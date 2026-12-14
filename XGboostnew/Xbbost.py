import pandas as pd
import numpy as np
import os
import glob
import ast
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# ------------------------------
# 1. 设置路径
# ------------------------------
data_folder = "./"
file_list = glob.glob(os.path.join(data_folder, "*.xlsx"))
print(f"找到 {len(file_list)} 个文件")

# ------------------------------
# 2. 解析函数
# ------------------------------
def parse_list(s):
    if isinstance(s, str):
        try:
            return ast.literal_eval(s)
        except:
            return []
    else:
        return s if isinstance(s, list) else []

# ------------------------------
# 3. 读取并展开数据，同时清洗异常 Id
# 
# 参数说明：
#   Ly: 沟道长度（channel length），单位为纳米(nm)
#       - 数据类型: int 或 float
#       - 取值范围: 1 ~ 1000 nm（FET器件典型沟道长度范围）
#       - 必填项: 是（已添加到 required_cols）
#       - 用途: 作为模型输入特征之一，影响晶体管的电流特性
# ------------------------------
all_rows = []
for file_path in file_list:
    base_name = os.path.basename(file_path)
    material = base_name.replace(".xlsx", "")
    for suffix in ["_DGFT", "_DGFET"]:
        if material.endswith(suffix):
            material = material[:-len(suffix)]
            break
    print(f"\n处理: {material}")
    # 尝试自动检测工作表名称（解决 Sheet1 不存在问题）
    try:
        df_raw = pd.read_excel(file_path, sheet_name=None)
        sheet_names = list(df_raw.keys())
        print(f"  可用工作表: {sheet_names}")
        df_raw = pd.read_excel(file_path, sheet_name=sheet_names[0])  # 读取第一个
    except Exception as e:
        print(f"  读取失败: {e}")
        continue

    required_cols = ['Lg', 'UL', 'Lz', 'Ly', 'doping', 'band_gap',
                     'polarity', 'Vb', 'type', 'Vg', 'current']
    if not all(c in df_raw.columns for c in required_cols):
        print(f"  跳过，缺少列: {set(required_cols) - set(df_raw.columns)}")
        continue

    for idx, row in df_raw.iterrows():
        # Ly 参数验证：确保 Ly 为正数且在合理范围内 (1nm - 1000nm)
        ly_value = row['Ly']
        if not isinstance(ly_value, (int, float)) or ly_value <= 0 or ly_value > 1000:
            print(f"  跳过行 {idx}: Ly={ly_value} 超出有效范围 (1-1000 nm)")
            continue
        
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
            continue
        curve_id = f"{material}_{idx}"
        scalar = {
            'material': material,
            'Lg': row['Lg'], 'UL': row['UL'], 'Lz': row['Lz'], 'Ly': row['Ly'],
            'doping': row['doping'],
            'band_gap': row['band_gap'], 'Vb': row['Vb'],
            'polarity': row['polarity'], 'type': row['type']
        }
        for vg, curr in zip(vg_list, current_list):
            # 清洗：丢弃 Id 明显异常的值（比如 >1e10 或 <=0）
            if curr > 1e10 or curr <= 0:
                continue
            sample = scalar.copy()
            sample['curve_id'] = curve_id
            sample['Vg'] = vg
            sample['Id'] = curr
            all_rows.append(sample)

df_all = pd.DataFrame(all_rows)
print(f"\n总样本数（清洗后）: {len(df_all)}")

# ------------------------------
# 4. 特征工程
# ------------------------------
def split_polarity(pol):
    pol_list = parse_list(pol)
    if len(pol_list) != 3:
        return (0.0, 0.0, 0.0)
    return pol_list[0], pol_list[1], pol_list[2]

df_all[['polarity_0', 'polarity_1', 'polarity_2']] = df_all['polarity'].apply(
    lambda x: pd.Series(split_polarity(x))
)

type_map = {'n_type': 1, 'p_type': -1}
df_all['type_encoded'] = df_all['type'].map(type_map).fillna(0).astype(int)

# 材料名称使用 OneHot 编码（避免标签编码引入顺序）
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
material_ohe = ohe.fit_transform(df_all[['material']])
material_cols = [f"material_{cat}" for cat in ohe.categories_[0]]
material_df = pd.DataFrame(material_ohe, columns=material_cols, index=df_all.index)
df_all = pd.concat([df_all, material_df], axis=1)

# 对数目标
df_all['log_Id'] = np.log10(df_all['Id'].clip(lower=1e-20))

# 特征列（去除原始 material 列）
feature_cols = (['Lg', 'UL', 'Lz', 'Ly', 'doping', 'band_gap', 'Vb', 'Vg',
                 'polarity_0', 'polarity_1', 'polarity_2', 'type_encoded'] +
                material_cols)
X = df_all[feature_cols].copy()
y = df_all['log_Id'].copy()
curve_ids = df_all['curve_id'].copy()

print("特征数:", len(feature_cols))

# ------------------------------
# 5. 按曲线划分
# ------------------------------
from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=curve_ids))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# ------------------------------
# 6. XGBoost 模型（强正则化 + 可选随机搜索）
# ------------------------------
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=500,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=1.0,      # L1 正则
    reg_lambda=2.0,     # L2 正则
    random_state=42,
    n_jobs=-1
)

# 随机搜索调优（可选，耗时较长）
# param_dist = {
#     'n_estimators': [300, 500],
#     'max_depth': [5, 6, 7],
#     'learning_rate': [0.01, 0.03, 0.05],
#     'reg_alpha': [0.5, 1, 2],
#     'reg_lambda': [1, 2, 3]
# }
# random_search = RandomizedSearchCV(xgb_model, param_dist, n_iter=20, cv=3,
#                                    scoring='r2', random_state=42, n_jobs=-1)
# random_search.fit(X_train, y_train)
# xgb_model = random_search.best_estimator_
# print("Best params:", random_search.best_params_)

xgb_model.fit(X_train, y_train)

# ------------------------------
# 7. 评估
# ------------------------------
y_train_pred_log = xgb_model.predict(X_train)
y_test_pred_log = xgb_model.predict(X_test)

y_train_pred = 10 ** y_train_pred_log
y_test_pred = 10 ** y_test_pred_log
y_train_true = 10 ** y_train.values
y_test_true = 10 ** y_test.values

print("\n========== XGBoost 性能 ==========")
print(f"训练集 R² (log scale) : {r2_score(y_train, y_train_pred_log):.4f}")
print(f"测试集 R² (log scale) : {r2_score(y_test, y_test_pred_log):.4f}")
print(f"测试集 MAE (log scale) : {mean_absolute_error(y_test, y_test_pred_log):.4f} (log10 A)")
print(f"测试集 RMSE (log scale): {np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.4f} (log10 A)")

# 检查预测值范围是否合理
print(f"预测 log_Id 范围: [{y_test_pred_log.min():.2f}, {y_test_pred_log.max():.2f}]")
print(f"真实 log_Id 范围: [{y_test.min():.2f}, {y_test.max():.2f}]")

# ------------------------------
# 8. 绘图（加上坐标范围限制）
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test_true, y_test_pred, alpha=0.3, s=5, edgecolors='k', linewidth=0.3)
# 限制坐标轴到合理范围
ax_min = max(1e-12, min(y_test_true.min(), y_test_pred.min()))
ax_max = min(1e3, max(y_test_true.max(), y_test_pred.max()))  # 限制最大1e3
plt.plot([ax_min, ax_max], [ax_min, ax_max], 'r--', lw=2, label='Ideal')
plt.xscale('log')
plt.yscale('log')
plt.xlim(ax_min, ax_max)
plt.ylim(ax_min, ax_max)
plt.xlabel("True Id (A)")
plt.ylabel("Predicted Id (A)")
plt.title("XGBoost (cleaned + onehot + regularization)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("xgb_improved.png", dpi=150)
plt.show()

# ------------------------------
# 9. 保存模型
# ------------------------------
joblib.dump(xgb_model, "xgboost_improved.pkl")
joblib.dump(ohe, "material_onehot.pkl")
print("\n模型已保存。")