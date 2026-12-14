import pandas as pd
import numpy as np
import os
import glob
import ast
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# ------------------------------
# 1. 设置数据文件夹路径
# ------------------------------
data_folder = "./"   # 修改为存放所有 .xlsx 文件的路径
file_list = glob.glob(os.path.join(data_folder, "*.xlsx"))
print(f"找到 {len(file_list)} 个 Excel 文件:")
for f in file_list:
    print("  -", os.path.basename(f))

# ------------------------------
# 2. 辅助函数：解析字符串列表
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
# 3. 遍历所有文件，展开 Vg-Id 数据，记录曲线ID
# ------------------------------
all_rows = []
for file_path in file_list:
    base_name = os.path.basename(file_path)
    material = base_name.replace(".xlsx", "")
    for suffix in ["_DGFT", "_DGFET"]:
        if material.endswith(suffix):
            material = material[:-len(suffix)]
            break
    print(f"\n处理材料: {material} ({base_name})")
    
    try:
        xls = pd.ExcelFile(file_path)
        sheet_names = xls.sheet_names
        if not sheet_names:
            print(f"  跳过 {base_name}，文件中没有工作表")
            continue
        df_raw = pd.read_excel(file_path, sheet_name=sheet_names[0])
        print(f"  使用工作表: {sheet_names[0]}")
    except Exception as e:
        print(f"  读取 {base_name} 失败: {str(e)}")
        continue
    required_cols = ['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap',
                     'polarity', 'Vb', 'type', 'Vg', 'current']
    if not all(c in df_raw.columns for c in required_cols):
        print(f"  跳过 {base_name}，缺少必要列")
        continue
    
    for idx, row in df_raw.iterrows():
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
            print(f"  警告: {base_name} 第{idx}行数据无效，跳过该曲线")
            continue
        
        curve_id = f"{material}_{idx}"   # 每条曲线的唯一标识
        
        scalar = {
            'material': material,
            'Lg': row['Lg'],
            'UL': row['UL'],
            'Lz': row['Lz'],
            'eps_oxide': row['eps_oxide'],
            'doping': row['doping'],
            'band_gap': row['band_gap'],
            'Vb': row['Vb'],
            'polarity': row['polarity'],
            'type': row['type']
        }
        
        for vg, curr in zip(vg_list, current_list):
            sample = scalar.copy()
            sample['curve_id'] = curve_id
            sample['Vg'] = vg
            sample['Id'] = curr
            all_rows.append(sample)
    
    print(f"  完成，该文件贡献 {len(df_raw)} 条曲线")

df_all = pd.DataFrame(all_rows)
print(f"\n总展开样本数: {len(df_all)}")
if len(df_all) == 0:
    raise ValueError("没有有效数据，请检查文件格式。")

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

type_map = {'n_type': 0, 'p_type': 1}
df_all['type_encoded'] = df_all['type'].map(type_map).fillna(2).astype(int)

le_material = LabelEncoder()
df_all['material_encoded'] = le_material.fit_transform(df_all['material'])

# 对目标取对数
df_all['log_Id'] = np.log10(df_all['Id'].clip(lower=1e-20))

feature_cols = ['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap', 'Vb', 'Vg',
                'polarity_0', 'polarity_1', 'polarity_2', 'type_encoded', 'material_encoded']
X = df_all[feature_cols].copy()
y = df_all['log_Id'].copy()
curve_ids = df_all['curve_id'].copy()

print("\n特征列表:")
print(feature_cols)
print(f"材料类别数: {len(le_material.classes_)}")
print(f"总样本数: {len(X)}")

# ------------------------------
# 5. 按曲线划分训练集和测试集
# ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=curve_ids))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(f"\n训练集样本数: {len(X_train)} (来自 {len(curve_ids[train_idx].unique())} 条曲线)")
print(f"测试集样本数: {len(X_test)} (来自 {len(curve_ids[test_idx].unique())} 条曲线)")

# ------------------------------
# 6. XGBoost 模型训练（带超参数调优）
# ------------------------------
# 基础模型参数（可先快速测试，再调优）
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# 可选：随机搜索超参数（如需调优，取消注释）
# param_dist = {
#     'n_estimators': [100, 200, 300, 500],
#     'max_depth': [5, 7, 9, 12],
#     'learning_rate': [0.01, 0.05, 0.1, 0.2],
#     'subsample': [0.7, 0.8, 0.9, 1.0],
#     'colsample_bytree': [0.6, 0.8, 1.0],
#     'reg_alpha': [0, 0.1, 0.5, 1],
#     'reg_lambda': [1, 1.5, 2]
# }
# random_search = RandomizedSearchCV(xgb_model, param_dist, n_iter=30, cv=3,
#                                    scoring='r2', random_state=42, n_jobs=-1, verbose=1)
# random_search.fit(X_train, y_train)
# xgb_model = random_search.best_estimator_
# print("最佳参数:", random_search.best_params_)

# 直接训练（如不调优）
xgb_model.fit(X_train, y_train)

# ------------------------------
# 7. 评估模型
# ------------------------------
y_train_pred_log = xgb_model.predict(X_train)
y_test_pred_log = xgb_model.predict(X_test)

# 还原到原始电流
y_train_pred = 10 ** y_train_pred_log
y_test_pred = 10 ** y_test_pred_log
y_train_true = 10 ** y_train.values
y_test_true = 10 ** y_test.values

print("\n========== XGBoost 性能 ==========")
print(f"训练集 R² (log scale) : {r2_score(y_train, y_train_pred_log):.4f}")
print(f"测试集 R² (log scale) : {r2_score(y_test, y_test_pred_log):.4f}")
print(f"测试集 MAE (log scale) : {mean_absolute_error(y_test, y_test_pred_log):.4f} (log10 A)")
print(f"测试集 RMSE (log scale): {np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.4f} (log10 A)")

print(f"\n测试集 MAE (原始 Id) : {mean_absolute_error(y_test_true, y_test_pred):.4e} A")
print(f"测试集 RMSE (原始 Id): {np.sqrt(mean_squared_error(y_test_true, y_test_pred)):.4e} A")

# ------------------------------
# 8. 特征重要性分析
# ------------------------------
importance = xgb_model.feature_importances_
indices = np.argsort(importance)[::-1]
plt.figure(figsize=(10, 6))
plt.title("XGBoost Feature Importance")
plt.barh(range(len(feature_cols)), importance[indices], align="center")
plt.yticks(range(len(feature_cols)), [feature_cols[i] for i in indices])
plt.xlabel("Relative Importance")
plt.tight_layout()
plt.savefig("xgb_feature_importance.png", dpi=150)
plt.show()

# ------------------------------
# 9. 绘制测试集预测 vs 真实散点图（双对数坐标）
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test_true, y_test_pred, alpha=0.3, s=5, edgecolors='k', linewidth=0.3)
min_val = max(1e-12, min(y_test_true.min(), y_test_pred.min()))
max_val = max(y_test_true.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
plt.xscale('log')
plt.yscale('log')
plt.xlabel("True Id (A)")
plt.ylabel("Predicted Id (A)")
plt.title("XGBoost Test Set: True vs Predicted Current")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("xgb_pred_vs_true_all_materials.png", dpi=150)
plt.show()

# ------------------------------
# 10. 保存模型和编码器
# ------------------------------
joblib.dump(xgb_model, "xgboost_id_model.pkl")
joblib.dump(le_material, "material_label_encoder.pkl")
print("\n模型已保存: xgboost_id_model.pkl")
print("材料编码器已保存: material_label_encoder.pkl")

# ------------------------------
# 11. 示例预测
# ------------------------------
sample = pd.DataFrame([{
    'Lg': 1, 'UL': 0, 'Lz': 12.2, 'eps_oxide': 3.9, 'doping': 1e13,
    'band_gap': 1.76, 'Vb': 0.41, 'Vg': -1.5,
    'polarity_0': 0, 'polarity_1': 0, 'polarity_2': 1.0,
    'type_encoded': 0,
    'material_encoded': le_material.transform(['Arsenene'])[0]
}])
pred_log = xgb_model.predict(sample)
pred_id = 10 ** pred_log[0]
print(f"\n示例预测: 材料=Arsenene, Vg={sample['Vg'].iloc[0]} V 时 Id ≈ {pred_id:.4e} A")