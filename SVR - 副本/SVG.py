import pandas as pd
import numpy as np
import os
import glob
import ast
from sklearn.svm import SVR
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib
from scipy.stats import uniform, loguniform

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
# 3. 遍历所有文件，展开 Vg-Id 数据，记录曲线ID，并进行严格清洗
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
    
    # 自动检测工作表名称（解决 Sheet1 不存在问题）
    try:
        xl = pd.ExcelFile(file_path)
        sheet_name = xl.sheet_names[0]
        df_raw = pd.read_excel(file_path, sheet_name=sheet_name)
        print(f"  使用工作表: {sheet_name}")
    except Exception as e:
        print(f"  读取失败: {e}")
        continue
    
    required_cols = ['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap',
                     'polarity', 'Vb', 'type', 'Vg', 'current']
    if not all(c in df_raw.columns for c in required_cols):
        print(f"  跳过，缺少列: {set(required_cols) - set(df_raw.columns)}")
        continue
    
    for idx, row in df_raw.iterrows():
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
            print(f"  警告: 第{idx}行列表无效，跳过该曲线")
            continue
        
        curve_id = f"{material}_{idx}"
        scalar = {
            'material': material,
            'Lg': row['Lg'], 'UL': row['UL'], 'Lz': row['Lz'],
            'eps_oxide': row['eps_oxide'], 'doping': row['doping'],
            'band_gap': row['band_gap'], 'Vb': row['Vb'],
            'polarity': row['polarity'], 'type': row['type']
        }
        
        for vg, curr in zip(vg_list, current_list):
            # ========== 关键清洗：剔除物理上不可能的电流值 ==========
            # 保留范围 1e-15 ~ 1e4 A（根据实际物理合理范围调整）
            if curr <= 0 or curr > 1e4:
                continue
            sample = scalar.copy()
            sample['curve_id'] = curve_id
            sample['Vg'] = vg
            sample['Id'] = curr
            all_rows.append(sample)
    
    print(f"  完成，该文件贡献 {len(df_raw)} 条曲线")

df_all = pd.DataFrame(all_rows)
print(f"\n总样本数（清洗后）: {len(df_all)}")
if len(df_all) == 0:
    raise ValueError("没有有效数据，请检查文件格式或清洗条件。")

# ------------------------------
# 4. 特征工程
# ------------------------------
# 4.1 拆分 polarity 三元组
def split_polarity(pol):
    pol_list = parse_list(pol)
    if len(pol_list) != 3:
        return (0.0, 0.0, 0.0)
    return pol_list[0], pol_list[1], pol_list[2]

df_all[['polarity_0', 'polarity_1', 'polarity_2']] = df_all['polarity'].apply(
    lambda x: pd.Series(split_polarity(x))
)

# 4.2 编码 type
type_map = {'n_type': 0, 'p_type': 1}
df_all['type_encoded'] = df_all['type'].map(type_map).fillna(2).astype(int)

# 4.3 材料名称：使用 OneHot 编码（避免标签编码的顺序问题）
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
material_ohe = ohe.fit_transform(df_all[['material']])
material_cols = [f"material_{cat}" for cat in ohe.categories_[0]]
material_df = pd.DataFrame(material_ohe, columns=material_cols, index=df_all.index)
df_all = pd.concat([df_all, material_df], axis=1)

# 4.4 对目标 Id 取对数（解决宽动态范围问题）
df_all['log_Id'] = np.log10(df_all['Id'])

# 检查对数目标范围是否合理（应大致在 -15 ~ 3 之间）
print(f"log_Id 范围: [{df_all['log_Id'].min():.2f}, {df_all['log_Id'].max():.2f}]")
if df_all['log_Id'].min() < -20 or df_all['log_Id'].max() > 10:
    print("警告: log_Id 范围异常，可能存在未清洗干净的极端值，请检查 Id 范围。")

# 4.5 选择特征列
feature_cols = (['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap', 'Vb', 'Vg',
                 'polarity_0', 'polarity_1', 'polarity_2', 'type_encoded'] +
                material_cols)
X = df_all[feature_cols].copy()
y = df_all['log_Id'].copy()
curve_ids = df_all['curve_id'].copy()

print("\n特征列表:")
print(feature_cols[:10], "... 共", len(feature_cols), "个特征")
print(f"材料类别数: {len(ohe.categories_[0])}")
print(f"总样本数: {len(X)}")

# ------------------------------
# 5. 按曲线划分训练集和测试集（避免数据泄露）
# ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=curve_ids))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(f"训练集样本数: {len(X_train)} (来自 {len(curve_ids[train_idx].unique())} 条曲线)")
print(f"测试集样本数: {len(X_test)} (来自 {len(curve_ids[test_idx].unique())} 条曲线)")

# ------------------------------
# 6. 特征标准化（SVR 必须）
# ------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 7. SVR 模型与随机搜索调参
# ------------------------------
print("\n开始 SVR 参数随机搜索...")
svr = SVR(kernel='rbf')
param_dist = {
    'C': loguniform(1e-1, 1e3),        # 0.1 ~ 1000
    'gamma': loguniform(1e-4, 1e1),    # 0.0001 ~ 10
    'epsilon': uniform(0.001, 0.05)    # 0.001 ~ 0.051
}

# 如果训练集很大，随机采样进行搜索以加速
if len(X_train) > 5000:
    rng = np.random.RandomState(42)
    idx_sub = rng.choice(len(X_train), size=3000, replace=False)
    X_sub = X_train_scaled[idx_sub]
    y_sub = y_train.iloc[idx_sub].values.ravel()
else:
    X_sub, y_sub = X_train_scaled, y_train.values.ravel()

random_search = RandomizedSearchCV(
    svr, param_dist, n_iter=30, cv=3, scoring='r2',
    random_state=42, n_jobs=-1, verbose=1
)
random_search.fit(X_sub, y_sub)

best_svr = random_search.best_estimator_
print("\n最佳 SVR 参数:", random_search.best_params_)
print("最佳交叉验证 R² (对数尺度):", random_search.best_score_)

# 使用全量训练数据重新拟合
best_svr.fit(X_train_scaled, y_train)

# ------------------------------
# 8. 模型评估
# ------------------------------
y_train_pred_log = best_svr.predict(X_train_scaled)
y_test_pred_log = best_svr.predict(X_test_scaled)

# 还原到原始电流
y_train_pred = 10 ** y_train_pred_log
y_test_pred = 10 ** y_test_pred_log
y_train_true = 10 ** y_train.values
y_test_true = 10 ** y_test.values

print("\n========== SVR 最终性能 ==========")
print(f"训练集 R² (log scale) : {r2_score(y_train, y_train_pred_log):.4f}")
print(f"测试集 R² (log scale) : {r2_score(y_test, y_test_pred_log):.4f}")
print(f"测试集 MAE (log scale) : {mean_absolute_error(y_test, y_test_pred_log):.4f} (log10 A)")
print(f"测试集 RMSE (log scale): {np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.4f} (log10 A)")

print(f"\n测试集 MAE (原始 Id) : {mean_absolute_error(y_test_true, y_test_pred):.4e} A")
print(f"测试集 RMSE (原始 Id): {np.sqrt(mean_squared_error(y_test_true, y_test_pred)):.4e} A")

# 检查预测范围是否合理
print(f"预测 log_Id 范围: [{y_test_pred_log.min():.2f}, {y_test_pred_log.max():.2f}]")
print(f"真实 log_Id 范围: [{y_test.min():.2f}, {y_test.max():.2f}]")

# ------------------------------
# 9. 绘制散点图（双对数坐标，限制合理范围）
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test_true, y_test_pred, alpha=0.3, s=5, edgecolors='k', linewidth=0.3)
ax_min = max(1e-12, min(y_test_true.min(), y_test_pred.min()))
ax_max = min(1e4, max(y_test_true.max(), y_test_pred.max()))
plt.plot([ax_min, ax_max], [ax_min, ax_max], 'r--', lw=2, label='Ideal')
plt.xscale('log')
plt.yscale('log')
plt.xlim(ax_min, ax_max)
plt.ylim(ax_min, ax_max)
plt.xlabel("True Id (A)")
plt.ylabel("Predicted Id (A)")
plt.title(f"SVR Test Set\nC={best_svr.C:.2f}, gamma={best_svr.gamma:.4f}, epsilon={best_svr.epsilon:.3f}")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("svr_optimized_pred_vs_true.png", dpi=150)
plt.show()

# ------------------------------
# 10. 保存模型和预处理器
# ------------------------------
joblib.dump(best_svr, "svr_optimized_model.pkl")
joblib.dump(scaler, "svr_scaler.pkl")
joblib.dump(ohe, "material_onehot.pkl")
print("\n模型已保存: svr_optimized_model.pkl")
print("标准化器已保存: svr_scaler.pkl")
print("材料 OneHot 编码器已保存: material_onehot.pkl")

# ------------------------------
# 11. 示例预测
# ------------------------------
# 构建一个示例样本（需包含所有特征列）
sample_material = "Arsenene"
# 将材料名转换为 OneHot 向量
sample_ohe = ohe.transform([[sample_material]])[0]
sample_dict = {
    'Lg': 1, 'UL': 0, 'Lz': 12.2, 'eps_oxide': 3.9, 'doping': 1e13,
    'band_gap': 1.76, 'Vb': 0.41, 'Vg': -1.5,
    'polarity_0': 0, 'polarity_1': 0, 'polarity_2': 1.0,
    'type_encoded': 0
}
# 加入材料 OneHot 列
for i, col in enumerate(material_cols):
    sample_dict[col] = sample_ohe[i]
sample_df = pd.DataFrame([sample_dict])[feature_cols]  # 确保列顺序一致
sample_scaled = scaler.transform(sample_df)
pred_log = best_svr.predict(sample_scaled)[0]
pred_id = 10 ** pred_log
print(f"\n示例预测: 材料={sample_material}, Vg={sample_dict['Vg']} V 时 Id ≈ {pred_id:.4e} A")