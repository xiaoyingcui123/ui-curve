import pandas as pd
import numpy as np
import os
import glob
import ast
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# ------------------------------
# 1. 设置数据文件夹路径
# ------------------------------
data_folder = "./"   # 请修改为存放所有 .xlsx 文件的文件夹路径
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
# 3. 遍历所有文件，展开 Vg-Id 数据，同时记录曲线 ID
# ------------------------------
all_rows = []
for file_path in file_list:
    # 提取材料名称（去除路径和后缀）
    base_name = os.path.basename(file_path)
    material = base_name.replace(".xlsx", "")
    for suffix in ["_DGFT", "_DGFET"]:
        if material.endswith(suffix):
            material = material[:-len(suffix)]
            break
    print(f"\n处理材料: {material} ({base_name})")
    
    # 获取Excel文件的所有工作表名称，使用第一个工作表
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    if len(sheet_names) == 0:
        print(f"  跳过 {base_name}，没有找到工作表")
        continue
    sheet_name = sheet_names[0]
    print(f"  使用工作表: {sheet_name}")
    df_raw = pd.read_excel(file_path, sheet_name=sheet_name)
    required_cols = ['Lg', 'UL', 'Lz', 'doping', 'band_gap', 
                     'polarity', 'Vb', 'type', 'Vg', 'current']
    if not all(c in df_raw.columns for c in required_cols):
        print(f"  跳过 {base_name}，缺少必要列")
        continue
    
    # 逐行展开（每条原始行对应一条 Id-Vg 曲线）
    for idx, row in df_raw.iterrows():
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
            print(f"  警告: {base_name} 第{idx}行数据无效，跳过该曲线")
            continue
        
        curve_id = f"{material}_{idx}"   # 每条曲线的唯一标识
        
        # 标量特征（每个曲线内这些值相同）
        scalar = {
            'material': material,
            'Lg': row['Lg'],
            'UL': row['UL'],
            'Lz': row['Lz'],
            'doping': row['doping'],
            'band_gap': row['band_gap'],
            'Vb': row['Vb'],
            'polarity': row['polarity'],
            'type': row['type']
        }
        
        # 展开每个 (Vg, Id) 点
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
# 4.1 处理 polarity 三元组
def split_polarity(pol):
    pol_list = parse_list(pol)
    if len(pol_list) != 3:
        return (0.0, 0.0, 0.0)
    return pol_list[0], pol_list[1], pol_list[2]

df_all[['polarity_0', 'polarity_1', 'polarity_2']] = df_all['polarity'].apply(
    lambda x: pd.Series(split_polarity(x))
)

# 4.2 处理 type
type_map = {'n_type': 1, 'p_type': -1}
df_all['type_encoded'] = df_all['type'].map(type_map).fillna(0).astype(int)

# 4.3 处理材料名称（LabelEncoder）
le_material = LabelEncoder()
df_all['material_encoded'] = le_material.fit_transform(df_all['material'])

# 4.4 对目标 Id 取对数（KNN 对尺度敏感，且电流范围极大）
df_all['log_Id'] = np.log10(df_all['Id'].clip(lower=1e-20))

# 4.5 选择特征列
feature_cols = ['Lg', 'UL', 'Lz', 'doping', 'band_gap', 'Vb', 'Vg',
                'polarity_0', 'polarity_1', 'polarity_2', 'type_encoded', 'material_encoded']
X = df_all[feature_cols].copy()
y = df_all['log_Id'].copy()
curve_ids = df_all['curve_id'].copy()

print("\n特征列表:")
print(feature_cols)
print(f"材料类别数: {len(le_material.classes_)}")
print(f"总样本数: {len(X)}")

# ------------------------------
# 5. 按曲线划分训练集和测试集（避免同一条曲线点分散）
# ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=curve_ids))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(f"\n训练集样本数: {len(X_train)} (来自 {len(curve_ids[train_idx].unique())} 条曲线)")
print(f"测试集样本数: {len(X_test)} (来自 {len(curve_ids[test_idx].unique())} 条曲线)")

# ------------------------------
# 6. 特征标准化（KNN 必须）
# ------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 7. KNN 模型与超参数网格搜索
# ------------------------------
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 15, 21],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]   # 1: Manhattan, 2: Euclidean
}

knn = KNeighborsRegressor()
grid_search = GridSearchCV(knn, param_grid, cv=3, scoring='r2', 
                           n_jobs=-1, verbose=1)
grid_search.fit(X_train_scaled, y_train)

best_knn = grid_search.best_estimator_
print("\n最佳 KNN 参数:", grid_search.best_params_)
print("最佳交叉验证 R^2 (对数尺度):", grid_search.best_score_)

# ------------------------------
# 8. 模型评估（在对数尺度和原始尺度上）
# ------------------------------
y_train_pred_log = best_knn.predict(X_train_scaled)
y_test_pred_log = best_knn.predict(X_test_scaled)

# 还原到原始电流
y_train_pred = 10 ** y_train_pred_log
y_test_pred = 10 ** y_test_pred_log
y_train_true = 10 ** y_train.values
y_test_true = 10 ** y_test.values

print("\n========== KNN 模型性能 ==========")
print(f"训练集 R^2 (log scale) : {r2_score(y_train, y_train_pred_log):.4f}")
print(f"测试集 R^2 (log scale) : {r2_score(y_test, y_test_pred_log):.4f}")
print(f"测试集 MAE (log scale) : {mean_absolute_error(y_test, y_test_pred_log):.4f} (log10 A)")
print(f"测试集 RMSE (log scale): {np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.4f} (log10 A)")

# 原始尺度上的评估（注意：R² 在原始尺度上可能很低，但对数尺度更合理）
print(f"\n测试集 MAE (原始 Id) : {mean_absolute_error(y_test_true, y_test_pred):.4e} A")
print(f"测试集 RMSE (原始 Id): {np.sqrt(mean_squared_error(y_test_true, y_test_pred)):.4e} A")

# ------------------------------
# 9. 绘制测试集预测 vs 真实散点图（双对数坐标）
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test_true, y_test_pred, alpha=0.4, s=8, edgecolors='k', linewidth=0.5)
min_val = max(1e-12, min(y_test_true.min(), y_test_pred.min()))
max_val = max(y_test_true.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
plt.xscale('log')
plt.yscale('log')
plt.xlabel("True Id (A)")
plt.ylabel("Predicted Id (A)")
plt.title(f"KNN Test Set: True vs Predicted Current\n(best n_neighbors={grid_search.best_params_['n_neighbors']})")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("knn_pred_vs_true_all_materials.png", dpi=150)
plt.show()

# ------------------------------
# 10. 保存模型和预处理器
# ------------------------------
joblib.dump(best_knn, "knn_id_model.pkl")
joblib.dump(scaler, "knn_scaler.pkl")
joblib.dump(le_material, "material_label_encoder.pkl")
print("\n模型已保存: knn_id_model.pkl")
print("标准化器已保存: knn_scaler.pkl")
print("材料编码器已保存: material_label_encoder.pkl")

# ------------------------------
# 11. 示例：对新样本进行预测
# ------------------------------
# 假设新样本是已知材料（如 Arsenene），需要提供所有特征，并使用相同的标准化和编码
new_sample = pd.DataFrame([{
    'Lg': 1, 'UL': 0, 'Lz': 12.2, 'doping': 1e13,
    'band_gap': 1.76, 'Vb': 0.41, 'Vg': -1.5,
    'polarity_0': 0, 'polarity_1': 0, 'polarity_2': 1.0,
    'type_encoded': 1,   # n_type
    'material_encoded': le_material.transform(['Arsenene'])[0]
}])
new_sample_scaled = scaler.transform(new_sample)
pred_log = best_knn.predict(new_sample_scaled)
pred_id = 10 ** pred_log[0]
print(f"\n示例预测: 材料=Arsenene, Vg={new_sample['Vg'].iloc[0]} V 时 Id ≈ {pred_id:.4e} A")