import pandas as pd
import numpy as np
import os
import glob
import ast
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# ------------------------------
# 1. 设置数据文件夹路径
# ------------------------------
data_folder = "./"   # 修改为实际路径
file_list = glob.glob(os.path.join(data_folder, "*.xlsx"))
print(f"找到 {len(file_list)} 个 Excel 文件")

# ------------------------------
# 2. 辅助函数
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
# 3. 读取所有文件，展开数据，记录曲线ID
# ------------------------------
all_rows = []
for file_path in file_list:
    base_name = os.path.basename(file_path)
    material = base_name.replace(".xlsx", "")
    for suffix in ["_DGFT", "_DGFET"]:
        if material.endswith(suffix):
            material = material[:-len(suffix)]
            break
    print(f"\n处理材料: {material}")
    xls = pd.ExcelFile(file_path)
    if len(xls.sheet_names) == 0:
        print(f"  跳过，文件无工作表")
        continue
    df_raw = pd.read_excel(file_path, sheet_name=xls.sheet_names[0])
    required_cols = ['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap',
                     'polarity', 'Vb', 'type', 'Vg', 'current']
    if not all(c in df_raw.columns for c in required_cols):
        print(f"  跳过，缺少列")
        continue
    for idx, row in df_raw.iterrows():
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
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
            sample = scalar.copy()
            sample['curve_id'] = curve_id
            sample['Vg'] = vg
            sample['Id'] = curr
            all_rows.append(sample)

df_all = pd.DataFrame(all_rows)
print(f"\n总样本数: {len(df_all)}")
if len(df_all) == 0:
    raise ValueError("无有效数据")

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
df_all['log_Id'] = np.log10(df_all['Id'].clip(lower=1e-20))

feature_cols = ['Lg', 'UL', 'Lz', 'eps_oxide', 'doping', 'band_gap', 'Vb', 'Vg',
                'polarity_0', 'polarity_1', 'polarity_2', 'type_encoded', 'material_encoded']
X = df_all[feature_cols].copy()
y = df_all['log_Id'].copy()
curve_ids = df_all['curve_id'].copy()

# ------------------------------
# 5. 按曲线划分数据集
# ------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=curve_ids))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
print(f"训练集: {len(X_train)} 样本, {len(curve_ids[train_idx].unique())} 曲线")
print(f"测试集: {len(X_test)} 样本, {len(curve_ids[test_idx].unique())} 曲线")

# ------------------------------
# 6. 特征缩放 (RobustScaler 抗异常值)
# ------------------------------
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 7. KNN 调参: 先无 PCA 搜索
# ------------------------------
param_grid = {
    'n_neighbors': [5, 7, 9, 11, 15, 21, 31, 41, 51],
    'weights': ['uniform', 'distance'],
    'p': [1, 2],
    'leaf_size': [20, 30, 40, 50]
}

knn = KNeighborsRegressor()
grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='r2', 
                           n_jobs=-1, verbose=1)
grid_search.fit(X_train_scaled, y_train)

best_knn = grid_search.best_estimator_
print("\n最佳 KNN 参数 (无 PCA):", grid_search.best_params_)
print("最佳交叉验证 R² (对数尺度):", grid_search.best_score_)

# 如果交叉验证 R² 太低，尝试 PCA 降维
if grid_search.best_score_ < 0.3:
    print("\n交叉验证 R² 过低，尝试 PCA 降维...")
    pca = PCA(n_components=0.95)  # 保留95%方差
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    print(f"PCA 降维后特征数: {X_train_pca.shape[1]}")
    print(f"解释方差比之和: {sum(pca.explained_variance_ratio_):.4f}")
    
    # 在降维后的数据上重新搜索
    grid_search_pca = GridSearchCV(knn, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=1)
    grid_search_pca.fit(X_train_pca, y_train)
    best_knn = grid_search_pca.best_estimator_
    print("\n最佳 KNN 参数 (PCA后):", grid_search_pca.best_params_)
    print("最佳交叉验证 R² (PCA后):", grid_search_pca.best_score_)
    # 保存 PCA 对象以便测试集变换
    pca_model = pca
    X_test_scaled = X_test_pca
    X_train_scaled = X_train_pca
else:
    pca_model = None

# ------------------------------
# 8. 评估最终模型
# ------------------------------
y_train_pred_log = best_knn.predict(X_train_scaled)
y_test_pred_log = best_knn.predict(X_test_scaled)

y_train_pred = 10 ** y_train_pred_log
y_test_pred = 10 ** y_test_pred_log
y_train_true = 10 ** y_train.values
y_test_true = 10 ** y_test.values

print("\n========== 最终 KNN 性能 ==========")
print(f"训练集 R² (log scale) : {r2_score(y_train, y_train_pred_log):.4f}")
print(f"测试集 R² (log scale) : {r2_score(y_test, y_test_pred_log):.4f}")
print(f"测试集 MAE (log scale) : {mean_absolute_error(y_test, y_test_pred_log):.4f} (log10 A)")
print(f"测试集 RMSE (log scale): {np.sqrt(mean_squared_error(y_test, y_test_pred_log)):.4f} (log10 A)")
print(f"\n测试集 MAE (原始 Id) : {mean_absolute_error(y_test_true, y_test_pred):.4e} A")
print(f"测试集 RMSE (原始 Id): {np.sqrt(mean_squared_error(y_test_true, y_test_pred)):.4e} A")

# ------------------------------
# 9. 绘图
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
plt.title(f"KNN (optimized) Test Set\nn_neighbors={best_knn.n_neighbors}, weights={best_knn.weights}")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("knn_optimized_pred_vs_true.png", dpi=150)
plt.show()

# ------------------------------
# 10. 保存模型和预处理器
# ------------------------------
joblib.dump(best_knn, "knn_optimized_model.pkl")
joblib.dump(scaler, "knn_robust_scaler.pkl")
if pca_model is not None:
    joblib.dump(pca_model, "knn_pca.pkl")
joblib.dump(le_material, "material_label_encoder.pkl")
print("\n模型和预处理器已保存。")
