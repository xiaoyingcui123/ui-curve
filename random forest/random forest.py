import pandas as pd
import numpy as np
import os
import glob
import ast
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# ------------------------------
# 参数说明文档
# ------------------------------
# Ly参数说明:
#   - 参数名称: Ly
#   - 数据类型: float或int
#   - 单位: nm（纳米）
#   - 取值范围: 必须为正数 (> 0)
#   - 是否必填: 是
#   - 用途: 描述器件在Y方向的物理尺寸，影响电流传输特性
#   - 位置: 在Excel数据文件中作为列名存在，在特征工程中作为数值特征使用
#   - 验证规则: 
#     * 必须为数值类型（int或float）
#     * 值必须大于0
#     * 不能为空值或NaN
#   - 示例值: 1.5, 2.0, 3.5等
#
# 器件类型(type)参数说明:
#   - 参数名称: type
#   - 数据类型: string
#   - 是否必填: 是
#   - 用途: 描述器件的导电类型
#   - 取值映射:
#     * n_type -> 1 (电子型器件)
#     * p_type -> -1 (空穴型器件)
#     * 其他 -> 0 (未知或未定义类型)
#   - 编码后字段名: type_encoded
#
# 其他几何参数说明:
#   - Lg: 栅极长度，单位：nm，必填，正数
#   - UL: 上层厚度，单位：nm，必填，非负数
#   - Lz: Z方向长度，单位：nm，必填，正数
#   - Ly: Y方向长度，单位：nm，必填，正数
#
# 材料参数说明:
#   - doping: 掺杂浓度，单位：cm^-3，必填，正数
#   - band_gap: 带隙宽度，单位：eV，必填，正数
#   - Vb: 内置电势，单位：V，必填
#
# 注意事项:
#   1. 所有Excel数据文件必须包含以下列: Lg, UL, Ly, Lz, doping, band_gap, Vb, type, Vg, current
#   2. Ly值会在数据加载时进行验证，无效值会被过滤
#   3. 预测新样本时必须提供有效的Ly值和type_encoded值
#   4. eps_oxide参数已移除，不再使用
#   5. polarity参数已移除，不再使用

# ------------------------------
# 1. 设置数据文件夹路径
# ------------------------------
# 请将下面的路径修改为存放所有材料 .xlsx 文件的文件夹
data_folder = "./"   # 当前目录，可改为实际路径，如 "./materials_data/"

# 获取所有 .xlsx 文件（支持 .xlsx 扩展名）
file_list = glob.glob(os.path.join(data_folder, "*.xlsx"))
print(f"找到 {len(file_list)} 个 Excel 文件:")
for f in file_list:
    print("  -", os.path.basename(f))

# ------------------------------
# 2. 定义解析列表的辅助函数
# ------------------------------
def parse_list(s):
    """将字符串形式的列表转换为Python列表"""
    if isinstance(s, str):
        try:
            return ast.literal_eval(s)
        except:
            return []
    else:
        return s if isinstance(s, list) else []

def validate_parameters(params):
    """
    验证输入参数的有效性
    
    参数说明:
        Ly (float): Y方向长度参数，单位：nm
            - 数据类型: float或int
            - 取值范围: 必须为正数 (> 0)
            - 是否必填: 是
            - 用途: 描述器件在Y方向的物理尺寸，影响电流传输特性
    
    返回:
        tuple: (is_valid: bool, error_message: str)
    """
    if 'Ly' in params:
        ly_value = params['Ly']
        if not isinstance(ly_value, (int, float)):
            return False, f"Ly参数类型错误，应为数值类型，实际为{type(ly_value)}"
        if ly_value <= 0:
            return False, f"Ly参数值无效，必须为正数，实际值为{ly_value}"
    return True, ""

# ------------------------------
# 3. 遍历每个文件，提取材料名称，并展开 Vg-Id 数据
# ------------------------------
all_rows = []   # 存储所有展开后的样本

for file_path in file_list:
    # 提取材料名称：去掉路径和扩展名，并去掉可能的 "_DGFT" / "_DGFET" 后缀
    base_name = os.path.basename(file_path)
    material = base_name.replace(".xlsx", "")
    for suffix in ["_DGFT", "_DGFET"]:
        if material.endswith(suffix):
            material = material[:-len(suffix)]
            break
    print(f"\n处理材料: {material} ({base_name})")
    
    # 读取 Excel 文件（使用索引0读取第一个工作表，避免工作表名称问题）
    df_raw = pd.read_excel(file_path, sheet_name=0)
    
    # 检查必需的列是否存在
    required_cols = ['Lg', 'UL', 'Ly', 'Lz', 'doping', 'band_gap', 
                     'Vb', 'type', 'Vg', 'current']
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        print(f"  跳过 {base_name}，缺少列: {missing}")
        continue
    
    # 只保留需要的列，并删除含有空值的行（避免后续解析错误）
    df_raw = df_raw[required_cols].dropna()
    
    # 验证Ly参数的有效性
    if 'Ly' in df_raw.columns:
        invalid_ly = df_raw[~df_raw['Ly'].apply(lambda x: isinstance(x, (int, float)) and x > 0)]
        if len(invalid_ly) > 0:
            print(f"  警告: {base_name} 中有 {len(invalid_ly)} 行的Ly值无效（必须为正数），这些行将被移除")
            df_raw = df_raw[df_raw['Ly'].apply(lambda x: isinstance(x, (int, float)) and x > 0)]
    
    # 逐行展开 Vg 和 current 列表
    for idx, row in df_raw.iterrows():
        vg_list = parse_list(row['Vg'])
        current_list = parse_list(row['current'])
        if not vg_list or not current_list or len(vg_list) != len(current_list):
            print(f"  警告: {base_name} 第{idx}行 Vg/current 列表无效或长度不一致，跳过该行")
            continue
        
        # 标量特征（不包括 Vg 本身）
        scalar = {
            'material': material,
            'Lg': row['Lg'],
            'UL': row['UL'],
            'Ly': row['Ly'],
            'Lz': row['Lz'],
            'doping': row['doping'],
            'band_gap': row['band_gap'],
            'Vb': row['Vb'],
            'type': row['type']
        }
        # 展开每个 Vg 点
        for vg, curr in zip(vg_list, current_list):
            sample = scalar.copy()
            sample['Vg'] = vg
            sample['Id'] = curr
            all_rows.append(sample)
    
    print(f"  完成，已添加 {len(df_raw)} 行的展开数据")

# 合并所有样本
df_all = pd.DataFrame(all_rows)
print(f"\n总样本数（展开后）: {len(df_all)}")
if len(df_all) == 0:
    raise ValueError("没有有效数据，请检查文件格式和列名是否正确。")

# ------------------------------
# 4. 特征工程
# ------------------------------
# 4.1 处理 type：映射为数值（n_type -> 1, p_type -> -1, 其他 -> 0）
type_map = {'n_type': 1, 'p_type': -1}
df_all['type_encoded'] = df_all['type'].map(type_map).fillna(0).astype(int)

# 4.3 处理材料名称：使用 LabelEncoder 编码
le_material = LabelEncoder()
df_all['material_encoded'] = le_material.fit_transform(df_all['material'])

# 4.4 选择最终特征列
feature_cols = ['Lg', 'UL', 'Ly', 'Lz', 'doping', 'band_gap', 'Vb', 'Vg',
                'type_encoded', 'material_encoded']
X = df_all[feature_cols]
y = df_all['Id']

print("\n特征列表:")
print(X.columns.tolist())
print(f"材料类别数: {len(le_material.classes_)}")
print("材料映射:", dict(zip(le_material.classes_, le_material.transform(le_material.classes_))))

# ------------------------------
# 5. 划分训练集和测试集
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# ------------------------------
# 6. 训练随机森林回归模型（可调整超参数）
# ------------------------------
rf = RandomForestRegressor(
    n_estimators=150,        # 树的数量
    max_depth=20,            # 最大深度
    min_samples_split=5,     # 内部节点再划分所需最小样本数
    min_samples_leaf=2,      # 叶子节点最少样本数
    random_state=42,
    n_jobs=-1                # 使用所有CPU核心
)
rf.fit(X_train, y_train)

# ------------------------------
# 7. 模型评估
# ------------------------------
y_train_pred = rf.predict(X_train)
y_test_pred = rf.predict(X_test)

print("\n========== 模型性能（随机森林） ==========")
print(f"训练集 R2  : {r2_score(y_train, y_train_pred):.4f}")
print(f"测试集 R2  : {r2_score(y_test, y_test_pred):.4f}")
print(f"测试集 MAE : {mean_absolute_error(y_test, y_test_pred):.4e} A")
print(f"测试集 RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4e} A")

# ------------------------------
# 8. 特征重要性分析
# ------------------------------
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Random Forest Feature Importance (All Materials)")
plt.barh(range(len(feature_cols)), importances[indices], align="center")
plt.yticks(range(len(feature_cols)), [feature_cols[i] for i in indices])
plt.xlabel("Relative Importance")
plt.tight_layout()
plt.savefig("feature_importance_all_materials.png", dpi=150)
plt.show()

# ------------------------------
# 9. 预测 vs 真实值散点图（测试集）
# ------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_pred, alpha=0.4, s=8, edgecolors='k', linewidth=0.5)
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel("True Id (A)")
plt.ylabel("Predicted Id (A)")
plt.title("Test Set: True vs Predicted Current (All Materials)")
plt.xscale('log')
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pred_vs_true_all_materials.png", dpi=150)
plt.show()

# ------------------------------
# 10. 保存模型和材料编码器
# ------------------------------
joblib.dump(rf, "random_forest_id_model_multi_material.pkl")
joblib.dump(le_material, "material_label_encoder.pkl")
print("\n模型已保存为 random_forest_id_model_multi_material.pkl")
print("材料编码器已保存为 material_label_encoder.pkl")

# ------------------------------
# 11. 示例：对新样本进行预测（包含材料名称）
# ------------------------------
# 假设新样本是某一种已知材料（如 Arsenene），给定其他参数
new_sample = pd.DataFrame([{
    'Lg': 1, 'UL': 0, 'Ly': 1.5, 'Lz': 12.2, 'doping': 1e13,
    'band_gap': 1.76, 'Vb': 0.41, 'Vg': -1.5,
    'type_encoded': 1,               # n_type (ntype=1)
    'material_encoded': le_material.transform(['Arsenene'])[0]  # 必须在训练集中出现过的材料名
}])

# 验证新样本参数
is_valid, error_msg = validate_parameters(new_sample.iloc[0].to_dict())
if not is_valid:
    print(f"参数验证失败: {error_msg}")
else:
    pred_id = rf.predict(new_sample)
    print(f"\n示例预测: 材料=Arsenene, Vg={new_sample['Vg'].iloc[0]} V 时 Id ≈ {pred_id[0]:.4e} A")
print("预测值统计:")
print(pd.Series(y_test_pred).describe())
print("真实值统计:")
print(pd.Series(y_test).describe())
print("预测值与真实值的相关系数:", np.corrcoef(y_test, y_test_pred)[0,1])
print(f"训练集 R^2: {r2_score(y_train, y_train_pred):.4f}")