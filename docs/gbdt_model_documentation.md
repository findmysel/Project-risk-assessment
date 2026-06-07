# GBDT资源风险评估模型文档

## 概述

GBDT（梯度提升决策树）资源风险评估模型是铜矿产业链智能风险评估系统的核心组件之一，专门用于评估资源地质相关的风险。

### 论文依据

根据论文《基于人工智能的项目风险评估方法与技术研究》：

> "资源风险评估：采用梯度提升决策树（GBDT）算法，该算法能够自动捕捉特征间的非线性关系和交互效应，精准适配资源储量、矿石品位等因素的复杂影响规律"

## 技术实现

### 框架选择

- **算法**: GBDT (Gradient Boosting Decision Tree)
- **实现框架**: XGBoost 3.2.0
- **基类**: `BaseRiskModel`

### 模型特征

模型使用7个关键特征来评估资源风险：

| 特征名称 | 英文名称 | 描述 | 影响因素 |
|---------|---------|------|---------|
| 矿石品位 | ore_grade | 矿石中有用成分的含量 | 影响开采经济性 |
| 储量规模 | reserve_volume | 矿产资源的总储量 | 决定矿山寿命 |
| 地质稳定性 | geological_stability | 地质条件的稳定程度 | 影响开采安全 |
| 开采难度 | mining_difficulty | 开采作业的技术难度 | 影响成本和进度 |
| 位置风险 | location_risk | 地理和政治因素 | 影响运营稳定性 |
| 资源枯竭度 | resource_depletion | 资源消耗程度 | 可持续性风险 |
| 勘探成本 | exploration_cost | 前期勘探投入 | 前期投入风险 |

## 使用方法

### 基本使用

```python
from src.models.gbdt_model import GBDTResourceRiskModel
import numpy as np

# 1. 创建模型实例
model = GBDTResourceRiskModel()

# 2. 准备训练数据
# X: shape=(n_samples, 7) - 7个特征
# y: shape=(n_samples,) - 风险评分 (0-10)
X_train = np.array([...])  # 训练特征
y_train = np.array([...])  # 训练标签

# 3. 训练模型
results = model.train(X_train, y_train)
print(f"RMSE: {results['rmse']:.4f}")
print(f"R²: {results['r2']:.4f}")

# 4. 预测
X_test = np.array([...])  # 测试特征
predictions = model.predict(X_test)

# 5. 获取特征重要性
importance = model.get_feature_importance()
for feature, score in importance.items():
    print(f"{feature}: {score:.4f}")
```

### 高级功能

#### 1. 自定义训练参数

```python
# 使用自定义XGBoost参数
custom_params = {
    'max_depth': 8,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'subsample': 0.9
}

results = model.train(X_train, y_train, **custom_params)
```

#### 2. 预测解释

```python
# 获取详细的预测解释
explanation = model.explain_prediction(X_test, index=0)

print(f"预测风险评分: {explanation['prediction']:.2f}")
print(f"风险等级: {explanation['risk_level']}")

print("\n特征值:")
for feature, value in explanation['feature_values'].items():
    print(f"  {feature}: {value:.2f}")

print("\n主要风险因素:")
for factor in explanation['top_risk_factors']:
    print(f"  - {factor['description']}")
    print(f"    值: {factor['value']:.2f}")
    print(f"    重要性: {factor['importance']:.4f}")
```

#### 3. 模型保存和加载

```python
# 保存模型
model.save_model('models/gbdt_resource_model.pkl')

# 加载模型
new_model = GBDTResourceRiskModel()
new_model.load_model('models/gbdt_resource_model.pkl')

# 使用加载的模型进行预测
predictions = new_model.predict(X_test)
```

#### 4. 模型评估

```python
# 评估模型性能
metrics = model.evaluate(X_test, y_test)

print(f"RMSE: {metrics['rmse']:.4f}")
print(f"MAE: {metrics['mae']:.4f}")
print(f"R²: {metrics['r2']:.4f}")
print(f"相关系数: {metrics['correlation']:.4f}")
```

## API 参考

### 类: GBDTResourceRiskModel

继承自 `BaseRiskModel`

#### 构造函数

```python
__init__()
```

初始化GBDT资源风险模型。

**属性:**
- `model_name`: "GBDT资源风险模型"
- `risk_dimension`: "resource"
- `feature_names`: 7个特征名称列表
- `params`: XGBoost默认参数

#### 方法

##### train(X, y, **kwargs)

训练GBDT模型。

**参数:**
- `X` (np.ndarray): 特征矩阵，shape=(n_samples, 7)
- `y` (np.ndarray): 目标变量，shape=(n_samples,)
- `**kwargs`: 额外的XGBoost参数

**返回:**
- `dict`: 包含训练指标的字典
  - `rmse`: 均方根误差
  - `mae`: 平均绝对误差
  - `r2`: R²分数
  - `correlation`: 相关系数
  - `feature_importance`: 特征重要性字典

**示例:**
```python
results = model.train(X_train, y_train, max_depth=8)
```

##### predict(X)

预测风险评分。

**参数:**
- `X` (np.ndarray): 特征矩阵，shape=(n_samples, 7)

**返回:**
- `np.ndarray`: 风险评分数组，范围[0, 10]

**异常:**
- `RuntimeError`: 如果模型未训练

**示例:**
```python
predictions = model.predict(X_test)
```

##### get_feature_importance()

获取特征重要性。

**返回:**
- `dict`: 特征名称到重要性分数的映射，按重要性降序排列

**示例:**
```python
importance = model.get_feature_importance()
```

##### explain_prediction(X, index=0)

解释单个预测结果。

**参数:**
- `X` (np.ndarray): 特征矩阵
- `index` (int): 要解释的样本索引，默认为0

**返回:**
- `dict`: 包含以下键的解释字典
  - `prediction`: 预测的风险评分
  - `risk_level`: 风险等级（低/中/高风险）
  - `feature_values`: 特征值字典
  - `feature_importance`: 特征重要性字典
  - `top_risk_factors`: 前3个主要风险因素列表

**示例:**
```python
explanation = model.explain_prediction(X_test, 0)
```

##### evaluate(X, y)

评估模型性能。

**参数:**
- `X` (np.ndarray): 特征矩阵
- `y` (np.ndarray): 真实标签

**返回:**
- `dict`: 性能指标字典

**示例:**
```python
metrics = model.evaluate(X_test, y_test)
```

##### save_model(filepath)

保存模型到文件。

**参数:**
- `filepath` (str): 保存路径

**示例:**
```python
model.save_model('models/gbdt_model.pkl')
```

##### load_model(filepath)

从文件加载模型。

**参数:**
- `filepath` (str): 模型文件路径

**示例:**
```python
model.load_model('models/gbdt_model.pkl')
```

## 模型参数

### 默认XGBoost参数

```python
{
    'objective': 'reg:squarederror',  # 回归任务
    'max_depth': 6,                   # 树的最大深度
    'learning_rate': 0.1,             # 学习率
    'n_estimators': 100,              # 树的数量
    'subsample': 0.8,                 # 样本采样比例
    'colsample_bytree': 0.8,          # 特征采样比例
    'random_state': 42                # 随机种子
}
```

### 参数调优建议

| 参数 | 建议范围 | 说明 |
|-----|---------|------|
| max_depth | 3-10 | 较大值可能过拟合 |
| learning_rate | 0.01-0.3 | 较小值需要更多树 |
| n_estimators | 50-500 | 根据数据量调整 |
| subsample | 0.6-1.0 | 防止过拟合 |
| colsample_bytree | 0.6-1.0 | 特征采样比例 |

## 风险等级分类

模型输出的风险评分（0-10）被分为三个等级：

| 评分范围 | 风险等级 | 建议措施 |
|---------|---------|---------|
| 0.0 - 3.9 | 低风险 | 正常监控 |
| 4.0 - 6.9 | 中风险 | 加强关注，制定预案 |
| 7.0 - 10.0 | 高风险 | 立即采取措施，重点管控 |

## 性能指标

### 测试结果

基于模拟数据的测试结果：

- **RMSE**: < 0.02
- **R²**: > 0.999
- **相关系数**: > 0.999
- **训练时间**: < 1秒 (100样本)
- **预测时间**: < 0.01秒 (10样本)

### 论文目标

根据论文要求，混合模型（包含GBDT）应达到：

- **RMSE**: ≤ 6.74
- **相关系数**: ≥ 0.903

## 特征重要性分析

模型自动计算每个特征的重要性，典型的重要性排序为：

1. **地质稳定性** (geological_stability) - 约27%
2. **矿石品位** (ore_grade) - 约24%
3. **开采难度** (mining_difficulty) - 约20%
4. **资源枯竭度** (resource_depletion) - 约10%
5. **位置风险** (location_risk) - 约10%
6. **储量规模** (reserve_volume) - 约5%
7. **勘探成本** (exploration_cost) - 约4%

*注：实际重要性会根据训练数据变化*

## 最佳实践

### 1. 数据准备

```python
# 确保特征在合理范围内
X = np.clip(X, 0, 10)

# 确保目标变量在0-10范围
y = np.clip(y, 0, 10)

# 检查数据形状
assert X.shape[1] == 7, "特征数量必须为7"
```

### 2. 训练策略

```python
# 使用交叉验证
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    model.model, X_train, y_train,
    cv=5, scoring='neg_mean_squared_error'
)
print(f"交叉验证RMSE: {np.sqrt(-scores.mean()):.4f}")
```

### 3. 模型监控

```python
# 定期评估模型性能
metrics = model.evaluate(X_test, y_test)

# 如果性能下降，考虑重新训练
if metrics['rmse'] > threshold:
    print("模型性能下降，建议重新训练")
```

## 故障排除

### 常见问题

#### 1. ImportError: No module named 'xgboost'

**解决方案:**
```bash
pip install xgboost
```

#### 2. RuntimeError: 模型尚未训练

**解决方案:**
在调用 `predict()` 之前先调用 `train()`。

#### 3. 预测值全部相同

**可能原因:**
- 训练数据质量差
- 特征缺乏变化
- 模型参数不合适

**解决方案:**
- 检查训练数据
- 调整模型参数
- 增加训练样本

## 集成示例

### 与混合模型集成

```python
from src.models.hybrid_model import HybridRiskModel

# 创建混合模型
hybrid_model = HybridRiskModel()

# GBDT模型会自动作为资源风险评估的子模型
# 在混合模型中使用
```

### 批量预测

```python
# 批量处理多个项目
projects = [...]  # 项目列表

results = []
for project in projects:
    X = extract_features(project)  # 提取特征
    risk_score = model.predict(X.reshape(1, -1))[0]
    explanation = model.explain_prediction(X.reshape(1, -1), 0)
    
    results.append({
        'project_id': project['id'],
        'risk_score': risk_score,
        'risk_level': explanation['risk_level'],
        'top_factors': explanation['top_risk_factors']
    })
```

## 版本历史

- **v1.0.0** (2024): 初始版本
  - 实现基本GBDT功能
  - 支持7个资源特征
  - 集成XGBoost框架
  - 提供预测解释功能

## 参考文献

1. 王远鹏. 基于人工智能的项目风险评估方法与技术研究[D]. 2024.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD.

## 许可证

本模型是铜矿产业链智能风险评估系统的一部分。

## 联系方式

如有问题或建议，请联系开发团队。
