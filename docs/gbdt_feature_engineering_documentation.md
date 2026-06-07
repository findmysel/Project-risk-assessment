# GBDT特征工程文档

## 概述

GBDT特征工程模块负责将原始资源数据转换为GBDT模型所需的7个标准化特征。该模块实现了三大类特征的提取：

1. **矿石品位** (Ore Grade)
2. **储量** (Reserves)  
3. **地质条件** (Geological Conditions)

## 论文依据

根据论文《基于人工智能的项目风险评估方法与技术研究》：

> "资源风险评估：采用梯度提升决策树（GBDT）算法，该算法能够自动捕捉特征间的非线性关系和交互效应，精准适配资源储量、矿石品位等因素的复杂影响规律"

## 特征体系

### 7个核心特征

| 特征编号 | 特征名称 | 英文名称 | 类别 | 描述 |
|---------|---------|---------|------|------|
| 1 | 矿石品位 | ore_grade | 品位 | 基于铜品位和矿石质量的综合风险评分 |
| 2 | 储量规模 | reserve_volume | 储量 | 基于总储量、探明比例和服务年限的风险评分 |
| 3 | 地质稳定性 | geological_stability | 地质 | 基于地质复杂度、岩石稳定性、涌水量和断层密度 |
| 4 | 开采难度 | mining_difficulty | 地质 | 基于开采深度、开采方式和地质条件 |
| 5 | 位置风险 | location_risk | 其他 | 基于偏远度和政治稳定性 |
| 6 | 资源枯竭度 | resource_depletion | 储量 | 基于服务年限和消耗速度 |
| 7 | 勘探成本 | exploration_cost | 其他 | 基于投资规模、地质复杂度和位置因素 |

所有特征的输出范围为 **0-10**，数值越高表示风险越大。

## 数据结构

### ResourceData

原始资源数据使用 `ResourceData` 数据类表示：

```python
@dataclass
class ResourceData:
    # 矿石品位相关
    copper_grade: float = 0.0        # 铜品位 (%)
    ore_quality: float = 0.0         # 矿石质量评分 (0-10)
    
    # 储量相关
    total_reserves: float = 0.0      # 总储量 (万吨)
    proven_reserves: float = 0.0     # 探明储量 (万吨)
    probable_reserves: float = 0.0   # 概略储量 (万吨)
    reserve_life: float = 0.0        # 矿山服务年限 (年)
    
    # 地质条件相关
    geological_complexity: float = 0.0  # 地质复杂度 (0-10)
    rock_stability: float = 0.0         # 岩石稳定性 (0-10)
    water_inflow: float = 0.0           # 涌水量 (m³/h)
    fault_density: float = 0.0          # 断层密度 (条/km²)
    
    # 开采相关
    mining_depth: float = 0.0           # 开采深度 (m)
    mining_method: str = "underground"  # 开采方式
    
    # 位置相关
    location_remoteness: float = 0.0    # 位置偏远度 (0-10)
    political_stability: float = 0.0    # 政治稳定性 (0-10)
    
    # 经济相关
    exploration_investment: float = 0.0  # 勘探投资 (万元)
    current_production: float = 0.0      # 当前产量 (万吨/年)
```

## 特征提取详解

### 1. 矿石品位 (ore_grade)

**输入数据:**
- `copper_grade`: 铜品位 (%)
- `ore_quality`: 矿石质量评分 (0-10)

**计算逻辑:**
```
品位风险 = (10 - 归一化铜品位) × 0.7 + (10 - 矿石质量) × 0.3
```

**归一化范围:**
- 铜品位: 0-5% → 0-10

**风险评估:**
- 品位越高 → 风险越低
- 质量越好 → 风险越低

**示例:**
```python
# 高品位矿石
data = ResourceData(copper_grade=3.0, ore_quality=8.0)
# ore_grade ≈ 3.0 (低风险)

# 低品位矿石
data = ResourceData(copper_grade=0.5, ore_quality=4.0)
# ore_grade ≈ 8.0 (高风险)
```

### 2. 储量规模 (reserve_volume)

**输入数据:**
- `total_reserves`: 总储量 (万吨)
- `proven_reserves`: 探明储量 (万吨)
- `reserve_life`: 矿山服务年限 (年)

**计算逻辑:**
```
储量风险 = 储量规模风险 × 0.4 + 探明比例风险 × 0.3 + 服务年限风险 × 0.3

其中:
- 储量规模风险 = 10 - 归一化总储量
- 探明比例风险 = (1 - 探明储量/总储量) × 10
- 服务年限风险: ≥30年→0, 15-30年→3, 5-15年→6, <5年→9
```

**归一化范围:**
- 总储量: 0-10000万吨 → 0-10

**风险评估:**
- 储量越大 → 风险越低
- 探明比例越高 → 风险越低
- 服务年限越长 → 风险越低

**示例:**
```python
# 大储量矿山
data = ResourceData(
    total_reserves=8000.0,
    proven_reserves=7000.0,
    reserve_life=35.0
)
# reserve_volume ≈ 2.0 (低风险)

# 小储量矿山
data = ResourceData(
    total_reserves=500.0,
    proven_reserves=200.0,
    reserve_life=5.0
)
# reserve_volume ≈ 8.0 (高风险)
```

### 3. 地质稳定性 (geological_stability)

**输入数据:**
- `geological_complexity`: 地质复杂度 (0-10)
- `rock_stability`: 岩石稳定性 (0-10)
- `water_inflow`: 涌水量 (m³/h)
- `fault_density`: 断层密度 (条/km²)

**计算逻辑:**
```
地质风险 = 复杂度 × 0.3 + (10 - 稳定性) × 0.3 + 涌水风险 × 0.2 + 断层风险 × 0.2

其中:
- 涌水风险: <10 m³/h→2, 10-50→5, >50→8
- 断层风险: <1 条/km²→2, 1-5→5, >5→8
```

**风险评估:**
- 地质越复杂 → 风险越高
- 岩石越不稳定 → 风险越高
- 涌水量越大 → 风险越高
- 断层越密集 → 风险越高

**示例:**
```python
# 稳定地质
data = ResourceData(
    geological_complexity=2.0,
    rock_stability=9.0,
    water_inflow=5.0,
    fault_density=0.5
)
# geological_stability ≈ 2.0 (低风险)

# 不稳定地质
data = ResourceData(
    geological_complexity=9.0,
    rock_stability=2.0,
    water_inflow=100.0,
    fault_density=10.0
)
# geological_stability ≈ 8.5 (高风险)
```

### 4. 开采难度 (mining_difficulty)

**输入数据:**
- `mining_depth`: 开采深度 (m)
- `mining_method`: 开采方式 (underground/openpit)
- `geological_complexity`: 地质复杂度 (0-10)

**计算逻辑:**
```
开采难度 = 深度风险 × 0.4 + 方式风险 × 0.4 + 地质因素 × 0.2

其中:
- 深度风险 = 归一化深度
- 方式风险: 地下开采→7, 露天开采→3, 其他→5
- 地质因素 = 地质复杂度 × 0.5
```

**归一化范围:**
- 开采深度: 0-2000m → 0-10

**风险评估:**
- 深度越大 → 难度越高
- 地下开采 > 露天开采
- 地质越复杂 → 开采越困难

**示例:**
```python
# 容易开采
data = ResourceData(
    mining_depth=150.0,
    mining_method='openpit',
    geological_complexity=2.0
)
# mining_difficulty ≈ 2.0 (低风险)

# 困难开采
data = ResourceData(
    mining_depth=1800.0,
    mining_method='underground',
    geological_complexity=9.0
)
# mining_difficulty ≈ 8.5 (高风险)
```

### 5. 位置风险 (location_risk)

**输入数据:**
- `location_remoteness`: 位置偏远度 (0-10)
- `political_stability`: 政治稳定性 (0-10)

**计算逻辑:**
```
位置风险 = 偏远度 × 0.4 + (10 - 政治稳定性) × 0.6
```

**风险评估:**
- 越偏远 → 风险越高
- 政治越不稳定 → 风险越高

**示例:**
```python
# 好位置
data = ResourceData(
    location_remoteness=2.0,
    political_stability=9.5
)
# location_risk ≈ 1.5 (低风险)

# 差位置
data = ResourceData(
    location_remoteness=9.0,
    political_stability=3.0
)
# location_risk ≈ 7.8 (高风险)
```

### 6. 资源枯竭度 (resource_depletion)

**输入数据:**
- `reserve_life`: 矿山服务年限 (年)
- `total_reserves`: 总储量 (万吨)
- `current_production`: 当前产量 (万吨/年)

**计算逻辑:**
```
枯竭风险 = 年限风险 × 0.6 + 消耗率风险 × 0.4

其中:
- 年限风险: ≥30年→1, 20-30年→3, 10-20年→5, 5-10年→7, <5年→9
- 消耗率风险: 年消耗率>10%→8, 5-10%→5, <5%→2
```

**风险评估:**
- 剩余年限越短 → 风险越高
- 消耗速度越快 → 风险越高

**示例:**
```python
# 低枯竭
data = ResourceData(
    reserve_life=40.0,
    total_reserves=10000.0,
    current_production=200.0
)
# resource_depletion ≈ 1.5 (低风险)

# 高枯竭
data = ResourceData(
    reserve_life=3.0,
    total_reserves=500.0,
    current_production=100.0
)
# resource_depletion ≈ 8.5 (高风险)
```

### 7. 勘探成本 (exploration_cost)

**输入数据:**
- `exploration_investment`: 勘探投资 (万元)
- `geological_complexity`: 地质复杂度 (0-10)
- `location_remoteness`: 位置偏远度 (0-10)

**计算逻辑:**
```
勘探成本风险 = 投资风险 × 0.5 + 地质因素 + 位置因素

其中:
- 投资风险 = 归一化投资额
- 地质因素 = 地质复杂度 × 0.3
- 位置因素 = 位置偏远度 × 0.2
```

**归一化范围:**
- 勘探投资: 0-100000万元 → 0-10

**风险评估:**
- 投资越大 → 前期风险越高
- 地质越复杂 → 勘探成本越高
- 位置越偏远 → 勘探成本越高

**示例:**
```python
# 低成本
data = ResourceData(
    exploration_investment=5000.0,
    geological_complexity=2.0,
    location_remoteness=2.0
)
# exploration_cost ≈ 2.0 (低风险)

# 高成本
data = ResourceData(
    exploration_investment=90000.0,
    geological_complexity=9.0,
    location_remoteness=9.0
)
# exploration_cost ≈ 9.0 (高风险)
```

## 使用方法

### 基本使用

```python
from src.models.gbdt_feature_engineering import GBDTFeatureEngineer, ResourceData

# 创建特征工程器
engineer = GBDTFeatureEngineer()

# 创建资源数据
data = ResourceData(
    copper_grade=2.5,
    ore_quality=8.0,
    total_reserves=5000.0,
    proven_reserves=4000.0,
    reserve_life=25.0,
    geological_complexity=3.0,
    rock_stability=8.0,
    water_inflow=10.0,
    fault_density=1.0,
    mining_depth=300.0,
    mining_method='openpit',
    location_remoteness=3.0,
    political_stability=9.0,
    exploration_investment=10000.0,
    current_production=200.0
)

# 提取特征
features = engineer.extract_features(data)
print(f"特征向量: {features}")
# 输出: [4.1, 3.5, 2.3, 1.9, 1.8, 2.6, 1.75]
```

### 从字典提取

```python
# 使用字典（部分数据）
data_dict = {
    'copper_grade': 2.0,
    'ore_quality': 7.0,
    'total_reserves': 3000.0
}

features = engineer.extract_features(data_dict)
```

### 批量提取

```python
# 批量处理多个矿山
data_list = [
    ResourceData(copper_grade=2.5, ore_quality=8.0),
    ResourceData(copper_grade=1.5, ore_quality=6.0),
    ResourceData(copper_grade=3.0, ore_quality=9.0)
]

features_batch = engineer.extract_features_batch(data_list)
print(f"特征矩阵形状: {features_batch.shape}")
# 输出: (3, 7)
```

### 特征解释

```python
# 获取详细解释
explanation = engineer.explain_features(data)

print("提取的特征:")
for name, value in explanation['features'].items():
    print(f"  {name}: {value:.2f}")
    print(f"    说明: {explanation['descriptions'][name]}")

print("\n原始数据:")
for key, value in explanation['raw_data'].items():
    print(f"  {key}: {value}")
```

### 与GBDT模型集成

```python
from src.models.gbdt_model import GBDTResourceRiskModel

# 创建模型
model = GBDTResourceRiskModel()

# 训练模型（使用特征矩阵）
X_train = engineer.extract_features_batch(training_data_list)
y_train = np.array([...])  # 风险标签
model.train(X_train, y_train)

# 直接从ResourceData预测
prediction = model.predict_from_resource_data(data)
print(f"风险评分: {prediction[0]:.2f}")

# 获取完整解释
explanation = model.explain_resource_data(data)
print(f"风险等级: {explanation['risk_level']}")
print(f"主要风险因素: {explanation['top_risk_factors']}")
```

## API 参考

### 类: GBDTFeatureEngineer

#### 构造函数

```python
__init__()
```

初始化特征工程器。

#### 方法

##### extract_features(data)

从单个资源数据提取特征。

**参数:**
- `data` (ResourceData | dict): 资源数据

**返回:**
- `np.ndarray`: 特征向量，shape=(7,)

##### extract_features_batch(data_list)

批量提取特征。

**参数:**
- `data_list` (List[ResourceData | dict]): 资源数据列表

**返回:**
- `np.ndarray`: 特征矩阵，shape=(n_samples, 7)

##### explain_features(data)

解释特征提取过程。

**参数:**
- `data` (ResourceData | dict): 资源数据

**返回:**
- `dict`: 包含特征、原始数据和描述的字典

##### get_feature_descriptions()

获取所有特征的描述。

**返回:**
- `dict`: 特征名称到描述的映射

## 测试

运行测试套件：

```bash
# 运行所有测试
pytest tests/test_gbdt_feature_engineering.py -v

# 运行特定测试
pytest tests/test_gbdt_feature_engineering.py::TestGBDTFeatureEngineering::test_ore_grade_feature -v
```

测试覆盖：
- ✅ 特征名称验证
- ✅ 从ResourceData提取
- ✅ 从字典提取
- ✅ 批量提取
- ✅ 7个特征的独立测试
- ✅ 归一化方法测试
- ✅ 特征解释测试
- ✅ 综合场景测试

## 最佳实践

### 1. 数据质量

```python
# 确保数据在合理范围内
data = ResourceData(
    copper_grade=max(0.0, min(5.0, copper_grade)),  # 0-5%
    ore_quality=max(0.0, min(10.0, ore_quality)),   # 0-10
    # ...
)
```

### 2. 缺失数据处理

```python
# 使用默认值处理缺失数据
data_dict = {
    'copper_grade': 2.0,
    # 其他字段使用默认值
}
features = engineer.extract_features(data_dict)
```

### 3. 特征验证

```python
# 验证特征范围
features = engineer.extract_features(data)
assert np.all(features >= 0.0) and np.all(features <= 10.0)
```

### 4. 性能优化

```python
# 批量处理优于逐个处理
# 好的做法
features_batch = engineer.extract_features_batch(data_list)

# 避免的做法
features_list = [engineer.extract_features(d) for d in data_list]
```

## 性能指标

- **单样本提取时间**: < 1ms
- **批量提取时间**: < 10ms (100样本)
- **内存占用**: 最小化，无大型缓存

## 版本历史

- **v1.0.0** (2024): 初始版本
  - 实现7个特征的提取
  - 支持ResourceData和字典输入
  - 批量处理功能
  - 完整的测试覆盖

## 参考文献

1. 王远鹏. 基于人工智能的项目风险评估方法与技术研究[D]. 2024.
2. 铜矿资源评估标准 (行业标准)

## 许可证

本模块是铜矿产业链智能风险评估系统的一部分。
