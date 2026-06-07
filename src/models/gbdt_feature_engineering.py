"""
GBDT资源风险模型特征工程模块

实现三大类特征的提取:
1. 矿石品位 (Ore Grade)
2. 储量 (Reserves)
3. 地质条件 (Geological Conditions)

论文依据:
"资源风险评估：采用梯度提升决策树（GBDT）算法，该算法能够自动捕捉特征间的
非线性关系和交互效应，精准适配资源储量、矿石品位等因素的复杂影响规律"
"""

from typing import Dict, Any, List, Union
import numpy as np
from dataclasses import dataclass


@dataclass
class ResourceData:
    """资源数据结构"""
    # 矿石品位相关
    copper_grade: float = 0.0  # 铜品位 (%)
    ore_quality: float = 0.0   # 矿石质量评分 (0-10)
    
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


class GBDTFeatureEngineer:
    """
    GBDT资源风险模型特征工程类
    
    将原始资源数据转换为模型所需的7个特征:
    1. ore_grade - 矿石品位
    2. reserve_volume - 储量规模
    3. geological_stability - 地质稳定性
    4. mining_difficulty - 开采难度
    5. location_risk - 位置风险
    6. resource_depletion - 资源枯竭度
    7. exploration_cost - 勘探成本
    """
    
    def __init__(self):
        """初始化特征工程器"""
        self.feature_names = [
            'ore_grade',
            'reserve_volume',
            'geological_stability',
            'mining_difficulty',
            'location_risk',
            'resource_depletion',
            'exploration_cost'
        ]
        
        # 特征归一化参数 (根据行业标准设定)
        self.normalization_params = {
            'copper_grade': {'min': 0.0, 'max': 5.0},      # 铜品位范围 0-5%
            'total_reserves': {'min': 0.0, 'max': 10000.0}, # 储量范围 0-1亿吨
            'mining_depth': {'min': 0.0, 'max': 2000.0},   # 深度范围 0-2000m
            'exploration_investment': {'min': 0.0, 'max': 100000.0}  # 投资范围 0-10亿元
        }
    
    def extract_features(self, data: Union[ResourceData, Dict[str, Any]]) -> np.ndarray:
        """
        从原始数据提取7个特征
        
        Args:
            data: ResourceData对象或字典
            
        Returns:
            特征向量 shape=(7,)
        """
        # 转换为ResourceData对象
        if isinstance(data, dict):
            data = ResourceData(**data)
        
        # 提取各个特征
        features = np.array([
            self._extract_ore_grade(data),
            self._extract_reserve_volume(data),
            self._extract_geological_stability(data),
            self._extract_mining_difficulty(data),
            self._extract_location_risk(data),
            self._extract_resource_depletion(data),
            self._extract_exploration_cost(data)
        ])
        
        # 确保特征在0-10范围内
        features = np.clip(features, 0.0, 10.0)
        
        return features
    
    def extract_features_batch(self, data_list: List[Union[ResourceData, Dict[str, Any]]]) -> np.ndarray:
        """
        批量提取特征
        
        Args:
            data_list: ResourceData对象或字典的列表
            
        Returns:
            特征矩阵 shape=(n_samples, 7)
        """
        features_list = []
        for data in data_list:
            features = self.extract_features(data)
            features_list.append(features)
        
        return np.array(features_list)
    
    # ========== 特征1: 矿石品位 (Ore Grade) ==========
    
    def _extract_ore_grade(self, data: ResourceData) -> float:
        """
        提取矿石品位特征
        
        考虑因素:
        - 铜品位: 主要指标
        - 矿石质量: 辅助指标
        
        计算逻辑:
        - 品位越高，风险越低
        - 质量越好，风险越低
        
        Returns:
            品位风险评分 (0-10, 越高风险越大)
        """
        # 归一化铜品位 (0-5% -> 0-10)
        normalized_grade = self._normalize(
            data.copper_grade,
            self.normalization_params['copper_grade']['min'],
            self.normalization_params['copper_grade']['max']
        ) * 10.0
        
        # 品位风险: 品位越低，风险越高
        grade_risk = 10.0 - normalized_grade
        
        # 考虑矿石质量
        quality_risk = 10.0 - data.ore_quality
        
        # 加权组合 (品位70%, 质量30%)
        ore_grade_risk = grade_risk * 0.7 + quality_risk * 0.3
        
        return ore_grade_risk
    
    # ========== 特征2: 储量规模 (Reserve Volume) ==========
    
    def _extract_reserve_volume(self, data: ResourceData) -> float:
        """
        提取储量规模特征
        
        考虑因素:
        - 总储量: 主要指标
        - 探明储量比例: 可靠性指标
        - 矿山服务年限: 可持续性指标
        
        计算逻辑:
        - 储量越大，风险越低
        - 探明比例越高，风险越低
        - 服务年限越长，风险越低
        
        Returns:
            储量风险评分 (0-10, 越高风险越大)
        """
        # 归一化总储量
        normalized_reserves = self._normalize(
            data.total_reserves,
            self.normalization_params['total_reserves']['min'],
            self.normalization_params['total_reserves']['max']
        ) * 10.0
        
        # 储量风险: 储量越小，风险越高
        volume_risk = 10.0 - normalized_reserves
        
        # 探明储量比例
        if data.total_reserves > 0:
            proven_ratio = data.proven_reserves / data.total_reserves
        else:
            proven_ratio = 0.0
        
        # 探明比例风险: 比例越低，风险越高
        proven_risk = (1.0 - proven_ratio) * 10.0
        
        # 服务年限风险: 年限越短，风险越高
        # 假设30年以上为低风险
        if data.reserve_life >= 30:
            life_risk = 0.0
        elif data.reserve_life >= 15:
            life_risk = 3.0
        elif data.reserve_life >= 5:
            life_risk = 6.0
        else:
            life_risk = 9.0
        
        # 加权组合 (储量40%, 探明比例30%, 年限30%)
        reserve_risk = volume_risk * 0.4 + proven_risk * 0.3 + life_risk * 0.3
        
        return reserve_risk
    
    # ========== 特征3: 地质稳定性 (Geological Stability) ==========
    
    def _extract_geological_stability(self, data: ResourceData) -> float:
        """
        提取地质稳定性特征
        
        考虑因素:
        - 地质复杂度: 主要指标
        - 岩石稳定性: 安全指标
        - 涌水量: 水文地质风险
        - 断层密度: 构造风险
        
        计算逻辑:
        - 地质越复杂，风险越高
        - 岩石越不稳定，风险越高
        - 涌水量越大，风险越高
        - 断层越密集，风险越高
        
        Returns:
            地质稳定性风险评分 (0-10, 越高风险越大)
        """
        # 地质复杂度风险 (直接使用)
        complexity_risk = data.geological_complexity
        
        # 岩石稳定性风险 (反向)
        stability_risk = 10.0 - data.rock_stability
        
        # 涌水量风险
        # 假设: <10 m³/h 低风险, 10-50 中风险, >50 高风险
        if data.water_inflow < 10:
            water_risk = 2.0
        elif data.water_inflow < 50:
            water_risk = 5.0
        else:
            water_risk = 8.0
        
        # 断层密度风险
        # 假设: <1 条/km² 低风险, 1-5 中风险, >5 高风险
        if data.fault_density < 1.0:
            fault_risk = 2.0
        elif data.fault_density < 5.0:
            fault_risk = 5.0
        else:
            fault_risk = 8.0
        
        # 加权组合 (复杂度30%, 稳定性30%, 涌水20%, 断层20%)
        geological_risk = (complexity_risk * 0.3 + 
                          stability_risk * 0.3 + 
                          water_risk * 0.2 + 
                          fault_risk * 0.2)
        
        return geological_risk
    
    # ========== 特征4: 开采难度 (Mining Difficulty) ==========
    
    def _extract_mining_difficulty(self, data: ResourceData) -> float:
        """
        提取开采难度特征
        
        考虑因素:
        - 开采深度: 主要指标
        - 开采方式: 技术难度
        - 地质复杂度: 辅助指标
        
        计算逻辑:
        - 深度越大，难度越高
        - 地下开采比露天开采难度高
        - 地质越复杂，开采越困难
        
        Returns:
            开采难度风险评分 (0-10, 越高风险越大)
        """
        # 归一化开采深度
        normalized_depth = self._normalize(
            data.mining_depth,
            self.normalization_params['mining_depth']['min'],
            self.normalization_params['mining_depth']['max']
        ) * 10.0
        
        # 深度风险
        depth_risk = normalized_depth
        
        # 开采方式风险
        if data.mining_method.lower() in ['underground', '地下']:
            method_risk = 7.0  # 地下开采高风险
        elif data.mining_method.lower() in ['openpit', 'open-pit', '露天']:
            method_risk = 3.0  # 露天开采中低风险
        else:
            method_risk = 5.0  # 其他方式中等风险
        
        # 地质复杂度影响开采难度
        geological_factor = data.geological_complexity * 0.5
        
        # 加权组合 (深度40%, 方式40%, 地质20%)
        mining_risk = depth_risk * 0.4 + method_risk * 0.4 + geological_factor * 0.2
        
        return mining_risk
    
    # ========== 特征5: 位置风险 (Location Risk) ==========
    
    def _extract_location_risk(self, data: ResourceData) -> float:
        """
        提取位置风险特征
        
        考虑因素:
        - 位置偏远度: 物流成本
        - 政治稳定性: 运营风险
        
        计算逻辑:
        - 越偏远，风险越高
        - 政治越不稳定，风险越高
        
        Returns:
            位置风险评分 (0-10, 越高风险越大)
        """
        # 偏远度风险 (直接使用)
        remoteness_risk = data.location_remoteness
        
        # 政治稳定性风险 (反向)
        political_risk = 10.0 - data.political_stability
        
        # 加权组合 (偏远度40%, 政治60%)
        location_risk = remoteness_risk * 0.4 + political_risk * 0.6
        
        return location_risk
    
    # ========== 特征6: 资源枯竭度 (Resource Depletion) ==========
    
    def _extract_resource_depletion(self, data: ResourceData) -> float:
        """
        提取资源枯竭度特征
        
        考虑因素:
        - 剩余储量: 主要指标
        - 当前产量: 消耗速度
        - 服务年限: 可持续性
        
        计算逻辑:
        - 剩余储量越少，枯竭风险越高
        - 产量越大，消耗越快
        - 服务年限越短，枯竭风险越高
        
        Returns:
            资源枯竭风险评分 (0-10, 越高风险越大)
        """
        # 服务年限风险
        if data.reserve_life >= 30:
            life_risk = 1.0  # 30年以上，低风险
        elif data.reserve_life >= 20:
            life_risk = 3.0
        elif data.reserve_life >= 10:
            life_risk = 5.0
        elif data.reserve_life >= 5:
            life_risk = 7.0
        else:
            life_risk = 9.0  # 5年以下，高风险
        
        # 产量消耗风险
        # 计算年消耗比例
        if data.total_reserves > 0 and data.current_production > 0:
            depletion_rate = data.current_production / data.total_reserves
            # 年消耗率 > 10% 高风险, 5-10% 中风险, < 5% 低风险
            if depletion_rate > 0.10:
                consumption_risk = 8.0
            elif depletion_rate > 0.05:
                consumption_risk = 5.0
            else:
                consumption_risk = 2.0
        else:
            consumption_risk = 5.0  # 无数据，中等风险
        
        # 加权组合 (年限60%, 消耗率40%)
        depletion_risk = life_risk * 0.6 + consumption_risk * 0.4
        
        return depletion_risk
    
    # ========== 特征7: 勘探成本 (Exploration Cost) ==========
    
    def _extract_exploration_cost(self, data: ResourceData) -> float:
        """
        提取勘探成本特征
        
        考虑因素:
        - 勘探投资: 主要指标
        - 地质复杂度: 影响勘探成本
        - 位置偏远度: 影响勘探成本
        
        计算逻辑:
        - 投资越大，前期风险越高
        - 地质越复杂，勘探成本越高
        - 位置越偏远，勘探成本越高
        
        Returns:
            勘探成本风险评分 (0-10, 越高风险越大)
        """
        # 归一化勘探投资
        normalized_investment = self._normalize(
            data.exploration_investment,
            self.normalization_params['exploration_investment']['min'],
            self.normalization_params['exploration_investment']['max']
        ) * 10.0
        
        # 投资风险
        investment_risk = normalized_investment
        
        # 地质复杂度增加勘探成本
        geological_factor = data.geological_complexity * 0.3
        
        # 位置偏远度增加勘探成本
        location_factor = data.location_remoteness * 0.2
        
        # 组合风险 (投资50%, 地质30%, 位置20%)
        exploration_risk = (investment_risk * 0.5 + 
                           geological_factor + 
                           location_factor)
        
        return exploration_risk
    
    # ========== 辅助方法 ==========
    
    def _normalize(self, value: float, min_val: float, max_val: float) -> float:
        """
        归一化到0-1范围
        
        Args:
            value: 原始值
            min_val: 最小值
            max_val: 最大值
            
        Returns:
            归一化后的值 (0-1)
        """
        if max_val <= min_val:
            return 0.0
        
        normalized = (value - min_val) / (max_val - min_val)
        return np.clip(normalized, 0.0, 1.0)
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        获取特征描述
        
        Returns:
            特征名称到描述的映射
        """
        return {
            'ore_grade': '矿石品位风险 - 基于铜品位和矿石质量',
            'reserve_volume': '储量规模风险 - 基于总储量、探明比例和服务年限',
            'geological_stability': '地质稳定性风险 - 基于地质复杂度、岩石稳定性、涌水量和断层密度',
            'mining_difficulty': '开采难度风险 - 基于开采深度、开采方式和地质条件',
            'location_risk': '位置风险 - 基于偏远度和政治稳定性',
            'resource_depletion': '资源枯竭风险 - 基于服务年限和消耗速度',
            'exploration_cost': '勘探成本风险 - 基于投资规模、地质复杂度和位置因素'
        }
    
    def explain_features(self, data: Union[ResourceData, Dict[str, Any]]) -> Dict[str, Any]:
        """
        解释特征提取过程
        
        Args:
            data: ResourceData对象或字典
            
        Returns:
            包含特征值和解释的字典
        """
        # 转换为ResourceData对象
        if isinstance(data, dict):
            data = ResourceData(**data)
        
        # 提取特征
        features = self.extract_features(data)
        
        # 构建解释
        explanations = {
            'features': {},
            'raw_data': {},
            'descriptions': self.get_feature_descriptions()
        }
        
        # 特征值
        for i, name in enumerate(self.feature_names):
            explanations['features'][name] = float(features[i])
        
        # 原始数据
        explanations['raw_data'] = {
            'copper_grade': data.copper_grade,
            'ore_quality': data.ore_quality,
            'total_reserves': data.total_reserves,
            'proven_reserves': data.proven_reserves,
            'reserve_life': data.reserve_life,
            'geological_complexity': data.geological_complexity,
            'rock_stability': data.rock_stability,
            'water_inflow': data.water_inflow,
            'fault_density': data.fault_density,
            'mining_depth': data.mining_depth,
            'mining_method': data.mining_method,
            'location_remoteness': data.location_remoteness,
            'political_stability': data.political_stability,
            'exploration_investment': data.exploration_investment,
            'current_production': data.current_production
        }
        
        return explanations


# 示例使用
if __name__ == "__main__":
    # 创建特征工程器
    engineer = GBDTFeatureEngineer()
    
    # 示例数据1: 优质矿山
    good_mine = ResourceData(
        copper_grade=2.5,           # 高品位
        ore_quality=8.0,            # 优质矿石
        total_reserves=5000.0,      # 大储量
        proven_reserves=4000.0,     # 高探明比例
        reserve_life=25.0,          # 长服务年限
        geological_complexity=3.0,  # 地质简单
        rock_stability=8.0,         # 岩石稳定
        water_inflow=5.0,           # 涌水量小
        fault_density=0.5,          # 断层少
        mining_depth=200.0,         # 浅部开采
        mining_method='openpit',    # 露天开采
        location_remoteness=3.0,    # 位置较好
        political_stability=9.0,    # 政治稳定
        exploration_investment=5000.0,  # 投资适中
        current_production=200.0    # 产量适中
    )
    
    # 示例数据2: 高风险矿山
    risky_mine = ResourceData(
        copper_grade=0.5,           # 低品位
        ore_quality=4.0,            # 矿石质量一般
        total_reserves=500.0,       # 小储量
        proven_reserves=200.0,      # 低探明比例
        reserve_life=8.0,           # 短服务年限
        geological_complexity=8.0,  # 地质复杂
        rock_stability=3.0,         # 岩石不稳定
        water_inflow=80.0,          # 涌水量大
        fault_density=8.0,          # 断层密集
        mining_depth=1500.0,        # 深部开采
        mining_method='underground', # 地下开采
        location_remoteness=8.0,    # 位置偏远
        political_stability=5.0,    # 政治不稳定
        exploration_investment=80000.0,  # 投资巨大
        current_production=80.0     # 高消耗
    )
    
    # 提取特征
    print("=" * 60)
    print("优质矿山特征提取")
    print("=" * 60)
    features_good = engineer.extract_features(good_mine)
    explanation_good = engineer.explain_features(good_mine)
    
    print("\n提取的特征:")
    for name, value in explanation_good['features'].items():
        print(f"  {name}: {value:.2f}")
        print(f"    说明: {explanation_good['descriptions'][name]}")
    
    print(f"\n平均风险评分: {features_good.mean():.2f}")
    
    print("\n" + "=" * 60)
    print("高风险矿山特征提取")
    print("=" * 60)
    features_risky = engineer.extract_features(risky_mine)
    explanation_risky = engineer.explain_features(risky_mine)
    
    print("\n提取的特征:")
    for name, value in explanation_risky['features'].items():
        print(f"  {name}: {value:.2f}")
        print(f"    说明: {explanation_risky['descriptions'][name]}")
    
    print(f"\n平均风险评分: {features_risky.mean():.2f}")
    
    # 批量提取
    print("\n" + "=" * 60)
    print("批量特征提取")
    print("=" * 60)
    
    data_list = [good_mine, risky_mine]
    features_batch = engineer.extract_features_batch(data_list)
    
    print(f"\n特征矩阵形状: {features_batch.shape}")
    print(f"特征矩阵:\n{features_batch}")
