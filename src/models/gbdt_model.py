"""
GBDT资源地质风险评估模型

论文依据:
"资源风险评估：采用梯度提升决策树（GBDT）算法，该算法能够自动捕捉特征间的
非线性关系和交互效应，精准适配资源储量、矿石品位等因素的复杂影响规律"

使用XGBoost实现GBDT算法
"""

from typing import Dict, Any, List, Union
import numpy as np
import sys
import os

# 添加项目根目录到路径
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.base_model import BaseRiskModel
from src.models.gbdt_feature_engineering import GBDTFeatureEngineer, ResourceData


class GBDTResourceRiskModel(BaseRiskModel):
    """
    GBDT资源地质风险评估模型
    
    特征包括:
    - 矿石品位
    - 资源储量
    - 地质条件稳定性
    - 开采难度
    - 矿区位置
    """
    
    def __init__(self):
        """初始化GBDT模型"""
        super().__init__(
            model_name="GBDT资源风险模型",
            risk_dimension="resource"
        )
        
        # 初始化特征工程器
        self.feature_engineer = GBDTFeatureEngineer()
        
        # 特征名称
        self.feature_names = self.feature_engineer.feature_names
        
        # XGBoost参数
        self.params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练GBDT模型
        
        Args:
            X: 特征矩阵 shape=(n_samples, n_features)
            y: 目标变量 shape=(n_samples,)
            **kwargs: 额外参数
            
        Returns:
            训练结果字典
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("请安装xgboost: pip install xgboost")
        
        # 更新参数
        params = {**self.params, **kwargs}
        
        # 创建XGBoost模型
        self.model = xgb.XGBRegressor(**params)
        
        # 训练模型
        self.model.fit(
            X, y,
            eval_set=[(X, y)],
            verbose=False
        )
        
        self.is_trained = True
        
        # 评估训练性能
        metrics = self.evaluate(X, y)
        
        # 获取特征重要性
        self.feature_importance = self.get_feature_importance()
        
        return {
            **metrics,
            'feature_importance': self.feature_importance
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测资源风险评分
        
        Args:
            X: 特征矩阵
            
        Returns:
            风险评分数组 (0-10)
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 预测
        predictions = self.model.predict(X)
        
        # 确保评分在0-10范围内
        predictions = np.clip(predictions, 0, 10)
        
        return predictions
    
    def predict_from_resource_data(self, data: Union[ResourceData, Dict[str, Any], List[Union[ResourceData, Dict[str, Any]]]]) -> np.ndarray:
        """
        从资源数据直接预测风险评分
        
        Args:
            data: ResourceData对象、字典或其列表
            
        Returns:
            风险评分数组 (0-10)
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 处理单个数据
        if isinstance(data, (ResourceData, dict)):
            features = self.feature_engineer.extract_features(data)
            features = features.reshape(1, -1)
        # 处理批量数据
        else:
            features = self.feature_engineer.extract_features_batch(data)
        
        return self.predict(features)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性
        
        Returns:
            特征名称到重要性分数的映射
        """
        if not self.is_trained:
            return {}
        
        # 获取XGBoost的特征重要性
        importance_scores = self.model.feature_importances_
        
        # 创建特征重要性字典
        importance_dict = {}
        for i, feature_name in enumerate(self.feature_names[:len(importance_scores)]):
            importance_dict[feature_name] = float(importance_scores[i])
        
        # 按重要性排序
        importance_dict = dict(sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        
        return importance_dict
    
    def explain_prediction(self, X: np.ndarray, index: int = 0) -> Dict[str, Any]:
        """
        解释单个预测结果
        
        Args:
            X: 特征矩阵
            index: 要解释的样本索引
            
        Returns:
            解释字典
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 预测
        prediction = self.predict(X[index:index+1])[0]
        
        # 获取特征值
        feature_values = {}
        for i, feature_name in enumerate(self.feature_names[:X.shape[1]]):
            feature_values[feature_name] = float(X[index, i])
        
        # 获取特征重要性
        importance = self.get_feature_importance()
        
        return {
            'prediction': prediction,
            'risk_level': self._classify_risk(prediction),
            'feature_values': feature_values,
            'feature_importance': importance,
            'top_risk_factors': self._identify_top_risk_factors(
                feature_values, importance
            )
        }
    
    def explain_resource_data(self, data: Union[ResourceData, Dict[str, Any]]) -> Dict[str, Any]:
        """
        从资源数据解释预测结果
        
        Args:
            data: ResourceData对象或字典
            
        Returns:
            包含预测、特征提取和解释的完整字典
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 提取特征并解释
        feature_explanation = self.feature_engineer.explain_features(data)
        
        # 预测
        features = self.feature_engineer.extract_features(data)
        prediction = self.predict(features.reshape(1, -1))[0]
        
        # 获取特征重要性
        importance = self.get_feature_importance()
        
        # 组合解释
        return {
            'prediction': float(prediction),
            'risk_level': self._classify_risk(prediction),
            'extracted_features': feature_explanation['features'],
            'raw_data': feature_explanation['raw_data'],
            'feature_descriptions': feature_explanation['descriptions'],
            'feature_importance': importance,
            'top_risk_factors': self._identify_top_risk_factors(
                feature_explanation['features'], importance
            )
        }
    
    def _classify_risk(self, score: float) -> str:
        """分类风险等级"""
        if score >= 7.0:
            return "高风险"
        elif score >= 4.0:
            return "中风险"
        else:
            return "低风险"
    
    def _identify_top_risk_factors(self, 
                                   feature_values: Dict[str, float],
                                   importance: Dict[str, float],
                                   top_n: int = 3) -> List[Dict[str, Any]]:
        """
        识别主要风险因素
        
        Args:
            feature_values: 特征值字典
            importance: 特征重要性字典
            top_n: 返回前N个因素
            
        Returns:
            风险因素列表
        """
        risk_factors = []
        
        for feature_name in list(importance.keys())[:top_n]:
            if feature_name in feature_values:
                risk_factors.append({
                    'factor': feature_name,
                    'value': feature_values[feature_name],
                    'importance': importance[feature_name],
                    'description': self._get_feature_description(feature_name)
                })
        
        return risk_factors
    
    def _get_feature_description(self, feature_name: str) -> str:
        """获取特征描述"""
        descriptions = {
            'ore_grade': '矿石品位 - 影响开采经济性',
            'reserve_volume': '储量规模 - 决定矿山寿命',
            'geological_stability': '地质稳定性 - 影响开采安全',
            'mining_difficulty': '开采难度 - 影响成本和进度',
            'location_risk': '位置风险 - 地理和政治因素',
            'resource_depletion': '资源枯竭度 - 可持续性风险',
            'exploration_cost': '勘探成本 - 前期投入风险'
        }
        return descriptions.get(feature_name, feature_name)


# 示例使用
if __name__ == "__main__":
    # 创建模型
    model = GBDTResourceRiskModel()
    
    print("=" * 70)
    print("GBDT资源风险模型 - 特征工程演示")
    print("=" * 70)
    
    # ========== 方法1: 使用原始特征矩阵训练 ==========
    print("\n方法1: 使用原始特征矩阵训练")
    print("-" * 70)
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 100
    X_train = np.random.rand(n_samples, 7) * 10  # 7个特征
    y_train = (X_train[:, 0] * 0.3 +  # 品位影响
               X_train[:, 2] * 0.25 +  # 稳定性影响
               X_train[:, 3] * 0.2 +   # 难度影响
               np.random.randn(n_samples) * 0.5)  # 噪声
    y_train = np.clip(y_train, 0, 10)
    
    # 训练模型
    print("训练GBDT资源风险模型...")
    results = model.train(X_train, y_train)
    
    print(f"\n训练结果:")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  R²: {results['r2']:.4f}")
    print(f"  相关系数: {results['correlation']:.4f}")
    
    print(f"\n特征重要性:")
    for feature, importance in results['feature_importance'].items():
        print(f"  {feature}: {importance:.4f}")
    
    # 测试预测
    X_test = np.random.rand(5, 7) * 10
    predictions = model.predict(X_test)
    
    print(f"\n预测结果:")
    for i, pred in enumerate(predictions):
        print(f"  样本{i+1}: {pred:.2f} ({model._classify_risk(pred)})")
    
    # ========== 方法2: 使用ResourceData和特征工程 ==========
    print("\n" + "=" * 70)
    print("方法2: 使用ResourceData和特征工程")
    print("-" * 70)
    
    # 创建示例资源数据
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
    
    # 使用ResourceData预测
    print("\n优质矿山预测:")
    pred_good = model.predict_from_resource_data(good_mine)[0]
    print(f"  风险评分: {pred_good:.2f} ({model._classify_risk(pred_good)})")
    
    print("\n高风险矿山预测:")
    pred_risky = model.predict_from_resource_data(risky_mine)[0]
    print(f"  风险评分: {pred_risky:.2f} ({model._classify_risk(pred_risky)})")
    
    # 详细解释
    print("\n" + "=" * 70)
    print("详细预测解释 - 优质矿山")
    print("-" * 70)
    explanation = model.explain_resource_data(good_mine)
    
    print(f"\n预测结果:")
    print(f"  风险评分: {explanation['prediction']:.2f}")
    print(f"  风险等级: {explanation['risk_level']}")
    
    print(f"\n提取的特征:")
    for feature, value in explanation['extracted_features'].items():
        print(f"  {feature}: {value:.2f}")
        print(f"    说明: {explanation['feature_descriptions'][feature]}")
    
    print(f"\n主要风险因素:")
    for factor in explanation['top_risk_factors']:
        print(f"  - {factor['description']}")
        print(f"    值: {factor['value']:.2f}")
        print(f"    重要性: {factor['importance']:.4f}")
    
    print("\n" + "=" * 70)
    print("特征工程演示完成")
    print("=" * 70)
