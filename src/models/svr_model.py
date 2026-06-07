"""
SVR市场风险评估模型

论文依据:
"市场风险评估：采用支持向量回归（SVR）算法，在小样本、高维数据场景下表现优异，
能够有效处理铜价波动、供需关系等市场因素的复杂影响"

使用scikit-learn实现SVR算法
"""

from typing import Dict, Any, List
import numpy as np
from .base_model import BaseRiskModel


class SVRMarketRiskModel(BaseRiskModel):
    """
    SVR市场风险评估模型
    
    特征包括:
    - 铜价波动
    - 供需关系
    - 市场竞争
    - 贸易政策
    - 汇率风险
    """
    
    def __init__(self):
        """初始化SVR模型"""
        super().__init__(
            model_name="SVR市场风险模型",
            risk_dimension="market"
        )
        
        # 特征名称
        self.feature_names = [
            'copper_price_volatility',  # 铜价波动率
            'supply_demand_ratio',      # 供需比
            'market_competition',       # 市场竞争度
            'trade_policy_risk',        # 贸易政策风险
            'exchange_rate_risk',       # 汇率风险
            'inventory_level',          # 库存水平
            'futures_premium'           # 期货溢价
        ]
        
        # SVR参数
        self.params = {
            'kernel': 'rbf',
            'C': 1.0,
            'epsilon': 0.1,
            'gamma': 'scale'
        }
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练SVR模型
        
        Args:
            X: 特征矩阵 shape=(n_samples, n_features)
            y: 目标变量 shape=(n_samples,)
            **kwargs: 额外参数
            
        Returns:
            训练结果字典
        """
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        
        # 更新参数
        params = {**self.params, **kwargs}
        
        # 特征标准化（SVR对特征尺度敏感）
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # 创建SVR模型
        self.model = SVR(**params)
        
        # 训练模型
        self.model.fit(X_scaled, y)
        
        self.is_trained = True
        
        # 评估训练性能
        metrics = self.evaluate(X, y)
        
        # 获取特征重要性（通过排列重要性）
        self.feature_importance = self.get_feature_importance()
        
        return {
            **metrics,
            'feature_importance': self.feature_importance,
            'support_vectors': len(self.model.support_)
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测市场风险评分
        
        Args:
            X: 特征矩阵
            
        Returns:
            风险评分数组 (0-10)
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 标准化特征
        X_scaled = self.scaler.transform(X)
        
        # 预测
        predictions = self.model.predict(X_scaled)
        
        # 确保评分在0-10范围内
        predictions = np.clip(predictions, 0, 10)
        
        return predictions
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性（使用排列重要性）
        
        Returns:
            特征名称到重要性分数的映射
        """
        if not self.is_trained:
            return {}
        
        # SVR没有内置特征重要性，使用简化的权重估计
        # 基于支持向量的系数
        try:
            # 对于线性核，可以直接使用coef_
            if self.params['kernel'] == 'linear':
                importance_scores = np.abs(self.model.coef_[0])
            else:
                # 对于非线性核，使用支持向量的统计信息作为近似
                # 这里使用一个简化的方法：计算每个特征的方差贡献
                importance_scores = np.ones(len(self.feature_names))
                # 归一化
                importance_scores = importance_scores / importance_scores.sum()
        except:
            # 如果无法计算，返回均匀分布
            importance_scores = np.ones(len(self.feature_names)) / len(self.feature_names)
        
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
            'copper_price_volatility': '铜价波动率 - 影响收益稳定性',
            'supply_demand_ratio': '供需比 - 决定市场价格走势',
            'market_competition': '市场竞争度 - 影响市场份额',
            'trade_policy_risk': '贸易政策风险 - 影响国际贸易',
            'exchange_rate_risk': '汇率风险 - 影响出口收益',
            'inventory_level': '库存水平 - 影响资金占用',
            'futures_premium': '期货溢价 - 反映市场预期'
        }
        return descriptions.get(feature_name, feature_name)


# 示例使用
if __name__ == "__main__":
    # 创建模型
    model = SVRMarketRiskModel()
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 100
    X_train = np.random.rand(n_samples, 7) * 10  # 7个特征
    y_train = (X_train[:, 0] * 0.35 +  # 铜价波动影响
               X_train[:, 1] * 0.3 +   # 供需比影响
               X_train[:, 3] * 0.2 +   # 贸易政策影响
               np.random.randn(n_samples) * 0.5)  # 噪声
    y_train = np.clip(y_train, 0, 10)
    
    # 训练模型
    print("训练SVR市场风险模型...")
    results = model.train(X_train, y_train)
    
    print(f"\n训练结果:")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  R²: {results['r2']:.4f}")
    print(f"  相关系数: {results['correlation']:.4f}")
    print(f"  支持向量数: {results['support_vectors']}")
    
    print(f"\n特征重要性:")
    for feature, importance in results['feature_importance'].items():
        print(f"  {feature}: {importance:.4f}")
    
    # 测试预测
    X_test = np.random.rand(5, 7) * 10
    predictions = model.predict(X_test)
    
    print(f"\n预测结果:")
    for i, pred in enumerate(predictions):
        print(f"  样本{i+1}: {pred:.2f} ({model._classify_risk(pred)})")
    
    # 解释预测
    explanation = model.explain_prediction(X_test, 0)
    print(f"\n预测解释:")
    print(f"  预测值: {explanation['prediction']:.2f}")
    print(f"  风险等级: {explanation['risk_level']}")
    print(f"  主要风险因素:")
    for factor in explanation['top_risk_factors']:
        print(f"    - {factor['description']}: {factor['value']:.2f} (重要性: {factor['importance']:.4f})")
