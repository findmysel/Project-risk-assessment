"""
贝叶斯线性回归技术风险评估模型

论文依据:
"技术风险评估：选用贝叶斯线性回归算法，能够提供预测结果的不确定性估计，
适用于技术工艺、设备状态等技术装备风险的评估"

使用scikit-learn实现贝叶斯岭回归
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from .base_model import BaseRiskModel


class BayesianTechnologyRiskModel(BaseRiskModel):
    """
    贝叶斯技术风险评估模型
    
    特征包括:
    - 技术工艺成熟度
    - 设备状态
    - 技术创新能力
    - 技术人员水平
    - 技术投入
    """
    
    def __init__(self):
        """初始化贝叶斯回归模型"""
        super().__init__(
            model_name="贝叶斯技术风险模型",
            risk_dimension="technology"
        )
        
        # 特征名称
        self.feature_names = [
            'technology_maturity',      # 技术工艺成熟度
            'equipment_condition',      # 设备状态
            'innovation_capability',    # 技术创新能力
            'technical_personnel',      # 技术人员水平
            'technology_investment',    # 技术投入
            'equipment_age',            # 设备使用年限
            'maintenance_quality'       # 维护保养质量
        ]
        
        # 贝叶斯回归参数
        self.params = {
            'alpha_1': 1e-6,
            'alpha_2': 1e-6,
            'lambda_1': 1e-6,
            'lambda_2': 1e-6,
            'compute_score': True
        }
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练贝叶斯回归模型
        
        Args:
            X: 特征矩阵 shape=(n_samples, n_features)
            y: 目标变量 shape=(n_samples,)
            **kwargs: 额外参数
            
        Returns:
            训练结果字典
        """
        from sklearn.linear_model import BayesianRidge
        
        # 更新参数
        params = {**self.params, **kwargs}
        
        # 创建贝叶斯回归模型
        self.model = BayesianRidge(**params)
        
        # 训练模型
        self.model.fit(X, y)
        
        self.is_trained = True
        
        # 评估训练性能
        metrics = self.evaluate(X, y)
        
        # 获取特征重要性
        self.feature_importance = self.get_feature_importance()
        
        return {
            **metrics,
            'feature_importance': self.feature_importance,
            'alpha': float(self.model.alpha_),
            'lambda': float(self.model.lambda_)
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测技术风险评分
        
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
    
    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测技术风险评分及不确定性
        
        Args:
            X: 特征矩阵
            
        Returns:
            (预测值, 标准差) 元组
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 预测均值和标准差
        y_mean, y_std = self.model.predict(X, return_std=True)
        
        # 确保评分在0-10范围内
        y_mean = np.clip(y_mean, 0, 10)
        
        return y_mean, y_std
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性（基于回归系数）
        
        Returns:
            特征名称到重要性分数的映射
        """
        if not self.is_trained:
            return {}
        
        # 使用回归系数的绝对值作为特征重要性
        importance_scores = np.abs(self.model.coef_)
        
        # 归一化
        if importance_scores.sum() > 0:
            importance_scores = importance_scores / importance_scores.sum()
        else:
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
        解释单个预测结果（包含不确定性）
        
        Args:
            X: 特征矩阵
            index: 要解释的样本索引
            
        Returns:
            解释字典
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 预测（含不确定性）
        y_mean, y_std = self.predict_with_uncertainty(X[index:index+1])
        prediction = y_mean[0]
        uncertainty = y_std[0]
        
        # 获取特征值
        feature_values = {}
        for i, feature_name in enumerate(self.feature_names[:X.shape[1]]):
            feature_values[feature_name] = float(X[index, i])
        
        # 获取特征重要性
        importance = self.get_feature_importance()
        
        # 计算置信区间（95%）
        confidence_interval = (
            max(0, prediction - 1.96 * uncertainty),
            min(10, prediction + 1.96 * uncertainty)
        )
        
        return {
            'prediction': prediction,
            'uncertainty': uncertainty,
            'confidence_interval': confidence_interval,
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
            'technology_maturity': '技术工艺成熟度 - 影响生产稳定性',
            'equipment_condition': '设备状态 - 影响生产安全',
            'innovation_capability': '技术创新能力 - 影响竞争力',
            'technical_personnel': '技术人员水平 - 影响技术实施',
            'technology_investment': '技术投入 - 影响技术升级',
            'equipment_age': '设备使用年限 - 影响设备可靠性',
            'maintenance_quality': '维护保养质量 - 影响设备寿命'
        }
        return descriptions.get(feature_name, feature_name)


# 示例使用
if __name__ == "__main__":
    # 创建模型
    model = BayesianTechnologyRiskModel()
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 100
    X_train = np.random.rand(n_samples, 7) * 10  # 7个特征
    y_train = (X_train[:, 0] * 0.3 +  # 技术成熟度影响
               X_train[:, 1] * 0.25 +  # 设备状态影响
               X_train[:, 5] * 0.2 +   # 设备年限影响
               np.random.randn(n_samples) * 0.5)  # 噪声
    y_train = np.clip(y_train, 0, 10)
    
    # 训练模型
    print("训练贝叶斯技术风险模型...")
    results = model.train(X_train, y_train)
    
    print(f"\n训练结果:")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  R²: {results['r2']:.4f}")
    print(f"  相关系数: {results['correlation']:.4f}")
    print(f"  Alpha: {results['alpha']:.6f}")
    print(f"  Lambda: {results['lambda']:.6f}")
    
    print(f"\n特征重要性:")
    for feature, importance in results['feature_importance'].items():
        print(f"  {feature}: {importance:.4f}")
    
    # 测试预测（含不确定性）
    X_test = np.random.rand(5, 7) * 10
    predictions, uncertainties = model.predict_with_uncertainty(X_test)
    
    print(f"\n预测结果（含不确定性）:")
    for i, (pred, unc) in enumerate(zip(predictions, uncertainties)):
        print(f"  样本{i+1}: {pred:.2f} ± {unc:.2f} ({model._classify_risk(pred)})")
    
    # 解释预测
    explanation = model.explain_prediction(X_test, 0)
    print(f"\n预测解释:")
    print(f"  预测值: {explanation['prediction']:.2f}")
    print(f"  不确定性: {explanation['uncertainty']:.2f}")
    print(f"  95%置信区间: [{explanation['confidence_interval'][0]:.2f}, {explanation['confidence_interval'][1]:.2f}]")
    print(f"  风险等级: {explanation['risk_level']}")
    print(f"  主要风险因素:")
    for factor in explanation['top_risk_factors']:
        print(f"    - {factor['description']}: {factor['value']:.2f} (重要性: {factor['importance']:.4f})")
