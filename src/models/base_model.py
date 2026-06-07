"""
基础模型类

定义所有风险评估模型的通用接口
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple
import numpy as np


class BaseRiskModel(ABC):
    """
    风险评估模型基类
    
    所有专用风险评估模型都应继承此类并实现抽象方法
    """
    
    def __init__(self, model_name: str, risk_dimension: str):
        """
        初始化基础模型
        
        Args:
            model_name: 模型名称
            risk_dimension: 风险维度（资源、安全、市场、环保、技术）
        """
        self.model_name = model_name
        self.risk_dimension = risk_dimension
        self.model = None
        self.is_trained = False
        self.feature_names = []
        self.feature_importance = {}
        
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            **kwargs: 其他训练参数
            
        Returns:
            训练结果字典，包含损失、准确率等指标
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测风险评分
        
        Args:
            X: 特征矩阵
            
        Returns:
            风险评分数组
        """
        pass
    
    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性
        
        Returns:
            特征名称到重要性分数的映射
        """
        pass
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            X: 特征矩阵
            y: 真实标签
            
        Returns:
            性能指标字典（RMSE, MAE, R²等）
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        y_pred = self.predict(X)
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        # 计算相关系数
        correlation = np.corrcoef(y, y_pred)[0, 1]
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'correlation': correlation
        }
    
    def save_model(self, filepath: str):
        """
        保存模型到文件
        
        Args:
            filepath: 保存路径
        """
        import joblib
        joblib.dump({
            'model': self.model,
            'model_name': self.model_name,
            'risk_dimension': self.risk_dimension,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }, filepath)
        
    def load_model(self, filepath: str):
        """
        从文件加载模型
        
        Args:
            filepath: 模型文件路径
        """
        import joblib
        data = joblib.load(filepath)
        self.model = data['model']
        self.model_name = data['model_name']
        self.risk_dimension = data['risk_dimension']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
