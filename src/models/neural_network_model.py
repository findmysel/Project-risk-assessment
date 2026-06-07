"""
神经网络环保风险评估模型

论文依据:
"环保风险评估：采用神经网络算法，通过多层网络结构捕捉环保指标与风险等级间的
复杂映射关系，适用于废水排放、生态修复等多维度环保合规评估"

使用TensorFlow/Keras实现多层感知机
"""

from typing import Dict, Any, List
import numpy as np
from .base_model import BaseRiskModel


class NeuralNetworkEnvironmentRiskModel(BaseRiskModel):
    """
    神经网络环保风险评估模型
    
    特征包括:
    - 废水排放
    - 废气排放
    - 固废处理
    - 生态修复
    - 环保投入
    """
    
    def __init__(self):
        """初始化神经网络模型"""
        super().__init__(
            model_name="神经网络环保风险模型",
            risk_dimension="environment"
        )
        
        # 特征名称
        self.feature_names = [
            'wastewater_discharge',     # 废水排放量
            'waste_gas_emission',       # 废气排放量
            'solid_waste_treatment',    # 固废处理率
            'ecological_restoration',   # 生态修复投入
            'environmental_investment', # 环保投入比例
            'compliance_rate',          # 合规达标率
            'pollution_incidents',      # 污染事故次数
            'environmental_monitoring'  # 环境监测覆盖率
        ]
        
        # 网络参数
        self.params = {
            'hidden_layers': [64, 32, 16],
            'activation': 'relu',
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'validation_split': 0.2
        }
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练神经网络模型
        
        Args:
            X: 特征矩阵 shape=(n_samples, n_features)
            y: 目标变量 shape=(n_samples,)
            **kwargs: 额外参数
            
        Returns:
            训练结果字典
        """
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            raise ImportError("请安装tensorflow: pip install tensorflow")
        
        # 更新参数
        params = {**self.params, **kwargs}
        
        # 特征标准化
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # 构建神经网络
        self.model = keras.Sequential()
        
        # 输入层
        self.model.add(layers.Input(shape=(X.shape[1],)))
        
        # 隐藏层
        for units in params['hidden_layers']:
            self.model.add(layers.Dense(units, activation=params['activation']))
            self.model.add(layers.Dropout(0.2))  # 防止过拟合
        
        # 输出层
        self.model.add(layers.Dense(1, activation='linear'))
        
        # 编译模型
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']),
            loss='mse',
            metrics=['mae']
        )
        
        # 训练模型
        history = self.model.fit(
            X_scaled, y,
            epochs=params['epochs'],
            batch_size=params['batch_size'],
            validation_split=params['validation_split'],
            verbose=0
        )
        
        self.is_trained = True
        self.history = history.history
        
        # 评估训练性能
        metrics = self.evaluate(X, y)
        
        # 获取特征重要性（通过排列重要性）
        self.feature_importance = self.get_feature_importance()
        
        return {
            **metrics,
            'feature_importance': self.feature_importance,
            'final_loss': history.history['loss'][-1],
            'final_val_loss': history.history['val_loss'][-1]
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测环保风险评分
        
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
        predictions = self.model.predict(X_scaled, verbose=0).flatten()
        
        # 确保评分在0-10范围内
        predictions = np.clip(predictions, 0, 10)
        
        return predictions
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性（使用权重分析）
        
        Returns:
            特征名称到重要性分数的映射
        """
        if not self.is_trained:
            return {}
        
        # 获取第一层权重的绝对值平均作为特征重要性
        try:
            first_layer_weights = self.model.layers[0].get_weights()[0]
            importance_scores = np.abs(first_layer_weights).mean(axis=1)
            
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
            'wastewater_discharge': '废水排放量 - 影响水环境质量',
            'waste_gas_emission': '废气排放量 - 影响空气质量',
            'solid_waste_treatment': '固废处理率 - 影响土壤环境',
            'ecological_restoration': '生态修复投入 - 影响生态恢复',
            'environmental_investment': '环保投入比例 - 反映环保重视度',
            'compliance_rate': '合规达标率 - 反映环保管理水平',
            'pollution_incidents': '污染事故次数 - 反映环保风险',
            'environmental_monitoring': '环境监测覆盖率 - 反映监管能力'
        }
        return descriptions.get(feature_name, feature_name)
    
    def save_model(self, filepath: str):
        """
        保存模型到文件
        
        Args:
            filepath: 保存路径
        """
        import joblib
        
        # 保存Keras模型
        self.model.save(filepath + '.h5')
        
        # 保存其他属性
        joblib.dump({
            'model_name': self.model_name,
            'risk_dimension': self.risk_dimension,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained,
            'scaler': self.scaler
        }, filepath + '.pkl')
        
    def load_model(self, filepath: str):
        """
        从文件加载模型
        
        Args:
            filepath: 模型文件路径
        """
        import joblib
        from tensorflow import keras
        
        # 加载Keras模型
        self.model = keras.models.load_model(filepath + '.h5')
        
        # 加载其他属性
        data = joblib.load(filepath + '.pkl')
        self.model_name = data['model_name']
        self.risk_dimension = data['risk_dimension']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        self.scaler = data['scaler']


# 示例使用
if __name__ == "__main__":
    # 创建模型
    model = NeuralNetworkEnvironmentRiskModel()
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 200
    X_train = np.random.rand(n_samples, 8) * 10  # 8个特征
    y_train = (X_train[:, 0] * 0.25 +  # 废水排放影响
               X_train[:, 1] * 0.25 +  # 废气排放影响
               X_train[:, 5] * 0.2 +   # 合规率影响
               X_train[:, 6] * 0.15 +  # 污染事故影响
               np.random.randn(n_samples) * 0.5)  # 噪声
    y_train = np.clip(y_train, 0, 10)
    
    # 训练模型
    print("训练神经网络环保风险模型...")
    results = model.train(X_train, y_train, epochs=50)
    
    print(f"\n训练结果:")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  R²: {results['r2']:.4f}")
    print(f"  相关系数: {results['correlation']:.4f}")
    print(f"  最终训练损失: {results['final_loss']:.4f}")
    print(f"  最终验证损失: {results['final_val_loss']:.4f}")
    
    print(f"\n特征重要性:")
    for feature, importance in results['feature_importance'].items():
        print(f"  {feature}: {importance:.4f}")
    
    # 测试预测
    X_test = np.random.rand(5, 8) * 10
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
