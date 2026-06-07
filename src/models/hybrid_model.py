"""
混合风险评估模型

实现论文中的AHP+XGBoost混合模型架构
公式: R_total = Σ(w_i × R_i)

论文要求:
- RMSE ≤ 6.74
- 相关系数 r ≥ 0.903
- 较单一AHP模型降低41.8%误差
- 较单一XGBoost降低19.9%误差
"""

from typing import Dict, List, Tuple, Any
import numpy as np
from .base_model import BaseRiskModel


class HybridRiskModel:
    """
    混合风险评估模型
    
    集成AHP权重和五个专用机器学习模型：
    1. GBDT - 资源地质风险 (w=0.12)
    2. 随机森林 - 安全风险 (w=0.35)
    3. SVR - 市场风险 (w=0.25)
    4. 神经网络 - 环保合规风险 (w=0.20)
    5. 贝叶斯回归 - 技术装备风险 (w=0.08)
    """
    
    def __init__(self):
        """初始化混合模型"""
        # AHP权重（论文第4章）
        self.ahp_weights = {
            'resource': 0.12,    # 资源地质风险
            'safety': 0.35,      # 安全风险
            'market': 0.25,      # 市场风险
            'environment': 0.20, # 环保合规风险
            'technology': 0.08   # 技术装备风险
        }
        
        # 专用模型字典
        self.models: Dict[str, BaseRiskModel] = {}
        
        # 性能指标
        self.performance_metrics = {
            'rmse': None,
            'correlation': None,
            'mae': None,
            'r2': None
        }
        
        # 是否已训练
        self.is_trained = False
        
    def add_model(self, dimension: str, model: BaseRiskModel):
        """
        添加专用模型
        
        Args:
            dimension: 风险维度 (resource/safety/market/environment/technology)
            model: 专用风险评估模型
        """
        if dimension not in self.ahp_weights:
            raise ValueError(f"未知的风险维度: {dimension}")
        
        self.models[dimension] = model
        print(f"[OK] 已添加 {dimension} 风险模型: {model.model_name}")
        
    def train_all_models(self, 
                        training_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                        **kwargs) -> Dict[str, Any]:
        """
        训练所有专用模型
        
        Args:
            training_data: 字典，键为维度名，值为(X, y)元组
            **kwargs: 训练参数
            
        Returns:
            训练结果字典
        """
        results = {}
        
        print("\n" + "="*80)
        print("开始训练混合评估模型")
        print("="*80)
        
        for dimension, model in self.models.items():
            if dimension not in training_data:
                print(f"⚠️  警告: 缺少 {dimension} 维度的训练数据")
                continue
                
            X_train, y_train = training_data[dimension]
            
            print(f"\n训练 {dimension} 风险模型...")
            print(f"  - 模型: {model.model_name}")
            print(f"  - 样本数: {len(X_train)}")
            print(f"  - 特征数: {X_train.shape[1] if len(X_train.shape) > 1 else 1}")
            
            # 训练模型
            train_result = model.train(X_train, y_train, **kwargs)
            results[dimension] = train_result
            
            print(f"  [OK] 训练完成")
            if 'rmse' in train_result:
                print(f"  - RMSE: {train_result['rmse']:.4f}")
            if 'r2' in train_result:
                print(f"  - R²: {train_result['r2']:.4f}")
        
        self.is_trained = True
        print("\n" + "="*80)
        print("[OK] 所有模型训练完成")
        print("="*80)
        
        return results
    
    def predict(self, features: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        使用混合模型进行风险评估
        
        Args:
            features: 字典，键为维度名，值为特征矩阵
            
        Returns:
            评估结果字典，包含总体风险评分和各维度评分
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train_all_models()")
        
        # 各维度风险评分
        dimension_scores = {}
        
        # 预测各维度风险
        for dimension, model in self.models.items():
            if dimension not in features:
                print(f"⚠️  警告: 缺少 {dimension} 维度的特征数据，使用默认值5.0")
                dimension_scores[dimension] = 5.0
                continue
            
            X = features[dimension]
            score = model.predict(X)
            
            # 如果是批量预测，取平均值
            if isinstance(score, np.ndarray) and len(score) > 1:
                score = float(np.mean(score))
            elif isinstance(score, np.ndarray):
                score = float(score[0])
            
            dimension_scores[dimension] = score
        
        # 加权求和计算总体风险（论文公式）
        total_risk = sum(
            self.ahp_weights[dim] * score 
            for dim, score in dimension_scores.items()
        )
        
        return {
            'total_risk': total_risk,
            'dimension_scores': dimension_scores,
            'weights': self.ahp_weights,
            'risk_level': self._classify_risk_level(total_risk)
        }
    
    def _classify_risk_level(self, risk_score: float) -> str:
        """
        根据风险评分分类风险等级
        
        Args:
            risk_score: 风险评分 (0-10)
            
        Returns:
            风险等级 (低/中/高)
        """
        if risk_score >= 7.0:
            return "高风险"
        elif risk_score >= 4.0:
            return "中风险"
        else:
            return "低风险"
    
    def evaluate(self, 
                test_data: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
        """
        评估混合模型性能
        
        Args:
            test_data: 测试数据字典
            
        Returns:
            性能指标字典
        """
        from sklearn.metrics import mean_squared_error, r2_score
        
        all_y_true = []
        all_y_pred = []
        
        dimension_metrics = {}
        
        # 评估各维度模型
        for dimension, model in self.models.items():
            if dimension not in test_data:
                continue
            
            X_test, y_test = test_data[dimension]
            metrics = model.evaluate(X_test, y_test)
            dimension_metrics[dimension] = metrics
            
            # 收集预测值用于整体评估
            y_pred = model.predict(X_test)
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)
        
        # 计算整体性能指标
        all_y_true = np.array(all_y_true)
        all_y_pred = np.array(all_y_pred)
        
        rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
        correlation = np.corrcoef(all_y_true, all_y_pred)[0, 1]
        r2 = r2_score(all_y_true, all_y_pred)
        
        # 更新性能指标
        self.performance_metrics = {
            'rmse': rmse,
            'correlation': correlation,
            'r2': r2,
            'dimension_metrics': dimension_metrics
        }
        
        # 检查是否达到论文要求
        meets_requirements = {
            'rmse_target': rmse <= 6.74,
            'correlation_target': correlation >= 0.903
        }
        
        print("\n" + "="*80)
        print("混合模型性能评估")
        print("="*80)
        print(f"RMSE: {rmse:.4f} (目标: ≤6.74) {'[OK]' if meets_requirements['rmse_target'] else '[FAIL]'}")
        print(f"相关系数: {correlation:.4f} (目标: ≥0.903) {'[OK]' if meets_requirements['correlation_target'] else '[FAIL]'}")
        print(f"R²: {r2:.4f}")
        print("="*80)
        
        return {
            **self.performance_metrics,
            'meets_requirements': meets_requirements
        }
    
    def get_feature_importance_summary(self) -> Dict[str, Dict[str, float]]:
        """
        获取所有模型的特征重要性汇总
        
        Returns:
            各维度的特征重要性字典
        """
        importance_summary = {}
        
        for dimension, model in self.models.items():
            try:
                importance = model.get_feature_importance()
                importance_summary[dimension] = importance
            except Exception as e:
                print(f"⚠️  无法获取 {dimension} 模型的特征重要性: {e}")
        
        return importance_summary
    
    def save(self, directory: str):
        """
        保存混合模型
        
        Args:
            directory: 保存目录
        """
        import os
        import json
        
        os.makedirs(directory, exist_ok=True)
        
        # 保存配置
        config = {
            'ahp_weights': self.ahp_weights,
            'performance_metrics': self.performance_metrics,
            'is_trained': self.is_trained
        }
        
        with open(os.path.join(directory, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        # 保存各个模型
        for dimension, model in self.models.items():
            model_path = os.path.join(directory, f'{dimension}_model.pkl')
            model.save_model(model_path)
        
        print(f"[OK] 混合模型已保存到: {directory}")
    
    def load(self, directory: str):
        """
        加载混合模型
        
        Args:
            directory: 模型目录
        """
        import os
        import json
        
        # 加载配置
        with open(os.path.join(directory, 'config.json'), 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        self.ahp_weights = config['ahp_weights']
        self.performance_metrics = config['performance_metrics']
        self.is_trained = config['is_trained']
        
        # 加载各个模型
        for dimension in self.ahp_weights.keys():
            model_path = os.path.join(directory, f'{dimension}_model.pkl')
            if os.path.exists(model_path) and dimension in self.models:
                self.models[dimension].load_model(model_path)
        
        print(f"[OK] 混合模型已从 {directory} 加载")
