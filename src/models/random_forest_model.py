"""
随机森林安全风险评估模型

论文依据:
"安全风险评估：选用随机森林算法，其对异常值不敏感的特性的能够有效应对
安全监测数据中的噪声干扰，同时可输出特征重要性排序，为安全风险溯源提供支持"

使用scikit-learn实现随机森林算法
"""

from typing import Dict, Any, List
import numpy as np
from .base_model import BaseRiskModel


class RandomForestSafetyRiskModel(BaseRiskModel):
    """
    随机森林安全风险评估模型
    
    特征包括:
    - 安全事故历史
    - 设备安全状态
    - 人员安全培训
    - 安全投入预算
    - 应急响应能力
    - 安全管理制度
    """
    
    def __init__(self):
        """初始化随机森林模型"""
        super().__init__(
            model_name="随机森林安全风险模型",
            risk_dimension="safety"
        )
        
        # 特征名称
        self.feature_names = [
            'accident_history',      # 事故历史记录
            'equipment_safety',      # 设备安全状态
            'personnel_training',    # 人员培训水平
            'safety_budget',         # 安全投入预算
            'emergency_response',    # 应急响应能力
            'safety_management',     # 安全管理制度
            'hazard_monitoring',     # 危险源监测
            'safety_inspection',     # 安全检查频率
            'protective_equipment',  # 防护装备配置
            'work_environment'       # 作业环境安全
        ]
        
        # 随机森林参数
        self.params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1
        }
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        训练随机森林模型
        
        Args:
            X: 特征矩阵 shape=(n_samples, n_features)
            y: 目标变量 shape=(n_samples,)
            **kwargs: 额外参数
            
        Returns:
            训练结果字典
        """
        from sklearn.ensemble import RandomForestRegressor
        
        # 更新参数
        params = {**self.params, **kwargs}
        
        # 创建随机森林模型
        self.model = RandomForestRegressor(**params)
        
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
            'n_trees': self.model.n_estimators
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测安全风险评分
        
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
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性
        
        论文要求: "可输出特征重要性排序，为安全风险溯源提供支持"
        
        Returns:
            特征名称到重要性分数的映射
        """
        if not self.is_trained:
            return {}
        
        # 获取随机森林的特征重要性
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
    
    def predict_with_uncertainty(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        预测并提供不确定性估计
        
        利用随机森林的多棵树提供预测区间
        
        Args:
            X: 特征矩阵
            
        Returns:
            包含预测值、标准差、置信区间的字典
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")
        
        # 获取每棵树的预测
        tree_predictions = np.array([
            tree.predict(X) for tree in self.model.estimators_
        ])
        
        # 计算统计量
        mean_pred = np.mean(tree_predictions, axis=0)
        std_pred = np.std(tree_predictions, axis=0)
        
        # 95%置信区间
        ci_lower = mean_pred - 1.96 * std_pred
        ci_upper = mean_pred + 1.96 * std_pred
        
        return {
            'prediction': np.clip(mean_pred, 0, 10),
            'std': std_pred,
            'ci_lower': np.clip(ci_lower, 0, 10),
            'ci_upper': np.clip(ci_upper, 0, 10)
        }
    
    def identify_safety_risks(self, X: np.ndarray, threshold: float = 6.0) -> List[Dict[str, Any]]:
        """
        识别高风险样本及其主要风险因素
        
        Args:
            X: 特征矩阵
            threshold: 风险阈值
            
        Returns:
            高风险样本列表
        """
        predictions = self.predict(X)
        importance = self.get_feature_importance()
        
        high_risk_samples = []
        
        for i, pred in enumerate(predictions):
            if pred >= threshold:
                # 分析该样本的风险因素
                feature_values = {}
                for j, feature_name in enumerate(self.feature_names[:X.shape[1]]):
                    feature_values[feature_name] = float(X[i, j])
                
                # 识别主要风险因素（高重要性且值异常）
                risk_factors = []
                for feature_name, imp in list(importance.items())[:5]:
                    if feature_name in feature_values:
                        value = feature_values[feature_name]
                        # 假设值越高风险越大
                        if value > 6.0:
                            risk_factors.append({
                                'factor': feature_name,
                                'value': value,
                                'importance': imp,
                                'description': self._get_feature_description(feature_name)
                            })
                
                high_risk_samples.append({
                    'sample_index': i,
                    'risk_score': float(pred),
                    'risk_level': self._classify_risk(pred),
                    'risk_factors': risk_factors
                })
        
        return high_risk_samples
    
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
        
        # 预测（含不确定性）
        pred_with_uncertainty = self.predict_with_uncertainty(X[index:index+1])
        prediction = pred_with_uncertainty['prediction'][0]
        uncertainty = pred_with_uncertainty['std'][0]
        
        # 获取特征值
        feature_values = {}
        for i, feature_name in enumerate(self.feature_names[:X.shape[1]]):
            feature_values[feature_name] = float(X[index, i])
        
        # 获取特征重要性
        importance = self.get_feature_importance()
        
        # 识别主要风险因素
        risk_factors = []
        for feature_name in list(importance.keys())[:3]:
            if feature_name in feature_values:
                risk_factors.append({
                    'factor': feature_name,
                    'value': feature_values[feature_name],
                    'importance': importance[feature_name],
                    'description': self._get_feature_description(feature_name)
                })
        
        return {
            'prediction': prediction,
            'uncertainty': uncertainty,
            'risk_level': self._classify_risk(prediction),
            'feature_values': feature_values,
            'feature_importance': importance,
            'top_risk_factors': risk_factors
        }
    
    def _classify_risk(self, score: float) -> str:
        """分类风险等级"""
        if score >= 7.0:
            return "高风险"
        elif score >= 4.0:
            return "中风险"
        else:
            return "低风险"
    
    def _get_feature_description(self, feature_name: str) -> str:
        """获取特征描述"""
        descriptions = {
            'accident_history': '事故历史记录 - 过往安全事故频率和严重程度',
            'equipment_safety': '设备安全状态 - 设备完好率和安全性能',
            'personnel_training': '人员培训水平 - 安全培训覆盖率和效果',
            'safety_budget': '安全投入预算 - 安全设施和管理投入',
            'emergency_response': '应急响应能力 - 应急预案和演练情况',
            'safety_management': '安全管理制度 - 安全制度完善性和执行力',
            'hazard_monitoring': '危险源监测 - 危险源识别和监控水平',
            'safety_inspection': '安全检查频率 - 定期检查和隐患排查',
            'protective_equipment': '防护装备配置 - 个人防护装备配备情况',
            'work_environment': '作业环境安全 - 工作场所安全条件'
        }
        return descriptions.get(feature_name, feature_name)
    
    def generate_safety_report(self, X: np.ndarray) -> Dict[str, Any]:
        """
        生成安全风险评估报告
        
        Args:
            X: 特征矩阵
            
        Returns:
            完整的安全评估报告
        """
        # 预测
        predictions_with_uncertainty = self.predict_with_uncertainty(X)
        predictions = predictions_with_uncertainty['prediction']
        
        # 统计
        avg_risk = float(np.mean(predictions))
        max_risk = float(np.max(predictions))
        min_risk = float(np.min(predictions))
        
        # 风险分布
        high_risk_count = int(np.sum(predictions >= 7.0))
        medium_risk_count = int(np.sum((predictions >= 4.0) & (predictions < 7.0)))
        low_risk_count = int(np.sum(predictions < 4.0))
        
        # 识别高风险样本
        high_risk_samples = self.identify_safety_risks(X, threshold=6.0)
        
        # 特征重要性
        importance = self.get_feature_importance()
        
        return {
            'summary': {
                'total_samples': len(predictions),
                'average_risk': avg_risk,
                'max_risk': max_risk,
                'min_risk': min_risk,
                'overall_level': self._classify_risk(avg_risk)
            },
            'risk_distribution': {
                'high_risk': high_risk_count,
                'medium_risk': medium_risk_count,
                'low_risk': low_risk_count
            },
            'high_risk_samples': high_risk_samples,
            'feature_importance': importance,
            'recommendations': self._generate_recommendations(avg_risk, importance)
        }
    
    def _generate_recommendations(self, avg_risk: float, importance: Dict[str, float]) -> List[str]:
        """生成安全改进建议"""
        recommendations = []
        
        if avg_risk >= 7.0:
            recommendations.append("⚠️ 整体安全风险较高，建议立即召开安全专题会议")
            recommendations.append("建议暂停高风险作业，进行全面安全检查")
        elif avg_risk >= 4.0:
            recommendations.append("整体安全风险中等，需要加强安全管理")
        
        # 根据最重要的特征给出建议
        top_features = list(importance.keys())[:3]
        
        if 'accident_history' in top_features:
            recommendations.append("加强事故分析和经验教训总结，防止类似事故重复发生")
        
        if 'equipment_safety' in top_features:
            recommendations.append("加大设备维护和更新投入，确保设备安全运行")
        
        if 'personnel_training' in top_features:
            recommendations.append("强化安全培训，提高员工安全意识和技能")
        
        if 'safety_budget' in top_features:
            recommendations.append("增加安全投入，完善安全设施和防护措施")
        
        return recommendations


# 示例使用
if __name__ == "__main__":
    # 创建模型
    model = RandomForestSafetyRiskModel()
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 150
    X_train = np.random.rand(n_samples, 10) * 10  # 10个特征
    
    # 模拟安全风险：事故历史和设备状态影响最大
    y_train = (X_train[:, 0] * 0.35 +  # 事故历史
               X_train[:, 1] * 0.25 +  # 设备安全
               X_train[:, 3] * 0.15 +  # 安全预算
               np.random.randn(n_samples) * 0.8)  # 噪声
    y_train = np.clip(y_train, 0, 10)
    
    # 训练模型
    print("训练随机森林安全风险模型...")
    results = model.train(X_train, y_train)
    
    print(f"\n训练结果:")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  R²: {results['r2']:.4f}")
    print(f"  相关系数: {results['correlation']:.4f}")
    print(f"  决策树数量: {results['n_trees']}")
    
    print(f"\n特征重要性排序:")
    for i, (feature, importance) in enumerate(results['feature_importance'].items(), 1):
        print(f"  {i}. {feature}: {importance:.4f}")
    
    # 测试预测
    X_test = np.random.rand(10, 10) * 10
    
    # 带不确定性的预测
    pred_with_uncertainty = model.predict_with_uncertainty(X_test)
    
    print(f"\n预测结果（带不确定性）:")
    for i in range(len(X_test)):
        pred = pred_with_uncertainty['prediction'][i]
        std = pred_with_uncertainty['std'][i]
        ci_lower = pred_with_uncertainty['ci_lower'][i]
        ci_upper = pred_with_uncertainty['ci_upper'][i]
        print(f"  样本{i+1}: {pred:.2f} ± {std:.2f} [{ci_lower:.2f}, {ci_upper:.2f}] ({model._classify_risk(pred)})")
    
    # 生成安全报告
    print(f"\n" + "="*80)
    report = model.generate_safety_report(X_test)
    
    print("安全风险评估报告")
    print("="*80)
    print(f"\n总体情况:")
    print(f"  样本数: {report['summary']['total_samples']}")
    print(f"  平均风险: {report['summary']['average_risk']:.2f}")
    print(f"  最高风险: {report['summary']['max_risk']:.2f}")
    print(f"  最低风险: {report['summary']['min_risk']:.2f}")
    print(f"  整体等级: {report['summary']['overall_level']}")
    
    print(f"\n风险分布:")
    print(f"  高风险: {report['risk_distribution']['high_risk']} 个")
    print(f"  中风险: {report['risk_distribution']['medium_risk']} 个")
    print(f"  低风险: {report['risk_distribution']['low_risk']} 个")
    
    if report['high_risk_samples']:
        print(f"\n高风险样本:")
        for sample in report['high_risk_samples'][:3]:
            print(f"  样本{sample['sample_index']+1}: {sample['risk_score']:.2f} ({sample['risk_level']})")
            if sample['risk_factors']:
                print(f"    主要风险因素:")
                for factor in sample['risk_factors'][:2]:
                    print(f"      - {factor['description']}: {factor['value']:.2f}")
    
    print(f"\n改进建议:")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"  {i}. {rec}")
