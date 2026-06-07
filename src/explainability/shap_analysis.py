"""
SHAP值分析模块

论文依据: "解释方法结合模型特定方法（如GBDT的特征重要性）与模型无关方法（如LIME局部解释）"
使用SHAP (SHapley Additive exPlanations) 进行模型解释
"""

from typing import Dict, Any, List, Optional
import numpy as np
import matplotlib.pyplot as plt


class SHAPAnalyzer:
    """SHAP分析器"""
    
    def __init__(self, model, model_type: str = 'tree'):
        """
        初始化SHAP分析器
        
        Args:
            model: 训练好的模型
            model_type: 模型类型 ('tree', 'linear', 'deep', 'kernel')
        """
        self.model = model
        self.model_type = model_type
        self.explainer = None
        self.shap_values = None
        
    def create_explainer(self, X_background: np.ndarray):
        """
        创建SHAP解释器
        
        Args:
            X_background: 背景数据集
        """
        import shap
        
        if self.model_type == 'tree':
            # 树模型（GBDT, RandomForest）
            self.explainer = shap.TreeExplainer(self.model)
        elif self.model_type == 'linear':
            # 线性模型（贝叶斯回归）
            self.explainer = shap.LinearExplainer(self.model, X_background)
        elif self.model_type == 'deep':
            # 深度学习模型（神经网络）
            self.explainer = shap.DeepExplainer(self.model, X_background)
        elif self.model_type == 'kernel':
            # 通用模型（SVR等）
            self.explainer = shap.KernelExplainer(self.model.predict, X_background)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        print(f"[OK] SHAP解释器创建完成 (类型: {self.model_type})")
    
    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """
        计算SHAP值
        
        Args:
            X: 输入数据
            
        Returns:
            SHAP值数组
        """
        if self.explainer is None:
            raise RuntimeError("请先调用 create_explainer() 创建解释器")
        
        self.shap_values = self.explainer.shap_values(X)
        return self.shap_values
    
    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """
        获取全局特征重要性
        
        Args:
            feature_names: 特征名称列表
            
        Returns:
            特征重要性字典
        """
        if self.shap_values is None:
            raise RuntimeError("请先调用 compute_shap_values() 计算SHAP值")
        
        # 计算平均绝对SHAP值
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        
        # 归一化
        if mean_abs_shap.sum() > 0:
            mean_abs_shap = mean_abs_shap / mean_abs_shap.sum()
        
        # 创建字典并排序
        importance_dict = {}
        for i, name in enumerate(feature_names[:len(mean_abs_shap)]):
            importance_dict[name] = float(mean_abs_shap[i])
        
        importance_dict = dict(sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        ))
        
        return importance_dict
    
    def explain_instance(self, 
                        X: np.ndarray, 
                        index: int,
                        feature_names: List[str]) -> Dict[str, Any]:
        """
        解释单个预测实例
        
        Args:
            X: 输入数据
            index: 样本索引
            feature_names: 特征名称列表
            
        Returns:
            解释字典
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        instance_shap = self.shap_values[index]
        
        # 获取特征值
        feature_values = {}
        feature_contributions = {}
        
        for i, name in enumerate(feature_names[:len(instance_shap)]):
            feature_values[name] = float(X[index, i])
            feature_contributions[name] = float(instance_shap[i])
        
        # 按贡献度排序
        sorted_contributions = dict(sorted(
            feature_contributions.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        ))
        
        return {
            'feature_values': feature_values,
            'feature_contributions': sorted_contributions,
            'base_value': float(self.explainer.expected_value) if hasattr(self.explainer, 'expected_value') else 0.0,
            'prediction': float(self.model.predict(X[index:index+1])[0])
        }
    
    def plot_summary(self, 
                    X: np.ndarray,
                    feature_names: List[str],
                    save_path: Optional[str] = None):
        """
        绘制SHAP摘要图
        
        Args:
            X: 输入数据
            feature_names: 特征名称列表
            save_path: 保存路径
        """
        import shap
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values, 
            X, 
            feature_names=feature_names,
            show=False
        )
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"[OK] SHAP摘要图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_waterfall(self,
                      X: np.ndarray,
                      index: int,
                      feature_names: List[str],
                      save_path: Optional[str] = None):
        """
        绘制瀑布图（单个预测的SHAP值）
        
        Args:
            X: 输入数据
            index: 样本索引
            feature_names: 特征名称列表
            save_path: 保存路径
        """
        import shap
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        plt.figure(figsize=(10, 6))
        
        # 创建Explanation对象
        explanation = shap.Explanation(
            values=self.shap_values[index],
            base_values=self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0,
            data=X[index],
            feature_names=feature_names
        )
        
        shap.waterfall_plot(explanation, show=False)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"[OK] 瀑布图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()


class CounterfactualExplainer:
    """反事实解释器"""
    
    def __init__(self, model):
        """
        初始化反事实解释器
        
        Args:
            model: 训练好的模型
        """
        self.model = model
    
    def generate_counterfactual(self,
                               X: np.ndarray,
                               index: int,
                               feature_names: List[str],
                               target_change: float = -1.0,
                               max_features: int = 3) -> Dict[str, Any]:
        """
        生成反事实解释
        
        论文要求: "系统支持反事实解释，回答'如果...那么...'类问题"
        
        Args:
            X: 输入数据
            index: 样本索引
            feature_names: 特征名称列表
            target_change: 目标风险变化量
            max_features: 最多改变的特征数
            
        Returns:
            反事实解释字典
        """
        original_x = X[index].copy()
        original_pred = self.model.predict(X[index:index+1])[0]
        
        # 尝试不同的特征组合
        best_counterfactual = None
        best_distance = float('inf')
        
        # 获取特征重要性（如果模型支持）
        try:
            importance = self.model.get_feature_importance()
            important_features = list(importance.keys())[:max_features]
        except:
            important_features = feature_names[:max_features]
        
        # 对每个重要特征进行扰动
        for feature_name in important_features:
            if feature_name not in feature_names:
                continue
            
            feature_idx = feature_names.index(feature_name)
            
            # 尝试增加和减少特征值
            for delta_pct in [0.1, 0.2, 0.3, -0.1, -0.2, -0.3]:
                modified_x = original_x.copy()
                modified_x[feature_idx] *= (1 + delta_pct)
                modified_x[feature_idx] = np.clip(modified_x[feature_idx], 0, 10)
                
                # 预测新的风险值
                new_pred = self.model.predict(modified_x.reshape(1, -1))[0]
                pred_change = new_pred - original_pred
                
                # 检查是否达到目标变化
                if abs(pred_change - target_change) < abs(best_distance):
                    best_distance = abs(pred_change - target_change)
                    best_counterfactual = {
                        'feature': feature_name,
                        'original_value': float(original_x[feature_idx]),
                        'new_value': float(modified_x[feature_idx]),
                        'change_pct': delta_pct * 100,
                        'original_risk': float(original_pred),
                        'new_risk': float(new_pred),
                        'risk_change': float(pred_change)
                    }
        
        return best_counterfactual
    
    def generate_what_if_scenarios(self,
                                   X: np.ndarray,
                                   index: int,
                                   feature_names: List[str],
                                   scenarios: List[Dict[str, float]]) -> List[Dict[str, Any]]:
        """
        生成"如果...那么..."场景分析
        
        Args:
            X: 输入数据
            index: 样本索引
            feature_names: 特征名称列表
            scenarios: 场景列表，每个场景是特征变化字典
            
        Returns:
            场景分析结果列表
        """
        original_x = X[index].copy()
        original_pred = self.model.predict(X[index:index+1])[0]
        
        results = []
        
        for scenario in scenarios:
            modified_x = original_x.copy()
            changes = []
            
            for feature_name, change_pct in scenario.items():
                if feature_name in feature_names:
                    feature_idx = feature_names.index(feature_name)
                    old_value = modified_x[feature_idx]
                    modified_x[feature_idx] *= (1 + change_pct / 100)
                    modified_x[feature_idx] = np.clip(modified_x[feature_idx], 0, 10)
                    
                    changes.append({
                        'feature': feature_name,
                        'old_value': float(old_value),
                        'new_value': float(modified_x[feature_idx]),
                        'change_pct': change_pct
                    })
            
            new_pred = self.model.predict(modified_x.reshape(1, -1))[0]
            
            results.append({
                'scenario': scenario,
                'changes': changes,
                'original_risk': float(original_pred),
                'new_risk': float(new_pred),
                'risk_change': float(new_pred - original_pred),
                'risk_change_pct': float((new_pred - original_pred) / original_pred * 100) if original_pred > 0 else 0
            })
        
        return results


# 示例使用
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
    
    from src.models.gbdt_model import GBDTResourceRiskModel
    import numpy as np
    
    print("="*80)
    print("SHAP分析测试")
    print("="*80)
    
    # 创建并训练模型
    model = GBDTResourceRiskModel()
    
    np.random.seed(42)
    X_train = np.random.rand(100, 7) * 10
    y_train = np.random.rand(100) * 10
    
    print("\n训练模型...")
    model.train(X_train, y_train)
    
    # 创建SHAP分析器
    print("\n创建SHAP分析器...")
    shap_analyzer = SHAPAnalyzer(model.model, model_type='tree')
    shap_analyzer.create_explainer(X_train[:50])
    
    # 计算SHAP值
    X_test = np.random.rand(20, 7) * 10
    print("\n计算SHAP值...")
    shap_analyzer.compute_shap_values(X_test)
    
    # 获取特征重要性
    print("\n全局特征重要性:")
    importance = shap_analyzer.get_feature_importance(model.feature_names)
    for feature, imp in importance.items():
        print(f"  {feature}: {imp:.4f}")
    
    # 解释单个实例
    print("\n单个实例解释:")
    explanation = shap_analyzer.explain_instance(X_test, 0, model.feature_names)
    print(f"  预测值: {explanation['prediction']:.2f}")
    print(f"  基准值: {explanation['base_value']:.2f}")
    print(f"  特征贡献:")
    for feature, contrib in list(explanation['feature_contributions'].items())[:3]:
        print(f"    {feature}: {contrib:+.4f}")
    
    # 反事实解释
    print("\n" + "="*80)
    print("反事实解释测试")
    print("="*80)
    
    cf_explainer = CounterfactualExplainer(model)
    
    print("\n生成反事实解释（目标：降低风险1分）...")
    counterfactual = cf_explainer.generate_counterfactual(
        X_test, 0, model.feature_names, target_change=-1.0
    )
    
    if counterfactual:
        print(f"  如果将 {counterfactual['feature']} 从 {counterfactual['original_value']:.2f} "
              f"改为 {counterfactual['new_value']:.2f} (变化 {counterfactual['change_pct']:+.1f}%)")
        print(f"  那么风险评分将从 {counterfactual['original_risk']:.2f} "
              f"变为 {counterfactual['new_risk']:.2f} (变化 {counterfactual['risk_change']:+.2f})")
    
    # What-if场景分析
    print("\n场景分析:")
    scenarios = [
        {'safety_budget': 20},  # 安全预算增加20%
        {'equipment_safety': -10},  # 设备安全降低10%
    ]
    
    # 使用实际存在的特征名
    scenarios = [
        {model.feature_names[3]: 20},  # 第4个特征增加20%
        {model.feature_names[1]: -10},  # 第2个特征降低10%
    ]
    
    scenario_results = cf_explainer.generate_what_if_scenarios(
        X_test, 0, model.feature_names, scenarios
    )
    
    for i, result in enumerate(scenario_results, 1):
        print(f"\n  场景{i}:")
        for change in result['changes']:
            print(f"    {change['feature']}: {change['old_value']:.2f} → {change['new_value']:.2f} "
                  f"({change['change_pct']:+.1f}%)")
        print(f"    风险变化: {result['original_risk']:.2f} → {result['new_risk']:.2f} "
              f"({result['risk_change']:+.2f}, {result['risk_change_pct']:+.1f}%)")
    
    print("\n" + "="*80)
    print("[OK] SHAP分析测试完成")
    print("="*80)
