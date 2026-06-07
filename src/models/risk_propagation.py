"""
风险传导模型

论文依据:
"利用贝叶斯网络构建风险传导模型，以网络节点代表各类风险因素，
节点之间的连线表示风险的因果联系，通过条件概率表量化风险传导强度"

使用pgmpy实现贝叶斯网络，K2算法学习结构
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


class RiskPropagationModel:
    """
    风险传导模型
    
    使用贝叶斯网络模拟五个风险维度之间的传导关系
    """
    
    def __init__(self):
        """初始化风险传导模型"""
        self.risk_dimensions = ['resource', 'safety', 'market', 'environment', 'technology']
        self.network = None
        self.model = None
        self.structure_learned = False
        
    def learn_structure(self, data: pd.DataFrame, algorithm: str = 'k2') -> Dict[str, Any]:
        """
        学习贝叶斯网络结构
        
        论文要求: "使用K2算法学习结构"
        
        Args:
            data: 训练数据，列名为风险维度
            algorithm: 学习算法 ('k2', 'hc', 'pc')
            
        Returns:
            学习结果字典
        """
        from pgmpy.estimators import HillClimbSearch, K2
        from pgmpy.parameter_estimator import DiscreteMLE
        from pgmpy.models import DiscreteBayesianNetwork
        
        print(f"\n使用{algorithm.upper()}算法学习贝叶斯网络结构...")
        
        if algorithm == 'k2':
            # K2算法
            k2_score = K2(data)
            hc = HillClimbSearch(data)
            best_model = hc.estimate(scoring_method=k2_score)
        elif algorithm == 'hc':
            # 爬山算法
            hc = HillClimbSearch(data)
            best_model = hc.estimate()
        else:
            raise ValueError(f"不支持的算法: {algorithm}")
        
        # 创建贝叶斯网络
        self.network = DiscreteBayesianNetwork(best_model.edges())
        
        # 学习参数（条件概率表）
        mle = DiscreteMLE()
        self.network.fit(data, estimator=mle)
        
        self.structure_learned = True
        
        # 获取网络信息
        edges = list(self.network.edges())
        nodes = list(self.network.nodes())
        
        print(f"[OK] 网络结构学习完成")
        print(f"  节点数: {len(nodes)}")
        print(f"  边数: {len(edges)}")
        print(f"  边: {edges}")
        
        return {
            'nodes': nodes,
            'edges': edges,
            'n_nodes': len(nodes),
            'n_edges': len(edges)
        }
    
    def build_manual_structure(self, edges: List[Tuple[str, str]]) -> None:
        """
        手动构建网络结构
        
        Args:
            edges: 边列表，每条边是(from, to)元组
        """
        from pgmpy.models import DiscreteBayesianNetwork
        
        self.network = DiscreteBayesianNetwork(edges)
        print(f"[OK] 手动网络结构已创建")
        print(f"  边: {edges}")
    
    def fit_parameters(self, data: pd.DataFrame) -> None:
        """
        拟合条件概率表
        
        Args:
            data: 训练数据
        """
        from pgmpy.parameter_estimator import DiscreteMLE
        
        if self.network is None:
            raise RuntimeError("请先创建网络结构")
        
        mle = DiscreteMLE()
        self.network.fit(data, estimator=mle)
        self.structure_learned = True
        
        print(f"[OK] 条件概率表已拟合")
    
    def predict_propagation(self, 
                           evidence: Dict[str, float],
                           target: Optional[str] = None) -> Dict[str, Any]:
        """
        预测风险传导
        
        Args:
            evidence: 已知风险值字典
            target: 目标风险维度（None表示预测所有）
            
        Returns:
            预测结果字典
        """
        from pgmpy.inference import VariableElimination
        
        if not self.structure_learned:
            raise RuntimeError("请先学习网络结构")
        
        # 创建推理引擎
        inference = VariableElimination(self.network)
        
        # 离散化证据（贝叶斯网络需要离散值）
        discrete_evidence = self._discretize_values(evidence)
        
        # 推理
        if target:
            result = inference.query(variables=[target], evidence=discrete_evidence)
            predictions = {target: self._get_expected_value(result)}
        else:
            # 预测所有未知维度
            unknown_dims = [dim for dim in self.risk_dimensions if dim not in evidence]
            predictions = {}
            
            for dim in unknown_dims:
                try:
                    result = inference.query(variables=[dim], evidence=discrete_evidence)
                    predictions[dim] = self._get_expected_value(result)
                except:
                    predictions[dim] = 5.0  # 默认值
        
        return {
            'evidence': evidence,
            'predictions': predictions,
            'discrete_evidence': discrete_evidence
        }
    
    def simulate_propagation(self,
                            initial_risk: Dict[str, float],
                            change: Dict[str, float]) -> Dict[str, Any]:
        """
        模拟风险传导
        
        Args:
            initial_risk: 初始风险值
            change: 风险变化
            
        Returns:
            传导结果
        """
        # 应用变化
        changed_risk = initial_risk.copy()
        for dim, delta in change.items():
            if dim in changed_risk:
                changed_risk[dim] += delta
                changed_risk[dim] = np.clip(changed_risk[dim], 0, 10)
        
        # 预测传导效果
        propagation = self.predict_propagation(changed_risk)
        
        # 计算影响
        impact = {}
        for dim in self.risk_dimensions:
            if dim in propagation['predictions']:
                impact[dim] = propagation['predictions'][dim] - initial_risk.get(dim, 5.0)
        
        return {
            'initial_risk': initial_risk,
            'change': change,
            'changed_risk': changed_risk,
            'propagated_risk': propagation['predictions'],
            'impact': impact
        }
    
    def get_risk_paths(self, source: str, target: str) -> List[List[str]]:
        """
        获取风险传导路径
        
        Args:
            source: 源风险维度
            target: 目标风险维度
            
        Returns:
            传导路径列表
        """
        import networkx as nx
        
        if self.network is None:
            return []
        
        # 转换为NetworkX图
        G = nx.DiGraph(self.network.edges())
        
        # 查找所有路径
        try:
            paths = list(nx.all_simple_paths(G, source, target))
            return paths
        except:
            return []
    
    def visualize_network(self, save_path: Optional[str] = None) -> None:
        """
        可视化贝叶斯网络
        
        Args:
            save_path: 保存路径
        """
        import networkx as nx
        import matplotlib.pyplot as plt
        
        if self.network is None:
            print("⚠️  网络尚未创建")
            return
        
        # 创建NetworkX图
        G = nx.DiGraph(self.network.edges())
        
        # 设置布局
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # 绘制
        plt.figure(figsize=(12, 8))
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=3000, alpha=0.9)
        
        # 绘制边
        nx.draw_networkx_edges(G, pos, edge_color='gray', 
                              arrows=True, arrowsize=20, 
                              arrowstyle='->', width=2)
        
        # 绘制标签
        labels = {node: node for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=12, font_weight='bold')
        
        plt.title("风险传导网络", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[OK] 网络图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def _discretize_values(self, values: Dict[str, float], bins: int = 3) -> Dict[str, int]:
        """
        离散化连续值
        
        Args:
            values: 连续值字典
            bins: 离散化区间数
            
        Returns:
            离散值字典
        """
        discrete = {}
        for key, value in values.items():
            # 将0-10的值离散化为0, 1, 2 (低、中、高)
            if value < 3.33:
                discrete[key] = 0  # 低风险
            elif value < 6.67:
                discrete[key] = 1  # 中风险
            else:
                discrete[key] = 2  # 高风险
        
        return discrete
    
    def _get_expected_value(self, probability_dist) -> float:
        """
        从概率分布获取期望值
        
        Args:
            probability_dist: 概率分布
            
        Returns:
            期望值
        """
        # 将离散概率转换回连续值
        # 0 -> 1.67, 1 -> 5.0, 2 -> 8.33
        value_map = {0: 1.67, 1: 5.0, 2: 8.33}
        
        expected = 0.0
        for state, prob in probability_dist.values.items():
            expected += value_map.get(state, 5.0) * prob
        
        return expected


# 示例使用
if __name__ == "__main__":
    print("="*80)
    print("风险传导模型测试")
    print("="*80)
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 200
    
    # 模拟风险数据（有一定的因果关系）
    data_dict = {}
    
    # 资源风险
    data_dict['resource'] = np.random.randint(0, 3, n_samples)
    
    # 安全风险受资源风险影响
    data_dict['safety'] = np.clip(
        data_dict['resource'] + np.random.randint(-1, 2, n_samples),
        0, 2
    )
    
    # 市场风险相对独立
    data_dict['market'] = np.random.randint(0, 3, n_samples)
    
    # 环保风险受资源和安全影响
    data_dict['environment'] = np.clip(
        (data_dict['resource'] + data_dict['safety']) // 2 + np.random.randint(-1, 2, n_samples),
        0, 2
    )
    
    # 技术风险受多个因素影响
    data_dict['technology'] = np.clip(
        (data_dict['safety'] + data_dict['environment']) // 2 + np.random.randint(-1, 2, n_samples),
        0, 2
    )
    
    data = pd.DataFrame(data_dict)
    
    print("\n数据样本:")
    print(data.head())
    
    # 创建模型
    model = RiskPropagationModel()
    
    # 学习结构
    structure = model.learn_structure(data, algorithm='k2')
    
    # 预测传导
    print("\n" + "="*80)
    print("风险传导预测")
    print("="*80)
    
    evidence = {'resource': 2, 'market': 1}  # 资源高风险，市场中风险
    print(f"\n已知风险: {evidence}")
    
    prediction = model.predict_propagation(evidence)
    print(f"\n预测的其他风险:")
    for dim, value in prediction['predictions'].items():
        print(f"  {dim}: {value:.2f}")
    
    # 模拟传导
    print("\n" + "="*80)
    print("风险传导模拟")
    print("="*80)
    
    initial_risk = {
        'resource': 5.0,
        'safety': 5.0,
        'market': 5.0,
        'environment': 5.0,
        'technology': 5.0
    }
    
    change = {'safety': 2.0}  # 安全风险增加2分
    
    print(f"\n初始风险: {initial_risk}")
    print(f"风险变化: {change}")
    
    simulation = model.simulate_propagation(initial_risk, change)
    
    print(f"\n传导后的风险:")
    for dim, value in simulation['propagated_risk'].items():
        impact = simulation['impact'].get(dim, 0)
        print(f"  {dim}: {value:.2f} (影响: {impact:+.2f})")
    
    # 可视化网络
    print("\n" + "="*80)
    print("网络可视化")
    print("="*80)
    
    model.visualize_network(save_path="risk_propagation_network.png")
    
    print("\n" + "="*80)
    print("[OK] 风险传导模型测试完成")
    print("="*80)
