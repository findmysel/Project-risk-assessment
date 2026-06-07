"""
风险评估智能体

集成所有模型和功能的统一接口
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
import sys
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.hybrid_model import HybridRiskModel
from models.gbdt_model import GBDTResourceRiskModel
from models.random_forest_model import RandomForestSafetyRiskModel
from models.svr_model import SVRMarketRiskModel
from models.neural_network_model import NeuralNetworkEnvironmentRiskModel
from models.bayesian_model import BayesianTechnologyRiskModel


class RiskAssessmentAgent:
    """
    风险评估智能体
    
    提供统一的风险评估接口
    """
    
    def __init__(self):
        """初始化智能体"""
        self.hybrid_model = None
        self.is_initialized = False
        
    def initialize(self, model_dir: Optional[str] = None):
        """
        初始化模型
        
        Args:
            model_dir: 模型目录（如果要加载已训练模型）
        """
        print("初始化风险评估智能体...")
        
        # 创建混合模型
        self.hybrid_model = HybridRiskModel()
        
        # 添加专用模型
        self.hybrid_model.add_model('resource', GBDTResourceRiskModel())
        self.hybrid_model.add_model('safety', RandomForestSafetyRiskModel())
        self.hybrid_model.add_model('market', SVRMarketRiskModel())
        self.hybrid_model.add_model('environment', NeuralNetworkEnvironmentRiskModel())
        self.hybrid_model.add_model('technology', BayesianTechnologyRiskModel())
        
        # 如果提供了模型目录，加载已训练模型
        if model_dir:
            try:
                self.hybrid_model.load(model_dir)
                print("[OK] 已加载训练好的模型")
            except:
                print("[WARN] 未找到训练好的模型，将使用未训练模型")
        
        self.is_initialized = True
        print("[OK] 智能体初始化完成")
    
    def assess_project(self, project_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估项目风险
        
        Args:
            project_data: 项目数据
            
        Returns:
            评估结果
        """
        if not self.is_initialized:
            self.initialize()
        
        # 从项目数据提取特征
        features = self._extract_features(project_data)
        
        # 如果模型未训练，使用模拟数据快速训练
        if not self.hybrid_model.is_trained:
            print("[WARN] 模型未训练，使用模拟数据进行快速训练...")
            self._quick_train()
        
        # 进行风险评估
        try:
            prediction = self.hybrid_model.predict(features)
            
            # 生成详细报告
            report = self._generate_report(prediction, project_data)
            
            return report
        except Exception as e:
            print(f"[FAIL] 评估失败: {e}")
            import traceback
            traceback.print_exc()
            
            # 返回默认结果
            return self._get_default_assessment()
    
    def _extract_features(self, project_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        从项目数据提取特征
        
        Args:
            project_data: 项目数据
            
        Returns:
            特征字典
        """
        # 这里使用简化的特征提取
        # 实际应用中应该根据项目数据计算真实特征
        
        # 从项目预算、周期等信息推断风险特征
        budget = project_data.get('budget', 1000)
        duration = project_data.get('duration', 12)
        project_type = project_data.get('type', 'general')
        
        # 归一化到0-10范围
        budget_risk = min(10, budget / 10000)  # 预算越大风险越高
        duration_risk = min(10, duration / 12)  # 周期越长风险越高
        
        # 生成特征向量（简化版本）
        features = {
            'resource': np.array([[
                budget_risk,  # 矿石品位
                duration_risk,  # 储量规模
                5.0,  # 地质稳定性
                5.0,  # 开采难度
                5.0,  # 位置风险
                5.0,  # 资源枯竭度
                budget_risk  # 勘探成本
            ]]),
            'safety': np.array([[
                5.0,  # 事故历史
                5.0,  # 设备安全
                5.0,  # 人员培训
                budget_risk,  # 安全预算
                5.0,  # 应急响应
                5.0,  # 安全管理
                5.0,  # 危险源监测
                5.0,  # 安全检查
                5.0,  # 防护装备
                5.0   # 作业环境
            ]]),
            'market': np.array([[
                5.0,  # 铜价波动
                5.0,  # 供需比
                5.0,  # 市场竞争
                5.0,  # 贸易政策
                5.0,  # 汇率风险
                5.0,  # 库存水平
                5.0   # 期货溢价
            ]]),
            'environment': np.array([[
                5.0,  # 废水排放
                5.0,  # 废气排放
                5.0,  # 固废处理
                5.0,  # 生态修复
                budget_risk,  # 环保投入
                5.0,  # 合规率
                5.0,  # 污染事故
                5.0   # 环境监测
            ]]),
            'technology': np.array([[
                5.0,  # 技术成熟度
                5.0,  # 设备状态
                5.0,  # 创新能力
                5.0,  # 技术人员
                budget_risk,  # 技术投入
                duration_risk,  # 设备年限
                5.0   # 维护质量
            ]])
        }
        
        return features
    
    def _quick_train(self):
        """快速训练模型（使用模拟数据）"""
        np.random.seed(42)
        
        training_data = {
            'resource': (np.random.rand(100, 7) * 10, np.random.rand(100) * 10),
            'safety': (np.random.rand(100, 10) * 10, np.random.rand(100) * 10),
            'market': (np.random.rand(100, 7) * 10, np.random.rand(100) * 10),
            'environment': (np.random.rand(100, 8) * 10, np.random.rand(100) * 10),
            'technology': (np.random.rand(100, 7) * 10, np.random.rand(100) * 10)
        }
        
        # 分别训练各个模型
        for dimension, model in self.hybrid_model.models.items():
            X_train, y_train = training_data[dimension]
            if dimension == 'environment':
                model.train(X_train, y_train, epochs=20, verbose=0)
            else:
                model.train(X_train, y_train)
        
        self.hybrid_model.is_trained = True
        print("[OK] 快速训练完成")
    
    def _generate_report(self, 
                        prediction: Dict[str, Any],
                        project_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成评估报告
        
        Args:
            prediction: 预测结果
            project_data: 项目数据
            
        Returns:
            评估报告
        """
        total_risk = prediction['total_risk']
        dimension_scores = prediction['dimension_scores']
        risk_level = prediction['risk_level']
        
        # 生成建议
        recommendations = self._generate_recommendations(dimension_scores)
        
        # 识别主要风险
        top_risks = sorted(
            dimension_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]
        
        return {
            'project_name': project_data.get('name', '未命名项目'),
            'assessment_time': datetime.now().isoformat(),
            'total_risk_score': float(total_risk),
            'risk_level': risk_level,
            'dimension_scores': {k: float(v) for k, v in dimension_scores.items()},
            'top_risks': [
                {
                    'dimension': dim,
                    'score': float(score),
                    'level': self._classify_risk(score)
                }
                for dim, score in top_risks
            ],
            'recommendations': recommendations,
            'weights': prediction['weights']
        }
    
    def _generate_recommendations(self, dimension_scores: Dict[str, float]) -> List[str]:
        """生成风险管理建议"""
        recommendations = []
        
        # 维度名称中英文映射
        dimension_names = {
            'resource': '资源',
            'safety': '安全',
            'market': '市场',
            'environment': '环境',
            'technology': '技术'
        }
        
        for dimension, score in dimension_scores.items():
            dimension_cn = dimension_names.get(dimension, dimension)
            
            if score >= 7.0:
                if dimension == 'resource':
                    recommendations.append("资源风险较高，建议加强地质勘探和储量评估")
                elif dimension == 'safety':
                    recommendations.append("安全风险较高，建议立即开展安全隐患排查和整改")
                elif dimension == 'market':
                    recommendations.append("市场风险较高，建议制定价格对冲策略和多元化销售渠道")
                elif dimension == 'environment':
                    recommendations.append("环保风险较高，建议加大环保设施投入和合规管理")
                elif dimension == 'technology':
                    recommendations.append("技术风险较高，建议引进先进技术和加强人员培训")
            elif score >= 4.0:
                recommendations.append(f"{dimension_cn}风险中等，需要持续关注和监控")
        
        if not recommendations:
            recommendations.append("整体风险可控，建议保持现有管理措施")
        
        return recommendations
    
    def _classify_risk(self, score: float) -> str:
        """分类风险等级"""
        if score >= 7.0:
            return "高风险"
        elif score >= 4.0:
            return "中风险"
        else:
            return "低风险"
    
    def _get_default_assessment(self) -> Dict[str, Any]:
        """获取默认评估结果"""
        from datetime import datetime
        
        return {
            'project_name': '未命名项目',
            'assessment_time': datetime.now().isoformat(),
            'total_risk_score': 5.0,
            'risk_level': '中风险',
            'dimension_scores': {
                'resource': 5.0,
                'safety': 5.0,
                'market': 5.0,
                'environment': 5.0,
                'technology': 5.0
            },
            'top_risks': [],
            'recommendations': ['系统初始化中，请稍后重试'],
            'weights': {
                'resource': 0.12,
                'safety': 0.35,
                'market': 0.25,
                'environment': 0.20,
                'technology': 0.08
            }
        }


# 示例使用
if __name__ == "__main__":
    from datetime import datetime
    
    print("="*80)
    print("风险评估智能体测试")
    print("="*80)
    
    # 创建智能体
    agent = RiskAssessmentAgent()
    agent.initialize()
    
    # 测试项目数据
    project_data = {
        'name': '铜矿开采项目',
        'type': '矿业项目',
        'budget': 50000,  # 5亿元
        'duration': 36,  # 36个月
        'location': '江西鹰潭'
    }
    
    print(f"\n评估项目: {project_data['name']}")
    print(f"  预算: {project_data['budget']}万元")
    print(f"  周期: {project_data['duration']}个月")
    
    # 进行评估
    result = agent.assess_project(project_data)
    
    print(f"\n评估结果:")
    print(f"  总体风险评分: {result['total_risk_score']:.2f}")
    print(f"  风险等级: {result['risk_level']}")
    
    print(f"\n各维度风险:")
    for dim, score in result['dimension_scores'].items():
        print(f"  {dim}: {score:.2f}")
    
    print(f"\n主要风险:")
    for risk in result['top_risks']:
        print(f"  {risk['dimension']}: {risk['score']:.2f} ({risk['level']})")
    
    print(f"\n管理建议:")
    for i, rec in enumerate(result['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "="*80)
    print("[OK] 智能体测试完成")
    print("="*80)
