"""
测试GBDT特征工程模块

测试三大类特征的提取:
1. 矿石品位 (Ore Grade)
2. 储量 (Reserves)
3. 地质条件 (Geological Conditions)
"""

import unittest
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.gbdt_feature_engineering import GBDTFeatureEngineer, ResourceData


class TestGBDTFeatureEngineering(unittest.TestCase):
    """测试GBDT特征工程"""
    
    def setUp(self):
        """设置测试环境"""
        self.engineer = GBDTFeatureEngineer()
    
    def test_feature_names(self):
        """测试特征名称"""
        expected_features = [
            'ore_grade',
            'reserve_volume',
            'geological_stability',
            'mining_difficulty',
            'location_risk',
            'resource_depletion',
            'exploration_cost'
        ]
        self.assertEqual(self.engineer.feature_names, expected_features)
    
    def test_extract_features_from_resource_data(self):
        """测试从ResourceData提取特征"""
        data = ResourceData(
            copper_grade=2.0,
            ore_quality=7.0,
            total_reserves=3000.0,
            proven_reserves=2500.0,
            reserve_life=20.0,
            geological_complexity=4.0,
            rock_stability=7.0,
            water_inflow=15.0,
            fault_density=2.0,
            mining_depth=500.0,
            mining_method='underground',
            location_remoteness=5.0,
            political_stability=8.0,
            exploration_investment=20000.0,
            current_production=150.0
        )
        
        features = self.engineer.extract_features(data)
        
        # 验证特征数量
        self.assertEqual(len(features), 7)
        
        # 验证特征在0-10范围内
        self.assertTrue(np.all(features >= 0.0))
        self.assertTrue(np.all(features <= 10.0))
    
    def test_extract_features_from_dict(self):
        """测试从字典提取特征"""
        data_dict = {
            'copper_grade': 1.5,
            'ore_quality': 6.0,
            'total_reserves': 2000.0,
            'proven_reserves': 1500.0,
            'reserve_life': 15.0
        }
        
        features = self.engineer.extract_features(data_dict)
        
        # 验证特征数量
        self.assertEqual(len(features), 7)
        
        # 验证特征在0-10范围内
        self.assertTrue(np.all(features >= 0.0))
        self.assertTrue(np.all(features <= 10.0))
    
    def test_ore_grade_feature(self):
        """测试矿石品位特征提取"""
        # 高品位矿石 - 低风险
        high_grade = ResourceData(
            copper_grade=4.0,  # 高品位
            ore_quality=9.0    # 优质
        )
        features_high = self.engineer.extract_features(high_grade)
        ore_grade_risk_high = features_high[0]
        
        # 低品位矿石 - 高风险
        low_grade = ResourceData(
            copper_grade=0.3,  # 低品位
            ore_quality=3.0    # 质量差
        )
        features_low = self.engineer.extract_features(low_grade)
        ore_grade_risk_low = features_low[0]
        
        # 验证: 低品位风险应该高于高品位
        self.assertGreater(ore_grade_risk_low, ore_grade_risk_high)
    
    def test_reserve_volume_feature(self):
        """测试储量规模特征提取"""
        # 大储量 - 低风险
        large_reserve = ResourceData(
            total_reserves=8000.0,
            proven_reserves=7000.0,
            reserve_life=35.0
        )
        features_large = self.engineer.extract_features(large_reserve)
        reserve_risk_large = features_large[1]
        
        # 小储量 - 高风险
        small_reserve = ResourceData(
            total_reserves=300.0,
            proven_reserves=100.0,
            reserve_life=3.0
        )
        features_small = self.engineer.extract_features(small_reserve)
        reserve_risk_small = features_small[1]
        
        # 验证: 小储量风险应该高于大储量
        self.assertGreater(reserve_risk_small, reserve_risk_large)
    
    def test_geological_stability_feature(self):
        """测试地质稳定性特征提取"""
        # 稳定地质 - 低风险
        stable_geology = ResourceData(
            geological_complexity=2.0,
            rock_stability=9.0,
            water_inflow=5.0,
            fault_density=0.3
        )
        features_stable = self.engineer.extract_features(stable_geology)
        geological_risk_stable = features_stable[2]
        
        # 不稳定地质 - 高风险
        unstable_geology = ResourceData(
            geological_complexity=9.0,
            rock_stability=2.0,
            water_inflow=100.0,
            fault_density=10.0
        )
        features_unstable = self.engineer.extract_features(unstable_geology)
        geological_risk_unstable = features_unstable[2]
        
        # 验证: 不稳定地质风险应该高于稳定地质
        self.assertGreater(geological_risk_unstable, geological_risk_stable)
    
    def test_mining_difficulty_feature(self):
        """测试开采难度特征提取"""
        # 容易开采 - 低风险
        easy_mining = ResourceData(
            mining_depth=100.0,
            mining_method='openpit',
            geological_complexity=2.0
        )
        features_easy = self.engineer.extract_features(easy_mining)
        mining_risk_easy = features_easy[3]
        
        # 困难开采 - 高风险
        difficult_mining = ResourceData(
            mining_depth=1800.0,
            mining_method='underground',
            geological_complexity=9.0
        )
        features_difficult = self.engineer.extract_features(difficult_mining)
        mining_risk_difficult = features_difficult[3]
        
        # 验证: 困难开采风险应该高于容易开采
        self.assertGreater(mining_risk_difficult, mining_risk_easy)
    
    def test_location_risk_feature(self):
        """测试位置风险特征提取"""
        # 好位置 - 低风险
        good_location = ResourceData(
            location_remoteness=2.0,
            political_stability=9.5
        )
        features_good = self.engineer.extract_features(good_location)
        location_risk_good = features_good[4]
        
        # 差位置 - 高风险
        bad_location = ResourceData(
            location_remoteness=9.0,
            political_stability=3.0
        )
        features_bad = self.engineer.extract_features(bad_location)
        location_risk_bad = features_bad[4]
        
        # 验证: 差位置风险应该高于好位置
        self.assertGreater(location_risk_bad, location_risk_good)
    
    def test_resource_depletion_feature(self):
        """测试资源枯竭度特征提取"""
        # 低枯竭 - 低风险
        low_depletion = ResourceData(
            reserve_life=40.0,
            total_reserves=10000.0,
            current_production=200.0
        )
        features_low = self.engineer.extract_features(low_depletion)
        depletion_risk_low = features_low[5]
        
        # 高枯竭 - 高风险
        high_depletion = ResourceData(
            reserve_life=3.0,
            total_reserves=500.0,
            current_production=100.0
        )
        features_high = self.engineer.extract_features(high_depletion)
        depletion_risk_high = features_high[5]
        
        # 验证: 高枯竭风险应该高于低枯竭
        self.assertGreater(depletion_risk_high, depletion_risk_low)
    
    def test_exploration_cost_feature(self):
        """测试勘探成本特征提取"""
        # 低成本 - 低风险
        low_cost = ResourceData(
            exploration_investment=3000.0,
            geological_complexity=2.0,
            location_remoteness=2.0
        )
        features_low = self.engineer.extract_features(low_cost)
        cost_risk_low = features_low[6]
        
        # 高成本 - 高风险
        high_cost = ResourceData(
            exploration_investment=90000.0,
            geological_complexity=9.0,
            location_remoteness=9.0
        )
        features_high = self.engineer.extract_features(high_cost)
        cost_risk_high = features_high[6]
        
        # 验证: 高成本风险应该高于低成本
        self.assertGreater(cost_risk_high, cost_risk_low)
    
    def test_batch_extraction(self):
        """测试批量特征提取"""
        data_list = [
            ResourceData(copper_grade=2.0, ore_quality=7.0),
            ResourceData(copper_grade=1.0, ore_quality=5.0),
            ResourceData(copper_grade=3.0, ore_quality=9.0)
        ]
        
        features_batch = self.engineer.extract_features_batch(data_list)
        
        # 验证形状
        self.assertEqual(features_batch.shape, (3, 7))
        
        # 验证所有特征在0-10范围内
        self.assertTrue(np.all(features_batch >= 0.0))
        self.assertTrue(np.all(features_batch <= 10.0))
    
    def test_explain_features(self):
        """测试特征解释"""
        data = ResourceData(
            copper_grade=2.5,
            ore_quality=8.0,
            total_reserves=5000.0
        )
        
        explanation = self.engineer.explain_features(data)
        
        # 验证解释包含必要的键
        self.assertIn('features', explanation)
        self.assertIn('raw_data', explanation)
        self.assertIn('descriptions', explanation)
        
        # 验证特征数量
        self.assertEqual(len(explanation['features']), 7)
        
        # 验证描述数量
        self.assertEqual(len(explanation['descriptions']), 7)
    
    def test_feature_descriptions(self):
        """测试特征描述"""
        descriptions = self.engineer.get_feature_descriptions()
        
        # 验证描述数量
        self.assertEqual(len(descriptions), 7)
        
        # 验证所有特征都有描述
        for feature_name in self.engineer.feature_names:
            self.assertIn(feature_name, descriptions)
            self.assertIsInstance(descriptions[feature_name], str)
            self.assertGreater(len(descriptions[feature_name]), 0)
    
    def test_normalization(self):
        """测试归一化方法"""
        # 测试正常范围
        result = self.engineer._normalize(5.0, 0.0, 10.0)
        self.assertAlmostEqual(result, 0.5)
        
        # 测试边界值
        result_min = self.engineer._normalize(0.0, 0.0, 10.0)
        self.assertAlmostEqual(result_min, 0.0)
        
        result_max = self.engineer._normalize(10.0, 0.0, 10.0)
        self.assertAlmostEqual(result_max, 1.0)
        
        # 测试超出范围（应该被裁剪）
        result_over = self.engineer._normalize(15.0, 0.0, 10.0)
        self.assertAlmostEqual(result_over, 1.0)
        
        result_under = self.engineer._normalize(-5.0, 0.0, 10.0)
        self.assertAlmostEqual(result_under, 0.0)
    
    def test_comprehensive_scenario(self):
        """测试综合场景"""
        # 优质矿山
        excellent_mine = ResourceData(
            copper_grade=3.5,
            ore_quality=9.0,
            total_reserves=8000.0,
            proven_reserves=7500.0,
            reserve_life=35.0,
            geological_complexity=2.0,
            rock_stability=9.0,
            water_inflow=3.0,
            fault_density=0.2,
            mining_depth=150.0,
            mining_method='openpit',
            location_remoteness=2.0,
            political_stability=9.5,
            exploration_investment=8000.0,
            current_production=200.0
        )
        
        # 高风险矿山
        risky_mine = ResourceData(
            copper_grade=0.4,
            ore_quality=3.0,
            total_reserves=400.0,
            proven_reserves=150.0,
            reserve_life=4.0,
            geological_complexity=9.0,
            rock_stability=2.0,
            water_inflow=120.0,
            fault_density=12.0,
            mining_depth=1900.0,
            mining_method='underground',
            location_remoteness=9.5,
            political_stability=3.0,
            exploration_investment=95000.0,
            current_production=100.0
        )
        
        # 提取特征
        features_excellent = self.engineer.extract_features(excellent_mine)
        features_risky = self.engineer.extract_features(risky_mine)
        
        # 计算平均风险
        avg_risk_excellent = features_excellent.mean()
        avg_risk_risky = features_risky.mean()
        
        # 验证: 高风险矿山的平均风险应该显著高于优质矿山
        self.assertGreater(avg_risk_risky, avg_risk_excellent)
        
        # 验证: 优质矿山平均风险应该较低（< 4.0）
        self.assertLess(avg_risk_excellent, 4.0)
        
        # 验证: 高风险矿山平均风险应该较高（> 6.0）
        self.assertGreater(avg_risk_risky, 6.0)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
