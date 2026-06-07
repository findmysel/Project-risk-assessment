"""
单元测试: GBDT资源风险评估模型

测试GBDT模型的所有功能，包括:
- 模型初始化
- 训练功能
- 预测功能
- 特征重要性
- 模型保存和加载
- 预测解释
"""

import unittest
import numpy as np
import tempfile
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from models.gbdt_model import GBDTResourceRiskModel


class TestGBDTResourceRiskModel(unittest.TestCase):
    """GBDT资源风险模型测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.model = GBDTResourceRiskModel()
        
        # 生成模拟数据
        np.random.seed(42)
        self.n_samples = 100
        self.X_train = np.random.rand(self.n_samples, 7) * 10
        self.y_train = (
            self.X_train[:, 0] * 0.3 +
            self.X_train[:, 2] * 0.25 +
            self.X_train[:, 3] * 0.2 +
            np.random.randn(self.n_samples) * 0.5
        )
        self.y_train = np.clip(self.y_train, 0, 10)
        
        self.X_test = np.random.rand(10, 7) * 10
    
    def test_initialization(self):
        """测试模型初始化"""
        self.assertEqual(self.model.model_name, "GBDT资源风险模型")
        self.assertEqual(self.model.risk_dimension, "resource")
        self.assertFalse(self.model.is_trained)
        self.assertEqual(len(self.model.feature_names), 7)
        self.assertIsNone(self.model.model)
    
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
        self.assertEqual(self.model.feature_names, expected_features)
    
    def test_train(self):
        """测试模型训练"""
        results = self.model.train(self.X_train, self.y_train)
        
        # 检查模型已训练
        self.assertTrue(self.model.is_trained)
        self.assertIsNotNone(self.model.model)
        
        # 检查返回的指标
        self.assertIn('rmse', results)
        self.assertIn('mae', results)
        self.assertIn('r2', results)
        self.assertIn('correlation', results)
        self.assertIn('feature_importance', results)
        
        # 检查指标值合理
        self.assertGreater(results['rmse'], 0)
        self.assertGreater(results['r2'], 0)
        self.assertGreater(results['correlation'], 0)
    
    def test_predict_before_training(self):
        """测试未训练时预测应该抛出异常"""
        with self.assertRaises(RuntimeError):
            self.model.predict(self.X_test)
    
    def test_predict(self):
        """测试预测功能"""
        # 先训练
        self.model.train(self.X_train, self.y_train)
        
        # 预测
        predictions = self.model.predict(self.X_test)
        
        # 检查预测结果
        self.assertEqual(len(predictions), len(self.X_test))
        self.assertTrue(np.all(predictions >= 0))
        self.assertTrue(np.all(predictions <= 10))
    
    def test_feature_importance(self):
        """测试特征重要性"""
        # 未训练时应返回空字典
        importance = self.model.get_feature_importance()
        self.assertEqual(importance, {})
        
        # 训练后应返回特征重要性
        self.model.train(self.X_train, self.y_train)
        importance = self.model.get_feature_importance()
        
        self.assertGreater(len(importance), 0)
        self.assertLessEqual(len(importance), 7)
        
        # 检查所有重要性值在0-1之间
        for value in importance.values():
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)
        
        # 检查是否按重要性排序
        importance_values = list(importance.values())
        self.assertEqual(importance_values, sorted(importance_values, reverse=True))
    
    def test_evaluate(self):
        """测试模型评估"""
        self.model.train(self.X_train, self.y_train)
        
        metrics = self.model.evaluate(self.X_train, self.y_train)
        
        self.assertIn('rmse', metrics)
        self.assertIn('mae', metrics)
        self.assertIn('r2', metrics)
        self.assertIn('correlation', metrics)
        
        # 在训练集上应该有较好的性能
        self.assertLess(metrics['rmse'], 1.0)
        self.assertGreater(metrics['r2'], 0.9)
    
    def test_save_and_load(self):
        """测试模型保存和加载"""
        # 训练模型
        self.model.train(self.X_train, self.y_train)
        original_predictions = self.model.predict(self.X_test)
        
        # 保存模型
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'test_model.pkl')
            self.model.save_model(model_path)
            
            # 检查文件存在
            self.assertTrue(os.path.exists(model_path))
            
            # 加载模型
            new_model = GBDTResourceRiskModel()
            new_model.load_model(model_path)
            
            # 检查加载的模型属性
            self.assertEqual(new_model.model_name, self.model.model_name)
            self.assertEqual(new_model.risk_dimension, self.model.risk_dimension)
            self.assertTrue(new_model.is_trained)
            
            # 检查预测一致性
            new_predictions = new_model.predict(self.X_test)
            np.testing.assert_array_almost_equal(
                original_predictions,
                new_predictions,
                decimal=5
            )
    
    def test_explain_prediction(self):
        """测试预测解释"""
        self.model.train(self.X_train, self.y_train)
        
        explanation = self.model.explain_prediction(self.X_test, 0)
        
        # 检查解释包含所有必要字段
        self.assertIn('prediction', explanation)
        self.assertIn('risk_level', explanation)
        self.assertIn('feature_values', explanation)
        self.assertIn('feature_importance', explanation)
        self.assertIn('top_risk_factors', explanation)
        
        # 检查预测值
        self.assertGreaterEqual(explanation['prediction'], 0)
        self.assertLessEqual(explanation['prediction'], 10)
        
        # 检查风险等级
        self.assertIn(explanation['risk_level'], ['低风险', '中风险', '高风险'])
        
        # 检查特征值
        self.assertEqual(len(explanation['feature_values']), 7)
        
        # 检查主要风险因素
        self.assertGreater(len(explanation['top_risk_factors']), 0)
        self.assertLessEqual(len(explanation['top_risk_factors']), 3)
    
    def test_classify_risk(self):
        """测试风险分类"""
        self.assertEqual(self.model._classify_risk(2.0), '低风险')
        self.assertEqual(self.model._classify_risk(5.0), '中风险')
        self.assertEqual(self.model._classify_risk(8.0), '高风险')
        
        # 边界值测试
        self.assertEqual(self.model._classify_risk(3.9), '低风险')
        self.assertEqual(self.model._classify_risk(4.0), '中风险')
        self.assertEqual(self.model._classify_risk(6.9), '中风险')
        self.assertEqual(self.model._classify_risk(7.0), '高风险')
    
    def test_feature_description(self):
        """测试特征描述"""
        for feature_name in self.model.feature_names:
            description = self.model._get_feature_description(feature_name)
            self.assertIsInstance(description, str)
            self.assertGreater(len(description), 0)
        
        # 测试未知特征
        unknown_desc = self.model._get_feature_description('unknown_feature')
        self.assertEqual(unknown_desc, 'unknown_feature')
    
    def test_custom_parameters(self):
        """测试自定义训练参数"""
        custom_params = {
            'max_depth': 4,
            'learning_rate': 0.05,
            'n_estimators': 50
        }
        
        results = self.model.train(self.X_train, self.y_train, **custom_params)
        
        # 检查模型使用了自定义参数
        self.assertEqual(self.model.model.max_depth, 4)
        self.assertEqual(self.model.model.learning_rate, 0.05)
        self.assertEqual(self.model.model.n_estimators, 50)
    
    def test_prediction_clipping(self):
        """测试预测值被正确裁剪到0-10范围"""
        self.model.train(self.X_train, self.y_train)
        
        # 创建极端测试数据
        X_extreme = np.array([
            [0, 0, 0, 0, 0, 0, 0],  # 全0
            [10, 10, 10, 10, 10, 10, 10],  # 全10
        ])
        
        predictions = self.model.predict(X_extreme)
        
        # 检查所有预测都在0-10范围内
        self.assertTrue(np.all(predictions >= 0))
        self.assertTrue(np.all(predictions <= 10))


class TestGBDTModelIntegration(unittest.TestCase):
    """GBDT模型集成测试"""
    
    def test_end_to_end_workflow(self):
        """测试完整的端到端工作流"""
        # 1. 创建模型
        model = GBDTResourceRiskModel()
        
        # 2. 准备数据
        np.random.seed(42)
        X_train = np.random.rand(100, 7) * 10
        y_train = np.random.rand(100) * 10
        X_test = np.random.rand(20, 7) * 10
        
        # 3. 训练
        train_results = model.train(X_train, y_train)
        self.assertIn('rmse', train_results)
        
        # 4. 预测
        predictions = model.predict(X_test)
        self.assertEqual(len(predictions), 20)
        
        # 5. 获取特征重要性
        importance = model.get_feature_importance()
        self.assertGreater(len(importance), 0)
        
        # 6. 解释预测
        explanation = model.explain_prediction(X_test, 0)
        self.assertIn('prediction', explanation)
        
        # 7. 保存和加载
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'model.pkl')
            model.save_model(model_path)
            
            new_model = GBDTResourceRiskModel()
            new_model.load_model(model_path)
            
            new_predictions = new_model.predict(X_test)
            np.testing.assert_array_almost_equal(predictions, new_predictions)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
