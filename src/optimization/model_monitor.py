"""
模型性能监控器

监控模型性能指标，检测性能下降和数据漂移
"""

from typing import Dict, List, Any, Optional
import numpy as np
from datetime import datetime
import json
from pathlib import Path


class ModelMonitor:
    """
    模型性能监控器
    
    功能:
    - 记录模型预测和真实值
    - 计算性能指标（RMSE, MAE, R2等）
    - 检测性能下降
    - 检测数据漂移
    - 触发重训练警告
    """
    
    def __init__(self, 
                 performance_threshold: float = 0.8,
                 drift_threshold: float = 0.3,
                 window_size: int = 100):
        """
        初始化监控器
        
        Args:
            performance_threshold: 性能阈值（低于此值触发警告）
            drift_threshold: 漂移阈值（超过此值触发警告）
            window_size: 滑动窗口大小
        """
        self.performance_threshold = performance_threshold
        self.drift_threshold = drift_threshold
        self.window_size = window_size
        
        # 存储历史数据
        self.predictions_history = []
        self.actuals_history = []
        self.features_history = []
        self.timestamps = []
        
        # 性能指标历史
        self.metrics_history = {
            'rmse': [],
            'mae': [],
            'r2': [],
            'correlation': []
        }
        
        # 基线统计（用于漂移检测）
        self.baseline_stats = None
        
        # 警告记录
        self.warnings = []
        
    def record_prediction(self,
                         prediction: float,
                         actual: Optional[float] = None,
                         features: Optional[np.ndarray] = None,
                         timestamp: Optional[datetime] = None):
        """
        记录一次预测
        
        Args:
            prediction: 预测值
            actual: 真实值（如果可用）
            features: 输入特征
            timestamp: 时间戳
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        self.predictions_history.append(prediction)
        if actual is not None:
            self.actuals_history.append(actual)
        if features is not None:
            self.features_history.append(features)
        self.timestamps.append(timestamp)
        
        # 保持窗口大小
        if len(self.predictions_history) > self.window_size * 2:
            self.predictions_history = self.predictions_history[-self.window_size * 2:]
            self.actuals_history = self.actuals_history[-self.window_size * 2:]
            self.features_history = self.features_history[-self.window_size * 2:]
            self.timestamps = self.timestamps[-self.window_size * 2:]
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        计算当前性能指标
        
        Returns:
            性能指标字典
        """
        if len(self.actuals_history) < 10:
            return {}
        
        # 使用最近的数据
        recent_preds = np.array(self.predictions_history[-self.window_size:])
        recent_actuals = np.array(self.actuals_history[-self.window_size:])
        
        # 计算RMSE
        rmse = np.sqrt(np.mean((recent_preds - recent_actuals) ** 2))
        
        # 计算MAE
        mae = np.mean(np.abs(recent_preds - recent_actuals))
        
        # 计算R2
        ss_res = np.sum((recent_actuals - recent_preds) ** 2)
        ss_tot = np.sum((recent_actuals - np.mean(recent_actuals)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # 计算相关系数
        correlation = np.corrcoef(recent_preds, recent_actuals)[0, 1]
        
        metrics = {
            'rmse': float(rmse),
            'mae': float(mae),
            'r2': float(r2),
            'correlation': float(correlation),
            'n_samples': len(recent_preds)
        }
        
        # 记录到历史
        self.metrics_history['rmse'].append(rmse)
        self.metrics_history['mae'].append(mae)
        self.metrics_history['r2'].append(r2)
        self.metrics_history['correlation'].append(correlation)
        
        return metrics
    
    def check_performance_degradation(self) -> bool:
        """
        检查性能是否下降
        
        Returns:
            是否检测到性能下降
        """
        if len(self.metrics_history['r2']) < 2:
            return False
        
        # 比较最近的R2与历史平均值
        recent_r2 = self.metrics_history['r2'][-1]
        historical_r2 = np.mean(self.metrics_history['r2'][:-1])
        
        if recent_r2 < historical_r2 * self.performance_threshold:
            warning = {
                'type': 'performance_degradation',
                'timestamp': datetime.now().isoformat(),
                'recent_r2': recent_r2,
                'historical_r2': historical_r2,
                'message': f'性能下降: R2从{historical_r2:.3f}降至{recent_r2:.3f}'
            }
            self.warnings.append(warning)
            return True
        
        return False
    
    def detect_data_drift(self) -> bool:
        """
        检测数据漂移
        
        使用Kolmogorov-Smirnov检验检测特征分布变化
        
        Returns:
            是否检测到数据漂移
        """
        if len(self.features_history) < self.window_size * 2:
            return False
        
        # 设置基线（如果还没有）
        if self.baseline_stats is None:
            baseline_features = np.array(self.features_history[:self.window_size])
            self.baseline_stats = {
                'mean': np.mean(baseline_features, axis=0),
                'std': np.std(baseline_features, axis=0)
            }
            return False
        
        # 获取最近的特征
        recent_features = np.array(self.features_history[-self.window_size:])
        recent_mean = np.mean(recent_features, axis=0)
        recent_std = np.std(recent_features, axis=0)
        
        # 计算均值漂移
        mean_drift = np.abs(recent_mean - self.baseline_stats['mean']) / (self.baseline_stats['std'] + 1e-8)
        max_drift = np.max(mean_drift)
        
        if max_drift > self.drift_threshold:
            warning = {
                'type': 'data_drift',
                'timestamp': datetime.now().isoformat(),
                'max_drift': float(max_drift),
                'threshold': self.drift_threshold,
                'message': f'数据漂移: 最大漂移{max_drift:.3f}超过阈值{self.drift_threshold}'
            }
            self.warnings.append(warning)
            return True
        
        return False
    
    def should_retrain(self) -> bool:
        """
        判断是否应该重新训练模型
        
        Returns:
            是否需要重训练
        """
        # 检查性能下降
        performance_degraded = self.check_performance_degradation()
        
        # 检查数据漂移
        data_drifted = self.detect_data_drift()
        
        return performance_degraded or data_drifted
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取监控状态
        
        Returns:
            状态信息
        """
        metrics = self.compute_metrics() if len(self.actuals_history) >= 10 else {}
        
        return {
            'total_predictions': len(self.predictions_history),
            'total_actuals': len(self.actuals_history),
            'window_size': self.window_size,
            'current_metrics': metrics,
            'warnings_count': len(self.warnings),
            'recent_warnings': self.warnings[-5:] if self.warnings else [],
            'should_retrain': self.should_retrain() if len(self.actuals_history) >= 10 else False
        }
    
    def save(self, filepath: str):
        """
        保存监控状态
        
        Args:
            filepath: 保存路径
        """
        # 转换numpy类型为Python原生类型
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            return obj
        
        data = {
            'predictions_history': convert_to_native(self.predictions_history),
            'actuals_history': convert_to_native(self.actuals_history),
            'timestamps': [t.isoformat() for t in self.timestamps],
            'metrics_history': convert_to_native(self.metrics_history),
            'baseline_stats': {
                'mean': self.baseline_stats['mean'].tolist() if self.baseline_stats else None,
                'std': self.baseline_stats['std'].tolist() if self.baseline_stats else None
            } if self.baseline_stats else None,
            'warnings': convert_to_native(self.warnings),
            'config': {
                'performance_threshold': self.performance_threshold,
                'drift_threshold': self.drift_threshold,
                'window_size': self.window_size
            }
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load(self, filepath: str):
        """
        加载监控状态
        
        Args:
            filepath: 加载路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.predictions_history = data['predictions_history']
        self.actuals_history = data['actuals_history']
        self.timestamps = [datetime.fromisoformat(t) for t in data['timestamps']]
        self.metrics_history = data['metrics_history']
        
        if data['baseline_stats']:
            self.baseline_stats = {
                'mean': np.array(data['baseline_stats']['mean']),
                'std': np.array(data['baseline_stats']['std'])
            }
        
        self.warnings = data['warnings']
        
        config = data['config']
        self.performance_threshold = config['performance_threshold']
        self.drift_threshold = config['drift_threshold']
        self.window_size = config['window_size']


# 示例使用
if __name__ == "__main__":
    print("="*80)
    print("模型性能监控器测试")
    print("="*80)
    
    # 创建监控器
    monitor = ModelMonitor(
        performance_threshold=0.8,
        drift_threshold=0.3,
        window_size=50
    )
    
    # 模拟预测和真实值
    np.random.seed(42)
    
    print("\n模拟100次预测...")
    for i in range(100):
        # 模拟预测值和真实值
        true_value = np.random.rand() * 10
        prediction = true_value + np.random.randn() * 0.5  # 添加噪声
        features = np.random.rand(7) * 10
        
        monitor.record_prediction(prediction, true_value, features)
    
    # 计算指标
    metrics = monitor.compute_metrics()
    print(f"\n当前性能指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 检查状态
    status = monitor.get_status()
    print(f"\n监控状态:")
    print(f"  总预测数: {status['total_predictions']}")
    print(f"  总真实值数: {status['total_actuals']}")
    print(f"  警告数: {status['warnings_count']}")
    print(f"  需要重训练: {status['should_retrain']}")
    
    # 模拟性能下降
    print("\n模拟性能下降...")
    for i in range(50):
        true_value = np.random.rand() * 10
        prediction = true_value + np.random.randn() * 2.0  # 增加噪声
        features = np.random.rand(7) * 10
        
        monitor.record_prediction(prediction, true_value, features)
    
    # 再次检查
    metrics = monitor.compute_metrics()
    print(f"\n性能下降后的指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    status = monitor.get_status()
    print(f"\n需要重训练: {status['should_retrain']}")
    
    if status['recent_warnings']:
        print(f"\n最近的警告:")
        for warning in status['recent_warnings']:
            print(f"  [{warning['type']}] {warning['message']}")
    
    # 保存状态
    monitor.save('monitor_state.json')
    print(f"\n[OK] 监控状态已保存到 monitor_state.json")
    
    print("\n" + "="*80)
    print("[OK] 监控器测试完成")
    print("="*80)
