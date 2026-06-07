"""
双回路反馈学习器

实现内循环（参数调优）和外循环（结构调整）
"""

from typing import Dict, List, Any, Optional, Callable
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import json
from pathlib import Path
from datetime import datetime


class FeedbackLearner:
    """
    双回路反馈学习器
    
    内循环: 参数调优（快速迭代，调整超参数）
    外循环: 结构调整（慢速迭代，调整模型结构和特征）
    """
    
    def __init__(self,
                 inner_loop_threshold: float = 0.05,
                 outer_loop_threshold: float = 0.15,
                 max_inner_iterations: int = 10,
                 max_outer_iterations: int = 3):
        """
        初始化反馈学习器
        
        Args:
            inner_loop_threshold: 内循环改进阈值
            outer_loop_threshold: 外循环改进阈值
            max_inner_iterations: 最大内循环迭代次数
            max_outer_iterations: 最大外循环迭代次数
        """
        self.inner_loop_threshold = inner_loop_threshold
        self.outer_loop_threshold = outer_loop_threshold
        self.max_inner_iterations = max_inner_iterations
        self.max_outer_iterations = max_outer_iterations
        
        # 学习历史
        self.learning_history = {
            'inner_loop': [],
            'outer_loop': []
        }
        
        # 最佳配置
        self.best_config = None
        self.best_score = -np.inf
    
    def inner_loop_optimize(self,
                           model: Any,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_val: np.ndarray,
                           y_val: np.ndarray,
                           param_grid: Dict[str, List]) -> Dict[str, Any]:
        """
        内循环: 参数调优
        
        使用网格搜索或随机搜索优化超参数
        
        Args:
            model: 模型对象
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            param_grid: 参数网格
            
        Returns:
            优化结果
        """
        print("[内循环] 开始参数调优...")
        
        iteration_results = []
        current_score = -np.inf
        
        for iteration in range(self.max_inner_iterations):
            # 使用随机搜索（更快）
            search = RandomizedSearchCV(
                model,
                param_grid,
                n_iter=10,
                cv=3,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                random_state=42 + iteration
            )
            
            search.fit(X_train, y_train)
            
            # 在验证集上评估
            y_pred = search.best_estimator_.predict(X_val)
            val_score = r2_score(y_val, y_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            
            improvement = val_score - current_score
            
            result = {
                'iteration': iteration + 1,
                'best_params': search.best_params_,
                'val_score': float(val_score),
                'val_rmse': float(val_rmse),
                'improvement': float(improvement),
                'timestamp': datetime.now().isoformat()
            }
            
            iteration_results.append(result)
            
            print(f"  迭代 {iteration + 1}: R2={val_score:.4f}, RMSE={val_rmse:.4f}, 改进={improvement:.4f}")
            
            # 检查是否达到收敛
            if improvement < self.inner_loop_threshold and iteration > 0:
                print(f"  [OK] 内循环收敛 (改进 < {self.inner_loop_threshold})")
                break
            
            current_score = val_score
        
        # 记录到历史
        self.learning_history['inner_loop'].append({
            'timestamp': datetime.now().isoformat(),
            'iterations': iteration_results,
            'final_score': float(current_score)
        })
        
        return {
            'best_params': search.best_params_,
            'best_model': search.best_estimator_,
            'best_score': float(current_score),
            'iterations': iteration_results
        }
    
    def outer_loop_optimize(self,
                           model_factory: Callable,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_val: np.ndarray,
                           y_val: np.ndarray,
                           structure_configs: List[Dict]) -> Dict[str, Any]:
        """
        外循环: 结构调整
        
        尝试不同的模型结构和特征组合
        
        Args:
            model_factory: 模型工厂函数
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            structure_configs: 结构配置列表
            
        Returns:
            优化结果
        """
        print("[外循环] 开始结构调整...")
        
        iteration_results = []
        
        for iteration, config in enumerate(structure_configs[:self.max_outer_iterations]):
            print(f"\n  尝试结构配置 {iteration + 1}/{len(structure_configs)}")
            print(f"  配置: {config}")
            
            # 创建模型
            model = model_factory(config)
            
            # 训练模型
            if hasattr(model, 'fit'):
                model.fit(X_train, y_train)
            else:
                model.train(X_train, y_train)
            
            # 评估
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_val)
            else:
                y_pred = model.predict(X_val)
            
            val_score = r2_score(y_val, y_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            
            result = {
                'iteration': iteration + 1,
                'config': config,
                'val_score': float(val_score),
                'val_rmse': float(val_rmse),
                'timestamp': datetime.now().isoformat()
            }
            
            iteration_results.append(result)
            
            print(f"  结果: R2={val_score:.4f}, RMSE={val_rmse:.4f}")
            
            # 更新最佳配置
            if val_score > self.best_score:
                improvement = val_score - self.best_score
                self.best_score = val_score
                self.best_config = config
                print(f"  [OK] 找到更好的配置 (改进: {improvement:.4f})")
        
        # 记录到历史
        self.learning_history['outer_loop'].append({
            'timestamp': datetime.now().isoformat(),
            'iterations': iteration_results,
            'best_config': self.best_config,
            'best_score': float(self.best_score)
        })
        
        return {
            'best_config': self.best_config,
            'best_score': float(self.best_score),
            'iterations': iteration_results
        }
    
    def adaptive_learning(self,
                         model: Any,
                         X_train: np.ndarray,
                         y_train: np.ndarray,
                         X_val: np.ndarray,
                         y_val: np.ndarray,
                         param_grid: Dict[str, List],
                         performance_history: List[float]) -> Dict[str, Any]:
        """
        自适应学习
        
        根据性能历史动态调整学习策略
        
        Args:
            model: 模型对象
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            param_grid: 参数网格
            performance_history: 性能历史
            
        Returns:
            学习结果
        """
        # 分析性能趋势
        if len(performance_history) >= 3:
            recent_trend = np.mean(np.diff(performance_history[-3:]))
            
            if recent_trend < -self.outer_loop_threshold:
                print("[自适应] 检测到性能下降，触发外循环优化")
                # 这里可以调用外循环优化
                return {'action': 'outer_loop', 'reason': 'performance_decline'}
            
            elif abs(recent_trend) < self.inner_loop_threshold:
                print("[自适应] 性能稳定，执行内循环微调")
                # 执行内循环优化
                result = self.inner_loop_optimize(
                    model, X_train, y_train, X_val, y_val, param_grid
                )
                return {'action': 'inner_loop', 'result': result}
        
        # 默认执行内循环
        result = self.inner_loop_optimize(
            model, X_train, y_train, X_val, y_val, param_grid
        )
        return {'action': 'inner_loop', 'result': result}
    
    def get_learning_summary(self) -> Dict[str, Any]:
        """
        获取学习摘要
        
        Returns:
            学习摘要
        """
        return {
            'inner_loop_runs': len(self.learning_history['inner_loop']),
            'outer_loop_runs': len(self.learning_history['outer_loop']),
            'best_config': self.best_config,
            'best_score': float(self.best_score),
            'recent_inner_loop': self.learning_history['inner_loop'][-1] if self.learning_history['inner_loop'] else None,
            'recent_outer_loop': self.learning_history['outer_loop'][-1] if self.learning_history['outer_loop'] else None
        }
    
    def save(self, filepath: str):
        """
        保存学习历史
        
        Args:
            filepath: 保存路径
        """
        data = {
            'learning_history': self.learning_history,
            'best_config': self.best_config,
            'best_score': float(self.best_score),
            'config': {
                'inner_loop_threshold': self.inner_loop_threshold,
                'outer_loop_threshold': self.outer_loop_threshold,
                'max_inner_iterations': self.max_inner_iterations,
                'max_outer_iterations': self.max_outer_iterations
            }
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load(self, filepath: str):
        """
        加载学习历史
        
        Args:
            filepath: 加载路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.learning_history = data['learning_history']
        self.best_config = data['best_config']
        self.best_score = data['best_score']
        
        config = data['config']
        self.inner_loop_threshold = config['inner_loop_threshold']
        self.outer_loop_threshold = config['outer_loop_threshold']
        self.max_inner_iterations = config['max_inner_iterations']
        self.max_outer_iterations = config['max_outer_iterations']


# 示例使用
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestRegressor
    
    print("="*80)
    print("双回路反馈学习器测试")
    print("="*80)
    
    # 创建学习器
    learner = FeedbackLearner(
        inner_loop_threshold=0.05,
        outer_loop_threshold=0.15,
        max_inner_iterations=5,
        max_outer_iterations=3
    )
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 200
    n_features = 10
    
    X = np.random.rand(n_samples, n_features) * 10
    y = np.sum(X[:, :3], axis=1) + np.random.randn(n_samples) * 0.5
    
    # 分割数据
    split = int(n_samples * 0.7)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    print(f"\n数据集:")
    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    
    # 定义参数网格
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # 执行内循环优化
    print("\n" + "="*80)
    model = RandomForestRegressor(random_state=42)
    result = learner.inner_loop_optimize(
        model, X_train, y_train, X_val, y_val, param_grid
    )
    
    print(f"\n[OK] 内循环优化完成")
    print(f"  最佳参数: {result['best_params']}")
    print(f"  最佳得分: {result['best_score']:.4f}")
    print(f"  迭代次数: {len(result['iterations'])}")
    
    # 获取学习摘要
    summary = learner.get_learning_summary()
    print(f"\n学习摘要:")
    print(f"  内循环运行次数: {summary['inner_loop_runs']}")
    print(f"  外循环运行次数: {summary['outer_loop_runs']}")
    print(f"  最佳得分: {summary['best_score']:.4f}")
    
    # 保存学习历史
    learner.save('learning_history.json')
    print(f"\n[OK] 学习历史已保存到 learning_history.json")
    
    print("\n" + "="*80)
    print("[OK] 反馈学习器测试完成")
    print("="*80)
