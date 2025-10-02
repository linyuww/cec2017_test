#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
蚁群优化算法实现
Ant Colony Optimization Algorithm Implementation
"""

import os
import time
import random
import numpy as np
from typing import List, Dict, Tuple
from src.core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS


class AntColonyOptimization:
    """蚁群优化算法类（连续优化版本）"""
    
    def __init__(self, func_no: int):
        """
        初始化蚁群优化算法
        
        Args:
            func_no: CEC2017函数编号
        """
        self.func_no = func_no
        self.config = GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        
        # 算法参数（与GA保持一致）
        self.colony_size = 50  # 蚂蚁数量
        self.dimension = 10
        self.max_iterations = 1000
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # ACO特有参数
        self.alpha = 1.0      # 信息素重要程度
        self.beta = 2.0       # 启发式信息重要程度
        self.rho = 0.1        # 信息素挥发率
        self.q = 1.0          # 信息素强度
        self.num_grids = 20   # 每个维度的网格数
        
        # 信息素矩阵（每个维度的每个网格点）
        self.pheromone = np.ones((self.dimension, self.num_grids))
        
        # 网格边界
        self.grid_bounds = []
        for d in range(self.dimension):
            bounds = np.linspace(self.lower_bound, self.upper_bound, self.num_grids + 1)
            self.grid_bounds.append(bounds)
        
        # 获取函数信息
        self.func_info = self.cec2017.get_function_info(func_no)
        
        print(f"初始化蚁群优化算法优化 {self.func_info['name']} (f{func_no})")
        print(f"参数配置: 蚂蚁数量={self.colony_size}, 迭代次数={self.max_iterations}, 维度={self.dimension}")
    
    def run_single_experiment(self, run_id: int, show_progress: bool = True, save_to_file: bool = True, progress_interval: int = 100) -> Dict:
        """
        运行单次实验
        
        Args:
            run_id: 运行编号
            show_progress: 是否显示进度
            save_to_file: 是否保存到文件
            progress_interval: 进度显示间隔
            
        Returns:
            实验结果
        """
        # 设置随机种子
        seed = self.config['random_seed_base'] + run_id
        np.random.seed(seed)
        random.seed(seed)
        
        # 重置评估计数
        self.cec2017.reset_evaluation_count()
        
        # 重置信息素
        self.pheromone = np.ones((self.dimension, self.num_grids))
        
        if show_progress:
            print(f"\n=== 第{run_id}次独立运行 (蚁群优化) ===")
            print(f"随机种子: {seed}")
        
        # 创建输出文件
        generation_data = []
        if save_to_file:
            os.makedirs('results', exist_ok=True)
            filename = f"results/aco_f{self.func_no}_run{run_id}_iterations.csv"
        
        # 全局最优解
        best_solution = None
        best_fitness = float('inf')
        
        # 记录历史
        best_fitness_history = []
        
        # 主循环
        for iteration in range(self.max_iterations + 1):  # +1 for iteration 0
            # 生成蚂蚁解
            ant_solutions = []
            ant_fitness = []
            
            for ant in range(self.colony_size):
                solution = self._construct_solution()
                fitness = self.cec2017.evaluate_single(solution, self.func_no)
                
                ant_solutions.append(solution)
                ant_fitness.append(fitness)
                
                # 更新全局最优
                if fitness < best_fitness:
                    best_fitness = fitness
                    best_solution = solution.copy()
            
            best_fitness_history.append(best_fitness)
            
            # 记录数据
            generation_record = {
                'iteration': iteration,
                'best_fitness': best_fitness,
                'average_fitness': np.mean(ant_fitness),
                'worst_fitness': np.max(ant_fitness),
                'std_fitness': np.std(ant_fitness),
                'evaluations': self.cec2017.get_evaluation_count(),
                'best_solution': best_solution.copy() if best_solution is not None else None
            }
            generation_data.append(generation_record)
            
            # 显示进度
            if show_progress and iteration % progress_interval == 0:
                print(f"第{iteration}代: 最优={best_fitness:.6f}, 平均={np.mean(ant_fitness):.6f}, 评估次数={self.cec2017.get_evaluation_count()}")
            
            # 更新信息素（除了最后一次迭代）
            if iteration < self.max_iterations:
                self._update_pheromone(ant_solutions, ant_fitness)
        
        # 保存数据到文件
        if save_to_file:
            self._save_iteration_data(generation_data, filename)
            print(f"数据已保存到: {filename}")
        
        total_evaluations = self.cec2017.get_evaluation_count()
        
        if show_progress:
            print(f"最终结果: 最优适应度={best_fitness:.6f}, 总评估次数={total_evaluations}")
        
        return {
            'run_id': run_id,
            'best_fitness': best_fitness,
            'best_solution': best_solution.copy(),
            'convergence_curve': best_fitness_history,
            'iteration_data': generation_data,
            'total_evaluations': total_evaluations,
            'random_seed': seed,
            'filename': filename if save_to_file else None
        }
    
    def run_multiple_experiments(self, num_runs: int = 20) -> Dict:
        """
        运行多次独立实验
        
        Args:
            num_runs: 运行次数
            
        Returns:
            汇总结果
        """
        print(f"\n{'='*60}")
        print(f"开始{num_runs}次独立实验优化 {self.func_info['name']} (f{self.func_no}) - 蚁群优化")
        print(f"目标最优值: {self.func_info['optimal_value']}")
        print(f"{'='*60}")
        
        all_results = []
        start_time = time.time()
        
        for run in range(1, num_runs + 1):
            result = self.run_single_experiment(run)
            all_results.append(result)
        
        total_time = time.time() - start_time
        
        # 统计分析
        best_fitness_values = [r['best_fitness'] for r in all_results]
        total_evaluations = [r['total_evaluations'] for r in all_results]
        
        statistics = {
            'mean': np.mean(best_fitness_values),
            'std': np.std(best_fitness_values),
            'min': np.min(best_fitness_values),
            'max': np.max(best_fitness_values),
            'median': np.median(best_fitness_values),
            'mean_evaluations': np.mean(total_evaluations),
            'total_time': total_time
        }
        
        # 找出最优运行
        best_run_idx = np.argmin(best_fitness_values)
        best_result = all_results[best_run_idx]
        
        # 打印汇总结果
        print(f"\n{'='*60}")
        print(f"蚁群优化 - f{self.func_no} - {num_runs}次独立运行结果汇总")
        print(f"{'='*60}")
        print(f"目标最优值:     {self.func_info['optimal_value']}")
        print(f"实际最优值:     {statistics['min']:.6f} (第{best_run_idx+1}次运行)")
        print(f"平均适应度:     {statistics['mean']:.6f}")
        print(f"标准差:         {statistics['std']:.6f}")
        print(f"最差适应度:     {statistics['max']:.6f}")
        print(f"中位数适应度:   {statistics['median']:.6f}")
        print(f"平均评估次数:   {statistics['mean_evaluations']:.0f}")
        print(f"总运行时间:     {statistics['total_time']:.2f}秒")
        print(f"{'='*60}")
        
        # 保存实验总结
        self._save_experiment_summary(all_results, self.func_no)
        
        return {
            'algorithm': 'AntColonyOptimization',
            'function_number': self.func_no,
            'function_name': self.func_info['name'],
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result
        }
    
    def _construct_solution(self) -> np.ndarray:
        """构造蚂蚁解"""
        solution = np.zeros(self.dimension)
        
        for d in range(self.dimension):
            # 计算每个网格的选择概率
            pheromone_values = self.pheromone[d] ** self.alpha
            
            # 启发式信息（这里使用简单的均匀分布）
            heuristic_values = np.ones(self.num_grids) ** self.beta
            
            # 计算概率
            probabilities = pheromone_values * heuristic_values
            probabilities = probabilities / np.sum(probabilities)
            
            # 轮盘赌选择网格
            grid_idx = np.random.choice(self.num_grids, p=probabilities)
            
            # 在选定网格内随机选择值
            lower = self.grid_bounds[d][grid_idx]
            upper = self.grid_bounds[d][grid_idx + 1]
            solution[d] = np.random.uniform(lower, upper)
        
        return solution
    
    def _update_pheromone(self, solutions: List[np.ndarray], fitness_values: List[float]):
        """更新信息素"""
        # 信息素挥发
        self.pheromone *= (1 - self.rho)
        
        # 找出最优解
        best_idx = np.argmin(fitness_values)
        best_solution = solutions[best_idx]
        best_fitness = fitness_values[best_idx]
        
        # 为最优解增加信息素
        for d in range(self.dimension):
            grid_idx = self._get_grid_index(best_solution[d], d)
            if 0 <= grid_idx < self.num_grids:
                # 信息素增量与适应度成反比
                delta_pheromone = self.q / (1 + abs(best_fitness))
                self.pheromone[d, grid_idx] += delta_pheromone
        
        # 为所有解增加少量信息素（多样性）
        for i, solution in enumerate(solutions):
            if i != best_idx:  # 跳过最优解（已处理）
                for d in range(self.dimension):
                    grid_idx = self._get_grid_index(solution[d], d)
                    if 0 <= grid_idx < self.num_grids:
                        delta_pheromone = self.q / (10 * (1 + abs(fitness_values[i])))
                        self.pheromone[d, grid_idx] += delta_pheromone
    
    def _get_grid_index(self, value: float, dimension: int) -> int:
        """获取值对应的网格索引"""
        bounds = self.grid_bounds[dimension]
        
        # 边界处理
        if value <= bounds[0]:
            return 0
        if value >= bounds[-1]:
            return self.num_grids - 1
        
        # 查找网格
        for i in range(self.num_grids):
            if bounds[i] <= value < bounds[i + 1]:
                return i
        
        return self.num_grids - 1
    
    def _save_iteration_data(self, iteration_data: List[Dict], filename: str):
        """保存每次迭代数据到CSV文件"""
        import csv
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['iteration', 'best_fitness', 'average_fitness', 'worst_fitness', 'std_fitness', 'evaluations']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for data in iteration_data:
                writer.writerow({
                    'iteration': data['iteration'],
                    'best_fitness': data['best_fitness'],
                    'average_fitness': data['average_fitness'],
                    'worst_fitness': data['worst_fitness'],
                    'std_fitness': data['std_fitness'],
                    'evaluations': data['evaluations']
                })
    
    def _save_experiment_summary(self, results: List[Dict], func_no: int):
        """保存实验总结"""
        import csv
        
        os.makedirs('results', exist_ok=True)
        filename = f"results/aco_f{func_no}_summary.csv"
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['run_id', 'best_fitness', 'total_evaluations', 'random_seed']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for result in results:
                writer.writerow({
                    'run_id': result['run_id'],
                    'best_fitness': result['best_fitness'],
                    'total_evaluations': result['total_evaluations'],
                    'random_seed': result['random_seed']
                })
        
        print(f"蚁群优化实验总结已保存到: {filename}")


def test_ant_colony():
    """测试蚁群优化算法"""
    print("=== 蚁群优化算法测试 ===")
    
    # 测试f1函数，3次运行
    func_no = 1
    aco = AntColonyOptimization(func_no=func_no)
    summary = aco.run_multiple_experiments(num_runs=3)
    
    print(f"蚁群优化测试完成！")
    print(f"最优结果: {summary['statistics']['min']:.6f}")


if __name__ == "__main__":
    test_ant_colony()
