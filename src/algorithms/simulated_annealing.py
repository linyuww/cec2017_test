#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
模拟退火算法实现
Simulated Annealing Algorithm Implementation
"""

import os
import time
import random
import numpy as np
import math
from typing import List, Dict, Tuple
from src.core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS


class SimulatedAnnealing:
    """模拟退火算法类"""
    
    def __init__(self, func_no: int):
        """
        初始化模拟退火算法
        
        Args:
            func_no: CEC2017函数编号
        """
        self.func_no = func_no
        self.config = GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        
        # 算法参数（与GA保持一致）
        self.population_size = 50  # 用于多点并行搜索
        self.dimension = 10
        self.max_iterations = 1000
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # 模拟退火特有参数
        self.initial_temperature = 100.0  # 初始温度
        self.final_temperature = 0.01     # 终止温度
        self.cooling_rate = 0.95          # 冷却率
        self.step_size = 0.1              # 步长
        
        # 获取函数信息
        self.func_info = self.cec2017.get_function_info(func_no)
        
        print(f"初始化模拟退火算法优化 {self.func_info['name']} (f{func_no})")
        print(f"参数配置: 并行点数={self.population_size}, 迭代次数={self.max_iterations}, 维度={self.dimension}")
    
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
        
        if show_progress:
            print(f"\n=== 第{run_id}次独立运行 (模拟退火) ===")
            print(f"随机种子: {seed}")
        
        # 创建输出文件
        generation_data = []
        if save_to_file:
            os.makedirs('results', exist_ok=True)
            filename = f"results/sa_f{self.func_no}_run{run_id}_iterations.csv"
        
        # 初始化多个起始点（并行搜索）
        current_solutions = []
        current_fitness = []
        
        for _ in range(self.population_size):
            solution = np.random.uniform(
                self.lower_bound, self.upper_bound, self.dimension
            )
            fitness = self.cec2017.evaluate_single(solution, self.func_no)
            current_solutions.append(solution)
            current_fitness.append(fitness)
        
        # 全局最优解
        best_idx = np.argmin(current_fitness)
        best_solution = current_solutions[best_idx].copy()
        best_fitness = current_fitness[best_idx]
        
        # 记录历史
        best_fitness_history = [best_fitness]
        
        # 记录第0代数据
        generation_record = {
            'iteration': 0,
            'best_fitness': best_fitness,
            'average_fitness': np.mean(current_fitness),
            'temperature': self.initial_temperature,
            'evaluations': self.cec2017.get_evaluation_count(),
            'best_solution': best_solution.copy()
        }
        generation_data.append(generation_record)
        
        if show_progress:
            print(f"第0代: 最优={best_fitness:.6f}, 平均={np.mean(current_fitness):.6f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
        # 计算冷却参数
        alpha = math.pow(self.final_temperature / self.initial_temperature, 1.0 / self.max_iterations)
        current_temperature = self.initial_temperature
        
        # 主循环
        for iteration in range(self.max_iterations):
            # 更新每个解
            for i in range(self.population_size):
                # 生成邻域解
                new_solution = self._generate_neighbor(current_solutions[i])
                new_fitness = self.cec2017.evaluate_single(new_solution, self.func_no)
                
                # 接受准则
                if self._accept_solution(current_fitness[i], new_fitness, current_temperature):
                    current_solutions[i] = new_solution
                    current_fitness[i] = new_fitness
                    
                    # 更新全局最优
                    if new_fitness < best_fitness:
                        best_solution = new_solution.copy()
                        best_fitness = new_fitness
            
            # 冷却
            current_temperature *= alpha
            
            best_fitness_history.append(best_fitness)
            
            # 记录数据
            generation_record = {
                'iteration': iteration + 1,
                'best_fitness': best_fitness,
                'average_fitness': np.mean(current_fitness),
                'temperature': current_temperature,
                'evaluations': self.cec2017.get_evaluation_count(),
                'best_solution': best_solution.copy()
            }
            generation_data.append(generation_record)
            
            # 显示进度
            if show_progress and (iteration + 1) % progress_interval == 0:
                print(f"第{iteration+1}代: 最优={best_fitness:.6f}, 平均={np.mean(current_fitness):.6f}, 温度={current_temperature:.4f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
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
        print(f"开始{num_runs}次独立实验优化 {self.func_info['name']} (f{self.func_no}) - 模拟退火")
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
        print(f"模拟退火 - f{self.func_no} - {num_runs}次独立运行结果汇总")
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
            'algorithm': 'SimulatedAnnealing',
            'function_number': self.func_no,
            'function_name': self.func_info['name'],
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result
        }
    
    def _generate_neighbor(self, solution: np.ndarray) -> np.ndarray:
        """生成邻域解"""
        # 随机扰动
        perturbation = np.random.normal(0, self.step_size, self.dimension)
        neighbor = solution + perturbation
        
        # 边界处理
        neighbor = np.clip(neighbor, self.lower_bound, self.upper_bound)
        
        return neighbor
    
    def _accept_solution(self, current_fitness: float, new_fitness: float, temperature: float) -> bool:
        """模拟退火接受准则"""
        if new_fitness <= current_fitness:
            return True
        
        if temperature <= 0:
            return False
        
        # 计算接受概率
        delta = new_fitness - current_fitness
        probability = math.exp(-delta / temperature)
        
        return random.random() < probability
    
    def _save_iteration_data(self, iteration_data: List[Dict], filename: str):
        """保存每次迭代数据到CSV文件"""
        import csv
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['iteration', 'best_fitness', 'average_fitness', 'temperature', 'evaluations']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for data in iteration_data:
                writer.writerow({
                    'iteration': data['iteration'],
                    'best_fitness': data['best_fitness'],
                    'average_fitness': data['average_fitness'],
                    'temperature': data['temperature'],
                    'evaluations': data['evaluations']
                })
    
    def _save_experiment_summary(self, results: List[Dict], func_no: int):
        """保存实验总结"""
        import csv
        
        os.makedirs('results', exist_ok=True)
        filename = f"results/sa_f{func_no}_summary.csv"
        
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
        
        print(f"模拟退火实验总结已保存到: {filename}")


def test_simulated_annealing():
    """测试模拟退火算法"""
    print("=== 模拟退火算法测试 ===")
    
    # 测试f1函数，3次运行
    func_no = 1
    sa = SimulatedAnnealing(func_no=func_no)
    summary = sa.run_multiple_experiments(num_runs=3)
    
    print(f"模拟退火测试完成！")
    print(f"最优结果: {summary['statistics']['min']:.6f}")


if __name__ == "__main__":
    test_simulated_annealing()
