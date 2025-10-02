#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
禁忌搜索算法实现
Tabu Search Algorithm Implementation
"""

import os
import time
import random
import numpy as np
from typing import List, Dict, Tuple
from src.core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS


class TabuSearch:
    """禁忌搜索算法类"""
    
    def __init__(self, func_no: int):
        """
        初始化禁忌搜索算法
        
        Args:
            func_no: CEC2017函数编号
        """
        self.func_no = func_no
        self.config = GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        
        # 算法参数（与GA保持一致）
        self.population_size = 50  # 候选解数量
        self.dimension = 10
        self.max_iterations = 1000
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # 禁忌搜索特有参数
        self.tabu_list_size = 20  # 禁忌表大小
        self.neighborhood_size = 10  # 邻域大小
        self.step_size = 0.1  # 步长
        
        # 获取函数信息
        self.func_info = self.cec2017.get_function_info(func_no)
        
        print(f"初始化禁忌搜索算法优化 {self.func_info['name']} (f{func_no})")
        print(f"参数配置: 候选解数量={self.population_size}, 迭代次数={self.max_iterations}, 维度={self.dimension}")
    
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
            print(f"\n=== 第{run_id}次独立运行 (禁忌搜索) ===")
            print(f"随机种子: {seed}")
        
        # 创建输出文件
        generation_data = []
        if save_to_file:
            os.makedirs('results', exist_ok=True)
            filename = f"results/tabu_f{self.func_no}_run{run_id}_iterations.csv"
        
        # 初始化当前解
        current_solution = np.random.uniform(
            self.lower_bound, self.upper_bound, self.dimension
        )
        current_fitness = self.cec2017.evaluate_single(current_solution, self.func_no)
        
        # 最优解
        best_solution = current_solution.copy()
        best_fitness = current_fitness
        
        # 禁忌表（存储解的哈希值）
        tabu_list = []
        
        # 记录历史
        best_fitness_history = [best_fitness]
        
        # 记录第0代数据
        generation_record = {
            'iteration': 0,
            'best_fitness': best_fitness,
            'current_fitness': current_fitness,
            'evaluations': self.cec2017.get_evaluation_count(),
            'best_solution': best_solution.copy()
        }
        generation_data.append(generation_record)
        
        if show_progress:
            print(f"第0代: 最优={best_fitness:.6f}, 当前={current_fitness:.6f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
        # 主循环
        for iteration in range(self.max_iterations):
            # 生成邻域解
            neighbors = self._generate_neighbors(current_solution)
            
            # 评估邻域解
            neighbor_fitness = []
            for neighbor in neighbors:
                fitness = self.cec2017.evaluate_single(neighbor, self.func_no)
                neighbor_fitness.append(fitness)
            
            # 选择最佳邻域解（非禁忌或满足aspirition准则）
            best_neighbor_idx = -1
            best_neighbor_fitness = float('inf')
            
            for i, (neighbor, fitness) in enumerate(zip(neighbors, neighbor_fitness)):
                neighbor_hash = self._solution_hash(neighbor)
                
                # 检查是否在禁忌表中
                is_tabu = neighbor_hash in tabu_list
                
                # 选择条件：非禁忌解或满足aspirition准则（比历史最优更好）
                if not is_tabu or fitness < best_fitness:
                    if fitness < best_neighbor_fitness:
                        best_neighbor_idx = i
                        best_neighbor_fitness = fitness
            
            # 更新当前解
            if best_neighbor_idx != -1:
                current_solution = neighbors[best_neighbor_idx].copy()
                current_fitness = neighbor_fitness[best_neighbor_idx]
                
                # 更新禁忌表
                solution_hash = self._solution_hash(current_solution)
                tabu_list.append(solution_hash)
                if len(tabu_list) > self.tabu_list_size:
                    tabu_list.pop(0)
                
                # 更新最优解
                if current_fitness < best_fitness:
                    best_solution = current_solution.copy()
                    best_fitness = current_fitness
            
            best_fitness_history.append(best_fitness)
            
            # 记录数据
            generation_record = {
                'iteration': iteration + 1,
                'best_fitness': best_fitness,
                'current_fitness': current_fitness,
                'evaluations': self.cec2017.get_evaluation_count(),
                'best_solution': best_solution.copy()
            }
            generation_data.append(generation_record)
            
            # 显示进度
            if show_progress and (iteration + 1) % progress_interval == 0:
                print(f"第{iteration+1}代: 最优={best_fitness:.6f}, 当前={current_fitness:.6f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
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
        print(f"开始{num_runs}次独立实验优化 {self.func_info['name']} (f{self.func_no}) - 禁忌搜索")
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
        print(f"禁忌搜索 - f{self.func_no} - {num_runs}次独立运行结果汇总")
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
            'algorithm': 'TabuSearch',
            'function_number': self.func_no,
            'function_name': self.func_info['name'],
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result
        }
    
    def _generate_neighbors(self, solution: np.ndarray) -> List[np.ndarray]:
        """生成邻域解"""
        neighbors = []
        
        for _ in range(self.neighborhood_size):
            # 随机扰动
            perturbation = np.random.normal(0, self.step_size, self.dimension)
            neighbor = solution + perturbation
            
            # 边界处理
            neighbor = np.clip(neighbor, self.lower_bound, self.upper_bound)
            neighbors.append(neighbor)
        
        return neighbors
    
    def _solution_hash(self, solution: np.ndarray) -> str:
        """计算解的哈希值用于禁忌表"""
        # 将解离散化后计算哈希
        discretized = np.round(solution, 3)
        return str(discretized.tolist())
    
    def _save_iteration_data(self, iteration_data: List[Dict], filename: str):
        """保存每次迭代数据到CSV文件"""
        import csv
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['iteration', 'best_fitness', 'current_fitness', 'evaluations']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for data in iteration_data:
                writer.writerow({
                    'iteration': data['iteration'],
                    'best_fitness': data['best_fitness'],
                    'current_fitness': data['current_fitness'],
                    'evaluations': data['evaluations']
                })
    
    def _save_experiment_summary(self, results: List[Dict], func_no: int):
        """保存实验总结"""
        import csv
        
        os.makedirs('results', exist_ok=True)
        filename = f"results/tabu_f{func_no}_summary.csv"
        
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
        
        print(f"禁忌搜索实验总结已保存到: {filename}")


def test_tabu_search():
    """测试禁忌搜索算法"""
    print("=== 禁忌搜索算法测试 ===")
    
    # 测试f1函数，3次运行
    func_no = 1
    ts = TabuSearch(func_no=func_no)
    summary = ts.run_multiple_experiments(num_runs=3)
    
    print(f"禁忌搜索测试完成！")
    print(f"最优结果: {summary['statistics']['min']:.6f}")


if __name__ == "__main__":
    test_tabu_search()
