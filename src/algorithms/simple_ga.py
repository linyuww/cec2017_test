#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
简化的遗传算法实现
专注于核心算法功能，显示每一代结果
"""

import numpy as np
import random
import time
import os
import csv
from typing import List, Dict, Tuple
from ..core.individual_population import Individual, Population
from ..core.genetic_operators import GeneticOperators
from ..core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS

class SimpleGeneticAlgorithm:
    """简化的遗传算法类"""
    
    def __init__(self, func_no: int):
        """
        初始化遗传算法
        
        Args:
            func_no: CEC2017函数编号
        """
        self.func_no = func_no
        self.config = GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        self.operators = GeneticOperators()
        
        # 算法参数（固定）
        self.population_size = 50
        self.dimension = 10
        self.max_generations = 1000
        self.crossover_rate = self.config['crossover_rate']
        self.mutation_rate = self.config['mutation_rate']
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # 获取函数信息
        self.func_info = self.cec2017.get_function_info(func_no)
        
        print(f"初始化遗传算法优化 {self.func_info['name']} (f{func_no})")
        print(f"参数配置: 种群大小={self.population_size}, 迭代次数={self.max_generations}, 维度={self.dimension}")
    
    def run_single_experiment(self, run_id: int, show_progress: bool = True, save_to_file: bool = True, progress_interval: int = 100) -> Dict:
        """
        运行单次实验
        
        Args:
            run_id: 运行编号
            show_progress: 是否显示进度
            save_to_file: 是否保存到文件
            progress_interval: 进度显示间隔（代数）
            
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
            print(f"\n=== 第{run_id}次独立运行 ===")
            print(f"随机种子: {seed}")
        
        # 创建输出文件
        generation_data = []  # 存储每一代的数据
        if save_to_file:
            os.makedirs('results', exist_ok=True)
            filename = f"results/f{self.func_no}_run{run_id}_generations.csv"
        
        # 初始化种群
        population = Population(
            size=self.population_size,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound
        )
        
        # 评估初始种群
        self._evaluate_population(population)
        
        # 记录初始状态
        best_fitness_history = []
        initial_best = population.get_best_individual()
        best_fitness_history.append(initial_best.fitness)
        
        # 记录第0代数据
        stats = population.get_fitness_statistics()
        evaluations = self.cec2017.get_evaluation_count()
        
        generation_record = {
            'generation': 0,
            'best_fitness': stats['best'],
            'average_fitness': stats['average'],
            'worst_fitness': stats['worst'],
            'std_fitness': stats['std'],
            'evaluations': evaluations,
            'best_solution': initial_best.genes.copy()
        }
        generation_data.append(generation_record)
        
        if show_progress:
            print(f"第0代: 最优={stats['best']:.6f}, 平均={stats['average']:.6f}, 最差={stats['worst']:.6f}, 标准差={stats['std']:.6f}, 评估次数={evaluations}")
        
        # 进化循环
        for generation in range(self.max_generations):
            # 创建新一代
            new_population = self._create_next_generation(population)
            
            # 评估新一代
            self._evaluate_population(new_population)
            
            # 更新种群
            population = new_population
            population.generation = generation + 1
            
            # 记录最优适应度
            best_individual = population.get_best_individual()
            best_fitness_history.append(best_individual.fitness)
            
            # 获取统计数据
            stats = population.get_fitness_statistics()
            evaluations = self.cec2017.get_evaluation_count()
            
            # 记录这一代的数据
            generation_record = {
                'generation': generation + 1,
                'best_fitness': stats['best'],
                'average_fitness': stats['average'],
                'worst_fitness': stats['worst'],
                'std_fitness': stats['std'],
                'evaluations': evaluations,
                'best_solution': best_individual.genes.copy()
            }
            generation_data.append(generation_record)
            
            # 每progress_interval代显示一次进度
            if show_progress and ((generation + 1) % progress_interval == 0 or generation + 1 == self.max_generations):
                print(f"第{generation+1}代: 最优={stats['best']:.6f}, 平均={stats['average']:.6f}, 最差={stats['worst']:.6f}, 标准差={stats['std']:.6f}, 评估次数={evaluations}")
        
        # 保存每一代数据到文件
        if save_to_file:
            self._save_generation_data(generation_data, filename)
            if show_progress:
                print(f"每代数据已保存到: {filename}")
        
        # 获取最终结果
        final_best = population.get_best_individual()
        total_evaluations = self.cec2017.get_evaluation_count()
        
        if show_progress:
            print(f"运行{run_id}完成: 最优适应度={final_best.fitness:.6f}, 总评估次数={total_evaluations}")
        
        return {
            'run_id': run_id,
            'best_fitness': final_best.fitness,
            'best_solution': final_best.genes.copy(),
            'convergence_curve': best_fitness_history,
            'generation_data': generation_data,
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
        print(f"开始{num_runs}次独立实验优化 {self.func_info['name']} (f{self.func_no})")
        print(f"目标最优值: {self.func_info['optimal_value']}")
        print(f"{'='*60}")
        
        all_results = []
        start_time = time.time()
        
        for run in range(1, num_runs + 1):
            result = self.run_single_experiment(run, show_progress=True, save_to_file=True)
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
        print(f"f{self.func_no} - {num_runs}次独立运行结果汇总")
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
        
        # 打印每次运行的结果
        print(f"\n各次运行详细结果:")
        print(f"{'运行次数':<8} {'最优适应度':<15} {'评估次数':<10} {'与目标差值':<15}")
        print(f"{'-'*60}")
        target = self.func_info['optimal_value']
        for i, result in enumerate(all_results):
            diff = result['best_fitness'] - target
            print(f"{i+1:<8} {result['best_fitness']:<15.6f} {result['total_evaluations']:<10} {diff:<15.6f}")
        
        # 保存实验总结
        self._save_experiment_summary(all_results, self.func_no)
        
        return {
            'function_number': self.func_no,
            'function_name': self.func_info['name'],
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result
        }
    
    def _evaluate_population(self, population: Population):
        """评估种群适应度"""
        unevaluated_individuals = [ind for ind in population.individuals if not ind.evaluated]
        
        if not unevaluated_individuals:
            return
        
        # 批量评估
        genes_matrix = np.array([ind.genes for ind in unevaluated_individuals])
        fitness_values = self.cec2017.evaluate_batch(genes_matrix, self.func_no)
        
        # 赋值
        for i, individual in enumerate(unevaluated_individuals):
            individual.fitness = fitness_values[i]
            individual.evaluated = True
        
        population.update_statistics()
    
    def _create_next_generation(self, population: Population) -> Population:
        """创建下一代种群"""
        new_population = Population(
            size=self.population_size,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound
        )
        new_population.individuals = []
        
        # 精英保留
        best_individual = population.get_best_individual()
        if best_individual:
            new_population.individuals.append(best_individual.copy())
        
        # 生成剩余个体
        while len(new_population.individuals) < self.population_size:
            # 选择
            parent1 = self.operators.selection(population, method='tournament')
            parent2 = self.operators.selection(population, method='tournament')
            
            # 交叉
            if random.random() < self.crossover_rate:
                child1, child2 = self.operators.crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # 变异
            if random.random() < self.mutation_rate:
                child1 = self.operators.mutation(child1)
            if random.random() < self.mutation_rate:
                child2 = self.operators.mutation(child2)
            
            # 添加到新种群
            if len(new_population.individuals) < self.population_size:
                new_population.individuals.append(child1)
            if len(new_population.individuals) < self.population_size:
                new_population.individuals.append(child2)
        
        # 确保种群大小
        new_population.individuals = new_population.individuals[:self.population_size]
        
        return new_population
    
    def _save_generation_data(self, generation_data: List[Dict], filename: str):
        """
        保存每一代数据到CSV文件
        
        Args:
            generation_data: 每一代的数据列表
            filename: 输出文件名
        """
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['generation', 'best_fitness', 'average_fitness', 'worst_fitness', 'std_fitness', 'evaluations']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # 写入表头
            writer.writeheader()
            
            # 写入数据（不包含best_solution，因为维度太高）
            for record in generation_data:
                row_data = {key: record[key] for key in fieldnames}
                writer.writerow(row_data)
    
    def _save_experiment_summary(self, results: List[Dict], func_no: int):
        """
        保存实验总结到CSV文件
        
        Args:
            results: 所有运行的结果
            func_no: 函数编号
        """
        os.makedirs('results', exist_ok=True)
        filename = f"results/f{func_no}_summary.csv"
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['run_id', 'best_fitness', 'total_evaluations', 'random_seed']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # 写入表头
            writer.writeheader()
            
            # 写入每次运行的结果
            for result in results:
                writer.writerow({
                    'run_id': result['run_id'],
                    'best_fitness': result['best_fitness'],
                    'total_evaluations': result['total_evaluations'],
                    'random_seed': result['random_seed']
                })
        
        print(f"实验总结已保存到: {filename}")
        
        # 计算并保存统计信息
        fitness_values = [result['best_fitness'] for result in results]
        stats_filename = f"results/f{func_no}_statistics.txt"
        
        with open(stats_filename, 'w', encoding='utf-8') as f:
            f.write(f"CEC2017 函数 f{func_no} 遗传算法优化结果统计\n")
            f.write("="*50 + "\n\n")
            f.write(f"独立运行次数: {len(results)}\n")
            f.write(f"最优适应度: {min(fitness_values):.6f}\n")
            f.write(f"最差适应度: {max(fitness_values):.6f}\n")
            f.write(f"平均适应度: {np.mean(fitness_values):.6f}\n")
            f.write(f"标准差: {np.std(fitness_values):.6f}\n")
            f.write(f"中位数: {np.median(fitness_values):.6f}\n\n")
            
            f.write("各次运行结果:\n")
            for i, result in enumerate(results, 1):
                f.write(f"运行{i}: {result['best_fitness']:.6f}\n")
        
        print(f"统计信息已保存到: {stats_filename}")


def test_simple_ga():
    """测试简化遗传算法"""
    print("=== 简化遗传算法测试 ===")
    print("注意: 进度每100代显示一次")
    
    # 测试多个函数，每个函数3次运行
    test_functions = [1, 4]  # 测试f1和f4函数
    
    for func_no in test_functions:
        print(f"\n{'='*80}")
        print(f"开始测试 CEC2017 函数 f{func_no}")
        print(f"{'='*80}")
        
        ga = SimpleGeneticAlgorithm(func_no=func_no)
        summary = ga.run_multiple_experiments(num_runs=3)
        
        print(f"f{func_no} 测试完成！")
        print(f"文件保存位置:")
        print(f"  - 每代数据: results/f{func_no}_run*_generations.csv")
        print(f"  - 实验总结: results/f{func_no}_summary.csv")
        print(f"  - 统计信息: results/f{func_no}_statistics.txt")
    
    print(f"\n{'='*80}")
    print("所有测试完成！")
    print("结果文件已保存到 results/ 目录")
    print(f"{'='*80}")

if __name__ == "__main__":
    test_simple_ga()