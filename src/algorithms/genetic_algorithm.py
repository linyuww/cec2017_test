#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
遗传算法主体模块
实现完整的遗传算法流程
"""

import numpy as np
import random
import time
from typing import List, Dict, Tuple
from ..core.individual_population import Individual, Population
from ..core.genetic_operators import GeneticOperators
from ..core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS

class GeneticAlgorithm:
    """遗传算法主类"""
    
    def __init__(self, func_no: int, config: dict = None):
        """
        初始化遗传算法
        
        Args:
            func_no: CEC2017函数编号
            config: 配置参数
        """
        self.func_no = func_no
        self.config = config or GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        self.operators = GeneticOperators(config)
        
        # 算法参数
        self.population_size = self.config['population_size']
        self.dimension = self.config['dimension']
        self.max_generations = self.config['max_generations']
        self.crossover_rate = self.config['crossover_rate']
        self.mutation_rate = self.config['mutation_rate']
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # 运行记录
        self.current_population = None
        self.best_individual_history = []
        self.fitness_history = []
        self.convergence_curve = []
        
        # 统计信息
        self.total_evaluations = 0
        self.start_time = 0
        self.end_time = 0
    
    def initialize_population(self) -> Population:
        """
        初始化种群
        
        Returns:
            初始化的种群
        """
        population = Population(
            size=self.population_size,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound
        )
        
        return population
    
    def evaluate_population(self, population: Population):
        """
        评估种群适应度
        
        Args:
            population: 待评估的种群
        """
        # 找出未评估的个体
        unevaluated_individuals = [ind for ind in population.individuals if not ind.evaluated]
        
        if not unevaluated_individuals:
            return
        
        # 准备批量评估的数据
        genes_matrix = np.array([ind.genes for ind in unevaluated_individuals])
        
        # 批量评估
        fitness_values = self.cec2017.evaluate_batch(genes_matrix, self.func_no)
        
        # 将适应度值赋给个体
        for i, individual in enumerate(unevaluated_individuals):
            individual.fitness = fitness_values[i]
            individual.evaluated = True
        
        # 更新种群统计
        population.update_statistics()
    
    def create_next_generation(self, population: Population) -> Population:
        """
        创建下一代种群
        
        Args:
            population: 当前种群
            
        Returns:
            新一代种群
        """
        new_population = Population(
            size=self.population_size,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound
        )
        new_population.individuals = []  # 清空默认个体
        
        # 精英保留策略：保留最优个体
        best_individual = population.get_best_individual()
        if best_individual:
            new_population.individuals.append(best_individual.copy())
        
        # 生成剩余个体
        while len(new_population.individuals) < self.population_size:
            # 选择父代
            parent1 = self.operators.selection(population, method='tournament')
            parent2 = self.operators.selection(population, method='tournament')
            
            # 交叉操作
            if random.random() < self.crossover_rate:
                child1, child2 = self.operators.crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # 变异操作
            if random.random() < self.mutation_rate:
                child1 = self.operators.mutation(child1)
            if random.random() < self.mutation_rate:
                child2 = self.operators.mutation(child2)
            
            # 添加到新种群
            if len(new_population.individuals) < self.population_size:
                new_population.individuals.append(child1)
            if len(new_population.individuals) < self.population_size:
                new_population.individuals.append(child2)
        
        # 确保种群大小正确
        new_population.individuals = new_population.individuals[:self.population_size]
        
        return new_population
    
    def run_single(self, random_seed: int = None, verbose: bool = True) -> Dict:
        """
        运行单次遗传算法
        
        Args:
            random_seed: 随机种子
            verbose: 是否显示详细信息
            
        Returns:
            运行结果字典
        """
        # 设置随机种子
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
        
        # 重置统计信息
        self.cec2017.reset_evaluation_count()
        self.convergence_curve = []
        self.best_individual_history = []
        
        # 记录开始时间
        self.start_time = time.time()
        
        if verbose:
            func_info = self.cec2017.get_function_info(self.func_no)
            print(f"开始优化 {func_info['name']} (f{self.func_no})")
            print(f"目标最优值: {func_info['optimal_value']}")
        
        # 初始化种群
        population = self.initialize_population()
        self.evaluate_population(population)
        
        # 记录初始状态
        best_individual = population.get_best_individual()
        self.convergence_curve.append(best_individual.fitness)
        self.best_individual_history.append(best_individual.copy())
        
        if verbose:
            stats = population.get_fitness_statistics()
            print(f"第0代: 最优={stats['best']:.6f}, 平均={stats['average']:.6f}")
        
        # 进化循环
        for generation in range(self.max_generations):
            population.generation = generation + 1
            
            # 创建新一代
            population = self.create_next_generation(population)
            
            # 评估新一代
            self.evaluate_population(population)
            
            # 记录历史
            best_individual = population.get_best_individual()
            self.convergence_curve.append(best_individual.fitness)
            self.best_individual_history.append(best_individual.copy())
            
            # 显示进度
            if verbose and (generation + 1) % 100 == 0:
                stats = population.get_fitness_statistics()
                print(f"第{generation+1}代: 最优={stats['best']:.6f}, 平均={stats['average']:.6f}")
        
        # 记录结束时间
        self.end_time = time.time()
        self.current_population = population
        
        # 获取最终结果
        final_best = population.get_best_individual()
        final_stats = population.get_fitness_statistics()
        
        if verbose:
            print(f"优化完成! 最优适应度: {final_best.fitness:.6f}")
            print(f"运行时间: {self.end_time - self.start_time:.2f}秒")
            print(f"函数评估次数: {self.cec2017.get_evaluation_count()}")
        
        # 返回结果
        result = {
            'best_fitness': final_best.fitness,
            'best_solution': final_best.genes.copy(),
            'convergence_curve': self.convergence_curve.copy(),
            'final_statistics': final_stats,
            'evaluations': self.cec2017.get_evaluation_count(),
            'runtime': self.end_time - self.start_time,
            'function_number': self.func_no,
            'random_seed': random_seed
        }
        
        return result
    
    def run_multiple(self, num_runs: int = None, verbose: bool = True) -> Dict:
        """
        运行多次独立实验
        
        Args:
            num_runs: 运行次数
            verbose: 是否显示详细信息
            
        Returns:
            多次运行结果汇总
        """
        if num_runs is None:
            num_runs = self.config.get('independent_runs', 20)
        
        if verbose:
            func_info = self.cec2017.get_function_info(self.func_no)
            print(f"\n=== 开始{num_runs}次独立实验 ===")
            print(f"测试函数: {func_info['name']} (f{self.func_no})")
            print(f"目标最优值: {func_info['optimal_value']}")
        
        all_results = []
        
        for run in range(num_runs):
            if verbose:
                print(f"\n--- 第{run+1}次运行 ---")
            
            # 使用不同的随机种子
            seed = self.config.get('random_seed_base', 42) + run
            
            # 运行单次实验
            result = self.run_single(random_seed=seed, verbose=verbose)
            all_results.append(result)
        
        # 统计分析
        best_fitness_values = [r['best_fitness'] for r in all_results]
        runtimes = [r['runtime'] for r in all_results]
        evaluations = [r['evaluations'] for r in all_results]
        
        # 找出最优结果
        best_run_idx = np.argmin(best_fitness_values)
        best_result = all_results[best_run_idx]
        
        # 计算统计指标
        statistics = {
            'mean': np.mean(best_fitness_values),
            'std': np.std(best_fitness_values),
            'min': np.min(best_fitness_values),
            'max': np.max(best_fitness_values),
            'median': np.median(best_fitness_values),
            'best_run_index': best_run_idx,
            'mean_runtime': np.mean(runtimes),
            'mean_evaluations': np.mean(evaluations)
        }
        
        if verbose:
            print(f"\n=== {num_runs}次实验结果汇总 ===")
            print(f"最优适应度: {statistics['min']:.6f}")
            print(f"平均适应度: {statistics['mean']:.6f} ± {statistics['std']:.6f}")
            print(f"最差适应度: {statistics['max']:.6f}")
            print(f"中位数适应度: {statistics['median']:.6f}")
            print(f"平均运行时间: {statistics['mean_runtime']:.2f}秒")
            print(f"平均评估次数: {statistics['mean_evaluations']:.0f}")
        
        # 返回汇总结果
        summary = {
            'function_number': self.func_no,
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result,
            'best_fitness_values': best_fitness_values
        }
        
        return summary


def test_genetic_algorithm():
    """测试遗传算法"""
    print("=== 遗传算法测试 ===")
    
    # 测试单次运行
    print("\n1. 测试单次运行 (f1函数):")
    ga = GeneticAlgorithm(func_no=1)
    
    # 修改参数以加快测试
    test_config = GA_CONFIG.copy()
    test_config['max_generations'] = 50
    test_config['population_size'] = 20
    
    ga.config = test_config
    ga.max_generations = test_config['max_generations']
    ga.population_size = test_config['population_size']
    
    result = ga.run_single(random_seed=42, verbose=True)
    print(f"测试结果: {result['best_fitness']:.6f}")
    
    # 测试多次运行
    print("\n2. 测试多次运行 (3次):")
    summary = ga.run_multiple(num_runs=3, verbose=True)
    print(f"多次运行完成，平均适应度: {summary['statistics']['mean']:.6f}")


if __name__ == "__main__":
    test_genetic_algorithm()