#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
遗传算法核心运算模块
包含选择、交叉、变异等遗传操作
"""

import numpy as np
import random
from typing import List, Tuple
from src.core.individual_population import Individual, Population
from src.core.config import GA_CONFIG, CROSSOVER_CONFIG, MUTATION_CONFIG

class GeneticOperators:
    """遗传算法操作类"""
    
    def __init__(self, config: dict = None):
        """
        初始化遗传操作
        
        Args:
            config: 配置参数字典
        """
        self.config = config or GA_CONFIG
        self.crossover_config = CROSSOVER_CONFIG
        self.mutation_config = MUTATION_CONFIG
    
    def tournament_selection(self, population: Population, tournament_size: int = None) -> Individual:
        """
        锦标赛选择
        
        Args:
            population: 种群
            tournament_size: 锦标赛大小
            
        Returns:
            选中的个体
        """
        if tournament_size is None:
            tournament_size = self.config.get('tournament_size', 3)
        
        # 随机选择参赛个体
        candidates = random.sample(population.individuals, 
                                 min(tournament_size, len(population.individuals)))
        
        # 选择最优个体（适应度最小）
        best = min(candidates, key=lambda x: x.fitness if x.evaluated else float('inf'))
        return best.copy()
    
    def roulette_wheel_selection(self, population: Population) -> Individual:
        """
        轮盘赌选择（用于最大化问题需要转换适应度）
        
        Args:
            population: 种群
            
        Returns:
            选中的个体
        """
        evaluated_individuals = [ind for ind in population.individuals if ind.evaluated]
        
        if not evaluated_individuals:
            return random.choice(population.individuals).copy()
        
        # 转换为适应度（最小化问题转为最大化）
        fitness_values = np.array([ind.fitness for ind in evaluated_individuals])
        
        # 避免负数适应度的问题
        min_fitness = np.min(fitness_values)
        if min_fitness < 0:
            fitness_values = fitness_values - min_fitness + 1
        
        # 转换为选择概率（适应度越小，概率越大）
        max_fitness = np.max(fitness_values)
        selection_probs = (max_fitness - fitness_values + 1)
        selection_probs = selection_probs / np.sum(selection_probs)
        
        # 轮盘赌选择
        selected_idx = np.random.choice(len(evaluated_individuals), p=selection_probs)
        return evaluated_individuals[selected_idx].copy()
    
    def uniform_crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        均匀交叉
        
        Args:
            parent1: 父代1
            parent2: 父代2
            
        Returns:
            子代1, 子代2
        """
        prob = self.crossover_config.get('uniform_prob', 0.5)
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # 对每个基因位进行交叉
        for i in range(len(parent1.genes)):
            if random.random() < prob:
                child1.genes[i] = parent2.genes[i]
                child2.genes[i] = parent1.genes[i]
        
        # 边界检查
        child1.bound_check()
        child2.bound_check()
        
        return child1, child2
    
    def single_point_crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        单点交叉
        
        Args:
            parent1: 父代1
            parent2: 父代2
            
        Returns:
            子代1, 子代2
        """
        # 选择交叉点
        crossover_point = random.randint(1, len(parent1.genes) - 1)
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # 交换交叉点后的基因
        child1.genes[crossover_point:] = parent2.genes[crossover_point:]
        child2.genes[crossover_point:] = parent1.genes[crossover_point:]
        
        # 边界检查
        child1.bound_check()
        child2.bound_check()
        
        return child1, child2
    
    def arithmetic_crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        算术交叉
        
        Args:
            parent1: 父代1
            parent2: 父代2
            
        Returns:
            子代1, 子代2
        """
        alpha = self.crossover_config.get('arithmetic_alpha', 0.5)
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # 算术组合
        child1.genes = alpha * parent1.genes + (1 - alpha) * parent2.genes
        child2.genes = (1 - alpha) * parent1.genes + alpha * parent2.genes
        
        # 边界检查
        child1.bound_check()
        child2.bound_check()
        
        return child1, child2
    
    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        交叉操作（根据配置选择策略）
        
        Args:
            parent1: 父代1
            parent2: 父代2
            
        Returns:
            子代1, 子代2
        """
        strategy = self.crossover_config.get('strategy', 'uniform')
        
        if strategy == 'uniform':
            return self.uniform_crossover(parent1, parent2)
        elif strategy == 'single_point':
            return self.single_point_crossover(parent1, parent2)
        elif strategy == 'arithmetic':
            return self.arithmetic_crossover(parent1, parent2)
        else:
            # 默认使用均匀交叉
            return self.uniform_crossover(parent1, parent2)
    
    def gaussian_mutation(self, individual: Individual) -> Individual:
        """
        高斯变异
        
        Args:
            individual: 待变异个体
            
        Returns:
            变异后个体
        """
        std = self.mutation_config.get('gaussian_std', 0.1)
        
        mutated = individual.copy()
        
        # 对每个基因进行高斯变异
        for i in range(len(mutated.genes)):
            # 计算变异范围（相对于搜索空间）
            range_size = individual.upper_bound - individual.lower_bound
            mutation_std = std * range_size
            
            # 添加高斯噪声
            noise = np.random.normal(0, mutation_std)
            mutated.genes[i] += noise
        
        # 边界检查
        mutated.bound_check()
        
        return mutated
    
    def uniform_mutation(self, individual: Individual) -> Individual:
        """
        均匀变异
        
        Args:
            individual: 待变异个体
            
        Returns:
            变异后个体
        """
        range_ratio = self.mutation_config.get('uniform_range', 0.1)
        
        mutated = individual.copy()
        
        # 对每个基因进行均匀变异
        for i in range(len(mutated.genes)):
            # 计算变异范围
            range_size = individual.upper_bound - individual.lower_bound
            mutation_range = range_ratio * range_size
            
            # 在当前值附近均匀变异
            noise = np.random.uniform(-mutation_range/2, mutation_range/2)
            mutated.genes[i] += noise
        
        # 边界检查
        mutated.bound_check()
        
        return mutated
    
    def mutation(self, individual: Individual) -> Individual:
        """
        变异操作（根据配置选择策略）
        
        Args:
            individual: 待变异个体
            
        Returns:
            变异后个体
        """
        strategy = self.mutation_config.get('strategy', 'gaussian')
        
        if strategy == 'gaussian':
            return self.gaussian_mutation(individual)
        elif strategy == 'uniform':
            return self.uniform_mutation(individual)
        else:
            # 默认使用高斯变异
            return self.gaussian_mutation(individual)
    
    def selection(self, population: Population, method: str = 'tournament') -> Individual:
        """
        选择操作
        
        Args:
            population: 种群
            method: 选择方法 ('tournament' 或 'roulette')
            
        Returns:
            选中的个体
        """
        if method == 'tournament':
            return self.tournament_selection(population)
        elif method == 'roulette':
            return self.roulette_wheel_selection(population)
        else:
            return self.tournament_selection(population)


def test_genetic_operators():
    """测试遗传操作"""
    print("=== 遗传操作测试 ===")
    
    # 创建测试种群
    population = Population(size=10, dimension=5)
    
    # 设置随机适应度
    fitness_values = np.random.uniform(100, 1000, size=10)
    population.set_fitness_values(fitness_values.tolist())
    
    # 创建遗传操作对象
    ga_ops = GeneticOperators()
    
    print("\n1. 测试选择操作:")
    selected1 = ga_ops.tournament_selection(population)
    selected2 = ga_ops.roulette_wheel_selection(population)
    print(f"锦标赛选择: 适应度 = {selected1.fitness:.6f}")
    print(f"轮盘赌选择: 适应度 = {selected2.fitness:.6f}")
    
    print("\n2. 测试交叉操作:")
    parent1 = population.individuals[0]
    parent2 = population.individuals[1]
    print(f"父代1: {parent1.genes[:3]}")
    print(f"父代2: {parent2.genes[:3]}")
    
    child1, child2 = ga_ops.crossover(parent1, parent2)
    print(f"子代1: {child1.genes[:3]}")
    print(f"子代2: {child2.genes[:3]}")
    
    print("\n3. 测试变异操作:")
    original = population.individuals[0].copy()
    mutated = ga_ops.mutation(original)
    print(f"原始: {original.genes[:3]}")
    print(f"变异: {mutated.genes[:3]}")
    print(f"差异: {mutated.genes[:3] - original.genes[:3]}")


if __name__ == "__main__":
    test_genetic_operators()