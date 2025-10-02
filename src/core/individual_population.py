#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
个体与种群数据结构模块
定义Individual和Population类
"""

import numpy as np
from typing import List, Optional
import copy

class Individual:
    """遗传算法个体类"""
    
    def __init__(self, dimension: int, lower_bound: float = -100.0, upper_bound: float = 100.0):
        """
        初始化个体
        
        Args:
            dimension: 变量维度
            lower_bound: 变量下界
            upper_bound: 变量上界
        """
        self.dimension = dimension
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
        # 随机初始化基因（变量向量）
        self.genes = np.random.uniform(
            low=lower_bound, 
            high=upper_bound, 
            size=dimension
        )
        
        # 适应度值（目标函数值）
        self.fitness = float('inf')
        
        # 是否已评估
        self.evaluated = False
    
    def copy(self):
        """深拷贝个体"""
        new_individual = Individual(self.dimension, self.lower_bound, self.upper_bound)
        new_individual.genes = self.genes.copy()
        new_individual.fitness = self.fitness
        new_individual.evaluated = self.evaluated
        return new_individual
    
    def bound_check(self):
        """边界检查和修正"""
        # 越界变量修正回搜索空间
        self.genes = np.clip(self.genes, self.lower_bound, self.upper_bound)
        # 修正后需要重新评估
        self.evaluated = False
    
    def __str__(self):
        """字符串表示"""
        return f"Individual(fitness={self.fitness:.6f}, genes={self.genes[:3]}...)"
    
    def __lt__(self, other):
        """比较运算符，用于排序（最小化问题）"""
        return self.fitness < other.fitness


class Population:
    """遗传算法种群类"""
    
    def __init__(self, size: int, dimension: int, lower_bound: float = -100.0, upper_bound: float = 100.0):
        """
        初始化种群
        
        Args:
            size: 种群大小
            dimension: 个体维度
            lower_bound: 变量下界
            upper_bound: 变量上界
        """
        self.size = size
        self.dimension = dimension
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
        # 初始化个体列表
        self.individuals: List[Individual] = []
        for _ in range(size):
            individual = Individual(dimension, lower_bound, upper_bound)
            self.individuals.append(individual)
        
        # 种群统计信息
        self.generation = 0
        self.best_individual: Optional[Individual] = None
        self.worst_individual: Optional[Individual] = None
        self.average_fitness = float('inf')
    
    def add_individual(self, individual: Individual):
        """添加个体到种群"""
        if len(self.individuals) < self.size:
            self.individuals.append(individual)
    
    def replace_individual(self, index: int, individual: Individual):
        """替换指定位置的个体"""
        if 0 <= index < len(self.individuals):
            self.individuals[index] = individual
    
    def get_best_individual(self) -> Individual:
        """获取最优个体"""
        if not self.individuals:
            return None
        
        best = min(self.individuals, key=lambda x: x.fitness if x.evaluated else float('inf'))
        return best
    
    def get_worst_individual(self) -> Individual:
        """获取最差个体"""
        if not self.individuals:
            return None
        
        worst = max(self.individuals, key=lambda x: x.fitness if x.evaluated else float('-inf'))
        return worst
    
    def update_statistics(self):
        """更新种群统计信息"""
        evaluated_individuals = [ind for ind in self.individuals if ind.evaluated]
        
        if not evaluated_individuals:
            return
        
        # 更新最优和最差个体
        self.best_individual = min(evaluated_individuals, key=lambda x: x.fitness)
        self.worst_individual = max(evaluated_individuals, key=lambda x: x.fitness)
        
        # 计算平均适应度
        fitness_values = [ind.fitness for ind in evaluated_individuals]
        self.average_fitness = np.mean(fitness_values)
    
    def get_fitness_statistics(self):
        """获取适应度统计信息"""
        evaluated_individuals = [ind for ind in self.individuals if ind.evaluated]
        
        if not evaluated_individuals:
            return {
                'best': float('inf'),
                'worst': float('inf'),
                'average': float('inf'),
                'std': 0.0
            }
        
        fitness_values = [ind.fitness for ind in evaluated_individuals]
        
        return {
            'best': np.min(fitness_values),
            'worst': np.max(fitness_values),
            'average': np.mean(fitness_values),
            'std': np.std(fitness_values)
        }
    
    def sort_by_fitness(self):
        """按适应度排序种群（升序，最优在前）"""
        self.individuals.sort(key=lambda x: x.fitness if x.evaluated else float('inf'))
    
    def get_genes_matrix(self) -> np.ndarray:
        """获取所有个体的基因矩阵"""
        genes_matrix = np.array([ind.genes for ind in self.individuals])
        return genes_matrix
    
    def set_fitness_values(self, fitness_values: List[float]):
        """批量设置适应度值"""
        for i, fitness in enumerate(fitness_values):
            if i < len(self.individuals):
                self.individuals[i].fitness = fitness
                self.individuals[i].evaluated = True
    
    def __len__(self):
        """种群大小"""
        return len(self.individuals)
    
    def __iter__(self):
        """迭代器"""
        return iter(self.individuals)
    
    def __getitem__(self, index):
        """索引访问"""
        return self.individuals[index]
    
    def __str__(self):
        """字符串表示"""
        stats = self.get_fitness_statistics()
        return (f"Population(size={len(self.individuals)}, generation={self.generation}, "
                f"best={stats['best']:.6f}, avg={stats['average']:.6f})")


if __name__ == "__main__":
    # 测试代码
    print("=== Individual和Population类测试 ===")
    
    # 测试个体类
    print("\n1. 测试Individual类:")
    ind = Individual(dimension=5)
    print(f"初始个体: {ind}")
    print(f"基因: {ind.genes}")
    
    # 测试边界检查
    ind.genes[0] = 150  # 超出上界
    ind.genes[1] = -150  # 超出下界
    print(f"越界前: {ind.genes[:2]}")
    ind.bound_check()
    print(f"越界后: {ind.genes[:2]}")
    
    # 测试种群类
    print("\n2. 测试Population类:")
    pop = Population(size=10, dimension=5)
    print(f"初始种群: {pop}")
    
    # 模拟适应度评估
    fitness_values = np.random.uniform(100, 1000, size=10)
    pop.set_fitness_values(fitness_values.tolist())
    pop.update_statistics()
    print(f"评估后种群: {pop}")
    
    best = pop.get_best_individual()
    print(f"最优个体: {best}")
    
    stats = pop.get_fitness_statistics()
    print(f"种群统计: {stats}")