#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
粒子群优化算法实现
Particle Swarm Optimization Algorithm Implementation
"""

import os
import time
import random
import numpy as np
from typing import List, Dict, Tuple
from src.core.cec2017_interface import CEC2017Interface
from ..core.config import GA_CONFIG, TEST_FUNCTIONS


class Particle:
    """粒子类"""
    
    def __init__(self, dimension: int, lower_bound: float, upper_bound: float):
        """
        初始化粒子
        
        Args:
            dimension: 维度
            lower_bound: 下界
            upper_bound: 上界
        """
        self.dimension = dimension
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
        # 随机初始化位置和速度
        self.position = np.random.uniform(lower_bound, upper_bound, dimension)
        self.velocity = np.random.uniform(-1, 1, dimension)
        
        # 个体最优
        self.best_position = self.position.copy()
        self.best_fitness = float('inf')
        
        # 当前适应度
        self.fitness = float('inf')
        self.evaluated = False
    
    def update_velocity(self, global_best_position: np.ndarray, w: float, c1: float, c2: float):
        """更新速度"""
        r1 = np.random.random(self.dimension)
        r2 = np.random.random(self.dimension)
        
        # PSO速度更新公式
        self.velocity = (w * self.velocity + 
                        c1 * r1 * (self.best_position - self.position) +
                        c2 * r2 * (global_best_position - self.position))
        
        # 速度限制
        v_max = (self.upper_bound - self.lower_bound) * 0.1
        self.velocity = np.clip(self.velocity, -v_max, v_max)
    
    def update_position(self):
        """更新位置"""
        self.position += self.velocity
        
        # 边界处理
        self.position = np.clip(self.position, self.lower_bound, self.upper_bound)
        
        # 重置评估标志
        self.evaluated = False
    
    def update_best(self):
        """更新个体最优"""
        if self.fitness < self.best_fitness:
            self.best_fitness = self.fitness
            self.best_position = self.position.copy()


class ParticleSwarmOptimization:
    """粒子群优化算法类"""
    
    def __init__(self, func_no: int):
        """
        初始化粒子群优化算法
        
        Args:
            func_no: CEC2017函数编号
        """
        self.func_no = func_no
        self.config = GA_CONFIG
        
        # 初始化组件
        self.cec2017 = CEC2017Interface()
        
        # 算法参数（与GA保持一致）
        self.swarm_size = 50  # 粒子群大小
        self.dimension = 10
        self.max_iterations = 1000
        self.lower_bound = self.config['lower_bound']
        self.upper_bound = self.config['upper_bound']
        
        # PSO特有参数
        self.w_max = 0.9    # 最大惯性权重
        self.w_min = 0.4    # 最小惯性权重
        self.c1 = 2.0       # 认知参数
        self.c2 = 2.0       # 社会参数
        
        # 获取函数信息
        self.func_info = self.cec2017.get_function_info(func_no)
        
        print(f"初始化粒子群优化算法优化 {self.func_info['name']} (f{func_no})")
        print(f"参数配置: 粒子数量={self.swarm_size}, 迭代次数={self.max_iterations}, 维度={self.dimension}")
    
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
            print(f"\n=== 第{run_id}次独立运行 (粒子群优化) ===")
            print(f"随机种子: {seed}")
        
        # 创建输出文件
        generation_data = []
        if save_to_file:
            os.makedirs('results', exist_ok=True)
            filename = f"results/pso_f{self.func_no}_run{run_id}_iterations.csv"
        
        # 初始化粒子群
        swarm = []
        for _ in range(self.swarm_size):
            particle = Particle(self.dimension, self.lower_bound, self.upper_bound)
            swarm.append(particle)
        
        # 评估初始粒子群
        self._evaluate_swarm(swarm)
        
        # 初始化全局最优
        global_best_particle = min(swarm, key=lambda p: p.fitness)
        global_best_position = global_best_particle.position.copy()
        global_best_fitness = global_best_particle.fitness
        
        # 记录历史
        best_fitness_history = [global_best_fitness]
        
        # 记录第0代数据
        fitness_values = [p.fitness for p in swarm]
        generation_record = {
            'iteration': 0,
            'best_fitness': global_best_fitness,
            'average_fitness': np.mean(fitness_values),
            'worst_fitness': np.max(fitness_values),
            'std_fitness': np.std(fitness_values),
            'evaluations': self.cec2017.get_evaluation_count(),
            'best_solution': global_best_position.copy()
        }
        generation_data.append(generation_record)
        
        if show_progress:
            print(f"第0代: 最优={global_best_fitness:.6f}, 平均={np.mean(fitness_values):.6f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
        # 主循环
        for iteration in range(self.max_iterations):
            # 计算当前惯性权重
            w = self.w_max - (self.w_max - self.w_min) * iteration / self.max_iterations
            
            # 更新每个粒子
            for particle in swarm:
                # 更新速度和位置
                particle.update_velocity(global_best_position, w, self.c1, self.c2)
                particle.update_position()
            
            # 评估粒子群
            self._evaluate_swarm(swarm)
            
            # 更新个体最优和全局最优
            for particle in swarm:
                particle.update_best()
                
                if particle.best_fitness < global_best_fitness:
                    global_best_fitness = particle.best_fitness
                    global_best_position = particle.best_position.copy()
            
            best_fitness_history.append(global_best_fitness)
            
            # 记录数据
            fitness_values = [p.fitness for p in swarm]
            generation_record = {
                'iteration': iteration + 1,
                'best_fitness': global_best_fitness,
                'average_fitness': np.mean(fitness_values),
                'worst_fitness': np.max(fitness_values),
                'std_fitness': np.std(fitness_values),
                'evaluations': self.cec2017.get_evaluation_count(),
                'best_solution': global_best_position.copy()
            }
            generation_data.append(generation_record)
            
            # 显示进度
            if show_progress and (iteration + 1) % progress_interval == 0:
                print(f"第{iteration+1}代: 最优={global_best_fitness:.6f}, 平均={np.mean(fitness_values):.6f}, 惯性权重={w:.3f}, 评估次数={self.cec2017.get_evaluation_count()}")
        
        # 保存数据到文件
        if save_to_file:
            self._save_iteration_data(generation_data, filename)
            print(f"数据已保存到: {filename}")
        
        total_evaluations = self.cec2017.get_evaluation_count()
        
        if show_progress:
            print(f"最终结果: 最优适应度={global_best_fitness:.6f}, 总评估次数={total_evaluations}")
        
        return {
            'run_id': run_id,
            'best_fitness': global_best_fitness,
            'best_solution': global_best_position.copy(),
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
        print(f"开始{num_runs}次独立实验优化 {self.func_info['name']} (f{self.func_no}) - 粒子群优化")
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
        print(f"粒子群优化 - f{self.func_no} - {num_runs}次独立运行结果汇总")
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
            'algorithm': 'ParticleSwarmOptimization',
            'function_number': self.func_no,
            'function_name': self.func_info['name'],
            'num_runs': num_runs,
            'statistics': statistics,
            'all_results': all_results,
            'best_result': best_result
        }
    
    def _evaluate_swarm(self, swarm: List[Particle]):
        """评估粒子群适应度"""
        unevaluated_particles = [p for p in swarm if not p.evaluated]
        
        if not unevaluated_particles:
            return
        
        # 批量评估
        positions_matrix = np.array([p.position for p in unevaluated_particles])
        fitness_values = self.cec2017.evaluate_batch(positions_matrix, self.func_no)
        
        # 赋值
        for i, particle in enumerate(unevaluated_particles):
            particle.fitness = fitness_values[i]
            particle.evaluated = True
    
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
        filename = f"results/pso_f{func_no}_summary.csv"
        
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
        
        print(f"粒子群优化实验总结已保存到: {filename}")


def test_particle_swarm():
    """测试粒子群优化算法"""
    print("=== 粒子群优化算法测试 ===")
    
    # 测试f1函数，3次运行
    func_no = 1
    pso = ParticleSwarmOptimization(func_no=func_no)
    summary = pso.run_multiple_experiments(num_runs=3)
    
    print(f"粒子群优化测试完成！")
    print(f"最优结果: {summary['statistics']['min']:.6f}")


if __name__ == "__main__":
    test_particle_swarm()
