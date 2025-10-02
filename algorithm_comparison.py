#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
算法比较实验主程序
Algorithm Comparison Experiment Main Program
运行遗传算法、禁忌搜索、模拟退火、粒子群优化、蚁群算法的对比实验
"""

import time
import os
import csv
import numpy as np
from typing import Dict, List
from src.algorithms.simple_ga import SimpleGeneticAlgorithm
from src.algorithms.tabu_search import TabuSearch
from src.algorithms.simulated_annealing import SimulatedAnnealing
from src.algorithms.particle_swarm import ParticleSwarmOptimization
from src.algorithms.ant_colony import AntColonyOptimization
from src.core.config import TEST_FUNCTIONS


class AlgorithmComparison:
    """算法比较实验类"""
    
    def __init__(self):
        """初始化算法比较实验"""
        self.algorithms = {
            'GA': ('遗传算法', SimpleGeneticAlgorithm),
            'TS': ('禁忌搜索', TabuSearch),
            'SA': ('模拟退火', SimulatedAnnealing),
            'PSO': ('粒子群优化', ParticleSwarmOptimization),
            'ACO': ('蚁群优化', AntColonyOptimization)
        }
        
        # 测试参数（保证公平性）
        self.test_functions = [1, 4, 11, 21]  # 根据需求文档
        self.num_runs = 20                     # 每种算法独立运行20次
        self.population_size = 50              # 种群大小50
        self.max_iterations = 1000             # 迭代次数1000
        
        print("🧬 多算法比较实验系统")
        print("=" * 80)
        print("实验配置:")
        print(f"  - 算法: {', '.join([name for name, _ in self.algorithms.values()])}")
        print(f"  - 种群/群体大小: {self.population_size}")
        print(f"  - 迭代次数: {self.max_iterations}")
        print(f"  - 独立运行次数: {self.num_runs}")
        print(f"  - 变量维度: 10")
        print(f"  - 测试函数: f{', f'.join(map(str, self.test_functions))}")
        print("=" * 80)
    
    def run_single_algorithm_experiment(self, algorithm_key: str, func_no: int) -> Dict:
        """
        运行单个算法的实验
        
        Args:
            algorithm_key: 算法标识
            func_no: 函数编号
            
        Returns:
            实验结果
        """
        algorithm_name, algorithm_class = self.algorithms[algorithm_key]
        
        print(f"\n🔬 开始实验: {algorithm_name} 优化 f{func_no}")
        print("-" * 50)
        
        # 创建算法实例
        algorithm = algorithm_class(func_no=func_no)
        
        # 运行实验
        start_time = time.time()
        summary = algorithm.run_multiple_experiments(num_runs=self.num_runs)
        experiment_time = time.time() - start_time
        
        # 添加算法标识和时间信息
        summary['algorithm_key'] = algorithm_key
        summary['algorithm_name'] = algorithm_name
        summary['experiment_time'] = experiment_time
        
        print(f"✅ {algorithm_name} 实验完成，用时 {experiment_time:.2f}秒")
        
        return summary
    
    def run_full_comparison(self) -> Dict:
        """
        运行完整的比较实验
        
        Returns:
            所有实验结果
        """
        print(f"\n🚀 开始完整算法比较实验")
        print(f"总实验数量: {len(self.algorithms)} 算法 × {len(self.test_functions)} 函数 = {len(self.algorithms) * len(self.test_functions)} 项")
        print("=" * 80)
        
        all_results = {}
        total_start_time = time.time()
        
        experiment_count = 0
        total_experiments = len(self.algorithms) * len(self.test_functions)
        
        for func_no in self.test_functions:
            all_results[f'f{func_no}'] = {}
            
            print(f"\n📊 测试函数 f{func_no}")
            print("=" * 50)
            
            for algorithm_key in self.algorithms:
                experiment_count += 1
                print(f"\n进度: [{experiment_count}/{total_experiments}]")
                
                # 运行单个算法实验
                result = self.run_single_algorithm_experiment(algorithm_key, func_no)
                all_results[f'f{func_no}'][algorithm_key] = result
                
                # 简要结果显示
                stats = result['statistics']
                print(f"  📈 {result['algorithm_name']}: 最优={stats['min']:.2e}, 平均={stats['mean']:.2e}, 标准差={stats['std']:.2e}")
        
        total_time = time.time() - total_start_time
        
        print(f"\n🎉 所有实验完成！")
        print(f"总用时: {total_time:.2f}秒 ({total_time/60:.1f}分钟)")
        
        # 保存详细结果
        self._save_detailed_results(all_results)
        
        # 生成比较分析
        self._generate_comparison_analysis(all_results, total_time)
        
        return all_results
    
    def run_single_function_comparison(self, func_no: int) -> Dict:
        """
        运行单个函数的所有算法比较
        
        Args:
            func_no: 函数编号
            
        Returns:
            该函数的所有算法结果
        """
        print(f"\n🎯 单函数比较实验: f{func_no}")
        print("=" * 50)
        
        results = {}
        start_time = time.time()
        
        for algorithm_key in self.algorithms:
            result = self.run_single_algorithm_experiment(algorithm_key, func_no)
            results[algorithm_key] = result
        
        total_time = time.time() - start_time
        
        # 生成该函数的比较表
        self._print_function_comparison(func_no, results, total_time)
        
        return results
    
    def _save_detailed_results(self, all_results: Dict):
        """保存详细实验结果"""
        os.makedirs('results', exist_ok=True)
        
        # 保存汇总表
        summary_filename = 'results/algorithm_comparison_summary.csv'
        
        with open(summary_filename, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = [
                'function', 'algorithm', 'algorithm_name', 
                'best_fitness', 'mean_fitness', 'std_fitness', 
                'worst_fitness', 'median_fitness', 'mean_evaluations', 
                'experiment_time', 'target_value'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for func_key, func_results in all_results.items():
                func_no = int(func_key[1:])  # 提取函数编号
                target_value = TEST_FUNCTIONS.get(func_key, {}).get('optimal_value', func_no * 100)
                
                for alg_key, alg_result in func_results.items():
                    stats = alg_result['statistics']
                    writer.writerow({
                        'function': func_key,
                        'algorithm': alg_key,
                        'algorithm_name': alg_result['algorithm_name'],
                        'best_fitness': stats['min'],
                        'mean_fitness': stats['mean'],
                        'std_fitness': stats['std'],
                        'worst_fitness': stats['max'],
                        'median_fitness': stats['median'],
                        'mean_evaluations': stats['mean_evaluations'],
                        'experiment_time': alg_result['experiment_time'],
                        'target_value': target_value
                    })
        
        print(f"\n📁 详细结果已保存到: {summary_filename}")
    
    def _generate_comparison_analysis(self, all_results: Dict, total_time: float):
        """生成比较分析报告"""
        print(f"\n📊 算法比较分析报告")
        print("=" * 80)
        
        # 按函数显示结果
        for func_key in sorted(all_results.keys()):
            func_no = int(func_key[1:])
            func_info = TEST_FUNCTIONS.get(func_key, {})
            func_name = func_info.get('name', f'f{func_no}')
            target_value = func_info.get('optimal_value', func_no * 100)
            
            print(f"\n📈 {func_key.upper()} - {func_name}")
            print(f"目标值: {target_value}")
            print("-" * 60)
            print(f"{'算法':<12} {'最优值':<15} {'平均值':<15} {'标准差':<12} {'中位数':<15}")
            print("-" * 60)
            
            # 收集该函数所有算法结果
            func_results = []
            for alg_key, alg_result in all_results[func_key].items():
                stats = alg_result['statistics']
                func_results.append((
                    alg_result['algorithm_name'],
                    stats['min'],
                    stats['mean'],
                    stats['std'],
                    stats['median']
                ))
            
            # 按最优值排序
            func_results.sort(key=lambda x: x[1])
            
            for name, best, mean, std, median in func_results:
                print(f"{name:<12} {best:<15.2e} {mean:<15.2e} {std:<12.2e} {median:<15.2e}")
        
        # 总体统计
        print(f"\n📋 总体实验统计")
        print("=" * 50)
        
        # 计算每个算法的平均排名
        algorithm_rankings = {alg_key: [] for alg_key in self.algorithms.keys()}
        
        for func_key, func_results in all_results.items():
            # 按最优值排序
            sorted_results = sorted(func_results.items(), key=lambda x: x[1]['statistics']['min'])
            
            for rank, (alg_key, _) in enumerate(sorted_results, 1):
                algorithm_rankings[alg_key].append(rank)
        
        print(f"{'算法':<12} {'平均排名':<10} {'最佳次数':<10} {'总实验时间(s)':<15}")
        print("-" * 50)
        
        for alg_key in self.algorithms.keys():
            rankings = algorithm_rankings[alg_key]
            avg_rank = np.mean(rankings)
            best_count = sum(1 for rank in rankings if rank == 1)
            
            # 计算总实验时间
            total_alg_time = sum(
                all_results[func_key][alg_key]['experiment_time']
                for func_key in all_results.keys()
            )
            
            alg_name = self.algorithms[alg_key][0]
            print(f"{alg_name:<12} {avg_rank:<10.1f} {best_count:<10} {total_alg_time:<15.1f}")
        
        print(f"\n⏱️  总实验时间: {total_time:.2f}秒 ({total_time/60:.1f}分钟)")
        print(f"📂 所有结果文件已保存到 results/ 目录")
    
    def _print_function_comparison(self, func_no: int, results: Dict, total_time: float):
        """打印单个函数的比较结果"""
        func_info = TEST_FUNCTIONS.get(f'f{func_no}', {})
        func_name = func_info.get('name', f'f{func_no}')
        target_value = func_info.get('optimal_value', func_no * 100)
        
        print(f"\n📊 f{func_no} ({func_name}) 算法比较结果")
        print(f"目标值: {target_value}")
        print("=" * 70)
        print(f"{'算法':<12} {'最优值':<15} {'平均值':<15} {'标准差':<12} {'用时(s)':<10}")
        print("-" * 70)
        
        # 按最优值排序
        sorted_results = sorted(results.items(), key=lambda x: x[1]['statistics']['min'])
        
        for alg_key, result in sorted_results:
            stats = result['statistics']
            print(f"{result['algorithm_name']:<12} {stats['min']:<15.2e} {stats['mean']:<15.2e} {stats['std']:<12.2e} {result['experiment_time']:<10.1f}")
        
        print("-" * 70)
        print(f"总用时: {total_time:.2f}秒")


def main():
    """主函数"""
    import sys
    
    comparison = AlgorithmComparison()
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--full':
            # 完整比较实验
            comparison.run_full_comparison()
        elif sys.argv[1].startswith('--func='):
            # 单函数比较
            func_no = int(sys.argv[1].split('=')[1])
            comparison.run_single_function_comparison(func_no)
        elif sys.argv[1] == '--test':
            # 快速测试模式（只测试f1函数，每个算法3次）
            print("🧪 快速测试模式")
            comparison.num_runs = 3
            comparison.run_single_function_comparison(1)
        else:
            print("用法:")
            print("  python algorithm_comparison.py --full           # 完整比较实验")
            print("  python algorithm_comparison.py --func=1         # 单函数比较")
            print("  python algorithm_comparison.py --test           # 快速测试模式")
    else:
        print("🧬 多算法比较实验系统")
        print("=" * 50)
        print("用法:")
        print("  python algorithm_comparison.py --full           # 完整比较实验")
        print("  python algorithm_comparison.py --func=1         # 单函数比较")
        print("  python algorithm_comparison.py --test           # 快速测试模式")


if __name__ == "__main__":
    main()