#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
快速测试脚本
Quick Test Script
验证所有算法是否正常运行
"""

import sys
import time
import traceback
from ..algorithms.simple_ga import SimpleGeneticAlgorithm
from ..algorithms.tabu_search import TabuSearch
from ..algorithms.simulated_annealing import SimulatedAnnealing
from ..algorithms.particle_swarm import ParticleSwarmOptimization
from ..algorithms.ant_colony import AntColonyOptimization


def test_single_algorithm(algorithm_class, algorithm_name, func_no=1, num_runs=2):
    """测试单个算法"""
    print(f"\n🧪 测试 {algorithm_name}...")
    
    try:
        # 创建算法实例
        algorithm = algorithm_class(func_no=func_no)
        
        # 运行少量实验
        start_time = time.time()
        result = algorithm.run_multiple_experiments(num_runs=num_runs)
        test_time = time.time() - start_time
        
        # 检查结果
        stats = result['statistics']
        print(f"✅ {algorithm_name} 测试成功!")
        print(f"   最优值: {stats['min']:.6f}")
        print(f"   平均值: {stats['mean']:.6f}")
        print(f"   用时: {test_time:.2f}秒")
        
        return True
        
    except Exception as e:
        print(f"❌ {algorithm_name} 测试失败!")
        print(f"   错误: {str(e)}")
        print(f"   详细信息:")
        traceback.print_exc()
        return False


def test_all_algorithms():
    """测试所有算法"""
    print("🚀 开始算法快速测试")
    print("=" * 50)
    print("测试配置:")
    print("  - 测试函数: f1")
    print("  - 运行次数: 每个算法2次")
    print("  - 种群大小: 50")
    print("  - 迭代次数: 1000")
    print("=" * 50)
    
    algorithms = [
        (SimpleGeneticAlgorithm, "遗传算法 (GA)"),
        (TabuSearch, "禁忌搜索 (TS)"),
        (SimulatedAnnealing, "模拟退火 (SA)"),
        (ParticleSwarmOptimization, "粒子群优化 (PSO)"),
        (AntColonyOptimization, "蚁群优化 (ACO)")
    ]
    
    success_count = 0
    total_time = time.time()
    
    for algorithm_class, algorithm_name in algorithms:
        success = test_single_algorithm(algorithm_class, algorithm_name)
        if success:
            success_count += 1
    
    total_time = time.time() - total_time
    
    print(f"\n📊 测试结果汇总")
    print("=" * 50)
    print(f"测试算法数量: {len(algorithms)}")
    print(f"成功算法数量: {success_count}")
    print(f"成功率: {success_count/len(algorithms)*100:.1f}%")
    print(f"总测试时间: {total_time:.2f}秒")
    
    if success_count == len(algorithms):
        print("\n🎉 所有算法测试通过!")
        print("✅ 系统运行正常，可以进行完整比较实验")
    else:
        print(f"\n⚠️  有 {len(algorithms) - success_count} 个算法测试失败")
        print("❌ 请检查错误信息并修复问题")
    
    return success_count == len(algorithms)


def test_algorithm_comparison():
    """测试算法比较模块"""
    print(f"\n🔬 测试算法比较模块...")
    
    try:
        from algorithm_comparison import AlgorithmComparison
        
        # 创建比较实例
        comparison = AlgorithmComparison()
        
        # 修改为快速测试模式
        comparison.num_runs = 2
        comparison.test_functions = [1]  # 只测试f1
        
        print("运行快速比较测试...")
        start_time = time.time()
        results = comparison.run_single_function_comparison(1)
        test_time = time.time() - start_time
        
        print(f"✅ 算法比较模块测试成功!")
        print(f"   测试了 {len(results)} 个算法")
        print(f"   用时: {test_time:.2f}秒")
        
        return True
        
    except Exception as e:
        print(f"❌ 算法比较模块测试失败!")
        print(f"   错误: {str(e)}")
        traceback.print_exc()
        return False


def main():
    """主函数"""
    print("🧬 多算法优化系统快速测试")
    print("=" * 60)
    
    # 测试所有单独算法
    all_algorithms_success = test_all_algorithms()
    
    if all_algorithms_success:
        # 测试算法比较模块
        comparison_success = test_algorithm_comparison()
        
        if comparison_success:
            print(f"\n🎊 完整系统测试通过!")
            print("现在可以运行以下命令进行完整实验:")
            print("  python algorithm_comparison.py --full      # 完整比较")
            print("  python algorithm_comparison.py --func=1    # 单函数比较")
            print("  python algorithm_comparison.py --test      # 快速比较")
        else:
            print(f"\n❌ 算法比较模块有问题，但单独算法可用")
    else:
        print(f"\n❌ 系统存在问题，请检查错误信息")


if __name__ == "__main__":
    main()