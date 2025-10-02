#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
遗传算法配置参数模块
包含所有可调节的参数设置
"""

# 遗传算法基本参数
GA_CONFIG = {
    # 种群参数
    'population_size': 50,          # 种群规模（固定为50）
    'dimension': 10,                # 变量维度
    'max_generations': 1000,        # 最大迭代次数（固定为1000）
    
    # 遗传操作参数
    'crossover_rate': 0.9,          # 交叉概率
    'mutation_rate': 0.1,           # 变异概率
    'tournament_size': 3,           # 锦标赛选择大小
    
    # 搜索空间
    'lower_bound': -100.0,          # 下界
    'upper_bound': 100.0,           # 上界
    
    # 实验参数
    'independent_runs': 20,         # 独立运行次数（固定为20）
    'random_seed_base': 42,         # 随机种子基数
}

# CEC2017测试函数配置
TEST_FUNCTIONS = {
    'f1': {
        'name': 'Shifted and Rotated Bent Cigar',
        'func_id': 1,
        'optimal_value': 100,
        'category': '单峰函数'
    },
    'f4': {
        'name': "Shifted and Rotated Rosenbrock's Function", 
        'func_id': 4,
        'optimal_value': 400,
        'category': '多峰函数'
    },
    'f11': {
        'name': 'Hybrid Function 1 (N=3)',
        'func_id': 11,
        'optimal_value': 1100,
        'category': '混合函数'
    },
    'f21': {
        'name': 'Composition Function 1 (N=3)',
        'func_id': 21,
        'optimal_value': 2100,
        'category': '复合函数'
    }
}

# 输出配置
OUTPUT_CONFIG = {
    'save_convergence_curve': False,    # 不保存收敛曲线文件
    'save_best_solutions': False,       # 不保存最优解文件
    'output_format': 'console',         # 输出格式: 控制台输出
    'results_dir': 'results',           # 结果保存目录
    'verbose': True,                    # 是否显示详细信息
    'show_generation_progress': True,   # 显示每一代进度
}

# 变异策略配置
MUTATION_CONFIG = {
    'strategy': 'gaussian',             # 变异策略: gaussian, uniform
    'gaussian_std': 0.1,               # 高斯变异标准差
    'uniform_range': 0.1,              # 均匀变异范围比例
}

# 交叉策略配置
CROSSOVER_CONFIG = {
    'strategy': 'uniform',             # 交叉策略: uniform, single_point, arithmetic
    'uniform_prob': 0.5,               # 均匀交叉概率
    'arithmetic_alpha': 0.5,           # 算术交叉参数
}