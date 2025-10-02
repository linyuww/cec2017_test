#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
CEC2017函数接口模块
封装CEC2017函数调用，提供统一的适应度评估接口
"""

import numpy as np
from typing import Union, List
import cec2017.functions as functions
from .config import TEST_FUNCTIONS

class CEC2017Interface:
    """CEC2017函数接口类"""
    
    def __init__(self):
        """初始化接口"""
        # CEC2017函数映射表
        self.function_map = {
            1: functions.f1,
            2: functions.f2,  
            3: functions.f3,
            4: functions.f4,
            5: functions.f5,
            6: functions.f6,
            7: functions.f7,
            8: functions.f8,
            9: functions.f9,
            10: functions.f10,
            11: functions.f11,
            12: functions.f12,
            13: functions.f13,
            14: functions.f14,
            15: functions.f15,
            16: functions.f16,
            17: functions.f17,
            18: functions.f18,
            19: functions.f19,
            20: functions.f20,
            21: functions.f21,
            22: functions.f22,
            23: functions.f23,
            24: functions.f24,
            25: functions.f25,
            26: functions.f26,
            27: functions.f27,
            28: functions.f28,
            29: functions.f29,
            30: functions.f30,
        }
        
        # 评估计数器
        self.evaluation_count = 0
    
    def evaluate_single(self, x: np.ndarray, func_no: int) -> float:
        """
        评估单个个体
        
        Args:
            x: 个体向量 (1D numpy array)
            func_no: 函数编号 (1-30)
            
        Returns:
            适应度值 (float)
        """
        if func_no not in self.function_map:
            raise ValueError(f"不支持的函数编号: {func_no}")
        
        func = self.function_map[func_no]
        
        # CEC2017函数期望输入为二维数组，输出为一维数组
        x_2d = x.reshape(1, -1)  # 转换为 (1, dimension) 形状
        
        try:
            fitness_array = func(x_2d)
            fitness = fitness_array[0]  # 取第一个（也是唯一一个）值
            
            self.evaluation_count += 1
            return float(fitness)
            
        except Exception as e:
            print(f"函数评估错误 f{func_no}: {e}")
            return float('inf')
    
    def evaluate_batch(self, X: np.ndarray, func_no: int) -> np.ndarray:
        """
        批量评估多个个体（更高效）
        
        Args:
            X: 个体矩阵 (2D numpy array, shape: [population_size, dimension])
            func_no: 函数编号 (1-30)
            
        Returns:
            适应度值数组 (1D numpy array)
        """
        if func_no not in self.function_map:
            raise ValueError(f"不支持的函数编号: {func_no}")
        
        func = self.function_map[func_no]
        
        try:
            fitness_array = func(X)
            self.evaluation_count += X.shape[0]
            return fitness_array
            
        except Exception as e:
            print(f"批量函数评估错误 f{func_no}: {e}")
            # 返回无穷大数组
            return np.full(X.shape[0], float('inf'))
    
    def get_function_info(self, func_no: int) -> dict:
        """
        获取函数信息
        
        Args:
            func_no: 函数编号
            
        Returns:
            函数信息字典
        """
        # 在TEST_FUNCTIONS中查找
        for key, info in TEST_FUNCTIONS.items():
            if info['func_id'] == func_no:
                return info
        
        # 如果不在配置中，返回基本信息
        return {
            'name': f'CEC2017 Function f{func_no}',
            'func_id': func_no,
            'optimal_value': func_no * 100,  # 估计值
            'category': '未知类别'
        }
    
    def reset_evaluation_count(self):
        """重置评估计数器"""
        self.evaluation_count = 0
    
    def get_evaluation_count(self) -> int:
        """获取评估次数"""
        return self.evaluation_count


def test_cec2017_interface():
    """测试CEC2017接口"""
    print("=== CEC2017接口测试 ===")
    
    interface = CEC2017Interface()
    
    # 测试函数编号
    test_funcs = [1, 4, 11, 21]
    dimension = 10
    
    for func_no in test_funcs:
        print(f"\n测试函数 f{func_no}:")
        
        # 获取函数信息
        info = interface.get_function_info(func_no)
        print(f"  名称: {info['name']}")
        print(f"  类别: {info['category']}")
        print(f"  理论最优值: {info['optimal_value']}")
        
        # 测试单个评估
        x = np.random.uniform(-100, 100, size=dimension)
        fitness = interface.evaluate_single(x, func_no)
        print(f"  单个评估: {fitness:.6f}")
        
        # 测试批量评估
        X = np.random.uniform(-100, 100, size=(5, dimension))
        fitness_batch = interface.evaluate_batch(X, func_no)
        print(f"  批量评估: {fitness_batch}")
        
        print(f"  累计评估次数: {interface.get_evaluation_count()}")
    
    print(f"\n总评估次数: {interface.get_evaluation_count()}")


if __name__ == "__main__":
    test_cec2017_interface()