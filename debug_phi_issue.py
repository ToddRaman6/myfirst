#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度调试主瓣搜索问题
"""

import numpy as np
import pandas as pd
import sys
import os

# 添加当前目录到路径
sys.path.append('/home/qyb/jailbreak/beamform')

from nsb_multithreaded import (
    load_antenna_data, calculate_steering_vector, 
    calculate_nsb_weights, calculate_beam_pattern_cached
)

def debug_beam_pattern_around_zero():
    """调试在phi=0度附近的波束图增益分布"""
    print("=== 调试phi=0度附近的波束图增益分布 ===")
    
    # 加载天线数据
    try:
        gain_data, plot_data = load_antenna_data('/home/qyb/jailbreak/beamform/data')
        print("✓ 成功加载天线数据")
    except Exception as e:
        print(f"✗ 加载天线数据失败: {e}")
        return
    
    # 测试用例：模拟一个具体的NSB场景
    desired_theta, desired_phi = 0.0, 0.0
    
    # 设置三个信号角度（期望信号 + 两个干扰）
    angles = [
        (desired_theta, desired_phi),           # 期望信号: (0, 0)
        (desired_theta + 5, (desired_phi + 15) % 360),  # 干扰1: (5, 15)
        (desired_theta + 10, (desired_phi + 30) % 360)  # 干扰2: (10, 30)
    ]
    
    print(f"信号角度配置:")
    print(f"  期望信号: θ={angles[0][0]}°, φ={angles[0][1]}°")
    print(f"  干扰信号1: θ={angles[1][0]}°, φ={angles[1][1]}°") 
    print(f"  干扰信号2: θ={angles[2][0]}°, φ={angles[2][1]}°")
    
    try:
        # 计算导向矢量
        a_soi = calculate_steering_vector(*angles[0], gain_data, plot_data)
        a_soa1 = calculate_steering_vector(*angles[1], gain_data, plot_data)
        a_soa2 = calculate_steering_vector(*angles[2], gain_data, plot_data)
        
        print(f"导向矢量计算完成")
        print(f"  a_soi模长: {np.linalg.norm(a_soi):.4f}")
        print(f"  a_soa1模长: {np.linalg.norm(a_soa1):.4f}")
        print(f"  a_soa2模长: {np.linalg.norm(a_soa2):.4f}")
        
        # 计算NSB权重
        weights = calculate_nsb_weights(a_soi, a_soa1, a_soa2)
        print(f"NSB权重计算完成，权重模长: {np.linalg.norm(weights):.4f}")
        
        # 在phi=0度附近详细搜索波束增益
        print(f"\n=== 详细波束增益分析 ===")
        print(f"{'Phi(°)':<8} {'增益(线性)':<12} {'增益(dB)':<12}")
        print("-" * 35)
        
        phi_test_range = np.concatenate([
            np.arange(350, 360, 0.5),  # 350°-360°
            np.arange(0, 10, 0.5)      # 0°-10°
        ])
        
        max_gain_linear = -1
        max_gain_phi = None
        
        for phi in phi_test_range:
            gain_complex = calculate_beam_pattern_cached(weights, desired_theta, phi, gain_data, plot_data)
            gain_linear = abs(gain_complex)**2
            gain_db = 10 * np.log10(gain_linear) if gain_linear > 0 else -np.inf
            
            print(f"{phi:<8.1f} {gain_linear:<12.6f} {gain_db:<12.2f}")
            
            if gain_linear > max_gain_linear:
                max_gain_linear = gain_linear
                max_gain_phi = phi
        
        print(f"\n最大增益位置: φ={max_gain_phi}°")
        print(f"最大增益值: {max_gain_linear:.6f} (线性), {10*np.log10(max_gain_linear):.2f} dB")
        
        # 分析是否存在相位问题
        print(f"\n=== 天线相位数据分析 ===")
        for i in range(1, 4):  # 检查前3个天线的相位
            try:
                response_0 = complex(0, 0)
                response_357 = complex(0, 0)
                # 这里需要调用get_antenna_response来获取具体的响应
                # 但由于函数复杂度，我们先看权重的虚部
                print(f"天线{i}权重: 实部={weights[i-1].real:.6f}, 虚部={weights[i-1].imag:.6f}")
            except Exception as e:
                print(f"分析天线{i}时出错: {e}")
                
    except Exception as e:
        print(f"✗ 调试过程出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_beam_pattern_around_zero()