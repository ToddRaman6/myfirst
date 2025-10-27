#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NSB (Null Steering Beamforming) 多进程数据集生成算法
基于NSB数据集生成说明-NSB.pdf实现

作者: AI Assistant
日期: 2025-09-16
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
import warnings
import os
import multiprocessing as mp
from multiprocessing import Lock, Process, Queue
import time
import threading
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')

def load_antenna_data(data_folder_path: str) -> Tuple[Dict, Dict]:
    """
    加载所有天线的HFSS仿真数据
    
    参数:
    data_folder_path: data文件夹路径
    
    返回:
    gain_data, plot_data: 增益和相位数据字典
    """
    gain_data = {}
    plot_data = {}
    
    try:
        for i in range(1, 10):  # 天线1到天线9
            gain_file = os.path.join(data_folder_path, f"{i}_re_mag.csv")
            plot_file = os.path.join(data_folder_path, f"{i}_re_phase.csv")
            
            gain_data[i] = pd.read_csv(gain_file)
            plot_data[i] = pd.read_csv(plot_file)
            
        print("成功读取所有天线的HFSS仿真数据")
        return gain_data, plot_data
    except Exception as e:
        raise FileNotFoundError(f"无法读取HFSS仿真CSV文件: {e}")

def get_antenna_response(element_id: int, theta: float, phi: float, 
                        gain_data: Dict, plot_data: Dict) -> complex:
    """
    从对应天线的CSV文件中获取天线响应
    
    参数:
    element_id: 天线编号 (1-9)
    theta: 俯仰角 (度)
    phi: 方位角 (度)
    gain_data: 增益数据字典
    plot_data: 相位数据字典
    
    返回:
    复数天线响应 G_i(θ,φ) * exp(j*φ_i(θ,φ))
    """
    try:
        # 获取对应天线的增益和相位数据
        gain_df = gain_data[element_id]
        plot_df = plot_data[element_id]
        
        # 将角度映射到CSV文件索引
        # +1 是为了避开第一行和第一列是标签的情况。
        theta_normalized = theta + 60 + 1  # 将[-60,60]映射到[1,121]
        phi_normalized = phi % 360 + 1     # 确保phi在[1,361)范围内

        # 简化处理：假设CSV按0.1度分辨率组织
        # 使用round避免浮点精度问题
        theta_idx = int(round(theta_normalized / 0.1))
        phi_idx = int(phi_normalized)
        
        # 确保索引在有效范围内
        theta_idx = min(max(theta_idx, 0), gain_df.shape[0] - 1)
        phi_idx = min(max(phi_idx, 0), gain_df.shape[1] - 1)
        
        # 读取增益和相位值
        gain_val = gain_df.iloc[theta_idx, phi_idx]
        phase_val = plot_df.iloc[theta_idx, phi_idx]
        
        # 将相位从度转换为弧度
        phase_rad = np.deg2rad(phase_val)
        
        # 返回复数天线响应：G_i(θ,φ) * exp(j*φ_i(θ,φ))
        return gain_val * np.exp(1j * phase_rad)
        
    except Exception as e:
        # 如果读取失败，返回默认值
        return 1.0 + 0j

def calculate_steering_vector(theta: float, phi: float, 
                            gain_data: Dict, plot_data: Dict) -> np.ndarray:
    """
    计算指定角度的导向矢量
    
    参数:
    theta: 俯仰角 (度)  
    phi: 方位角 (度)
    gain_data: 增益数据字典
    plot_data: 相位数据字典
    
    返回:
    9×1的复数导向矢量
    """
    steering_vector = np.zeros(9, dtype=complex)
    for i in range(9):
        element_id = i + 1
        # 第i个阵元在角度(θ,φ)处的响应
        steering_vector[i] = get_antenna_response(element_id, theta, phi, gain_data, plot_data)
    return steering_vector

def calculate_nsb_weights(a_soi: np.ndarray, a_soa1: np.ndarray, a_soa2: np.ndarray) -> np.ndarray:
    """
    计算NSB波束形成权值
    
    根据NSB.pdf文档公式：ω = A(A^H A)^(-1) f
    其中：A = [a_soi, a_soa1, a_soa2] (9×3矩阵)
          f = [1, 0, 0]^T
    
    参数:
    a_soi: 期望信号导向矢量 (9×1)
    a_soa1: 干扰信号1导向矢量 (9×1)  
    a_soa2: 干扰信号2导向矢量 (9×1)
    
    返回:
    NSB权值向量 (9×1)
    """
    try:
        # 构建导向矩阵 A = [a_soi, a_soa1, a_soa2] (9×3)
        A = np.column_stack([a_soi, a_soa1, a_soa2])
        
        # 构建约束向量 f = [1, 0, 0]^T (3×1)
        f = np.array([1, 0, 0])
        
        # NSB权值计算：ω = A(A^H A)^(-1) f
        A_H = A.conj().T  # A的共轭转置 (3×9)
        AHA = A_H @ A     # A^H A (3×3)
        
        # 计算 (A^H A)^(-1)
        AHA_inv = np.linalg.inv(AHA)
        
        # 计算最终权值
        w_nsb = A @ AHA_inv @ f
        
        return w_nsb
        
    except np.linalg.LinAlgError:
        # 如果矩阵奇异，使用伪逆
        A = np.column_stack([a_soi, a_soa1, a_soa2])
        f = np.array([1, 0, 0])
        A_H = A.conj().T
        AHA = A_H @ A
        AHA_pinv = np.linalg.pinv(AHA)
        w_nsb = A @ AHA_pinv @ f
        return w_nsb

def calculate_beam_pattern(weights: np.ndarray, theta: float, phi: float, 
                         gain_data: Dict, plot_data: Dict) -> complex:
    """计算给定角度的波束方向图值"""
    steering_vec = calculate_steering_vector(theta, phi, gain_data, plot_data)
    return weights.conj().T @ steering_vec

class BeamPatternCache:
    """波束方向图计算缓存，提高重复计算性能"""
    def __init__(self, cache_size: int = 50000):
        self._cache = {}
        self.cache_size = cache_size
        self.hit_count = 0
        self.miss_count = 0
        self._lock = threading.Lock()  # 添加线程锁保护缓存操作

    def get_beam_pattern(self, weights: np.ndarray, theta: float, phi: float,
                        gain_data: Dict, plot_data: Dict) -> complex:
        # 创建缓存键，适度精度避免缓存失效
        key = (tuple(np.round(weights.real, 4)), tuple(np.round(weights.imag, 4)),
               round(theta, 2), round(phi, 2))

        with self._lock:  # 使用线程锁保护整个缓存操作
            if key in self._cache:
                self.hit_count += 1
                return self._cache[key]

            self.miss_count += 1

            # 缓存大小控制
            if len(self._cache) >= self.cache_size:
                # 清理最旧的一半缓存
                keys_to_remove = list(self._cache.keys())[:self.cache_size//2]
                for k in keys_to_remove:
                    if k in self._cache:  # 额外检查键是否存在，避免KeyError
                        del self._cache[k]

        # 在锁外执行计算以减少锁的持有时间
        result = calculate_beam_pattern(weights, theta, phi, gain_data, plot_data)
        
        # 再次获取锁来更新缓存
        with self._lock:
            self._cache[key] = result
            
        return result

    def get_stats(self):
        with self._lock:
            total = self.hit_count + self.miss_count
            hit_rate = self.hit_count / total if total > 0 else 0
            cache_size = len(self._cache)
        return f"缓存命中率: {hit_rate:.2%} ({self.hit_count}/{total}), 缓存大小: {cache_size}"

    def clear_cache(self):
        """清理缓存，用于实验之间的内存管理"""
        with self._lock:
            self._cache.clear()
            self.hit_count = 0
            self.miss_count = 0

# 全局缓存实例
_beam_cache = BeamPatternCache()

def calculate_beam_pattern_cached(weights: np.ndarray, theta: float, phi: float,
                                gain_data: Dict, plot_data: Dict) -> complex:
    """带缓存的波束方向图计算"""
    return _beam_cache.get_beam_pattern(weights, theta, phi, gain_data, plot_data)

def find_main_lobe_direction(weights: np.ndarray, expected_theta: float, expected_phi: float,
                           gain_data: Dict, plot_data: Dict) -> Tuple[float, float]:
    """
    优化但稳定的主瓣方向搜索

    采用两级搜索策略：粗搜索 + 精细搜索，确保稳定性和精度
    """
    # ===== 第一级：粗搜索，范围适中，步长合理 =====
    max_gain = -np.inf
    coarse_best_theta, coarse_best_phi = expected_theta, expected_phi

    # 搜索范围：±3度，步长0.2度 - 平衡精度和速度
    theta_coarse = np.arange(
        max(-60, expected_theta - 3),
        min(60, expected_theta + 3),
        0.2
    )
    # 处理phi角度的周期性
    phi_start = (expected_phi - 6) % 360
    phi_end = (expected_phi + 6) % 360

    if phi_start < phi_end:
        phi_coarse = np.arange(phi_start, phi_end, 0.4)
    else:
        # 跨越0度边界的情况
        phi_coarse = np.concatenate([
            np.arange(phi_start, 360, 0.4),
            np.arange(0, phi_end, 0.4)
        ])

    for theta in theta_coarse:
        for phi in phi_coarse:
            gain = abs(calculate_beam_pattern_cached(weights, theta, phi, gain_data, plot_data))**2
            if gain > max_gain:
                max_gain = gain
                coarse_best_theta, coarse_best_phi = theta, phi

    # ===== 第二级：精细搜索，小范围高精度 =====
    fine_max_gain = max_gain
    fine_best_theta, fine_best_phi = coarse_best_theta, coarse_best_phi

    # 精细搜索：范围±0.5度，步长0.05度
    theta_fine = np.arange(
        max(-60, coarse_best_theta - 0.5),
        min(60, coarse_best_theta + 0.5),
        0.05
    )
    # 处理phi精细搜索的周期性
    phi_fine_start = (coarse_best_phi - 1.0) % 360
    phi_fine_end = (coarse_best_phi + 1.0) % 360

    if phi_fine_start < phi_fine_end:
        phi_fine = np.arange(phi_fine_start, phi_fine_end, 0.1)
    else:
        # 跨越0度边界的情况
        phi_fine = np.concatenate([
            np.arange(phi_fine_start, 360, 0.1),
            np.arange(0, phi_fine_end, 0.1)
        ])

    for theta in theta_fine:
        for phi in phi_fine:
            gain = abs(calculate_beam_pattern_cached(weights, theta, phi, gain_data, plot_data))**2
            if gain > fine_max_gain:
                fine_max_gain = gain
                fine_best_theta, fine_best_phi = theta, phi

    return fine_best_theta, fine_best_phi

def find_single_null_optimized(weights: np.ndarray, expected_angle: Tuple[float, float],
                              gain_data: Dict, plot_data: Dict) -> Tuple[float, float]:
    """
    简化但稳定的零陷搜索

    采用两级搜索：粗搜索确定大致位置，精细搜索提高精度
    """
    expected_theta, expected_phi = expected_angle

    # ===== 第一级：粗搜索 =====
    min_gain = np.inf
    coarse_best_theta, coarse_best_phi = expected_theta, expected_phi

    # 搜索范围：±4度，步长0.5度
    theta_coarse = np.arange(
        max(-60, expected_theta - 4),
        min(60, expected_theta + 4),
        0.5
    )
    # 处理phi角度的周期性
    phi_start_null = (expected_phi - 8) % 360
    phi_end_null = (expected_phi + 8) % 360

    if phi_start_null < phi_end_null:
        phi_coarse = np.arange(phi_start_null, phi_end_null, 1.0)
    else:
        # 跨越0度边界的情况
        phi_coarse = np.concatenate([
            np.arange(phi_start_null, 360, 1.0),
            np.arange(0, phi_end_null, 1.0)
        ])

    for theta in theta_coarse:
        for phi in phi_coarse:
            gain = abs(calculate_beam_pattern_cached(weights, theta, phi, gain_data, plot_data))**2
            if gain < min_gain:
                min_gain = gain
                coarse_best_theta, coarse_best_phi = theta, phi

    # ===== 第二级：精细搜索 =====
    fine_min_gain = min_gain
    fine_best_theta, fine_best_phi = coarse_best_theta, coarse_best_phi

    # 精细搜索：范围±1度，步长0.1度
    theta_fine = np.arange(
        max(-60, coarse_best_theta - 1),
        min(60, coarse_best_theta + 1),
        0.1
    )
    # 处理phi精细搜索的周期性
    phi_fine_start_null = (coarse_best_phi - 2) % 360
    phi_fine_end_null = (coarse_best_phi + 2) % 360

    if phi_fine_start_null < phi_fine_end_null:
        phi_fine = np.arange(phi_fine_start_null, phi_fine_end_null, 0.2)
    else:
        # 跨越0度边界的情况
        phi_fine = np.concatenate([
            np.arange(phi_fine_start_null, 360, 0.2),
            np.arange(0, phi_fine_end_null, 0.2)
        ])

    for theta in theta_fine:
        for phi in phi_fine:
            gain = abs(calculate_beam_pattern_cached(weights, theta, phi, gain_data, plot_data))**2
            if gain < fine_min_gain:
                fine_min_gain = gain
                fine_best_theta, fine_best_phi = theta, phi

    return fine_best_theta, fine_best_phi

def find_null_directions(weights: np.ndarray, interference_angles: List[Tuple[float, float]],
                        gain_data: Dict, plot_data: Dict) -> List[Tuple[float, float]]:
    """
    优化的零陷方向搜索，支持并行处理
    """
    # 如果只有1个或2个干扰信号，使用并行处理
    if len(interference_angles) <= 2:
        with ThreadPoolExecutor(max_workers=min(2, len(interference_angles))) as executor:
            futures = [
                executor.submit(find_single_null_optimized, weights, angle, gain_data, plot_data)
                for angle in interference_angles
            ]
            null_directions = [future.result() for future in futures]
    else:
        # 对于更多干扰信号，使用串行处理避免过多线程开销
        null_directions = [
            find_single_null_optimized(weights, angle, gain_data, plot_data)
            for angle in interference_angles
        ]
    
    return null_directions

def calculate_sinr(weights: np.ndarray, a_soi: np.ndarray, a_soa_list: List[np.ndarray], 
                  P_n: float) -> float:
    """
    计算信干噪比 (SINR)
    
    根据NSB.pdf文档公式：
    SINR[dB] = 10*log10(|ω^H * a_soi|^2 / (ω^H * A_soa * A_soa^H * ω + P_n * ω^H * ω))
    
    参数:
    weights: NSB权值向量 (9×1)
    a_soi: 期望信号导向矢量 (9×1)
    a_soa_list: 干扰信号导向矢量列表 [a_soa1, a_soa2] 
    P_n: 噪声功率
    
    返回:
    SINR值 (dB)
    """
    try:
        # 计算期望信号功率: |ω^H * a_soi|^2
        signal_power = abs(weights.conj().T @ a_soi) ** 2
        
        # 构建干扰信号矩阵: A_soa = [a_soa1, a_soa2]
        A_soa = np.column_stack(a_soa_list)  # 9×2矩阵
        
        # 计算干扰功率: ω^H * A_soa * A_soa^H * ω
        interference_power = np.real(weights.conj().T @ A_soa @ A_soa.conj().T @ weights)
        
        # 计算噪声功率: P_n * ω^H * ω  
        noise_power = P_n * np.real(weights.conj().T @ weights)
        
        # 总干扰+噪声功率
        total_interference_noise = interference_power + noise_power
        
        # 避免除零
        if total_interference_noise <= 1e-12:
            total_interference_noise = 1e-12
            
        # 计算SINR (dB)
        sinr_linear = signal_power / total_interference_noise
        sinr_db = 10 * np.log10(sinr_linear)
        
        return sinr_db
        
    except Exception as e:
        # 出错时返回一个极小值
        return -100.0

def csv_writer_worker(write_queue: Queue, output_csv_path: str, file_lock: Lock, stop_event):
    """CSV写入进程，负责实时写入计算结果"""
    written_count = 0
    
    # 创建CSV文件并写入表头
    header = [
        'theta_base', 'phi_base', 'theta_interval', 'phi_interval',
        'config_idx', 'desired_theta', 'desired_phi',
        'interference1_theta', 'interference1_phi',
        'interference2_theta', 'interference2_phi',
        'weight_real_1', 'weight_real_2', 'weight_real_3', 'weight_real_4', 'weight_real_5',
        'weight_real_6', 'weight_real_7', 'weight_real_8', 'weight_real_9',
        'weight_imag_1', 'weight_imag_2', 'weight_imag_3', 'weight_imag_4', 'weight_imag_5',
        'weight_imag_6', 'weight_imag_7', 'weight_imag_8', 'weight_imag_9',
        'actual_main_lobe_theta', 'actual_main_lobe_phi',
        'main_lobe_error_theta', 'main_lobe_error_phi',
        'actual_null1_theta', 'actual_null1_phi',
        'null1_error_theta', 'null1_error_phi',
        'actual_null2_theta', 'actual_null2_phi',
        'null2_error_theta', 'null2_error_phi',
        'sinr_db', 'snr_db'
    ]
    
    with file_lock:
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
            f.write(','.join(header) + '\n')
    
    try:
        while not stop_event.is_set() or not write_queue.empty():
            try:
                # 设置超时避免死锁
                item = write_queue.get(timeout=1.0)
                
                if item is None:  # 结束信号
                    break
                
                # 写入数据行
                with file_lock:
                    with open(output_csv_path, 'a', newline='', encoding='utf-8') as f:
                        f.write(','.join(map(str, item)) + '\n')
                
                written_count += 1
                
                # 定期报告进度
                if written_count % 1000 == 0:
                    print(f"已写入 {written_count} 行数据到 {output_csv_path}")
                    
            except:
                continue  # 超时或其他错误，继续循环
                
    except Exception as e:
        print(f"CSV写入进程出错: {e}")
    
    print(f"CSV写入进程完成，总共写入 {written_count} 行数据")

def process_theta_segment_realtime(process_id: int, theta_segment: List[float], 
                                 phi_values: np.ndarray, angle_interval: Tuple[float, float],
                                 snr_db: float, gain_data: Dict, plot_data: Dict,
                                 write_queue: Queue, progress_queue: Queue):
    """
    实时处理theta角度段的NSB算法计算
    
    参数:
    process_id: 进程ID
    theta_segment: 分配给该进程的theta角度列表
    phi_values: 所有phi角度值
    angle_interval: 角度间隔 (theta_interval, phi_interval)
    snr_db: 信噪比 (dB)
    gain_data: 增益数据字典
    plot_data: 相位数据字典  
    write_queue: 结果写入队列
    progress_queue: 进度报告队列
    """
    theta_interval, phi_interval = angle_interval
    processed_count = 0
    
    print(f"进程 {process_id} 开始处理 {len(theta_segment)} 个theta值")
    
    # 计算噪声功率: P_n = 10^(-SNR/10)
    P_n = 10 ** (-snr_db / 10)
    
    try:
        for theta_base in theta_segment:
            for phi_base in phi_values:
                # 生成三个信号的角度 (根据NSB.pdf的遍历策略)
                angles = [
                    (theta_base, phi_base % 360),
                    (theta_base + theta_interval, (phi_base + phi_interval) % 360),
                    (theta_base + 2 * theta_interval, (phi_base + 2 * phi_interval) % 360)
                ]

                # 检查theta角度是否超出范围 - 只要有一个信号的theta在范围内就继续处理
                valid_angles = [(theta, phi) for theta, phi in angles if -60 <= theta <= 60]
                if len(valid_angles) < 2:  # 至少需要2个信号（1个期望+1个干扰）
                    continue

                # 如果所有三个角度都有效，使用全部；否则只使用有效的角度
                if len(valid_angles) == 3:
                    final_angles = angles
                else:
                    # 跳过这个配置，因为NSB需要期望信号+两个干扰信号
                    continue
                
                # 三种信号配置（轮流作为期望信号）
                for config_idx in range(3):
                    processed_count += 1
                    
                    # 确定期望信号和干扰信号
                    desired_idx = config_idx
                    interference_indices = [i for i in range(3) if i != desired_idx]

                    desired_angle = final_angles[desired_idx]
                    interference_angles = [final_angles[i] for i in interference_indices]
                    
                    # 计算三个信号的导向矢量
                    if desired_idx == 0:
                        a_soi = calculate_steering_vector(*final_angles[0], gain_data, plot_data)
                        a_soa1 = calculate_steering_vector(*final_angles[1], gain_data, plot_data)
                        a_soa2 = calculate_steering_vector(*final_angles[2], gain_data, plot_data)
                    elif desired_idx == 1:
                        a_soi = calculate_steering_vector(*final_angles[1], gain_data, plot_data)
                        a_soa1 = calculate_steering_vector(*final_angles[0], gain_data, plot_data)
                        a_soa2 = calculate_steering_vector(*final_angles[2], gain_data, plot_data)
                    else:
                        a_soi = calculate_steering_vector(*final_angles[2], gain_data, plot_data)
                        a_soa1 = calculate_steering_vector(*final_angles[0], gain_data, plot_data)
                        a_soa2 = calculate_steering_vector(*final_angles[1], gain_data, plot_data)
                    
                    # 计算NSB权值
                    weights = calculate_nsb_weights(a_soi, a_soa1, a_soa2)
                    
                    # 权值分解：w = Re(w) + j*Im(w)
                    weights_real = np.real(weights)
                    weights_imag = np.imag(weights)
                    
                    # 寻找实际主瓣和零陷方向
                    actual_main_lobe = find_main_lobe_direction(weights, *desired_angle, gain_data, plot_data)
                    actual_nulls = find_null_directions(weights, interference_angles, gain_data, plot_data)
                    
                    # 计算主瓣误差
                    main_lobe_error_theta = abs(actual_main_lobe[0] - desired_angle[0])
                    main_lobe_error_phi = abs(actual_main_lobe[1] - desired_angle[1])
                    
                    # 处理φ角度的周期性
                    if main_lobe_error_phi > 180:
                        main_lobe_error_phi = 360 - main_lobe_error_phi
                    
                    # 计算零陷误差
                    null_errors = []
                    for i, (actual_null, expected_null) in enumerate(zip(actual_nulls, interference_angles)):
                        error_theta = abs(actual_null[0] - expected_null[0])
                        error_phi = abs(actual_null[1] - expected_null[1])
                        if error_phi > 180:
                            error_phi = 360 - error_phi
                        null_errors.append((error_theta, error_phi))
                    
                    # 计算SINR
                    sinr_db = calculate_sinr(weights, a_soi, [a_soa1, a_soa2], P_n)
                    
                    # 准备输出数据
                    row_data = [
                        theta_base, phi_base, theta_interval, phi_interval,
                        config_idx, desired_angle[0], desired_angle[1],
                        interference_angles[0][0], interference_angles[0][1],
                        interference_angles[1][0], interference_angles[1][1]
                    ] + list(weights_real) + list(weights_imag) + [
                        actual_main_lobe[0], actual_main_lobe[1],
                        main_lobe_error_theta, main_lobe_error_phi,
                        actual_nulls[0][0], actual_nulls[0][1],
                        null_errors[0][0], null_errors[0][1],
                        actual_nulls[1][0], actual_nulls[1][1],
                        null_errors[1][0], null_errors[1][1],
                        sinr_db, snr_db
                    ]
                    
                    # 将结果添加到写入队列
                    write_queue.put(row_data)
                    
                    # 定期报告进度
                    if processed_count % 1000 == 0:
                        progress_queue.put((process_id, processed_count))
    
    except Exception as e:
        print(f"进程 {process_id} 出错: {e}")
    
    # 发送完成信号
    progress_queue.put((process_id, processed_count, True))  # 完成标志
    print(f"进程 {process_id} 完成，共处理 {processed_count} 个数据点")

def run_nsb_realtime_multiprocess(
    data_folder_path: str = "data",
    angle_interval: Tuple[float, float] = (5, 15),
    snr_db: float = 10,
    output_csv_path: str = None,
    num_processes: int = 24
) -> str:
    """
    实时多进程NSB算法计算函数
    
    参数:
    data_folder_path: 天线数据文件夹路径，默认"data"
    angle_interval: 角度间隔 (theta, phi)，默认(5, 15)
    snr_db: 信噪比，默认10dB
    output_csv_path: 输出CSV文件路径，如果为None则自动生成
    num_processes: 进程数量，默认24
    
    返回:
    输出CSV文件路径
    """
    if output_csv_path is None:
        output_csv_path = f"nsb_results_angle_interval_{angle_interval[0]}_{angle_interval[1]}_snr_{snr_db}dB_realtime.csv"
    
    print(f"开始实时多进程NSB算法计算，使用 {num_processes} 个进程")
    print(f"角度遍历范围：θ∈[-60°,60°], φ∈[0°,360°)")
    print(f"角度间隔：(Δθ,Δφ) = {angle_interval}")
    print(f"信噪比：{snr_db}dB")
    print(f"结果将实时写入: {output_csv_path}")
    
    # 加载天线数据
    gain_data, plot_data = load_antenna_data(data_folder_path)
    
    # 角度遍历范围：θ∈[-60°,60°], φ∈[0°,360°)
    theta_start, theta_end = -60, 60
    phi_start, phi_end = 0, 360
    step_size = 0.1
    
    # 生成遍历角度
    theta_values = np.arange(theta_start, theta_end + step_size, step_size)
    phi_values = np.arange(phi_start, phi_end, step_size)
    
    # 将theta角度分割为num_processes段，避免数据重复
    theta_segments = np.array_split(theta_values, num_processes)
    
    print(f"总共 {len(theta_values)} 个theta值，分配给 {num_processes} 个进程")
    for i, segment in enumerate(theta_segments):
        print(f"进程 {i}: theta范围 [{segment[0]:.1f}°, {segment[-1]:.1f}°], 共 {len(segment)} 个值")
    
    # 创建进程间通信对象
    write_queue = Queue(maxsize=1000)  # 限制队列大小避免内存溢出
    progress_queue = Queue()
    file_lock = Lock()
    stop_event = mp.Event()
    
    # 删除已存在的输出文件
    if os.path.exists(output_csv_path):
        os.remove(output_csv_path)
    
    # 启动CSV写入进程
    writer_process = Process(
        target=csv_writer_worker,
        args=(write_queue, output_csv_path, file_lock, stop_event)
    )
    writer_process.start()
    
    # 创建并启动计算进程
    compute_processes = []
    for i in range(num_processes):
        if i < len(theta_segments):  # 确保不超过实际分段数
            p = Process(
                target=process_theta_segment_realtime,
                args=(i, theta_segments[i], phi_values, angle_interval, snr_db, 
                     gain_data, plot_data, write_queue, progress_queue)
            )
            compute_processes.append(p)
            p.start()
    
    # 监控进度
    completed_processes = 0
    process_progress = {i: 0 for i in range(len(compute_processes))}
    
    start_time = time.time()
    last_report_time = start_time
    
    print("\n=== 进程进度监控 ===")
    
    while completed_processes < len(compute_processes):
        try:
            # 获取进度信息，设置超时避免阻塞
            progress_info = progress_queue.get(timeout=10.0)
            
            if len(progress_info) == 3:
                # 进程完成
                process_id, final_count, completed = progress_info
                if completed:
                    process_progress[process_id] = final_count
                    completed_processes += 1
                    print(f"进程 {process_id} 已完成，处理了 {final_count} 个数据点")
            else:
                # 进度更新
                process_id, count = progress_info
                process_progress[process_id] = count
            
            # 定期报告总体进度
            current_time = time.time()
            if current_time - last_report_time >= 30.0:  # 每30秒报告一次
                total_processed = sum(process_progress.values())
                elapsed_time = current_time - start_time
                print(f"总进度: {total_processed} 个数据点已处理，用时 {elapsed_time:.1f} 秒")
                print(f"活跃进程: {len(compute_processes) - completed_processes}/{len(compute_processes)}")
                last_report_time = current_time
                
        except:
            # 超时，检查进程状态
            continue
    
    # 等待所有计算进程完成
    for p in compute_processes:
        p.join()
    
    # 停止写入进程
    write_queue.put(None)  # 发送结束信号
    stop_event.set()
    writer_process.join()
    
    total_time = time.time() - start_time
    total_processed = sum(process_progress.values())
    
    print(f"\n=== NSB算法计算完成 ===")
    print(f"总处理数据点: {total_processed}")
    print(f"总用时: {total_time:.2f} 秒")
    print(f"平均处理速度: {total_processed/total_time:.1f} 点/秒") 
    print(f"结果已保存到: {output_csv_path}")
    print(f"缓存优化统计: {_beam_cache.get_stats()}")
    
    return output_csv_path

def main():
    """主函数：运行NSB多进程数据集生成"""
    print("NSB (Null Steering Beamforming) 多进程数据集生成算法")
    print("=" * 60)
    
    # 默认参数
    data_folder = "data"
    
    # 清理之前的缓存
    _beam_cache.clear_cache()
    
    # 测试不同的角度间隔
    test_configs = [
        ((5, 15), 10),   # 角度间隔(5°,15°), SNR=10dB
        ((5, 15), 0),    # 角度间隔(5°,15°), SNR=0dB  
        ((10, 30), 10),  # 角度间隔(10°,30°), SNR=10dB
        ((10, 30), 0),   # 角度间隔(10°,30°), SNR=0dB
    ]
    
    for angle_interval, snr_db in test_configs:
        print(f"\n开始测试配置: 角度间隔{angle_interval}, SNR={snr_db}dB")
        
        try:
            output_file = run_nsb_realtime_multiprocess(
                data_folder_path=data_folder,
                angle_interval=angle_interval,
                snr_db=snr_db,
                num_processes=24
            )
            print(f"配置完成: {output_file}")
            
        except Exception as e:
            print(f"配置失败: {e}")
            continue
    
    print("\n所有NSB数据集生成完成！")

if __name__ == "__main__":
    main()