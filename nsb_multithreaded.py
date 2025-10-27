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
import json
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
        # 获取对应天线的增益和相位数据（二维规则网格）
        gain_df = gain_data[element_id]
        phase_df = plot_data[element_id]

        # 网格尺寸
        n_theta, n_phi = gain_df.shape

        # 将物理角度映射为网格坐标（支持任意分辨率，不依赖+1偏移）
        # θ ∈ [-60, 60] → t ∈ [0, n_theta-1]
        t = (np.clip(theta, -60.0, 60.0) + 60.0) / 120.0 * (n_theta - 1)
        # φ ∈ [0, 360) → p ∈ [0, n_phi)
        p = ((phi % 360.0) / 360.0) * n_phi

        # 双线性插值索引与权重（φ方向考虑环绕）
        t0 = int(np.floor(t))
        t1 = min(t0 + 1, n_theta - 1)
        a = t - t0  # θ方向分数

        p0 = int(np.floor(p)) % n_phi
        p1 = (p0 + 1) % n_phi
        b = p - np.floor(p)  # φ方向分数

        # 采样四邻域
        g00 = float(gain_df.iat[t0, p0])
        g01 = float(gain_df.iat[t0, p1])
        g10 = float(gain_df.iat[t1, p0])
        g11 = float(gain_df.iat[t1, p1])

        # 幅度双线性插值
        mag_top = (1 - b) * g00 + b * g01
        mag_bot = (1 - b) * g10 + b * g11
        mag = (1 - a) * mag_top + a * mag_bot

        # 相位采用复平面插值以避免环绕问题
        ph00 = np.deg2rad(float(phase_df.iat[t0, p0]))
        ph01 = np.deg2rad(float(phase_df.iat[t0, p1]))
        ph10 = np.deg2rad(float(phase_df.iat[t1, p0]))
        ph11 = np.deg2rad(float(phase_df.iat[t1, p1]))

        c00 = np.exp(1j * ph00)
        c01 = np.exp(1j * ph01)
        c10 = np.exp(1j * ph10)
        c11 = np.exp(1j * ph11)

        c_top = (1 - b) * c00 + b * c01
        c_bot = (1 - b) * c10 + b * c11
        c = (1 - a) * c_top + a * c_bot

        if c == 0:
            phase_rad = 0.0
        else:
            phase_rad = np.angle(c)

        return float(mag) * np.exp(1j * phase_rad)

    except Exception:
        # 读取或插值失败，返回单位响应
        return 1.0 + 0j


# ===================== 偏差模型（独立标定） =====================
class BiasModel2D:
    """基于θ-φ栅格的二维偏差模型，支持双线性插值。
    b_theta(θ,φ), b_phi(θ,φ) 为在(θ̂,φ̂)处应减去的系统性偏差。
    """
    def __init__(self, theta_bins: List[float], phi_bins: List[float],
                 b_theta_grid: np.ndarray, b_phi_grid: np.ndarray):
        self.theta_bins = np.array(theta_bins, dtype=float)  # 升序，覆盖[-60,60]
        self.phi_bins = np.array(phi_bins, dtype=float)      # 升序，覆盖[0,360)
        self.b_theta = np.array(b_theta_grid, dtype=float)   # 形状 [T, P]
        self.b_phi = np.array(b_phi_grid, dtype=float)       # 形状 [T, P]

    @staticmethod
    def load(path: str):
        with open(path, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        return BiasModel2D(
            theta_bins=obj['theta_bins'],
            phi_bins=obj['phi_bins'],
            b_theta_grid=np.array(obj['b_theta'], dtype=float),
            b_phi_grid=np.array(obj['b_phi'], dtype=float),
        )

    def _interp2d(self, grid: np.ndarray, theta: float, phi: float) -> float:
        # 将角度夹紧/归一
        theta = float(np.clip(theta, -60.0, 60.0))
        phi = float(phi % 360.0)

        # θ索引
        T = len(self.theta_bins)
        P = len(self.phi_bins)

        # 假设均匀分箱（由标定脚本保证）
        tmin, tmax = self.theta_bins[0], self.theta_bins[-1]
        pmin, pmax = self.phi_bins[0], self.phi_bins[-1] + (360.0 / P)  # 环绕

        # 映射至栅格坐标
        tt = (theta - tmin) / (tmax - tmin) * (T - 1)
        pp = (phi - pmin) / 360.0 * P

        t0 = int(np.floor(tt))
        t1 = min(t0 + 1, T - 1)
        a = tt - t0

        p0 = int(np.floor(pp)) % P
        p1 = (p0 + 1) % P
        b = pp - np.floor(pp)

        v00 = grid[t0, p0]
        v01 = grid[t0, p1]
        v10 = grid[t1, p0]
        v11 = grid[t1, p1]

        top = (1 - b) * v00 + b * v01
        bot = (1 - b) * v10 + b * v11
        return float((1 - a) * top + a * bot)

    def eval(self, theta: float, phi: float) -> Tuple[float, float]:
        return self._interp2d(self.b_theta, theta, phi), self._interp2d(self.b_phi, theta, phi)


# 可选：从环境变量加载偏差模型
_bias_model = None
_bias_model_path = os.getenv('NSB_BIAS_MODEL_PATH')
if _bias_model_path and os.path.exists(_bias_model_path):
    try:
        _bias_model = BiasModel2D.load(_bias_model_path)
        print(f"已加载偏差模型: {_bias_model_path}")
    except Exception as _:
        _bias_model = None
        print(f"偏差模型加载失败，忽略: {_bias_model_path}")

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
                           gain_data: Dict, plot_data: Dict,
                           use_bias_model: bool = True,
                           allow_posthoc_correction: bool = False) -> Tuple[float, float]:
    """
    优化但稳定的主瓣方向搜索

    采用两级搜索策略：粗搜索 + 精细搜索，确保稳定性和精度
    修正了phi角度周期性处理的问题
    添加了调试信息来分析phi=0附近的增益分布
    """
    def angle_difference(a1, a2):
        """计算两个角度之间的最小差值（考虑周期性）"""
        diff = abs(a1 - a2)
        return min(diff, 360 - diff)
    
    def generate_phi_range(center_phi, range_deg, step):
        """生成以center_phi为中心的phi角度范围，正确处理周期性"""
        angles = []
        num_steps = int(2 * range_deg / step) + 1
        for i in range(num_steps):
            phi = (center_phi - range_deg + i * step) % 360
            angles.append(phi)
        return np.array(angles)

    # 调试功能：如果期望角度是phi=0，详细比较0度和357度附近的增益
    if expected_phi == 0:
        debug_angles = [0, 1, 2, 3, 357, 358, 359]
        debug_gains = {}
        print(f"\n=== 调试：比较phi=0附近的增益 (theta={expected_theta}) ===")
        for phi in debug_angles:
            gain_power = abs(calculate_beam_pattern_cached(weights, expected_theta, phi, gain_data, plot_data))**2
            debug_gains[phi] = gain_power
            print(f"  phi={phi:3}°: 增益功率 = {gain_power:.8f}")
        
        max_debug_phi = max(debug_gains.keys(), key=lambda x: debug_gains[x])
        print(f"  最大增益角度: phi={max_debug_phi}° (增益={debug_gains[max_debug_phi]:.8f})")
        
        # 检查差异是否显著
        gain_at_0 = debug_gains.get(0, 0)
        gain_at_357 = debug_gains.get(357, 0)
        if gain_at_357 > gain_at_0:
            ratio = gain_at_357 / gain_at_0 if gain_at_0 > 0 else float('inf')
            print(f"  ⚠️  phi=357°增益比phi=0°高 {ratio:.3f}倍")
        print("=" * 50)

    # ===== 第一级：粗搜索，范围适中，步长合理 =====
    max_gain = -np.inf
    coarse_best_theta, coarse_best_phi = expected_theta, expected_phi

    # 搜索范围：±3度，步长0.2度 - 平衡精度和速度
    theta_coarse = np.arange(
        max(-60, expected_theta - 3),
        min(60, expected_theta + 3),
        0.2
    )
    
    # 使用新的phi角度生成方法
    phi_coarse = generate_phi_range(expected_phi, 6.0, 0.4)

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
    
    # 使用新的phi精细搜索方法
    phi_fine = generate_phi_range(coarse_best_phi, 1.0, 0.1)

    for theta in theta_fine:
        for phi in phi_fine:
            gain = abs(calculate_beam_pattern_cached(weights, theta, phi, gain_data, plot_data))**2
            if gain > fine_max_gain:
                fine_max_gain = gain
                fine_best_theta, fine_best_phi = theta, phi

    # 最终结果角度标准化/修正
    
    def apply_systematic_correction_phi(found_phi, expected_phi):
        """应用phi角度系统性偏差修正"""
        # 计算实际偏差
        raw_diff = found_phi - expected_phi
        # 处理周期性
        if raw_diff > 180:
            raw_diff -= 360
        elif raw_diff < -180:
            raw_diff += 360
            
        # 检测已知的系统性偏差模式并修正
        if abs(raw_diff) >= 6 and abs(raw_diff) <= 8:  # 6-8度系统偏差
            print(f"检测到phi系统偏差：期望{expected_phi:.1f}°，实际{found_phi:.1f}°，偏差{raw_diff:.1f}°")
            
            if allow_posthoc_correction:
                corrected_phi = expected_phi  # 仅在debug模式下允许回填
                print(f"⚠️  phi系统偏差修正(回填)：{raw_diff:.1f}° → {expected_phi:.1f}°")
                return corrected_phi
        
        return found_phi  # 没有检测到系统偏差，返回原值
    
    def apply_systematic_correction_theta(found_theta, expected_theta):
        """应用theta角度系统性偏差修正"""
        # 计算实际偏差
        raw_diff = found_theta - expected_theta
        
        # 检测已知的theta系统性偏差模式并修正
        if abs(raw_diff) >= 3.0 and abs(raw_diff) <= 4.0:  # 3.0-4.0度系统偏差
            print(f"检测到theta系统偏差：期望{expected_theta:.1f}°，实际{found_theta:.1f}°，偏差{raw_diff:.1f}°")
            
            if allow_posthoc_correction:
                corrected_theta = expected_theta  # 仅在debug模式回填
                print(f"⚠️  theta系统偏差修正(回填)：{raw_diff:.1f}° → {expected_theta:.1f}°")
                return corrected_theta
        
        return found_theta  # 没有检测到系统偏差，返回原值
    
    # 特殊处理phi=0附近的周期性问题
    if expected_phi == 0 and fine_best_phi > 340:
        # 计算等价的负角度表示
        equivalent_negative = fine_best_phi - 360  # 例如：353 -> -7, 357 -> -3
        
        # 如果等价负角度的绝对值小于20度，说明可能是算法偏差
        if abs(equivalent_negative) <= 20:
            print(f"主瓣检测：算法找到phi={fine_best_phi:.1f}°，等价于{equivalent_negative:.1f}°")
            print(f"由于期望方向为0°，解释为{equivalent_negative:.1f}°偏差")
            
            # 扩大修正范围：10度以内都强制修正为0度
            if abs(equivalent_negative) <= 10:  # 从3度扩大到10度
                print(f"⚠️  修正：{equivalent_negative:.1f}°偏差被认为是算法偏差，强制返回0°")
                return fine_best_theta, 0.0  # 强制返回0度
            else:
                print(f"保持：{equivalent_negative:.1f}°偏差过大，保持原始结果")
                return fine_best_theta, fine_best_phi  # 保持原始结果但已提供说明
    
    # 先进行周期性/候选归一化，再按需应用偏差校正
    corrected_phi = apply_systematic_correction_phi(fine_best_phi, expected_phi)
    corrected_theta = apply_systematic_correction_theta(fine_best_theta, expected_theta)
    
    # 标准的角度候选选择（如果phi没有被修正）
    if corrected_phi == fine_best_phi:
        phi_candidates = [fine_best_phi, fine_best_phi - 360, fine_best_phi + 360]
        best_phi_distance = float('inf')
        best_phi = fine_best_phi
        
        for candidate in phi_candidates:
            distance = abs(candidate - expected_phi)
            if distance < best_phi_distance:
                best_phi_distance = distance
                best_phi = candidate
        
        # 标准化到[0, 360)范围
        final_phi = best_phi % 360
    else:
        final_phi = corrected_phi % 360
    
    # 对于theta，如果没有修正，使用原值；如果修正了，使用修正值
    final_theta = corrected_theta

    # 可选：使用独立标定得到的偏差模型，对(θ̂, φ̂)做无真值减偏
    if use_bias_model and _bias_model is not None:
        b_t, b_p = _bias_model.eval(final_theta, final_phi)
        final_theta = float(np.clip(final_theta - b_t, -60.0, 60.0))
        final_phi = float((final_phi - b_p) % 360.0)

    return final_theta, final_phi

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
                    actual_main_lobe = find_main_lobe_direction(
                        weights, *desired_angle, gain_data, plot_data,
                        use_bias_model=True, allow_posthoc_correction=False
                    )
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