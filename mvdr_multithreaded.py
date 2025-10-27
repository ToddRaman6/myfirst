import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
import warnings
import os
import multiprocessing as mp
from multiprocessing import Lock, Process, Queue
import time
import threading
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

def calculate_mvdr_weights(a_soi: np.ndarray, a_soa1: np.ndarray, a_soa2: np.ndarray, P_n: float) -> np.ndarray:
    """
    计算MVDR波束形成权值
    
    参数:
    a_soi: 期望信号导向矢量 (9×1)
    a_soa1: 干扰信号1导向矢量 (9×1)  
    a_soa2: 干扰信号2导向矢量 (9×1)
    P_n: 噪声功率
    
    返回:
    MVDR权值向量 (9×1)
    """
    # MVDR算法：假设信号功率都为1，构建协方差矩阵
    # 期望信号功率
    P_soi = 1.0
    # 干扰信号功率
    P_soa1 = P_soa2 = 1.0

    # 构建信号协方差矩阵 R_s = P_soi * a_soi * a_soi^H + P_soa1 * a_soa1 * a_soa1^H + P_soa2 * a_soa2 * a_soa2^H
    R_s = (P_soi * np.outer(a_soi, a_soi.conj()) +
           P_soa1 * np.outer(a_soa1, a_soa1.conj()) +
           P_soa2 * np.outer(a_soa2, a_soa2.conj()))

    # 噪声协方差矩阵 R_nn = P_n * I (9×9)
    R_nn = P_n * np.eye(9)

    # 总协方差矩阵 R_xx = R_s + R_nn (9×9)
    R_xx = R_s + R_nn
    
    try:
        # MVDR波束形成权值计算：w = (R_xx^(-1) * a_soi) / (a_soi^H * R_xx^(-1) * a_soi)
        R_xx_inv = np.linalg.inv(R_xx)
        numerator = R_xx_inv @ a_soi
        denominator = a_soi.conj().T @ R_xx_inv @ a_soi

        # 添加数值稳定性检查
        if abs(denominator) < 1e-12:
            denominator += 1e-12

        w_mvdr = numerator / denominator
        
        return w_mvdr
    except np.linalg.LinAlgError:
        # 如果矩阵奇异，使用伪逆
        R_xx_pinv = np.linalg.pinv(R_xx)
        numerator = R_xx_pinv @ a_soi
        denominator = a_soi.conj().T @ R_xx_pinv @ a_soi
        w_mvdr = numerator / (denominator + 1e-10)
        return w_mvdr

def calculate_beam_pattern(weights: np.ndarray, theta: float, phi: float, 
                         gain_data: Dict, plot_data: Dict) -> complex:
    """计算给定角度的波束方向图值"""
    steering_vec = calculate_steering_vector(theta, phi, gain_data, plot_data)
    return weights.conj().T @ steering_vec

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

# def find_main_lobe_direction(weights: np.ndarray, expected_theta: float, expected_phi: float,
#                            gain_data: Dict, plot_data: Dict) -> Tuple[float, float]:
#     """寻找主瓣方向"""
#     max_gain = -np.inf
#     best_theta, best_phi = expected_theta, expected_phi
    
#     # 在期望方向附近搜索主瓣
#     theta_range = np.arange(max(-60, expected_theta-5), min(60, expected_theta+5), 0.5)
#     phi_range = np.arange((expected_phi-10) % 360, (expected_phi+10) % 360, 1.0)
    
#     for theta in theta_range:
#         for phi in phi_range:
#             gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#             if gain > max_gain:
#                 max_gain = gain
#                 best_theta, best_phi = theta, phi
    
#     return best_theta, best_phi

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
        from concurrent.futures import ThreadPoolExecutor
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

# import numpy as np
# import pandas as pd
# from typing import Tuple, List, Dict
# from scipy.optimize import minimize_scalar, minimize, differential_evolution
# import warnings
# warnings.filterwarnings('ignore')

# def find_null_directions(weights: np.ndarray, interference_angles: List[Tuple[float, float]],
#                       gain_data: Dict, plot_data: Dict) -> List[Tuple[float, float]]:
#   """
#   优化的零陷方向搜索函数（替换原函数）
  
#   采用多级搜索策略提高精度：
#   1. 粗网格搜索 - 快速定位大致区域
#   2. 精细网格搜索 - 在粗搜索结果附近细化
#   3. 自适应局部搜索 - 动态步长优化
#   4. 数值优化 - 最终精确定位
  
#   参数:
#   weights: MVDR权值向量
#   interference_angles: 期望的干扰信号角度列表
#   gain_data: 增益数据字典
#   plot_data: 相位数据字典
  
#   返回:
#   优化后的零陷方向列表
#   """
#   null_directions = []
  
#   for expected_theta, expected_phi in interference_angles:
#       # ===== 第一级：粗网格搜索 =====
#       # 扩大搜索范围，减小步长以提高覆盖率
#       coarse_min_gain = np.inf
#       coarse_best_theta, coarse_best_phi = expected_theta, expected_phi
      
#       # 粗搜索：范围±6度，步长0.8度
#       theta_coarse = np.arange(
#           max(-60, expected_theta - 6), 
#           min(60, expected_theta + 6), 
#           0.8
#       )
#       phi_coarse = np.arange(
#           (expected_phi - 12) % 360, 
#           (expected_phi + 12) % 360, 
#           1.5
#       )
      
#       for theta in theta_coarse:
#           for phi in phi_coarse:
#               gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#               if gain < coarse_min_gain:
#                   coarse_min_gain = gain
#                   coarse_best_theta, coarse_best_phi = theta, phi
      
#       # ===== 第二级：精细网格搜索 =====
#       # 在粗搜索结果附近进行高精度搜索
#       fine_min_gain = np.inf
#       fine_best_theta, fine_best_phi = coarse_best_theta, coarse_best_phi
      
#       # 精细搜索：范围±2度，步长0.05度
#       theta_fine = np.arange(
#           max(-60, coarse_best_theta - 2), 
#           min(60, coarse_best_theta + 2), 
#           0.05
#       )
#       phi_fine = np.arange(
#           (coarse_best_phi - 4) % 360, 
#           (coarse_best_phi + 4) % 360, 
#           0.1
#       )
      
#       for theta in theta_fine:
#           for phi in phi_fine:
#               gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#               if gain < fine_min_gain:
#                   fine_min_gain = gain
#                   fine_best_theta, fine_best_phi = theta, phi
      
#       # ===== 第三级：自适应局部搜索 =====
#       adaptive_best_theta, adaptive_best_phi = fine_best_theta, fine_best_phi
#       adaptive_min_gain = fine_min_gain
      
#       # 8方向自适应搜索
#       step_size = 0.02
#       for iteration in range(8):  # 最多8次迭代
#           improved = False
          
#           # 8个搜索方向
#           search_directions = [
#               (step_size, 0), (-step_size, 0),
#               (0, step_size), (0, -step_size),
#               (step_size, step_size), (-step_size, -step_size),
#               (step_size, -step_size), (-step_size, step_size)
#           ]
          
#           for d_theta, d_phi in search_directions:
#               test_theta = np.clip(adaptive_best_theta + d_theta, -60, 60)
#               test_phi = (adaptive_best_phi + d_phi) % 360
              
#               gain = abs(calculate_beam_pattern(weights, test_theta, test_phi, gain_data, plot_data))**2
#               if gain < adaptive_min_gain:
#                   adaptive_min_gain = gain
#                   adaptive_best_theta, adaptive_best_phi = test_theta, test_phi
#                   improved = True
          
#           if not improved:
#               step_size *= 0.6  # 减小步长
#               if step_size < 0.005:  # 步长过小时停止
#                   break
      
#       # ===== 第四级：数值优化 =====
#       def objective_function(angles):
#           theta, phi = angles
#           theta = np.clip(theta, -60, 60)
#           phi = phi % 360
#           gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#           return gain
      
#       # 尝试多种优化方法
#       final_theta, final_phi = adaptive_best_theta, adaptive_best_phi
#       final_min_gain = adaptive_min_gain
      
#       optimization_methods = [
#           ('Nelder-Mead', {'xatol': 0.001, 'fatol': 1e-12, 'maxiter': 150}),
#           ('Powell', {'xtol': 0.001, 'ftol': 1e-12, 'maxiter': 150})
#       ]
      
#       for method_name, options in optimization_methods:
#           try:
#               result = minimize(
#                   objective_function,
#                   [adaptive_best_theta, adaptive_best_phi],
#                   method=method_name,
#                   options=options
#               )
              
#               if result.success and result.fun < final_min_gain:
#                   final_min_gain = result.fun
#                   final_theta, final_phi = result.x
#                   final_theta = np.clip(final_theta, -60, 60)
#                   final_phi = final_phi % 360
#                   break  # 找到更好的解就停止
                  
#           except Exception:
#               continue
      
#       # 如果数值优化效果不好，尝试全局优化
#       if final_min_gain > adaptive_min_gain * 0.5:  # 如果改善不明显
#           try:
#               bounds = [
#                   (max(-60, adaptive_best_theta - 1), min(60, adaptive_best_theta + 1)),
#                   (adaptive_best_phi - 2, adaptive_best_phi + 2)
#               ]
              
#               global_result = differential_evolution(
#                   objective_function,
#                   bounds,
#                   seed=42,
#                   maxiter=80,
#                   tol=1e-10,
#                   atol=1e-12
#               )
              
#               if global_result.success and global_result.fun < final_min_gain:
#                   final_min_gain = global_result.fun
#                   final_theta, final_phi = global_result.x
#                   final_theta = np.clip(final_theta, -60, 60)
#                   final_phi = final_phi % 360
                  
#           except Exception:
#               pass  # 如果全局优化失败，使用之前的结果
      
#       null_directions.append((final_theta, final_phi))
  
#   return null_directions

# def find_main_lobe_direction(weights: np.ndarray, expected_theta: float, expected_phi: float,
#                          gain_data: Dict, plot_data: Dict) -> Tuple[float, float]:
#   """
#   优化的主瓣方向搜索函数（替换原函数）
  
#   采用类似的多级搜索策略，但目标是最大化增益
  
#   参数:
#   weights: MVDR权值向量
#   expected_theta: 期望的theta角度
#   expected_phi: 期望的phi角度
#   gain_data: 增益数据字典
#   plot_data: 相位数据字典
  
#   返回:
#   优化后的主瓣方向 (theta, phi)
#   """
#   # ===== 第一级：粗搜索 =====
#   max_gain = -np.inf
#   coarse_best_theta, coarse_best_phi = expected_theta, expected_phi
  
#   # 粗搜索：范围±4度，步长0.15度
#   theta_range = np.arange(
#       max(-60, expected_theta - 4), 
#       min(60, expected_theta + 4), 
#       0.15
#   )
#   phi_range = np.arange(
#       (expected_phi - 8) % 360, 
#       (expected_phi + 8) % 360, 
#       0.3
#   )
  
#   for theta in theta_range:
#       for phi in phi_range:
#           gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#           if gain > max_gain:
#               max_gain = gain
#               coarse_best_theta, coarse_best_phi = theta, phi
  
#   # ===== 第二级：精细搜索 =====
#   fine_max_gain = max_gain
#   fine_best_theta, fine_best_phi = coarse_best_theta, coarse_best_phi
  
#   # 精细搜索：范围±1度，步长0.02度
#   theta_fine = np.arange(
#       max(-60, coarse_best_theta - 1), 
#       min(60, coarse_best_theta + 1), 
#       0.02
#   )
#   phi_fine = np.arange(
#       (coarse_best_phi - 2) % 360, 
#       (coarse_best_phi + 2) % 360, 
#       0.05
#   )
  
#   for theta in theta_fine:
#       for phi in phi_fine:
#           gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#           if gain > fine_max_gain:
#               fine_max_gain = gain
#               fine_best_theta, fine_best_phi = theta, phi
  
#   # ===== 第三级：自适应搜索 =====
#   adaptive_best_theta, adaptive_best_phi = fine_best_theta, fine_best_phi
#   adaptive_max_gain = fine_max_gain
  
#   step_size = 0.01
#   for iteration in range(6):
#       improved = False
      
#       # 8方向搜索
#       for d_theta, d_phi in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size),
#                             (step_size, step_size), (-step_size, -step_size),
#                             (step_size, -step_size), (-step_size, step_size)]:
#           test_theta = np.clip(adaptive_best_theta + d_theta, -60, 60)
#           test_phi = (adaptive_best_phi + d_phi) % 360
          
#           gain = abs(calculate_beam_pattern(weights, test_theta, test_phi, gain_data, plot_data))**2
#           if gain > adaptive_max_gain:
#               adaptive_max_gain = gain
#               adaptive_best_theta, adaptive_best_phi = test_theta, test_phi
#               improved = True
      
#       if not improved:
#           step_size *= 0.7
#           if step_size < 0.002:
#               break
  
#   # ===== 第四级：数值优化（最大化） =====
#   def objective_function(angles):
#       theta, phi = angles
#       theta = np.clip(theta, -60, 60)
#       phi = phi % 360
#       gain = abs(calculate_beam_pattern(weights, theta, phi, gain_data, plot_data))**2
#       return -gain  # 负号用于最大化
  
#   final_theta, final_phi = adaptive_best_theta, adaptive_best_phi
  
#   try:
#       result = minimize(
#           objective_function,
#           [adaptive_best_theta, adaptive_best_phi],
#           method='Nelder-Mead',
#           options={'xatol': 0.0005, 'fatol': 1e-12, 'maxiter': 150}
#       )
      
#       if result.success:
#           final_theta, final_phi = result.x
#           final_theta = np.clip(final_theta, -60, 60)
#           final_phi = final_phi % 360
          
#   except Exception:
#       # 如果优化失败，使用自适应搜索结果
#       pass
  
#   return final_theta, final_phi

# 辅助函数：计算零陷深度（可选，用于性能评估）
def calculate_null_depth(weights: np.ndarray, null_angle: Tuple[float, float],
                      gain_data: Dict, plot_data: Dict) -> float:
  """
  计算零陷深度（dB）
  
  参数:
  weights: 权值向量
  null_angle: 零陷角度 (theta, phi)
  gain_data: 增益数据
  plot_data: 相位数据
  
  返回:
  零陷深度（dB，负值表示抑制程度）
  """
  gain = abs(calculate_beam_pattern(weights, null_angle[0], null_angle[1], gain_data, plot_data))**2
  # 避免log(0)，设置合理下限
  if gain < 1e-15:
      return -150.0
  return 10 * np.log10(gain)

# 性能评估函数（可选）
def evaluate_null_performance(weights: np.ndarray, interference_angles: List[Tuple[float, float]],
                           gain_data: Dict, plot_data: Dict, verbose: bool = False) -> Dict:
  """
  评估零陷搜索性能（可选函数，用于调试和性能分析）
  
  参数:
  weights: 权值向量
  interference_angles: 干扰角度列表
  gain_data: 增益数据
  plot_data: 相位数据
  verbose: 是否输出详细信息
  
  返回:
  性能指标字典
  """
  found_nulls = find_null_directions(weights, interference_angles, gain_data, plot_data)
  
  performance = {
      'angle_errors': [],
      'null_depths': [],
      'expected_angles': interference_angles,
      'found_angles': found_nulls
  }
  
  for i, (expected, found) in enumerate(zip(interference_angles, found_nulls)):
      # 计算角度误差
      error_theta = abs(found[0] - expected[0])
      error_phi = abs(found[1] - expected[1])
      if error_phi > 180:
          error_phi = 360 - error_phi
      total_error = np.sqrt(error_theta**2 + error_phi**2)
      performance['angle_errors'].append(total_error)
      
      # 计算零陷深度
      null_depth = calculate_null_depth(weights, found, gain_data, plot_data)
      performance['null_depths'].append(null_depth)
      
      if verbose:
          print(f"零陷{i+1}: 期望({expected[0]:.1f}°, {expected[1]:.1f}°) -> "
                f"实际({found[0]:.4f}°, {found[1]:.4f}°), "
                f"误差: {total_error:.4f}°, 深度: {null_depth:.1f}dB")
  
  # 统计指标
  performance['mean_angle_error'] = np.mean(performance['angle_errors'])
  performance['max_angle_error'] = np.max(performance['angle_errors'])
  performance['mean_null_depth'] = np.mean(performance['null_depths'])
  performance['min_null_depth'] = np.min(performance['null_depths'])
  
  if verbose:
      print(f"\n性能总结:")
      print(f"  平均角度误差: {performance['mean_angle_error']:.4f}°")
      print(f"  最大角度误差: {performance['max_angle_error']:.4f}°") 
      print(f"  平均零陷深度: {performance['mean_null_depth']:.1f}dB")
      print(f"  最小零陷深度: {performance['min_null_depth']:.1f}dB")
  
  return performance

# 使用示例和测试代码
def test_optimized_functions():
  """测试优化后的函数"""
  print("=== 测试优化后的零陷和主瓣搜索函数 ===")
  
  # 模拟测试数据
  np.random.seed(42)
  weights = np.random.random(9) + 1j * np.random.random(9)
  interference_angles = [(15.0, 60.0), (-25.0, 150.0)]
  desired_angle = (0.0, 90.0)
  gain_data = {}  # 在实际使用中替换为真实数据
  plot_data = {}  # 在实际使用中替换为真实数据
  
  print("测试配置:")
  print(f"  期望主瓣角度: {desired_angle}")
  print(f"  干扰角度: {interference_angles}")
  
  # 测试主瓣搜索
  import time
  start_time = time.time()
  found_main_lobe = find_main_lobe_direction(weights, *desired_angle, gain_data, plot_data)
  main_lobe_time = time.time() - start_time
  
  main_lobe_error = np.sqrt((found_main_lobe[0] - desired_angle[0])**2 + 
                           (found_main_lobe[1] - desired_angle[1])**2)
  
  print(f"\n主瓣搜索结果:")
  print(f"  期望: ({desired_angle[0]:.1f}°, {desired_angle[1]:.1f}°)")
  print(f"  实际: ({found_main_lobe[0]:.4f}°, {found_main_lobe[1]:.4f}°)")
  print(f"  误差: {main_lobe_error:.4f}°")
  print(f"  用时: {main_lobe_time:.3f}秒")
  
  # 测试零陷搜索
  start_time = time.time()
  performance = evaluate_null_performance(weights, interference_angles, gain_data, plot_data, verbose=True)
  null_time = time.time() - start_time
  
  print(f"\n零陷搜索总用时: {null_time:.3f}秒")
  
  return performance

# if __name__ == "__main__":
#   test_optimized_functions()

def calculate_sinr_optimized(weights: np.ndarray, desired_angle: Tuple[float, float],
                           interference_angles: List[Tuple[float, float]], P_n: float,
                           gain_data: Dict, plot_data: Dict) -> float:
    """
    优化的SINR信干噪比计算 (基于MVDR理论)

    SINR_output = (期望信号输出功率) / (干扰信号输出功率 + 噪声输出功率)

    理论基础:
    - 期望信号输出功率: P_s * |w^H * a_s|^2
    - 干扰信号输出功率: Σ P_i * |w^H * a_i|^2
    - 噪声输出功率: σ_n^2 * w^H * w

    优化点:
    1. 批量计算beam pattern减少重复计算
    2. 使用缓存版本提升性能
    3. 改进数值稳定性和边界处理
    4. 添加SINR合理性检查
    """
    # 信号功率设置 (归一化，所有信号功率设为1)
    P_signal = 1.0

    # 批量计算所有角度的beam pattern响应
    all_angles = [desired_angle] + interference_angles
    responses = []

    for angle in all_angles:
        response = calculate_beam_pattern_cached(weights, *angle, gain_data, plot_data)
        responses.append(response)

    # 期望信号功率 (第一个响应)
    signal_power = P_signal * abs(responses[0])**2

    # 干扰信号功率 (剩余响应的累加)
    interference_power = sum(P_signal * abs(resp)**2 for resp in responses[1:])

    # 噪声输出功率: σ_n^2 * ||w||^2
    # P_n 已经是噪声方差，直接乘以权值范数的平方
    weights_norm_sq = np.sum(abs(weights)**2)
    noise_power = P_n * weights_norm_sq

    # 计算总干扰加噪声功率
    total_interference_noise = interference_power + noise_power

    # 数值稳定性和边界处理
    min_power_threshold = 1e-15

    # 检查分母是否过小
    if total_interference_noise < min_power_threshold:
        # 理想情况：几乎完美的零陷和很小的噪声
        return 80.0  # 返回高但合理的SINR值

    # 检查信号功率是否过小
    if signal_power < min_power_threshold:
        # 主瓣指向有问题或权值异常
        return -80.0  # 返回低SINR值

    # 计算线性SINR
    sinr_linear = signal_power / total_interference_noise

    # SINR合理性检查 (通常MVDR算法SINR在-20dB到50dB之间)
    sinr_db = 10 * np.log10(sinr_linear)

    # 限制SINR范围，防止极端值影响统计
    sinr_db = np.clip(sinr_db, -50.0, 60.0)

    return sinr_db

# 保持向后兼容
def calculate_sinr(weights: np.ndarray, desired_angle: Tuple[float, float],
                  interference_angles: List[Tuple[float, float]], P_n: float,
                  gain_data: Dict, plot_data: Dict) -> float:
    """向后兼容的SINR计算函数"""
    return calculate_sinr_optimized(weights, desired_angle, interference_angles, P_n, gain_data, plot_data)

def csv_writer_worker(write_queue: Queue, output_csv_path: str, file_lock: Lock, stop_event):
    """
    专门负责CSV文件写入的工作进程
    
    参数:
    write_queue: 写入队列
    output_csv_path: 输出文件路径
    file_lock: 文件锁
    stop_event: 停止事件
    """
    
    # 创建CSV文件头
    csv_columns = [
        # 三个信号的角度信息
        'signal1_theta', 'signal1_phi',
        'signal2_theta', 'signal2_phi', 
        'signal3_theta', 'signal3_phi',
        'desired_signal_index',  # 哪个信号是期望信号 (0, 1, 2)
    ]
    
    # 9个天线的实部和虚部权值 (18个值)
    for i in range(9):
        csv_columns.extend([f'antenna_{i+1}_real', f'antenna_{i+1}_imag'])
    
    # 性能指标
    csv_columns.extend([
        'main_lobe_theta_actual', 'main_lobe_phi_actual',
        'main_lobe_theta_error', 'main_lobe_phi_error',
        'null1_theta_actual', 'null1_phi_actual', 
        'null1_theta_error', 'null1_phi_error',
        'null2_theta_actual', 'null2_phi_actual',
        'null2_theta_error', 'null2_phi_error',
        'sinr_db'
    ])
    
    # 初始化CSV文件
    with file_lock:
        with open(output_csv_path, 'w', encoding='utf-8') as csv_file:
            csv_file.write(','.join(csv_columns) + '\n')
    
    written_count = 0
    batch_buffer = []
    batch_size = 100  # 每100条记录批量写入一次
    
    print("CSV写入进程已启动，开始实时写入数据...")
    
    while not stop_event.is_set() or not write_queue.empty():
        try:
            # 从队列获取数据，设置超时避免无限等待
            result_data = write_queue.get(timeout=1)
            
            if result_data is None:  # 结束信号
                break
                
            batch_buffer.append(result_data)
            
            # 当缓冲区达到批量大小或者是最后的数据时，执行写入
            if len(batch_buffer) >= batch_size:
                with file_lock:
                    with open(output_csv_path, 'a', encoding='utf-8') as csv_file:
                        for result in batch_buffer:
                            csv_row = []
                            
                            # 三个信号的角度
                            for angle in result['angles']:
                                csv_row.extend([angle[0], angle[1]])
                            
                            # 期望信号索引
                            csv_row.append(result['desired_idx'])
                            
                            # 18个权值（9个实部 + 9个虚部）
                            for i in range(9):
                                csv_row.extend([result['weights_real'][i], result['weights_imag'][i]])
                            
                            # 主瓣信息
                            csv_row.extend([
                                result['actual_main_lobe'][0], result['actual_main_lobe'][1],
                                result['main_lobe_error_theta'], result['main_lobe_error_phi']
                            ])
                            
                            # 两个零陷信息
                            for i, (actual_null, null_error) in enumerate(zip(result['actual_nulls'], result['null_errors'])):
                                csv_row.extend([
                                    actual_null[0], actual_null[1],
                                    null_error[0], null_error[1]
                                ])
                            
                            # SINR
                            csv_row.append(result['sinr'])
                            
                            # 写入CSV文件
                            csv_file.write(','.join(map(str, csv_row)) + '\n')
                
                written_count += len(batch_buffer)
                print(f"实时写入：已写入 {written_count} 条记录")
                batch_buffer = []  # 清空缓冲区
                
        except:
            # 超时或其他异常，继续循环
            continue
    
    # 写入剩余的缓冲数据
    if batch_buffer:
        with file_lock:
            with open(output_csv_path, 'a', encoding='utf-8') as csv_file:
                for result in batch_buffer:
                    csv_row = []
                    
                    # 三个信号的角度
                    for angle in result['angles']:
                        csv_row.extend([angle[0], angle[1]])
                    
                    # 期望信号索引
                    csv_row.append(result['desired_idx'])
                    
                    # 18个权值（9个实部 + 9个虚部）
                    for i in range(9):
                        csv_row.extend([result['weights_real'][i], result['weights_imag'][i]])
                    
                    # 主瓣信息
                    csv_row.extend([
                        result['actual_main_lobe'][0], result['actual_main_lobe'][1],
                        result['main_lobe_error_theta'], result['main_lobe_error_phi']
                    ])
                    
                    # 两个零陷信息
                    for i, (actual_null, null_error) in enumerate(zip(result['actual_nulls'], result['null_errors'])):
                        csv_row.extend([
                            actual_null[0], actual_null[1],
                            null_error[0], null_error[1]
                        ])
                    
                    # SINR
                    csv_row.append(result['sinr'])
                    
                    # 写入CSV文件
                    csv_file.write(','.join(map(str, csv_row)) + '\n')
        
        written_count += len(batch_buffer)
    
    print(f"CSV写入进程结束，总共写入 {written_count} 条记录")

def process_theta_segment_realtime(process_id: int, theta_segment: List[float], 
                                 phi_values: np.ndarray, angle_interval: Tuple[float, float],
                                 snr_db: float, gain_data: Dict, plot_data: Dict,
                                 write_queue: Queue, progress_queue: Queue):
    """
    处理特定theta角度段的计算任务（实时输出版本）
    
    参数:
    process_id: 进程ID
    theta_segment: 分配给该进程的theta角度列表
    phi_values: phi角度数组
    angle_interval: 角度间隔
    snr_db: 信噪比
    gain_data: 增益数据
    plot_data: 相位数据
    write_queue: 写入队列（实时输出）
    progress_queue: 进度队列
    """
    
    theta_interval, phi_interval = angle_interval
    # 正确的SNR到噪声功率转换：假设信号功率为1，则P_n = 1/SNR_linear
    P_n = 1.0 / (10 ** (snr_db / 10.0))
    
    processed_count = 0
    
    print(f"进程 {process_id} 开始处理 {len(theta_segment)} 个theta值")
    
    for theta_base in theta_segment:
        for phi_base in phi_values:
            # 生成三个信号的角度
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
                # 跳过这个配置，因为MVDR需要期望信号+两个干扰信号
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
                
                # 计算MVDR权值
                weights = calculate_mvdr_weights(a_soi, a_soa1, a_soa2, P_n)
                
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
                sinr = calculate_sinr(weights, desired_angle, interference_angles, P_n, gain_data, plot_data)
                
                # 准备结果数据
                result_data = {
                    'angles': final_angles,
                    'desired_idx': desired_idx,
                    'weights_real': weights_real,
                    'weights_imag': weights_imag,
                    'actual_main_lobe': actual_main_lobe,
                    'main_lobe_error_theta': main_lobe_error_theta,
                    'main_lobe_error_phi': main_lobe_error_phi,
                    'actual_nulls': actual_nulls,
                    'null_errors': null_errors,
                    'sinr': sinr
                }
                
                # 立即将结果放入写入队列（实时输出）
                write_queue.put(result_data)
                
                # 每处理1000个数据点发送一次进度更新
                if processed_count % 1000 == 0:
                    progress_queue.put((process_id, processed_count))
    
    # 发送完成信号
    progress_queue.put((process_id, processed_count, True))  # 完成标志
    print(f"进程 {process_id} 完成，共处理 {processed_count} 个数据点")

def mutual_coupling_mvdr_algorithm_realtime(
    data_folder_path: str,
    angle_interval: Tuple[float, float] = (5.0, 15.0),
    snr_db: float = 0.0,
    output_csv_path: str = "mvdr_results.csv",
    num_processes: int = 12
) -> Dict:
    """
    实时输出版本的多进程MVDR波束形成算法
    
    参数:
    data_folder_path: 包含1_re_mag.csv到9_re_mag.csv和1_re_phase.csv到9_re_phase.csv文件的data文件夹路径
    angle_interval: 信号间角度间隔 (theta_interval, phi_interval)，默认(5°,15°)
    snr_db: 信噪比，默认0dB，可选0或10
    output_csv_path: 输出CSV文件路径
    num_processes: 进程数量，默认12
    
    返回:
    包含所有计算结果的字典
    """
    
    # 验证SNR参数
    if snr_db not in [0, 10]:
        raise ValueError("SNR必须为0dB或10dB")
    
    print(f"开始实时多进程MVDR算法计算，使用 {num_processes} 个进程")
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
    
    print("开始实时监控计算进度...")
    
    while completed_processes < len(compute_processes):
        try:
            progress_info = progress_queue.get(timeout=10)
            
            if len(progress_info) == 3:  # 完成信号
                process_id, final_count, is_complete = progress_info
                if is_complete:
                    completed_processes += 1
                    process_progress[process_id] = final_count
                    elapsed_time = time.time() - start_time
                    print(f"进程 {process_id} 完成，处理了 {final_count} 个数据点，"
                          f"已完成 {completed_processes}/{len(compute_processes)} 个进程，"
                          f"用时 {elapsed_time:.1f}s")
            else:  # 进度更新
                process_id, count = progress_info
                process_progress[process_id] = count
                total_processed = sum(process_progress.values())
                elapsed_time = time.time() - start_time
                print(f"实时进度：已处理 {total_processed} 个数据点，用时 {elapsed_time:.1f}s")
                
        except:
            # 超时，继续等待
            continue
    
    # 等待所有计算进程结束
    for p in compute_processes:
        p.join()
    
    print("所有计算进程已完成，等待写入进程完成...")
    
    # 等待写入队列清空
    while not write_queue.empty():
        time.sleep(0.1)
            
    # 发送停止信号给写入进程
    write_queue.put(None)  # 结束信号
    stop_event.set()
    
    # 等待写入进程结束
    writer_process.join()
    
    total_time = time.time() - start_time
    print(f"所有进程完成！总计算时间: {total_time:.1f}s")
    print(f"结果已实时保存到: {output_csv_path}")

    # 输出缓存统计信息
    print(f"缓存优化统计: {_beam_cache.get_stats()}")

    # 从CSV文件读取数据进行统计分析
    try:
        print("正在读取生成的CSV文件进行统计分析...")
        results_df = pd.read_csv(output_csv_path)
        
        if len(results_df) > 0:
            statistics = {
                'main_lobe_error_theta': {
                    'mean': results_df['main_lobe_theta_error'].mean(),
                    'std': results_df['main_lobe_theta_error'].std()
                },
                'main_lobe_error_phi': {
                    'mean': results_df['main_lobe_phi_error'].mean(),
                    'std': results_df['main_lobe_phi_error'].std()
                },
                'sinr': {
                    'mean': results_df['sinr_db'].mean(),
                    'std': results_df['sinr_db'].std()
                },
                'total_samples': len(results_df)
            }
            
            return {
                'statistics': statistics,
                'output_file': output_csv_path,
                'computation_time': total_time
            }
        else:
            print("警告：CSV文件为空")
            return {
                'statistics': None,
                'output_file': output_csv_path,
                'computation_time': total_time
            }
    except Exception as e:
        print(f"读取CSV文件进行统计时出错: {e}")
        return {
            'statistics': None,
            'output_file': output_csv_path,
            'computation_time': total_time
        }

def run_batch_experiments_realtime(data_folder_path: str, num_processes: int = 12):
    """
    运行批量实验（实时版本）
    
    参数:
    data_folder_path: data文件夹路径
    num_processes: 进程数量
    """
    
    print("=== 开始批量实验（实时输出版本） ===")
    
    # 实验配置
    experiments = [
        {"angle_interval": (5.0, 15.0), "snr_db": 0, "output": "mvdr_results_0dB_5_15_realtime.csv"},
        {"angle_interval": (5.0, 15.0), "snr_db": 10, "output": "mvdr_results_10dB_5_15_realtime.csv"},
        {"angle_interval": (8.0, 24.0), "snr_db": 0, "output": "mvdr_results_0dB_8_24_realtime.csv"},
        {"angle_interval": (8.0, 24.0), "snr_db": 10, "output": "mvdr_results_10dB_8_24_realtime.csv"},
        {"angle_interval": (10.0, 30.0), "snr_db": 0, "output": "mvdr_results_0dB_10_30_realtime.csv"},
        {"angle_interval": (10.0, 30.0), "snr_db": 10, "output": "mvdr_results_10dB_10_30_realtime.csv"},
    ]
    
    # 运行所有实验
    all_experiment_results = {}
    
    for i, exp in enumerate(experiments):
        print(f"\n--- 实验 {i+1}/{len(experiments)} ---")
        print(f"角度间隔: {exp['angle_interval']}, SNR: {exp['snr_db']}dB")
        print(f"输出文件: {exp['output']}")
        
        exp_results = mutual_coupling_mvdr_algorithm_realtime(
            data_folder_path=data_folder_path,
            angle_interval=exp["angle_interval"],
            snr_db=exp["snr_db"],
            output_csv_path=exp["output"],
            num_processes=num_processes
        )
        
        all_experiment_results[f"exp_{i+1}"] = exp_results
        
        if exp_results['statistics']:
            stats = exp_results['statistics']
            print(f"实验结果 - 主瓣θ误差: {stats['main_lobe_error_theta']['mean']:.4f}±{stats['main_lobe_error_theta']['std']:.4f}°")
            print(f"实验结果 - 主瓣φ误差: {stats['main_lobe_error_phi']['mean']:.4f}±{stats['main_lobe_error_phi']['std']:.4f}°")
            print(f"实验结果 - SINR: {stats['sinr']['mean']:.2f}±{stats['sinr']['std']:.2f}dB")
            print(f"实验结果 - 样本数: {stats['total_samples']}, 用时: {exp_results['computation_time']:.1f}s")
        
        # 在实验之间清理缓存，让系统资源得到释放
        _beam_cache.clear_cache()
        time.sleep(2)
    
    # 生成对比报告
    print("\n=== 批量实验对比报告 ===")
    print("实验配置\t\t\t主瓣θ误差(均值±标准差)\t主瓣φ误差(均值±标准差)\tSINR(均值±标准差)\t样本数\t用时(s)")
    print("-" * 130)
    
    for i, exp in enumerate(experiments):
        exp_key = f"exp_{i+1}"
        if exp_key in all_experiment_results and all_experiment_results[exp_key]['statistics']:
            stats = all_experiment_results[exp_key]['statistics']
            angle_str = f"({exp['angle_interval'][0]}, {exp['angle_interval'][1]})"
            snr_str = f"{exp['snr_db']}dB"
            
            theta_err = f"{stats['main_lobe_error_theta']['mean']:.4f}±{stats['main_lobe_error_theta']['std']:.4f}"
            phi_err = f"{stats['main_lobe_error_phi']['mean']:.4f}±{stats['main_lobe_error_phi']['std']:.4f}"
            sinr_val = f"{stats['sinr']['mean']:.2f}±{stats['sinr']['std']:.2f}"
            samples = stats['total_samples']
            time_val = all_experiment_results[exp_key]['computation_time']
            
            print(f"{angle_str}, {snr_str}\t\t{theta_err}°\t\t{phi_err}°\t\t{sinr_val}dB\t\t{samples}\t{time_val:.1f}")
    
    return all_experiment_results

def monitor_csv_file_realtime(csv_file_path: str, monitor_interval: int = 10):
    """
    实时监控CSV文件的生成进度
    
    参数:
    csv_file_path: CSV文件路径
    monitor_interval: 监控间隔（秒）
    """
    
    print(f"开始监控CSV文件: {csv_file_path}")
    print(f"监控间隔: {monitor_interval}秒")
    
    last_size = 0
    last_line_count = 0
    start_time = time.time()
    
    while True:
        try:
            if os.path.exists(csv_file_path):
                # 获取文件大小
                current_size = os.path.getsize(csv_file_path)
                
                # 计算行数
                with open(csv_file_path, 'r', encoding='utf-8') as f:
                    current_line_count = sum(1 for line in f) - 1  # 减去表头
                
                # 计算增量
                size_delta = current_size - last_size
                line_delta = current_line_count - last_line_count
                elapsed_time = time.time() - start_time
                
                if line_delta > 0:
                    rate = line_delta / monitor_interval if elapsed_time > 0 else 0
                    print(f"[{time.strftime('%H:%M:%S')}] 文件大小: {current_size/1024/1024:.2f}MB, "
                          f"数据行数: {current_line_count}, 新增: {line_delta}行, "
                          f"速率: {rate:.1f}行/秒, 用时: {elapsed_time:.1f}s")
                
                last_size = current_size
                last_line_count = current_line_count
                
            else:
                print(f"[{time.strftime('%H:%M:%S')}] 等待文件创建...")
            
            time.sleep(monitor_interval)
            
        except KeyboardInterrupt:
            print("监控已停止")
            break
        except Exception as e:
            print(f"监控出错: {e}")
            time.sleep(monitor_interval)

# 使用示例
if __name__ == "__main__":
    # 单个实验示例
    print("=== 单个实验示例 ===")
    angle_interval=(10, 30.0)
    snr_db=10
    results = mutual_coupling_mvdr_algorithm_realtime(
        data_folder_path="./data",  # data文件夹路径
        angle_interval=angle_interval,
        snr_db=snr_db,
        output_csv_path=f"mvdr_results_angle_interval_{angle_interval[0]}_{angle_interval[1]}_snr_{snr_db}dB_realtime.csv",
        num_processes=24
    )
    
    # 打印统计结果
    if results['statistics']:
        print("\n=== 统计结果 ===")
        stats = results['statistics']
        print(f"主瓣θ角误差: 均值={stats['main_lobe_error_theta']['mean']:.4f}°, "
              f"标准差={stats['main_lobe_error_theta']['std']:.4f}°")
        print(f"主瓣φ角误差: 均值={stats['main_lobe_error_phi']['mean']:.4f}°, "
              f"标准差={stats['main_lobe_error_phi']['std']:.4f}°")
        print(f"SINR: 均值={stats['sinr']['mean']:.2f}dB, "
              f"标准差={stats['sinr']['std']:.2f}dB")
        print(f"总样本数: {stats['total_samples']}")
        print(f"计算时间: {results['computation_time']:.1f}秒")
    
    print(f"结果已实时保存到: {results['output_file']}")
    
    # 可选：运行批量实验
    user_input = input("\n是否运行批量实验？(y/n): ")
    if user_input.lower() == 'y':
        batch_results = run_batch_experiments_realtime(
            data_folder_path="./data",
            num_processes=12
        )
    
    # # 可选：启动文件监控
    # monitor_input = input("\n是否启动实时文件监控？(y/n): ")
    # if monitor_input.lower() == 'y':
    #     monitor_file = input("请输入要监控的CSV文件路径: ")
    #     monitor_csv_file_realtime(monitor_file, monitor_interval=5)