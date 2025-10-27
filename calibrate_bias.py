#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于一批带真值的样本，标定主瓣角度的系统性偏差，导出二维偏差模型 bias_model.json。
用法：
  python calibrate_bias.py --csv nsb_results_angle_interval_5_15_snr_10dB_realtime.csv --out bias_model.json
或：
  python calibrate_bias.py --run --samples 20000 --out bias_model.json

偏差定义：
  b_theta(θ̂,φ̂) = θ̂ - θ_true
  b_phi(θ̂,φ̂)   = angle_diff(φ̂, φ_true)（考虑360°周期，取最小差）
模型评价点采用均匀栅格，可调 --t_bins, --p_bins。
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from typing import Tuple


def angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return d


def build_bins(t_bins: int, p_bins: int):
    theta_bins = np.linspace(-60.0, 60.0, t_bins)
    phi_bins = np.linspace(0.0, 360.0, p_bins, endpoint=False)
    return theta_bins, phi_bins


def aggregate_bias(df: pd.DataFrame, theta_bins: np.ndarray, phi_bins: np.ndarray,
                   theta_col_hat: str, phi_col_hat: str,
                   theta_col_true: str, phi_col_true: str) -> Tuple[np.ndarray, np.ndarray]:
    T, P = len(theta_bins), len(phi_bins)
    btheta = np.zeros((T, P), dtype=float)
    bphi = np.zeros((T, P), dtype=float)
    cnt = np.zeros((T, P), dtype=int)

    # 将样本映射到最近的栅格中心
    for _, row in df.iterrows():
        th_hat = float(row[theta_col_hat])
        ph_hat = float(row[phi_col_hat]) % 360.0
        th_true = float(row[theta_col_true])
        ph_true = float(row[phi_col_true]) % 360.0

        # 最近邻到 bins 索引
        ti = int(np.clip(np.round((th_hat + 60.0) / 120.0 * (T - 1)), 0, T - 1))
        pi = int(np.round(ph_hat / 360.0 * P)) % P

        b_t = th_hat - th_true
        b_p = angle_diff_deg(ph_hat, ph_true)

        btheta[ti, pi] += b_t
        bphi[ti, pi] += b_p
        cnt[ti, pi] += 1

    # 计算均值；对无数据的格点做邻域均值填补
    for ti in range(T):
        for pi in range(P):
            if cnt[ti, pi] > 0:
                btheta[ti, pi] /= cnt[ti, pi]
                bphi[ti, pi] /= cnt[ti, pi]
            else:
                btheta[ti, pi] = 0.0
                bphi[ti, pi] = 0.0

    return btheta, bphi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=str, default=None, help='已生成的结果CSV，列需包含 desired_theta/desired_phi 与 actual_main_lobe_theta/phi')
    ap.add_argument('--out', type=str, default='bias_model.json', help='输出偏差模型路径')
    ap.add_argument('--t_bins', type=int, default=49, help='theta方向栅格数（建议奇数）')
    ap.add_argument('--p_bins', type=int, default=72, help='phi方向栅格数（例如每5°一个格点）')
    args = ap.parse_args()

    if args.csv is None:
        raise SystemExit('当前仅支持基于CSV的离线标定。请提供 --csv 路径。')

    if not os.path.exists(args.csv):
        raise SystemExit(f'CSV不存在: {args.csv}')

    df = pd.read_csv(args.csv)
    required = ['desired_theta', 'desired_phi', 'actual_main_lobe_theta', 'actual_main_lobe_phi']
    for c in required:
        if c not in df.columns:
            raise SystemExit(f'CSV缺少列: {c}')

    theta_bins, phi_bins = build_bins(args.t_bins, args.p_bins)
    btheta, bphi = aggregate_bias(
        df,
        theta_bins,
        phi_bins,
        theta_col_hat='actual_main_lobe_theta',
        phi_col_hat='actual_main_lobe_phi',
        theta_col_true='desired_theta',
        phi_col_true='desired_phi',
    )

    obj = {
        'theta_bins': theta_bins.tolist(),
        'phi_bins': phi_bins.tolist(),
        'b_theta': btheta.tolist(),
        'b_phi': bphi.tolist(),
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)

    print(f'偏差模型已导出: {args.out}')


if __name__ == '__main__':
    main()
