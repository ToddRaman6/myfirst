# NSB多进程数据集生成说明

## 快速测试
```bash
cd /home/qyb/jailbreak/beamform
conda activate AutoDAN
python run_nsb_demo.py
```

## 完整数据集生成（后台运行）
```bash
cd /home/qyb/jailbreak/beamform
conda activate AutoDAN

# 生成完整NSB数据集，包含时间戳的日志文件
nohup python nsb_multithreaded.py > nsb_log$(date +%Y%m%d_%H%M%S).txt 2>&1 &
```

## 单独运行某个配置
```bash
cd /home/qyb/jailbreak/beamform
conda activate AutoDAN

# 在Python中调用
python -c "
from nsb_multithreaded import run_nsb_realtime_multiprocess
run_nsb_realtime_multiprocess(
    data_folder_path='data',
    angle_interval=(5, 15),  # 角度间隔
    snr_db=10,              # 信噪比
    num_processes=12        # 进程数
)
"
```

## 生成的文件说明

NSB算法会生成以下格式的CSV文件：
- `nsb_results_angle_interval_5_15_snr_10dB_realtime.csv`
- `nsb_results_angle_interval_5_15_snr_0dB_realtime.csv`
- `nsb_results_angle_interval_10_30_snr_10dB_realtime.csv`
- `nsb_results_angle_interval_10_30_snr_0dB_realtime.csv`

每个文件包含以下列：
- 基本参数：theta_base, phi_base, theta_interval, phi_interval
- 信号配置：config_idx, desired_theta, desired_phi, interference1/2_theta/phi
- NSB权值：weight_real_1~9, weight_imag_1~9
- 性能指标：actual_main_lobe_theta/phi, main_lobe_error_theta/phi
- 零陷性能：actual_null1/2_theta/phi, null1/2_error_theta/phi
- SINR值：sinr_db, snr_db

## NSB与MVDR的主要区别

1. **权值计算公式**：
   - MVDR: `w = (R_xx^(-1) * a_soi) / (a_soi^H * R_xx^(-1) * a_soi)`
   - NSB: `w = A(A^H A)^(-1) f`，其中A=[a_soi, a_soa1, a_soa2], f=[1,0,0]^T

2. **设计目标**：
   - MVDR: 最小化输出功率同时保持期望方向单位增益
   - NSB: 保持期望方向单位增益，在干扰方向形成零陷

3. **性能指标**：
   - 两者都计算主瓣误差、零陷误差
   - NSB额外计算SINR (信干噪比)

## 注意事项

1. 确保data文件夹包含完整的天线增益和相位数据
2. 多进程运行可能占用大量CPU资源
3. 生成的CSV文件可能很大，请确保有足够的磁盘空间
4. 使用nohup命令可以在后台长时间运行