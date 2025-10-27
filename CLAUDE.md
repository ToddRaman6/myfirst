# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a MVDR (Minimum Variance Distortionless Response) beamforming algorithm implementation for a 3×3 antenna array (9 elements total). The project focuses on adaptive beamforming for signal reception at 2.2GHz with 68mm element spacing.

## Project Structure

The repository contains:
- `mvdr_multithreaded.py` - Main implementation with multi-threaded MVDR algorithm
- `data/` - HFSS simulation data containing gain and phase information for each antenna element
  - `{1-9}_gain_mag.csv` - Magnitude gain data for antennas 1-9
  - `{1-9}_gain_phase.csv` - Phase data for antennas 1-9
- `数据集生成说明-MVDR.pdf` - Technical specification document (Chinese)

## Key Architecture Components

### Core Algorithm Flow
1. **Data Loading**: Load HFSS simulation data from CSV files for 9 antenna elements
2. **Steering Vector Calculation**: Calculate complex antenna responses for given angles (θ,φ)
3. **MVDR Weight Computation**: Calculate optimal beamforming weights using covariance matrix inversion
4. **Beam Pattern Analysis**: Find main lobe and null directions through optimization
5. **Performance Evaluation**: Calculate SINR and directional errors

### Multi-Processing Architecture
- **Main Process**: Coordinates angle traversal and process management
- **Compute Processes**: Handle MVDR calculations for specific theta angle segments
- **CSV Writer Process**: Real-time data output with batch buffering
- **Progress Monitor**: Tracks computation progress across all processes

### Data Processing Pipeline
```
Angle Parameters → Steering Vectors → MVDR Weights → Beam Pattern → Performance Metrics → CSV Output
```

## Running the Algorithm

### Single Experiment
```bash
python mvdr_multithreaded.py
```

### Key Parameters
- `angle_interval`: Signal separation angles (default: (5°, 15°))
- `snr_db`: Signal-to-noise ratio (0dB or 10dB)
- `num_processes`: Number of parallel processes (default: 12)
- `data_folder_path`: Path to HFSS data files (default: "./data")

### Batch Experiments
The script supports automated batch processing with different parameter combinations:
- Multiple angle intervals: (5°,15°), (8°,24°), (10°,30°)
- Different SNR values: 0dB and 10dB
- Real-time CSV output for each configuration

## Data Specifications

### Input Data Format
- **Angle Constraints**: θ ∈ [-60°, 60°], φ ∈ [0°, 360°)
- **Step Size**: 0.1° resolution for both angles
- **CSV Structure**: Gain/phase indexed by theta (rows) and phi (columns)

### Output CSV Columns
- Signal angles (6 columns): `signal1_theta`, `signal1_phi`, etc.
- Antenna weights (18 columns): Real and imaginary parts for 9 antennas
- Performance metrics: Main lobe errors, null errors, SINR

### Expected Processing Volume
- Full parameter sweep generates ~13 million data points per experiment
- Each row contains 31 data fields
- Typical file sizes: 500MB-1GB per experiment

## Performance Considerations

### Optimization Features
- **Multi-level Search Strategy**: Coarse → fine → adaptive → numerical optimization
- **Memory Management**: Queue-based processing with size limits
- **Real-time Output**: Streaming CSV writes to prevent memory overflow
- **Progress Monitoring**: Live tracking of computation status

### Resource Requirements
- **Memory**: ~2-4GB for full dataset processing
- **CPU**: Scales with `num_processes` parameter (recommended: 8-16 cores)
- **Storage**: ~1GB per experiment output file
- **Runtime**: 15-30 minutes per experiment depending on hardware

## Common Operations

### Monitor Progress
```bash
# The algorithm provides real-time progress updates
# Watch for "实时进度" messages showing processed data points
```

### Change Parameters
```python
# Edit the main execution block in mvdr_multithreaded.py
angle_interval = (10, 30.0)  # Modify signal separation
snr_db = 0                   # Change SNR (0 or 10)
num_processes = 16           # Adjust parallelism
```

### Analyze Results
```python
# Results include automatic statistical analysis
# Main lobe errors, null depths, SINR statistics printed at completion
```

## Troubleshooting

### Common Issues
- **File not found**: Ensure `data/` folder contains all 18 CSV files (9 gain + 9 phase)
- **Memory errors**: Reduce `num_processes` or implement disk-based processing
- **Slow performance**: Verify CSV files are not corrupted and adjust process count

### Data Validation
- Check CSV file sizes are consistent (gain files ~7MB, phase files ~900KB)
- Verify theta/phi indexing matches expected 0.1° resolution
- Ensure angle ranges stay within [-60°, 60°] bounds

## Technical Notes

This implementation follows the MVDR algorithm specification from the included PDF document, including proper handling of:
- Complex steering vector calculations using HFSS simulation data
- Covariance matrix construction and inversion
- Multi-signal scenarios (1 desired + 2 interference signals)
- Real-time performance optimization and beam pattern analysis