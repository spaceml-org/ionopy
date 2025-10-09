# ionopy

**Data-Driven Ionosphere Forecasting from Sparse GNSS-derived Data with Temporal-Fusion Transformers**

## Overview

Ionopy is a cutting-edge machine learning framework for predicting ionospheric vertical Total Electron Content (vTEC) using sparse Global Navigation Satellite System (GNSS) data as ground truth. The package implements Temporal-Fusion Transformers (TFT) to forecast ionospheric conditions, which is crucial for space weather monitoring and satellite communication systems.

### Key Features

- 🛰️ **Multi-source Data Integration**: Combines GNSS TEC data with space weather indices (OMNI, JPLD, TIMED, SET, Celestrack)
- 🧠 **Temporal-Fusion Transformers**: Advanced attention-based neural architecture for time series forecasting
- 🌍 **Global Coverage**: Handles sparse GNSS measurements from worldwide stations
- 📊 **Comprehensive Preprocessing**: Automated data cleaning, normalization, and feature engineering
- 🚀 **GPU Acceleration**: Optimized for CUDA-enabled training and inference
- 📈 **Uncertainty Quantification**: Provides prediction intervals alongside point forecasts

## Installation

### Prerequisites

- Python 3.8 or higher

### Setup Environment

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/ionopy.git
   cd ionopy
   ```

2. **Create and activate conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate ionopy
   ```

## Quick Start

### Basic Usage

```python
import ionopy
from ionopy import MadrigalDatasetTimeSeries

# Configure data sources
config = {
    'madrigal_path': 'data/subset_tec_5mln.csv',
    'use_omni_indices': True,
    'use_jpld': True,
    'batch_size': 256
}

# Initialize dataset
dataset = MadrigalDatasetTimeSeries(config)

# Split data
dataset._set_indices(test_month_idx=[2], validation_month_idx=[4])

print(f"Training samples: {len(dataset.train_indices)}")
print(f"Input features: {dataset.input_features.shape}")
```

### Training a Model

```bash
cd scripts
python train.py \
    --batch_size 256 \
    --epochs 50 \
    --lr 0.0001 \
    --model_type tft \
    --subset_type 5
```

### Advanced Configuration

```bash
python train.py \
    --batch_size 512 \
    --epochs 100 \
    --lr 0.0005 \
    --dropout 0.15 \
    --state_size 128 \
    --attention_heads 8 \
    --no_timed \
    --wandb_inactive
```

## Project Structure

```
ionopy/
├── ionopy/                 # Main package
│   ├── __init__.py        # Package initialization
│   ├── dataset.py         # Data loading and preprocessing
│   ├── train.py           # Training script
│   ├── nn.py              # Neural network utilities
│   └── util.py            # Utility functions
├── docs/                  # Documentation (generated)
├── scripts/               # Training and analysis scripts
├── data/                  # Data directory (not tracked)
├── environment.yml        # Conda environment
├── requirements.txt       # Pip requirements
└── README.md             # This file
```

## Data Sources

Ionopy integrates multiple space weather data sources:

| Data Source | Description | Resolution | Lag Time |
|-------------|-------------|------------|----------|
| **Madrigal GNSS** | Ground truth TEC measurements | Point measurements | Real-time |
| **OMNI Indices** | Solar wind and geomagnetic indices | 1-hour | 2-6 days |
| **JPLD** | JPL Global Ionosphere Maps | 15 minutes | 1-2 days |
| **TIMED SEE** | Solar EUV measurements | 1 day | 144 days |
| **SET/Celestrack** | Solar flux proxies (F10.7, Ap) | 1 day | 81-144 days |

## Model Architecture

The Temporal-Fusion Transformer (TFT) architecture includes:

- **Variable Selection Networks**: Automatic feature importance weighting
- **LSTM Encoder-Decoder**: Captures temporal dependencies
- **Multi-Head Attention**: Identifies relevant time steps
- **Quantile Regression**: Provides uncertainty estimates

### Key Parameters

- `state_size`: Hidden dimension (default: 64)
- `lstm_layers`: Number of LSTM layers (default: 2)
- `attention_heads`: Multi-head attention heads (default: 4)
- `dropout`: Regularization rate (default: 0.1)
- `output_quantiles`: Prediction intervals [0.5, 0.75]

## API Reference

### Core Classes

- `MadrigalDatasetTimeSeries`: Main dataset class
- `weight_init`: Neural network weight initialization utilities
- `mae_loss`: Mean Absolute Error loss function

### Training Parameters

```bash
usage: train.py [-h] [--device DEVICE] [--batch_size BATCH_SIZE] 
                [--epochs EPOCHS] [--lr LR] [--model_type {tft}]
                [--subset_type {5,10,20,30,40}] [--wandb_inactive]
                [additional options...]

example arguments:
  --device DEVICE        Device: 'cuda', 'cpu', 'mps', ..
  --batch_size BATCH_SIZE Batch size (default: 256)
  --epochs EPOCHS        Training epochs (default: 20)
  --lr LR               Learning rate (default: 0.0001)
  --model_type {tft}     Model architecture
  --subset_type {5,10,20,30,40} Dataset size in millions
```

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Submit a pull request

## Citation

If you use ionopy in your research, please cite our paper:

```bibtex
@misc{acciarini2025forecasting,
  title        = {Forecasting the Ionosphere from Sparse GNSS Data with Temporal-Fusion Transformers},
  author       = {Acciarini, Giacomo and Mestici, Simone and Kelebek, Halil and Wolniewicz, Linnea and Vergalla, Michael and Guhathakurta, Madhulika and Rebbapragada, Umaa and Poduval, Bala and Baydin, At{\i}l{\i}m G{\"u}ne{\c{s}} and Soboczenski, Frank},
  year         = {2025},
  eprint       = {2509.00631},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG}
}
```

## Acknowledgements

This work is a research product of **FDL-X Heliolab**, a public/private partnership between NASA, Trillium Technologies Inc., and commercial AI partners including Google Cloud, NVIDIA, and Pasteur Labs & ISI.

### Team

**Researchers:** Linnea Wolniewicz, Halil Kelebek, Simone Mestici, Michael Vergalla

**Faculty:** Giacomo Acciarini, Atilim Gunes Baydin, Tom Berger, Frank Soboczenski

**Advisors:** Bala Poduval, Umaa Rebbapragada, Olga Verkhoglyadova

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

- 📧 **Email**: [giacomo.acciarini@gmail.com]
- 💬 **Issues**: [GitHub Issues](https://github.com/spaceml-org/ionopy/issues)
- 📚 **Documentation**: [...](...)
- 🚀 **Paper**: [arXiv:2509.00631](https://arxiv.org/abs/2509.00631)

---

> **Note**: This is research software under active development. APIs may change between versions. 
