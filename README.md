# cortex-sdk: EMG Signal Processing for Neuro-Controlled Prosthetics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

## Overview

**cortex-sdk** is a production-grade Python package for electromyography (EMG) signal processing, designed specifically for neuro-controlled prosthetics applications. Built by **Cortex Dynamics**, it provides researchers, engineers, and medical device developers with tools to acquire, process, and extract meaningful features from EMG signals in real-time or batch mode.

## Key Features

- **Real-time EMG Streaming**: Ring-buffer based streaming interface with configurable window/overlap for low-latency processing
- **Comprehensive Signal Preprocessing**: Bandpass filtering, notch filtering (50/60Hz powerline rejection), full-wave rectification, envelope extraction
- **Advanced Feature Extraction**: 30+ time-domain and frequency-domain features including Hudgins features, spectral moments, zero crossings, and more
- **Signal Decomposition**: PCA, FastICA, and wavelet-based denoising for advanced signal analysis
- **Synthetic Data Generation**: Create realistic synthetic EMG signals for testing and algorithm development
- **Production-Ready**: Type hints, comprehensive error handling, and optimized NumPy/SciPy implementations

## Installation

### From PyPI
```bash
pip install cortex-sdk
```

### Development Installation
```bash
git clone https://github.com/cortexdynamics/cortex-sdk.git
cd cortex-sdk
pip install -e ".[dev]"
```

## Quick Start

### Basic EMG Signal Processing

```python
import numpy as np
from cortex_sdk import signal, features, utils

# Generate 2 seconds of synthetic EMG at 2kHz
emg_signal = utils.generate_synthetic_emg(duration=2.0, fs=2000, n_channels=1, snr_db=10)
emg_signal = emg_signal.flatten()  # Single channel

# Preprocess: bandpass (10-500Hz) + notch (60Hz) + envelope
config = {
    'bandpass': {'low': 10, 'high': 500, 'order': 4},
    'notch': {'freq': 60, 'quality': 30},
    'envelope': {'window_size': 100},
    'normalize': True
}
processed = signal.preprocess_pipeline(emg_signal, fs=2000, config=config)

# Extract features
feature_dict = features.extract_features(processed, fs=2000, feature_set='full')
print(f"RMS: {feature_dict['rms']:.4f}")
print(f"Mean Absolute Value: {feature_dict['mav']:.4f}")
print(f"Zero Crossings: {feature_dict['zero_crossings']}")
```

### Real-Time Streaming

```python
from cortex_sdk.stream import EMGStream

# Create a stream: 2kHz sampling, 200ms windows, 50% overlap
stream = EMGStream(fs=2000, window_size=400, overlap=0.5, n_channels=1)

# Simulate incoming data
for i in range(100):
    # In real application: data comes from EMG hardware
    new_sample = np.random.randn(1, 1)
    stream.push(new_sample)

    if stream.is_ready():
        window = stream.get_window()
        feats = stream.get_features(feature_set='fast')
        print(f"Frame {i}: RMS={feats['rms']:.4f}")
```

### Feature Extraction Comparison

```python
from cortex_sdk import features

# Extract different feature sets
fast_features = features.extract_features(emg_signal, fs=2000, feature_set='fast')
full_features = features.extract_features(emg_signal, fs=2000, feature_set='full')
frequency_features = features.extract_features(emg_signal, fs=2000, feature_set='frequency')

print(f"Fast features ({len(fast_features)}): {list(fast_features.keys())}")
print(f"Full features ({len(full_features)}): {list(full_features.keys())}")
```

## API Overview

### cortex_sdk.signal
Core signal processing functions:
- `bandpass_filter()` — Butterworth bandpass filtering
- `notch_filter()` — Powerline interference rejection
- `full_wave_rectify()` — Full-wave rectification
- `rms_envelope()` — RMS envelope extraction
- `normalize()` — Z-score or min-max normalization
- `preprocess_pipeline()` — Configurable end-to-end preprocessing

### cortex_sdk.features
Feature extraction functions:
- `rms()` — Root Mean Square
- `mean_absolute_value()` — MAV
- `zero_crossings()` — Zero crossing count
- `slope_sign_changes()` — SSC
- `waveform_length()` — WL
- `willison_amplitude()` — WAMP
- `hudgins_features()` — All Hudgins time-domain features
- `frequency_features()` — Spectral features (MNF, MDF, etc.)
- `extract_features()` — Batch feature extraction with configurable sets

### cortex_sdk.stream
Real-time streaming:
- `EMGStream` — Ring-buffer based streaming with feature extraction

### cortex_sdk.decomposition
Signal decomposition:
- `pca_decompose()` — Principal Component Analysis
- `ica_decompose()` — Independent Component Analysis
- `wavelet_denoise()` — Wavelet-based denoising

### cortex_sdk.utils
Utilities:
- `generate_synthetic_emg()` — Synthetic EMG generation
- `window_signal()` — Sliding window segmentation
- `load_csv()` — CSV data loading

## Documentation

See the `examples/` directory for complete working examples:
- `basic_processing.py` — End-to-end signal processing pipeline
- `realtime_stream.py` — Real-time streaming simulation
- `feature_comparison.py` — Feature extraction comparison

## Requirements

- Python 3.8+
- NumPy >= 1.19.0
- SciPy >= 1.5.0
- scikit-learn >= 0.24.0
- PyWavelets >= 1.1.0

## License

MIT License - see LICENSE file for details.

## Citation

If you use cortex-sdk in your research, please cite:

```bibtex
@software{cortexsdk2024,
  title={cortex-sdk: EMG Signal Processing for Neuro-Controlled Prosthetics},
  author={Cortex Dynamics},
  year={2024},
  url={https://github.com/cortexdynamics/cortex-sdk}
}
```

## Contributing

Contributions are welcome! Please submit pull requests or open issues on GitHub.

## Support

For questions or issues, contact: team@cortexdynamics.ai

---

**Cortex Dynamics** — Advancing neural interfaces for human augmentation.
