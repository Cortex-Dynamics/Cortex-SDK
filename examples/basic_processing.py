"""
Basic EMG Signal Processing Example

This example demonstrates an end-to-end EMG signal processing pipeline:
1. Generate synthetic EMG signal
2. Apply preprocessing (filtering, rectification, envelope)
3. Extract features
4. Display results
"""

import numpy as np
import sys
sys.path.insert(0, '/sessions/funny-sleepy-tesla/mnt/outputs/cortex-sdk')

from cortex_sdk import signal, features, utils


def main():
    """Run basic EMG processing example."""
    print("=" * 70)
    print("Cortex SDK - Basic EMG Processing Example")
    print("=" * 70)

    # Configuration
    duration = 2.0  # seconds
    fs = 2000  # Hz (sampling frequency)
    snr_db = 15  # dB (signal-to-noise ratio)

    # Step 1: Generate synthetic EMG signal
    print("\n[1] Generating synthetic EMG signal...")
    print(f"    Duration: {duration}s at {fs}Hz = {int(duration*fs)} samples")

    emg_raw = utils.generate_synthetic_emg(
        duration=duration,
        fs=fs,
        n_channels=1,
        snr_db=snr_db
    )
    emg_raw = emg_raw.flatten()  # Convert to 1D

    print(f"    Raw signal: min={emg_raw.min():.4f}, max={emg_raw.max():.4f}, "
          f"mean={emg_raw.mean():.4f}, std={emg_raw.std():.4f}")

    # Step 2: Preprocessing pipeline
    print("\n[2] Applying preprocessing pipeline...")
    config = {
        'bandpass': {'low': 10, 'high': 500, 'order': 4},
        'notch': {'freq': 60, 'quality': 30},
        'rectify': True,
        'envelope': {'window_size': int(0.05*fs)},  # 50ms window
        'normalize': True
    }

    emg_processed = signal.preprocess_pipeline(emg_raw, fs, config=config)

    print(f"    After preprocessing: min={emg_processed.min():.4f}, "
          f"max={emg_processed.max():.4f}, mean={emg_processed.mean():.4f}, "
          f"std={emg_processed.std():.4f}")

    # Step 3: Extract Hudgins features
    print("\n[3] Extracting Hudgins time-domain features...")
    hudgins_feats = features.hudgins_features(emg_processed)

    for feat_name, feat_value in hudgins_feats.items():
        print(f"    {feat_name.upper():6s}: {feat_value:10.6f}")

    # Step 4: Extract frequency features
    print("\n[4] Extracting frequency-domain features...")
    freq_feats = features.frequency_features(emg_processed, fs)

    for feat_name, feat_value in freq_feats.items():
        print(f"    {feat_name:20s}: {feat_value:10.6f}")

    # Step 5: Windowed feature extraction
    print("\n[5] Extracting features from sliding windows...")
    window_size = int(0.2 * fs)  # 200ms windows
    overlap = 0.5

    windows = utils.window_signal(emg_processed, window_size=window_size, overlap=overlap)
    print(f"    Created {windows.shape[0]} windows of {window_size} samples with 50% overlap")

    # Extract features for first 5 windows
    print("\n    First 5 windows:")
    print(f"    {'Window':<8} {'RMS':<10} {'MAV':<10} {'ZC':<10} {'SSC':<10}")
    print("    " + "-" * 45)

    for i in range(min(5, windows.shape[0])):
        win_feats = features.extract_features(windows[i], fs, feature_set='hudgins')
        print(f"    {i:<8} {win_feats['rms']:<10.6f} {win_feats['mav']:<10.6f} "
              f"{win_feats['zc']:<10} {win_feats['ssc']:<10}")

    # Step 6: Full feature set extraction
    print("\n[6] Full feature set extraction...")
    all_features = features.extract_features(emg_processed, fs, feature_set='full')
    print(f"    Total features extracted: {len(all_features)}")
    print(f"    Feature names: {', '.join(list(all_features.keys())[:5])}...")

    print("\n" + "=" * 70)
    print("Example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
