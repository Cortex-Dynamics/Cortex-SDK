"""
Real-time EMG Streaming Example

This example demonstrates the EMGStream class for real-time processing:
1. Initialize a streaming buffer
2. Simulate incoming EMG data
3. Extract features in real-time as data arrives
4. Handle sliding windows with overlap
"""

import numpy as np
import sys
sys.path.insert(0, '/sessions/funny-sleepy-tesla/mnt/outputs/cortex-sdk')

from cortex_sdk import utils
from cortex_sdk.stream import EMGStream


def main():
    """Run real-time streaming example."""
    print("=" * 70)
    print("Cortex SDK - Real-time EMG Streaming Example")
    print("=" * 70)

    # Configuration
    fs = 2000  # Hz (sampling frequency)
    window_size = int(0.2 * fs)  # 200ms windows
    overlap = 0.5  # 50% overlap
    n_channels = 2  # 2-channel EMG (e.g., antagonist muscles)

    # Preprocessing configuration
    preprocess_config = {
        'bandpass': {'low': 10, 'high': 500, 'order': 4},
        'notch': {'freq': 60, 'quality': 30},
        'rectify': True,
        'envelope': {'window_size': int(0.05*fs)},
        'normalize': True
    }

    # Step 1: Initialize the stream
    print("\n[1] Initializing EMGStream...")
    stream = EMGStream(
        fs=fs,
        window_size=window_size,
        overlap=overlap,
        n_channels=n_channels,
        preprocess_config=preprocess_config
    )
    print(f"    {stream}")
    print(f"    Window size: {window_size} samples ({window_size/fs*1000:.0f}ms)")
    print(f"    Hop size: {stream.hop_size} samples ({stream.hop_size/fs*1000:.0f}ms)")

    # Step 2: Generate synthetic EMG data stream
    print("\n[2] Generating synthetic EMG data stream...")
    total_duration = 2.0  # seconds
    total_samples = int(total_duration * fs)
    emg_data = utils.generate_synthetic_emg(
        duration=total_duration,
        fs=fs,
        n_channels=n_channels,
        snr_db=15
    )
    print(f"    Generated {total_samples} samples over {total_duration}s")

    # Step 3: Simulate real-time processing with streaming data
    print("\n[3] Processing stream (simulating real-time data arrival)...")
    print(f"    {'Frame':<8} {'Status':<15} {'RMS Ch1':<12} {'RMS Ch2':<12}")
    print("    " + "-" * 50)

    batch_size = 50  # Push data in 50-sample batches (25ms at 2kHz)
    features_collected = []

    for batch_num in range(0, total_samples, batch_size):
        # Get next batch of samples
        end_idx = min(batch_num + batch_size, total_samples)
        batch_data = emg_data[batch_num:end_idx]

        # Push to stream
        stream.push(batch_data)

        # Check if we have a complete window ready
        if stream.is_ready():
            # Extract features
            feats = stream.get_features(feature_set='hudgins', preprocess=True)
            features_collected.append(feats)

            # Display every 2nd ready window (for brevity)
            if len(features_collected) % 2 == 0:
                print(f"    {len(features_collected):<8} Ready          "
                      f"{feats['rms']:<12.6f} {feats['rms']:<12.6f}")

    # Step 4: Summary statistics
    print("\n[4] Processing complete. Summary statistics:")
    if features_collected:
        print(f"    Total windows processed: {len(features_collected)}")

        # Compute statistics across all windows
        rms_values = np.array([f['rms'] for f in features_collected])
        mav_values = np.array([f['mav'] for f in features_collected])

        print(f"    RMS statistics across windows:")
        print(f"      Mean: {rms_values.mean():.6f}")
        print(f"      Std:  {rms_values.std():.6f}")
        print(f"      Min:  {rms_values.min():.6f}")
        print(f"      Max:  {rms_values.max():.6f}")

        print(f"    MAV statistics across windows:")
        print(f"      Mean: {mav_values.mean():.6f}")
        print(f"      Std:  {mav_values.std():.6f}")

    # Step 5: Multi-batch streaming example
    print("\n[5] Fast-batch streaming example (large chunks)...")
    stream.reset()

    large_batch_size = int(0.5 * fs)  # 500ms batches
    for batch_num in range(0, total_samples, large_batch_size):
        end_idx = min(batch_num + large_batch_size, total_samples)
        batch_data = emg_data[batch_num:end_idx]
        stream.push(batch_data)

        if stream.is_ready():
            window_feats = stream.get_features(feature_set='fast')
            print(f"    Window ready: RMS={window_feats['rms']:.6f}, "
                  f"MAV={window_feats['mav']:.6f}")

    print("\n" + "=" * 70)
    print("Streaming example completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
