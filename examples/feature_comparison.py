"""
Feature Extraction Comparison Example

This example compares different feature sets and extraction methods:
1. Extract fast features (RMS, MAV)
2. Extract Hudgins features (6 classical features)
3. Extract frequency-domain features
4. Extract full feature set
5. Compare computational cost and feature values
"""

import time
import numpy as np
import sys
sys.path.insert(0, '/sessions/funny-sleepy-tesla/mnt/outputs/cortex-sdk')

from cortex_sdk import features, utils


def main():
    """Run feature comparison example."""
    print("=" * 80)
    print("Cortex SDK - Feature Extraction Comparison Example")
    print("=" * 80)

    # Generate synthetic EMG data
    print("\n[1] Generating synthetic EMG signal...")
    fs = 2000
    duration = 1.0
    emg_signal = utils.generate_synthetic_emg(
        duration=duration,
        fs=fs,
        n_channels=1,
        snr_db=15
    ).flatten()

    print(f"    Signal: {len(emg_signal)} samples at {fs}Hz")

    # Compare different feature sets
    feature_sets = ['fast', 'hudgins', 'frequency', 'full']

    print("\n[2] Feature extraction and timing comparison:")
    print("    " + "-" * 75)
    print(f"    {'Feature Set':<15} {'# Features':<12} {'Time (ms)':<15} {'Features':<35}")
    print("    " + "-" * 75)

    extraction_results = {}

    for feature_set in feature_sets:
        # Measure extraction time
        start_time = time.time()
        feats = features.extract_features(emg_signal, fs, feature_set=feature_set)
        elapsed = (time.time() - start_time) * 1000  # Convert to ms

        extraction_results[feature_set] = {
            'features': feats,
            'time': elapsed,
            'count': len(feats)
        }

        # Get feature names
        feat_names = ', '.join(list(feats.keys())[:3])
        if len(feats) > 3:
            feat_names += f", ... ({len(feats)-3} more)"

        print(f"    {feature_set:<15} {len(feats):<12} {elapsed:<15.3f} {feat_names:<35}")

    # Detailed feature values
    print("\n[3] Detailed feature values:")
    print("    " + "-" * 75)

    for feature_set in feature_sets:
        print(f"\n    {feature_set.upper()} Features:")
        feats = extraction_results[feature_set]['features']

        # Print values in columns
        feat_items = list(feats.items())
        for i in range(0, len(feat_items), 3):
            line = "      "
            for j in range(3):
                if i + j < len(feat_items):
                    name, value = feat_items[i + j]
                    line += f"{name:<15} = {value:>10.6f}   "
            print(line)

    # Hudgins features detailed
    print("\n[4] Hudgins Features Detail:")
    print("    " + "-" * 75)
    hudgins_feats = extraction_results['hudgins']['features']
    print("    These 6 time-domain features are highly discriminative for EMG-based control:")
    print()
    feature_descriptions = {
        'mav': 'Mean Absolute Value - Amplitude indicator',
        'rms': 'Root Mean Square - Signal energy',
        'wl': 'Waveform Length - Signal complexity',
        'zc': 'Zero Crossings - Frequency content indicator',
        'ssc': 'Slope Sign Changes - Rate of change',
        'wamp': 'Willison Amplitude - Impulse activity'
    }

    for feat_name, description in feature_descriptions.items():
        value = hudgins_feats[feat_name]
        print(f"    {feat_name.upper():<6} = {value:>10.6f}   ({description})")

    # Frequency features detailed
    print("\n[5] Frequency Domain Features Detail:")
    print("    " + "-" * 75)
    freq_feats = extraction_results['frequency']['features']
    print("    Spectral characteristics of the signal:")
    print()

    print(f"    Mean Frequency (MNF)       = {freq_feats['mnf']:>10.2f} Hz")
    print(f"    Median Frequency (MDF)     = {freq_feats['mdf']:>10.2f} Hz")
    print(f"    Peak PSD                   = {freq_feats['psd_max']:>10.6f}")
    print(f"    Spectral Moment 1 (M1)     = {freq_feats['spectral_moment_1']:>10.2f}")
    print(f"    Spectral Moment 2 (M2)     = {freq_feats['spectral_moment_2']:>10.2f}")
    print(f"    Spectral Moment 3 (M3)     = {freq_feats['spectral_moment_3']:>10.2f}")

    # Performance ranking
    print("\n[6] Performance Ranking:")
    print("    " + "-" * 75)

    sorted_by_time = sorted(
        extraction_results.items(),
        key=lambda x: x[1]['time']
    )

    print("\n    By Extraction Speed (fastest to slowest):")
    for rank, (feat_set, data) in enumerate(sorted_by_time, 1):
        print(f"    {rank}. {feat_set:<15} - {data['time']:>7.3f}ms "
              f"({data['count']} features)")

    print("\n    By Information Content (features extracted):")
    sorted_by_count = sorted(
        extraction_results.items(),
        key=lambda x: x[1]['count'],
        reverse=True
    )

    for rank, (feat_set, data) in enumerate(sorted_by_count, 1):
        print(f"    {rank}. {feat_set:<15} - {data['count']:>2} features "
              f"({data['time']:>7.3f}ms)")

    # Use case recommendations
    print("\n[7] Use Case Recommendations:")
    print("    " + "-" * 75)
    print("""
    FAST Features:
      - Use for: Ultra-low latency real-time control (< 5ms processing)
      - Pros: Fastest extraction, minimal computation
      - Cons: Limited discriminative power

    HUDGINS Features:
      - Use for: Real-time prosthetic control with good performance/speed trade-off
      - Pros: Well-validated, proven for EMG control, 6 complementary features
      - Cons: May miss some signal information

    FREQUENCY Features:
      - Use for: Spectral analysis, signal characterization
      - Pros: Reveals signal frequency content, useful for diagnostics
      - Cons: Requires FFT computation (slower)

    FULL Features:
      - Use for: Offline analysis, pattern recognition, ML model training
      - Pros: Maximum information content, comprehensive signal description
      - Cons: Slower computation, may have redundant features
    """)

    print("=" * 80)
    print("Feature comparison completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
