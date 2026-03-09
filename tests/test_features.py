"""Tests for cortex_sdk.features module."""

import numpy as np
import pytest
from cortex_sdk import features


class TestTimedomainFeatures:
    """Tests for time-domain feature extraction."""

    def test_rms(self):
        """Test RMS calculation."""
        sig = np.array([1, 2, 3, 4, 5], dtype=float)
        rms_val = features.rms(sig)

        expected = np.sqrt(np.mean(sig ** 2))
        assert np.isclose(rms_val, expected)

    def test_rms_zero_signal(self):
        """Test RMS of zero signal."""
        sig = np.zeros(100)
        rms_val = features.rms(sig)
        assert rms_val == 0

    def test_mean_absolute_value(self):
        """Test MAV calculation."""
        sig = np.array([-1, -2, 1, 2, 3], dtype=float)
        mav = features.mean_absolute_value(sig)

        expected = np.mean(np.abs(sig))
        assert np.isclose(mav, expected)

    def test_zero_crossings(self):
        """Test zero crossing detection."""
        # Signal that crosses zero at specific points
        sig = np.array([1, 0.5, 0, -0.5, -1, -0.5, 0, 0.5, 1])
        zc = features.zero_crossings(sig)

        assert zc > 0
        assert isinstance(zc, int)

    def test_zero_crossings_with_threshold(self):
        """Test zero crossings with threshold."""
        sig = np.array([1, 0.1, -1, 1, -0.1, -1])
        zc_no_thresh = features.zero_crossings(sig, threshold=0)
        zc_with_thresh = features.zero_crossings(sig, threshold=0.5)

        # With threshold should have fewer or equal crossings
        assert zc_with_thresh <= zc_no_thresh

    def test_slope_sign_changes(self):
        """Test SSC calculation."""
        sig = np.array([0, 1, 0.5, 0, 0.5, 1, 0])
        ssc = features.slope_sign_changes(sig)

        assert isinstance(ssc, int)
        assert ssc >= 0

    def test_waveform_length(self):
        """Test waveform length calculation."""
        sig = np.array([0, 1, 2, 3, 4, 5])
        wl = features.waveform_length(sig)

        # For linear signal, WL = sum of differences = 5
        assert np.isclose(wl, 5)

    def test_willison_amplitude(self):
        """Test WAMP calculation."""
        sig = np.array([0, 0.05, 0.15, 0.3, 0.15, 0.05, 0])
        wamp = features.willison_amplitude(sig, threshold=0.01)

        assert isinstance(wamp, int)
        assert wamp >= 0

    def test_hudgins_features(self):
        """Test Hudgins feature extraction."""
        sig = np.random.randn(1000)
        hudgins = features.hudgins_features(sig)

        # Should return dict with 6 features
        assert isinstance(hudgins, dict)
        assert len(hudgins) == 6
        assert all(k in hudgins for k in ["mav", "rms", "wl", "zc", "ssc", "wamp"])
        # All should be numeric
        assert all(isinstance(v, (int, float)) for v in hudgins.values())


class TestFrequencyFeatures:
    """Tests for frequency-domain feature extraction."""

    def test_frequency_features(self):
        """Test frequency feature extraction."""
        # Create signal with known frequency content
        fs = 2000
        t = np.arange(0, 1, 1 / fs)
        sig = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 200 * t)

        freq_feats = features.frequency_features(sig, fs)

        assert isinstance(freq_feats, dict)
        assert "mnf" in freq_feats
        assert "mdf" in freq_feats
        assert "psd_max" in freq_feats
        assert "spectral_moment_1" in freq_feats
        assert "spectral_moment_2" in freq_feats
        assert "spectral_moment_3" in freq_feats

        # All values should be positive
        assert all(v >= 0 for v in freq_feats.values())


class TestFeatureExtraction:
    """Tests for batch feature extraction."""

    def test_extract_features_fast(self):
        """Test fast feature extraction."""
        sig = np.random.randn(1000)
        fs = 2000

        feats = features.extract_features(sig, fs, feature_set="fast")

        assert isinstance(feats, dict)
        assert "rms" in feats
        assert "mav" in feats
        assert len(feats) == 2  # Only 2 fast features

    def test_extract_features_hudgins(self):
        """Test Hudgins feature extraction."""
        sig = np.random.randn(1000)
        fs = 2000

        feats = features.extract_features(sig, fs, feature_set="hudgins")

        assert len(feats) == 6
        expected_keys = {"mav", "rms", "wl", "zc", "ssc", "wamp"}
        assert set(feats.keys()) == expected_keys

    def test_extract_features_frequency(self):
        """Test frequency feature extraction."""
        sig = np.random.randn(1000)
        fs = 2000

        feats = features.extract_features(sig, fs, feature_set="frequency")

        assert "mnf" in feats
        assert "mdf" in feats
        assert "psd_max" in feats

    def test_extract_features_full(self):
        """Test full feature extraction."""
        sig = np.random.randn(1000)
        fs = 2000

        feats = features.extract_features(sig, fs, feature_set="full")

        # Should have Hudgins + frequency features
        assert len(feats) > 6
        assert "rms" in feats
        assert "mnf" in feats

    def test_extract_features_default(self):
        """Test default feature extraction."""
        sig = np.random.randn(1000)
        fs = 2000

        feats = features.extract_features(sig, fs)

        # Default is 'full'
        assert len(feats) > 6


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_short_signal(self):
        """Test with very short signal."""
        sig = np.array([1.0, 2.0, 3.0])

        # Should not crash
        ssc = features.slope_sign_changes(sig)
        assert isinstance(ssc, int)

    def test_constant_signal(self):
        """Test with constant signal."""
        sig = np.ones(100)

        rms_val = features.rms(sig)
        assert np.isclose(rms_val, 1)

        mav = features.mean_absolute_value(sig)
        assert np.isclose(mav, 1)

        zc = features.zero_crossings(sig)
        assert zc == 0

    def test_all_features_consistent(self):
        """Test that all feature methods work on same signal."""
        sig = np.random.randn(2000)
        fs = 2000

        all_features = features.extract_features(sig, fs, feature_set="full")

        # Check all are valid numeric values
        assert all(np.isfinite(v) for v in all_features.values())
        assert len(all_features) > 0
