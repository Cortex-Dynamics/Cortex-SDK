"""Tests for cortex_sdk.signal module."""

import numpy as np
import pytest
from cortex_sdk import signal


class TestBandpassFilter:
    """Tests for bandpass_filter function."""

    def test_basic_filtering(self):
        """Test basic bandpass filtering."""
        # Create signal with 10 Hz + 100 Hz + 500 Hz components
        fs = 1000
        t = np.arange(0, 1, 1 / fs)
        sig = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 500 * t)

        # Filter 20-300 Hz
        filtered = signal.bandpass_filter(sig, 20, 300, fs, order=4)

        assert len(filtered) == len(sig)
        assert np.isfinite(filtered).all()
        # 100 Hz component should pass, 10 and 500 Hz should be attenuated

    def test_invalid_frequencies(self):
        """Test invalid frequency parameters."""
        sig = np.random.randn(1000)
        fs = 1000

        with pytest.raises(ValueError):
            signal.bandpass_filter(sig, 100, 50, fs)  # low > high

        with pytest.raises(ValueError):
            signal.bandpass_filter(sig, -10, 100, fs)  # negative frequency

        with pytest.raises(ValueError):
            signal.bandpass_filter(sig, 100, 600, fs)  # exceeds Nyquist


class TestNotchFilter:
    """Tests for notch_filter function."""

    def test_notch_50hz(self):
        """Test notch filter at 50 Hz."""
        fs = 1000
        t = np.arange(0, 1, 1 / fs)
        # Mix of 50 Hz (noise) and 100 Hz (signal)
        sig = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 100 * t)

        filtered = signal.notch_filter(sig, 50, fs, quality=30)

        assert len(filtered) == len(sig)
        assert np.isfinite(filtered).all()

    def test_invalid_notch_freq(self):
        """Test invalid notch frequency."""
        sig = np.random.randn(1000)
        fs = 1000

        with pytest.raises(ValueError):
            signal.notch_filter(sig, -10, fs)  # negative

        with pytest.raises(ValueError):
            signal.notch_filter(sig, 600, fs)  # exceeds Nyquist


class TestRectification:
    """Tests for full_wave_rectify function."""

    def test_rectification(self):
        """Test full-wave rectification."""
        sig = np.array([-1, -2, 1, 2, -3])
        rectified = signal.full_wave_rectify(sig)

        expected = np.array([1, 2, 1, 2, 3])
        np.testing.assert_array_equal(rectified, expected)


class TestRMSEnvelope:
    """Tests for rms_envelope function."""

    def test_envelope_extraction(self):
        """Test RMS envelope extraction."""
        sig = np.random.randn(1000)
        envelope = signal.rms_envelope(sig, window_size=100)

        assert len(envelope) == len(sig)
        assert np.all(envelope >= 0)  # RMS is non-negative

    def test_window_size_validation(self):
        """Test window size validation."""
        sig = np.random.randn(100)

        with pytest.raises(ValueError):
            signal.rms_envelope(sig, window_size=0)

        with pytest.raises(ValueError):
            signal.rms_envelope(sig, window_size=200)  # Larger than signal


class TestNormalization:
    """Tests for normalize function."""

    def test_zscore_normalization(self):
        """Test z-score normalization."""
        sig = np.array([1, 2, 3, 4, 5], dtype=float)
        normalized = signal.normalize(sig, method="zscore")

        assert np.isclose(np.mean(normalized), 0, atol=1e-10)
        assert np.isclose(np.std(normalized), 1, atol=1e-10)

    def test_minmax_normalization(self):
        """Test min-max normalization."""
        sig = np.array([0, 5, 10], dtype=float)
        normalized = signal.normalize(sig, method="minmax")

        assert normalized[0] == 0
        assert normalized[-1] == 1
        assert np.all((normalized >= 0) & (normalized <= 1))

    def test_invalid_normalization_method(self):
        """Test invalid normalization method."""
        sig = np.random.randn(100)

        with pytest.raises(ValueError):
            signal.normalize(sig, method="unknown")


class TestPreprocessPipeline:
    """Tests for preprocess_pipeline function."""

    def test_default_pipeline(self):
        """Test default preprocessing pipeline."""
        sig = np.random.randn(2000)
        fs = 2000

        processed = signal.preprocess_pipeline(sig, fs)

        assert len(processed) == len(sig)
        assert np.isfinite(processed).all()

    def test_custom_config(self):
        """Test custom preprocessing configuration."""
        sig = np.random.randn(2000)
        fs = 2000

        config = {
            "bandpass": {"low": 20, "high": 400, "order": 3},
            "notch": False,
            "rectify": False,
            "envelope": False,
            "normalize": False,
        }

        processed = signal.preprocess_pipeline(sig, fs, config=config)

        assert len(processed) == len(sig)
        assert np.isfinite(processed).all()

    def test_pipeline_with_all_steps(self):
        """Test pipeline with all steps enabled."""
        sig = np.random.randn(4000)
        fs = 2000

        config = {
            "bandpass": {"low": 10, "high": 500, "order": 4},
            "notch": {"freq": 60, "quality": 30},
            "rectify": True,
            "envelope": {"window_size": 200},
            "normalize": True,
        }

        processed = signal.preprocess_pipeline(sig, fs, config=config)

        assert len(processed) == len(sig)
        assert np.isfinite(processed).all()
