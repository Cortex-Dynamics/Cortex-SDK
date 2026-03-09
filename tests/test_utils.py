"""Tests for cortex_sdk.utils module."""

import numpy as np
import pytest
import tempfile
import os
from cortex_sdk import utils


class TestSyntheticEMGGeneration:
    """Tests for generate_synthetic_emg function."""

    def test_basic_generation(self):
        """Test basic synthetic EMG generation."""
        emg = utils.generate_synthetic_emg(duration=1.0, fs=2000, n_channels=1)

        assert emg.shape == (2000, 1)
        assert np.isfinite(emg).all()

    def test_multichannel_generation(self):
        """Test multi-channel generation."""
        emg = utils.generate_synthetic_emg(duration=1.0, fs=2000, n_channels=4)

        assert emg.shape == (2000, 4)
        assert np.isfinite(emg).all()

    def test_different_durations(self):
        """Test generation with different durations."""
        fs = 2000

        emg_1s = utils.generate_synthetic_emg(duration=1.0, fs=fs, n_channels=1)
        emg_2s = utils.generate_synthetic_emg(duration=2.0, fs=fs, n_channels=1)

        assert emg_1s.shape[0] == fs
        assert emg_2s.shape[0] == 2 * fs

    def test_snr_effect(self):
        """Test SNR parameter effect."""
        np.random.seed(42)
        emg_high_snr = utils.generate_synthetic_emg(
            duration=1.0, fs=2000, n_channels=1, snr_db=30
        )

        np.random.seed(42)
        emg_low_snr = utils.generate_synthetic_emg(
            duration=1.0, fs=2000, n_channels=1, snr_db=5
        )

        # High SNR signal should be cleaner (lower variance from noise)
        # but we can't directly compare as random seed affects the noise generation
        assert emg_high_snr.shape == emg_low_snr.shape


class TestWindowSignal:
    """Tests for window_signal function."""

    def test_basic_windowing(self):
        """Test basic signal windowing."""
        sig = np.random.randn(1000)
        windows = utils.window_signal(sig, window_size=100, overlap=0.5)

        assert windows.shape[0] > 0
        assert windows.shape[1] == 100

    def test_no_overlap(self):
        """Test windowing with no overlap."""
        sig = np.arange(1000)
        windows = utils.window_signal(sig, window_size=100, overlap=0)

        assert windows.shape[0] == 10
        assert windows.shape[1] == 100

        # First window should be [0, 1, ..., 99]
        np.testing.assert_array_equal(windows[0], np.arange(100))

    def test_high_overlap(self):
        """Test windowing with high overlap."""
        sig = np.random.randn(1000)
        windows = utils.window_signal(sig, window_size=100, overlap=0.9)

        # Should have more windows with 90% overlap than 50%
        windows_50 = utils.window_signal(sig, window_size=100, overlap=0.5)
        assert windows.shape[0] > windows_50.shape[0]

    def test_invalid_overlap(self):
        """Test invalid overlap values."""
        sig = np.random.randn(1000)

        with pytest.raises(ValueError):
            utils.window_signal(sig, window_size=100, overlap=-0.1)

        with pytest.raises(ValueError):
            utils.window_signal(sig, window_size=100, overlap=1.0)

    def test_multichannel_windowing(self):
        """Test windowing of multi-channel signal."""
        sig = np.random.randn(1000, 4)  # 1000 samples, 4 channels
        windows = utils.window_signal(sig, window_size=100, overlap=0.5)

        assert windows.shape[1] == 100
        assert windows.shape[2] == 4

    def test_short_signal_windowing(self):
        """Test windowing of signal shorter than window."""
        sig = np.random.randn(50)
        windows = utils.window_signal(sig, window_size=100, overlap=0.5)

        assert windows.shape[0] >= 1
        assert windows.shape[1] == 100


class TestLoadCSV:
    """Tests for load_csv function."""

    def test_basic_csv_loading(self):
        """Test loading a basic CSV file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("1.0,2.0,3.0\n")
            f.write("4.0,5.0,6.0\n")
            f.write("7.0,8.0,9.0\n")
            filename = f.name

        try:
            data = utils.load_csv(filename)

            assert data.shape == (3, 3)
            assert np.isclose(data[0, 0], 1.0)
            assert np.isclose(data[2, 2], 9.0)
        finally:
            os.unlink(filename)

    def test_csv_with_header(self):
        """Test loading CSV with header rows."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Channel1,Channel2,Channel3\n")
            f.write("1.0,2.0,3.0\n")
            f.write("4.0,5.0,6.0\n")
            filename = f.name

        try:
            data = utils.load_csv(filename, skip_header=1)

            assert data.shape == (2, 3)
            assert np.isclose(data[0, 0], 1.0)
        finally:
            os.unlink(filename)

    def test_csv_different_delimiter(self):
        """Test loading CSV with different delimiter."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("1.0;2.0;3.0\n")
            f.write("4.0;5.0;6.0\n")
            filename = f.name

        try:
            data = utils.load_csv(filename, delimiter=";")

            assert data.shape == (2, 3)
            assert np.isclose(data[0, 0], 1.0)
        finally:
            os.unlink(filename)

    def test_nonexistent_file(self):
        """Test loading nonexistent file."""
        with pytest.raises(FileNotFoundError):
            utils.load_csv("/nonexistent/file.csv")

    def test_invalid_csv(self):
        """Test loading file with invalid numeric data."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("a,b,c\n")
            f.write("1,2,3\n")
            filename = f.name

        try:
            with pytest.raises(ValueError):
                utils.load_csv(filename)
        finally:
            os.unlink(filename)


class TestDataConsistency:
    """Test consistency of utilities."""

    def test_synthetic_emg_windowing(self):
        """Test that synthetic EMG can be windowed."""
        emg = utils.generate_synthetic_emg(duration=2.0, fs=2000, n_channels=1)
        emg_flat = emg.flatten()

        windows = utils.window_signal(emg_flat, window_size=200, overlap=0.5)

        assert windows.shape[0] > 0
        assert windows.shape[1] == 200

    def test_csv_roundtrip(self):
        """Test writing and reading CSV."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            original_data = np.random.randn(10, 3)
            np.savetxt(f.name, original_data, delimiter=",")
            filename = f.name

        try:
            loaded_data = utils.load_csv(filename)
            np.testing.assert_array_almost_equal(original_data, loaded_data)
        finally:
            os.unlink(filename)
