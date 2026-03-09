"""
Utility functions for EMG signal processing.

Provides synthetic data generation, signal windowing, and data loading utilities.
"""

from typing import Tuple, Optional
import numpy as np
import csv


def generate_synthetic_emg(
    duration: float,
    fs: float,
    n_channels: int = 1,
    snr_db: float = 20.0,
) -> np.ndarray:
    """
    Generate realistic synthetic EMG signals for testing and development.

    Parameters
    ----------
    duration : float
        Duration of signal in seconds.
    fs : float
        Sampling frequency in Hz.
    n_channels : int, optional
        Number of channels (default: 1).
    snr_db : float, optional
        Signal-to-noise ratio in dB (default: 20.0).
        Higher values = cleaner signal, lower values = noisier.

    Returns
    -------
    np.ndarray
        Synthetic EMG signal with shape (n_samples, n_channels).

    Notes
    -----
    Generates EMG-like signals using:
    1. Multiple sinusoidal components (EMG frequency content: 20-500 Hz)
    2. Modulation envelope (varying amplitude)
    3. White Gaussian noise
    4. Powerline interference (50/60 Hz)

    The generated signals mimic real EMG characteristics including frequency
    content, amplitude modulation, and realistic noise levels.
    """
    n_samples = int(duration * fs)
    t = np.arange(n_samples) / fs

    # Initialize signal array
    signal = np.zeros((n_samples, n_channels))

    for ch in range(n_channels):
        # EMG signal components: mix of sinusoids in typical EMG band (20-500 Hz)
        emg_clean = np.zeros(n_samples)

        # Add multiple frequency components (motor unit action potentials)
        frequencies = [50, 100, 150, 200, 250, 300]
        for freq in frequencies:
            phase = np.random.uniform(0, 2 * np.pi)
            amplitude = np.random.uniform(0.5, 1.5)
            emg_clean += amplitude * np.sin(2 * np.pi * freq * t + phase)

        # Add amplitude modulation (muscle activation pattern)
        # Create envelope: combination of slow oscillations
        envelope = (
            1.0
            + 0.5 * np.sin(2 * np.pi * 2 * t)  # 2 Hz modulation
            + 0.3 * np.cos(2 * np.pi * 1.5 * t + np.pi / 4)  # 1.5 Hz modulation
        )
        envelope = np.maximum(envelope, 0.1)  # Prevent zero amplitude
        emg_clean = emg_clean * envelope

        # Add powerline interference (50 or 60 Hz)
        powerline_freq = 60  # Hz
        powerline_amplitude = 0.1
        emg_clean += powerline_amplitude * np.sin(2 * np.pi * powerline_freq * t)

        # Add white Gaussian noise
        signal_power = np.mean(emg_clean ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power) * np.random.randn(n_samples)

        signal[:, ch] = emg_clean + noise

    return signal


def window_signal(
    signal_data: np.ndarray,
    window_size: int,
    overlap: float,
) -> np.ndarray:
    """
    Segment signal into overlapping windows.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal (1D or 2D array).
    window_size : int
        Size of each window in samples.
    overlap : float
        Overlap ratio between 0 and 1 (exclusive).

    Returns
    -------
    np.ndarray
        3D array of windows with shape (n_windows, window_size, ...)
        where ... represents additional dimensions (e.g., channels).

    Raises
    ------
    ValueError
        If parameters are invalid.

    Examples
    --------
    >>> signal = np.random.randn(10000)
    >>> windows = window_signal(signal, window_size=500, overlap=0.5)
    >>> print(windows.shape)  # (19, 500) with 50% overlap
    """
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1 (exclusive)")
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    signal_data = np.atleast_1d(signal_data)

    # Calculate hop size
    hop_size = int(window_size * (1 - overlap))
    if hop_size <= 0:
        hop_size = 1

    # Get signal length
    n_samples = signal_data.shape[0]

    # Calculate number of windows
    n_windows = (n_samples - window_size) // hop_size + 1
    if n_windows <= 0:
        n_windows = 1

    # Create windows
    if signal_data.ndim == 1:
        windows = np.zeros((n_windows, window_size))
        for i in range(n_windows):
            start = i * hop_size
            end = start + window_size
            if end <= n_samples:
                windows[i] = signal_data[start:end]
            else:
                # Pad last window if needed
                windows[i, : n_samples - start] = signal_data[start:]

    else:
        # Multi-dimensional signal
        extra_dims = signal_data.shape[1:]
        windows = np.zeros((n_windows, window_size) + extra_dims)
        for i in range(n_windows):
            start = i * hop_size
            end = start + window_size
            if end <= n_samples:
                windows[i] = signal_data[start:end]
            else:
                windows[i, : n_samples - start] = signal_data[start:]

    return windows


def load_csv(
    filepath: str,
    delimiter: str = ",",
    skip_header: int = 0,
) -> np.ndarray:
    """
    Load EMG data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    delimiter : str, optional
        CSV delimiter (default: ',').
    skip_header : int, optional
        Number of header rows to skip (default: 0).

    Returns
    -------
    np.ndarray
        Loaded data as 2D array (n_samples, n_channels).

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    ValueError
        If file cannot be parsed as numeric data.

    Examples
    --------
    >>> data = load_csv('emg_data.csv')
    >>> print(data.shape)
    """
    try:
        # Try using numpy's loadtxt first (faster for numeric data)
        data = np.loadtxt(
            filepath,
            delimiter=delimiter,
            skiprows=skip_header,
            ndmin=2,
        )
        return data

    except Exception:
        # Fallback to manual CSV reading
        data = []
        with open(filepath, "r") as f:
            reader = csv.reader(f, delimiter=delimiter)
            for i, row in enumerate(reader):
                if i < skip_header:
                    continue
                try:
                    numeric_row = [float(val) for val in row]
                    data.append(numeric_row)
                except ValueError as e:
                    raise ValueError(
                        f"Cannot parse row {i} as numeric data: {row}"
                    ) from e

        if not data:
            raise ValueError("No data found in CSV file")

        return np.array(data)
