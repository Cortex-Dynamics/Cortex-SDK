"""
Signal preprocessing module for EMG signal conditioning.

Provides functions for filtering, envelope extraction, rectification, and normalization
of electromyography signals.
"""

from typing import Optional, Dict, Any, Union
import numpy as np
from scipy import signal as sp_signal


def bandpass_filter(
    signal_data: np.ndarray,
    low_freq: float,
    high_freq: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """
    Apply a Butterworth bandpass filter to the signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal (1D array).
    low_freq : float
        Lower cutoff frequency in Hz.
    high_freq : float
        Upper cutoff frequency in Hz.
    fs : float
        Sampling frequency in Hz.
    order : int, optional
        Filter order (default: 4).

    Returns
    -------
    np.ndarray
        Filtered signal.

    Raises
    ------
    ValueError
        If frequencies are invalid or outside Nyquist range.
    """
    if low_freq < 0 or high_freq < 0:
        raise ValueError("Frequencies must be non-negative")
    if low_freq >= high_freq:
        raise ValueError("low_freq must be less than high_freq")
    if high_freq >= fs / 2:
        raise ValueError(f"high_freq must be less than Nyquist frequency ({fs/2} Hz)")

    nyquist = fs / 2
    low = low_freq / nyquist
    high = high_freq / nyquist

    b, a = sp_signal.butter(order, [low, high], btype="band")
    filtered = sp_signal.filtfilt(b, a, signal_data)

    return filtered


def notch_filter(
    signal_data: np.ndarray,
    freq: float,
    fs: float,
    quality: float = 30,
) -> np.ndarray:
    """
    Apply a notch filter to remove powerline interference (50/60 Hz).

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal (1D array).
    freq : float
        Frequency to notch out (Hz), typically 50 or 60 Hz.
    fs : float
        Sampling frequency in Hz.
    quality : float, optional
        Quality factor (Q). Higher Q = narrower notch (default: 30).

    Returns
    -------
    np.ndarray
        Filtered signal.

    Raises
    ------
    ValueError
        If frequency is outside valid range.
    """
    if freq <= 0 or freq >= fs / 2:
        raise ValueError(f"Notch frequency must be between 0 and {fs/2} Hz")

    w0 = freq / (fs / 2)
    b, a = sp_signal.iirnotch(w0, quality)
    filtered = sp_signal.filtfilt(b, a, signal_data)

    return filtered


def full_wave_rectify(signal_data: np.ndarray) -> np.ndarray:
    """
    Apply full-wave rectification to the signal (absolute value).

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.

    Returns
    -------
    np.ndarray
        Rectified signal (absolute value).
    """
    return np.abs(signal_data)


def rms_envelope(
    signal_data: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """
    Extract RMS envelope using a sliding window.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    window_size : int
        Size of the sliding window in samples.

    Returns
    -------
    np.ndarray
        RMS envelope signal (same length as input).

    Notes
    -----
    The envelope is computed using a sliding window RMS calculation.
    Boundaries are handled by zero-padding.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if window_size > len(signal_data):
        raise ValueError("window_size cannot be larger than signal length")

    # Pad signal at both ends
    half_window = window_size // 2
    padded = np.pad(signal_data, (half_window, half_window), mode="constant")

    # Compute RMS for each window
    envelope = np.zeros(len(signal_data))
    for i in range(len(signal_data)):
        window_data = padded[i : i + window_size]
        envelope[i] = np.sqrt(np.mean(window_data ** 2))

    return envelope


def normalize(
    signal_data: np.ndarray,
    method: str = "zscore",
) -> np.ndarray:
    """
    Normalize the signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    method : str, optional
        Normalization method ('zscore' or 'minmax', default: 'zscore').

    Returns
    -------
    np.ndarray
        Normalized signal.

    Raises
    ------
    ValueError
        If method is not recognized.
    """
    if method == "zscore":
        mean = np.mean(signal_data)
        std = np.std(signal_data)
        if std == 0:
            return signal_data - mean
        return (signal_data - mean) / std

    elif method == "minmax":
        sig_min = np.min(signal_data)
        sig_max = np.max(signal_data)
        if sig_max == sig_min:
            return np.zeros_like(signal_data)
        return (signal_data - sig_min) / (sig_max - sig_min)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def preprocess_pipeline(
    signal_data: np.ndarray,
    fs: float,
    config: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Apply a complete preprocessing pipeline with configurable steps.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal (1D array).
    fs : float
        Sampling frequency in Hz.
    config : dict, optional
        Configuration dictionary with keys:
        - 'bandpass': {'low': float, 'high': float, 'order': int}
        - 'notch': {'freq': float, 'quality': float}
        - 'rectify': bool
        - 'envelope': {'window_size': int}
        - 'normalize': bool or {'method': str}

        Default config if None:
        {
            'bandpass': {'low': 10, 'high': 500, 'order': 4},
            'notch': {'freq': 60, 'quality': 30},
            'rectify': True,
            'envelope': {'window_size': 100},
            'normalize': True
        }

    Returns
    -------
    np.ndarray
        Preprocessed signal.

    Examples
    --------
    >>> signal_data = np.random.randn(10000)
    >>> fs = 2000
    >>> processed = preprocess_pipeline(signal_data, fs)
    """
    if config is None:
        config = {
            "bandpass": {"low": 10, "high": 500, "order": 4},
            "notch": {"freq": 60, "quality": 30},
            "rectify": True,
            "envelope": {"window_size": 100},
            "normalize": True,
        }

    processed = signal_data.copy()

    # Bandpass filter
    if "bandpass" in config:
        bp_params = config["bandpass"]
        processed = bandpass_filter(
            processed,
            bp_params["low"],
            bp_params["high"],
            fs,
            bp_params.get("order", 4),
        )

    # Notch filter
    if "notch" in config:
        notch_params = config["notch"]
        processed = notch_filter(
            processed,
            notch_params["freq"],
            fs,
            notch_params.get("quality", 30),
        )

    # Rectification
    if config.get("rectify", True):
        processed = full_wave_rectify(processed)

    # Envelope extraction
    if "envelope" in config:
        env_params = config["envelope"]
        processed = rms_envelope(processed, env_params["window_size"])

    # Normalization
    if "normalize" in config:
        normalize_cfg = config["normalize"]
        if isinstance(normalize_cfg, bool) and normalize_cfg:
            processed = normalize(processed, method="zscore")
        elif isinstance(normalize_cfg, dict):
            processed = normalize(processed, method=normalize_cfg.get("method", "zscore"))

    return processed
