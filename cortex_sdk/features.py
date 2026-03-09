"""
Feature extraction module for EMG signal analysis.

Provides time-domain and frequency-domain feature extraction for EMG signals,
including Hudgins features and spectral features.
"""

from typing import Dict, Literal, Optional
import numpy as np
from scipy import signal as sp_signal


def rms(signal_data: np.ndarray) -> float:
    """
    Calculate Root Mean Square (RMS) of the signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.

    Returns
    -------
    float
        RMS value.
    """
    return float(np.sqrt(np.mean(signal_data ** 2)))


def mean_absolute_value(signal_data: np.ndarray) -> float:
    """
    Calculate Mean Absolute Value (MAV) of the signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.

    Returns
    -------
    float
        MAV value.
    """
    return float(np.mean(np.abs(signal_data)))


def zero_crossings(
    signal_data: np.ndarray,
    threshold: float = 0,
) -> int:
    """
    Count zero crossings with optional threshold.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    threshold : float, optional
        Threshold for zero crossing detection (default: 0).
        A crossing is counted when sign changes and magnitude exceeds threshold.

    Returns
    -------
    int
        Number of zero crossings.
    """
    # Subtract threshold and check sign changes
    crossed = np.diff(np.sign(signal_data - threshold)).nonzero()[0]
    return len(crossed)


def slope_sign_changes(
    signal_data: np.ndarray,
    threshold: float = 0,
) -> int:
    """
    Count slope sign changes (SSC) with optional threshold.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    threshold : float, optional
        Threshold for SSC detection (default: 0).

    Returns
    -------
    int
        Number of slope sign changes.

    Notes
    -----
    SSC is the number of times the slope of the EMG signal changes sign.
    """
    if len(signal_data) < 3:
        return 0

    ssc_count = 0
    for i in range(1, len(signal_data) - 1):
        val1 = signal_data[i] - signal_data[i - 1]
        val2 = signal_data[i + 1] - signal_data[i]

        if val1 * val2 < 0:  # Sign change
            if np.abs(val1) > threshold or np.abs(val2) > threshold:
                ssc_count += 1

    return ssc_count


def waveform_length(signal_data: np.ndarray) -> float:
    """
    Calculate waveform length (WL) of the signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.

    Returns
    -------
    float
        Waveform length.

    Notes
    -----
    WL is the cumulative length of the signal waveform over a segment.
    """
    if len(signal_data) < 2:
        return 0.0

    diff = np.diff(signal_data)
    wl = np.sum(np.abs(diff))
    return float(wl)


def willison_amplitude(
    signal_data: np.ndarray,
    threshold: float = 0.01,
) -> int:
    """
    Calculate Willison Amplitude (WAMP).

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    threshold : float, optional
        Amplitude threshold (default: 0.01).

    Returns
    -------
    int
        Willison amplitude count.

    Notes
    -----
    WAMP counts the number of times the change between consecutive samples
    exceeds a given threshold.
    """
    if len(signal_data) < 2:
        return 0

    diff = np.abs(np.diff(signal_data))
    wamp = np.sum(diff > threshold)
    return int(wamp)


def hudgins_features(signal_data: np.ndarray) -> Dict[str, float]:
    """
    Extract all Hudgins time-domain features.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.

    Returns
    -------
    dict
        Dictionary containing all Hudgins features:
        - 'mav': Mean Absolute Value
        - 'rms': Root Mean Square
        - 'wl': Waveform Length
        - 'zc': Zero Crossings
        - 'ssc': Slope Sign Changes
        - 'wamp': Willison Amplitude

    Notes
    -----
    Hudgins et al. (1994) identified these six time-domain features
    as highly discriminative for EMG-based gesture recognition.
    """
    return {
        "mav": mean_absolute_value(signal_data),
        "rms": rms(signal_data),
        "wl": waveform_length(signal_data),
        "zc": zero_crossings(signal_data),
        "ssc": slope_sign_changes(signal_data),
        "wamp": willison_amplitude(signal_data),
    }


def frequency_features(
    signal_data: np.ndarray,
    fs: float,
) -> Dict[str, float]:
    """
    Extract frequency-domain features using spectral analysis.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    dict
        Dictionary containing frequency features:
        - 'mnf': Mean Frequency
        - 'mdf': Median Frequency
        - 'psd_max': Peak Power Spectral Density
        - 'spectral_moment_1': First spectral moment
        - 'spectral_moment_2': Second spectral moment
        - 'spectral_moment_3': Third spectral moment

    Notes
    -----
    Uses Welch's method for PSD estimation to reduce variance.
    """
    # Compute power spectral density
    freqs, psd = sp_signal.welch(signal_data, fs, nperseg=min(256, len(signal_data)))

    # Ensure positive PSD (handle numerical errors)
    psd = np.maximum(psd, 0)

    # Normalize PSD
    psd_norm = psd / np.sum(psd) if np.sum(psd) > 0 else psd

    # Mean Frequency (MNF)
    mnf = float(np.sum(freqs * psd_norm))

    # Median Frequency (MDF)
    cumsum_psd = np.cumsum(psd_norm)
    mdf_idx = np.argmin(np.abs(cumsum_psd - 0.5))
    mdf = float(freqs[mdf_idx])

    # Peak PSD
    psd_max = float(np.max(psd))

    # Spectral moments
    sm1 = float(np.sum((freqs ** 1) * psd_norm))
    sm2 = float(np.sum((freqs ** 2) * psd_norm))
    sm3 = float(np.sum((freqs ** 3) * psd_norm))

    return {
        "mnf": mnf,
        "mdf": mdf,
        "psd_max": psd_max,
        "spectral_moment_1": sm1,
        "spectral_moment_2": sm2,
        "spectral_moment_3": sm3,
    }


def extract_features(
    signal_data: np.ndarray,
    fs: float,
    feature_set: Literal["fast", "full", "frequency", "hudgins"] = "full",
) -> Dict[str, float]:
    """
    Extract a configurable set of features from EMG signal.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal.
    fs : float
        Sampling frequency in Hz.
    feature_set : {'fast', 'full', 'frequency', 'hudgins'}, optional
        Feature set to extract (default: 'full'):
        - 'fast': RMS, MAV (fastest)
        - 'hudgins': Hudgins 6 features
        - 'frequency': Frequency-domain features only
        - 'full': All features (RMS, MAV, WL, ZC, SSC, WAMP, frequency features)

    Returns
    -------
    dict
        Dictionary of extracted features.

    Examples
    --------
    >>> signal = np.random.randn(1000)
    >>> features = extract_features(signal, fs=2000, feature_set='full')
    >>> print(f"RMS: {features['rms']}")
    """
    features_dict = {}

    if feature_set in ("fast", "full", "hudgins"):
        hudgins = hudgins_features(signal_data)
        features_dict.update(hudgins)

    if feature_set in ("frequency", "full"):
        freq_feats = frequency_features(signal_data, fs)
        features_dict.update(freq_feats)

    if feature_set == "fast":
        # Only keep the fastest features
        features_dict = {k: v for k, v in features_dict.items() if k in ["mav", "rms"]}

    return features_dict
