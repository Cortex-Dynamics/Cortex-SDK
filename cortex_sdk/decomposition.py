"""
Signal decomposition module for advanced EMG analysis.

Provides PCA, ICA, and wavelet-based decomposition methods.
"""

from typing import Tuple
import numpy as np
from scipy import signal as sp_signal
import pywt
from sklearn.decomposition import PCA, FastICA


def pca_decompose(
    signals: np.ndarray,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform Principal Component Analysis decomposition on multi-channel signals.

    Parameters
    ----------
    signals : np.ndarray
        Input signals with shape (n_samples, n_channels).
    n_components : int
        Number of principal components to extract.

    Returns
    -------
    components : np.ndarray
        Principal components with shape (n_components, n_channels).
    transformed : np.ndarray
        Transformed signals with shape (n_samples, n_components).
    explained_variance : np.ndarray
        Variance explained by each component.

    Raises
    ------
    ValueError
        If n_components is invalid or signals have wrong shape.

    Notes
    -----
    Useful for dimensionality reduction and identifying dominant EMG patterns.
    """
    if signals.ndim != 2:
        raise ValueError(f"signals must be 2D, got {signals.ndim}D")
    if n_components <= 0:
        raise ValueError("n_components must be positive")
    if n_components > signals.shape[1]:
        raise ValueError(
            f"n_components ({n_components}) cannot exceed n_channels ({signals.shape[1]})"
        )

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(signals)

    return (
        pca.components_,
        transformed,
        pca.explained_variance_,
    )


def ica_decompose(
    signals: np.ndarray,
    n_components: int,
    max_iter: int = 500,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform Independent Component Analysis decomposition on multi-channel signals.

    Parameters
    ----------
    signals : np.ndarray
        Input signals with shape (n_samples, n_channels).
    n_components : int
        Number of independent components to extract.
    max_iter : int, optional
        Maximum number of iterations (default: 500).
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    components : np.ndarray
        Independent components with shape (n_components, n_channels).
    transformed : np.ndarray
        Transformed signals (independent sources) with shape (n_samples, n_components).

    Raises
    ------
    ValueError
        If n_components is invalid or signals have wrong shape.

    Notes
    -----
    ICA separates mixed EMG signals into independent source components.
    Useful for artifact removal and signal source separation.
    """
    if signals.ndim != 2:
        raise ValueError(f"signals must be 2D, got {signals.ndim}D")
    if n_components <= 0:
        raise ValueError("n_components must be positive")
    if n_components > signals.shape[1]:
        raise ValueError(
            f"n_components ({n_components}) cannot exceed n_channels ({signals.shape[1]})"
        )

    ica = FastICA(
        n_components=n_components,
        max_iter=max_iter,
        random_state=random_state,
    )
    transformed = ica.fit_transform(signals)

    return ica.components_, transformed


def wavelet_denoise(
    signal_data: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    threshold_method: str = "universal",
) -> np.ndarray:
    """
    Denoise EMG signal using wavelet decomposition and thresholding.

    Parameters
    ----------
    signal_data : np.ndarray
        Input signal (1D array).
    wavelet : str, optional
        Wavelet type (default: 'db4' - Daubechies 4).
        Common choices: 'db4', 'db6', 'sym5', 'coif2'
    level : int, optional
        Decomposition level (default: 4).
        Higher values = more aggressive denoising but more distortion.
    threshold_method : str, optional
        Thresholding method ('universal' or 'soft', default: 'universal').

    Returns
    -------
    np.ndarray
        Denoised signal.

    Raises
    ------
    ValueError
        If parameters are invalid.

    Notes
    -----
    Uses wavelet decomposition with soft thresholding for denoising.
    Universal threshold is computed from noise estimation (Donoho & Johnstone).
    """
    if level <= 0:
        raise ValueError("level must be positive")
    if level > np.log2(len(signal_data)):
        raise ValueError(f"level too high for signal length {len(signal_data)}")

    # Decompose signal
    coeffs = pywt.wavedec(signal_data, wavelet, level=level)

    # Extract detail coefficients (all except first, which is approximation)
    detail_coeffs = coeffs[1:]

    # Estimate noise standard deviation from highest frequency details
    sigma = np.median(np.abs(detail_coeffs[-1])) / 0.6745

    if threshold_method == "universal":
        # Donoho-Johnstone universal threshold
        threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
    elif threshold_method == "soft":
        # Alternative: use a fraction of the signal's standard deviation
        threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
    else:
        raise ValueError(f"Unknown threshold_method: {threshold_method}")

    # Apply soft thresholding to detail coefficients
    thresholded_coeffs = [coeffs[0]]  # Keep approximation coefficients
    for coeff in detail_coeffs:
        # Soft thresholding: shrink coefficients towards zero
        thresholded = np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
        thresholded_coeffs.append(thresholded)

    # Reconstruct signal
    denoised = pywt.waverec(thresholded_coeffs, wavelet)

    # Ensure same length as input
    if len(denoised) > len(signal_data):
        denoised = denoised[: len(signal_data)]
    elif len(denoised) < len(signal_data):
        denoised = np.pad(denoised, (0, len(signal_data) - len(denoised)))

    return denoised
