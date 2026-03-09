"""
Real-time streaming module for EMG signal processing.

Provides ring buffer-based streaming interface for low-latency EMG processing.
"""

from typing import Optional, Dict, Literal
import numpy as np
from . import signal as sig_module
from . import features as feat_module


class EMGStream:
    """
    Ring buffer-based streaming interface for real-time EMG processing.

    This class manages a circular buffer that allows continuous sampling of EMG
    signals while providing windowed feature extraction.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz.
    window_size : int
        Size of the processing window in samples.
    overlap : float, optional
        Overlap ratio between windows (0 to 1, default: 0.5).
    n_channels : int, optional
        Number of EMG channels (default: 1).
    preprocess_config : dict, optional
        Configuration for signal preprocessing (see signal.preprocess_pipeline).
        If None, no preprocessing is applied.

    Attributes
    ----------
    fs : float
        Sampling frequency.
    window_size : int
        Window size in samples.
    hop_size : int
        Number of samples to advance per frame (based on overlap).
    n_channels : int
        Number of channels.
    """

    def __init__(
        self,
        fs: float,
        window_size: int,
        overlap: float = 0.5,
        n_channels: int = 1,
        preprocess_config: Optional[Dict] = None,
    ):
        """Initialize the EMGStream."""
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be between 0 and 1 (exclusive)")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if n_channels <= 0:
            raise ValueError("n_channels must be positive")

        self.fs = fs
        self.window_size = window_size
        self.overlap = overlap
        self.n_channels = n_channels
        self.preprocess_config = preprocess_config

        # Calculate hop size (samples to advance per window)
        self.hop_size = int(window_size * (1 - overlap))
        if self.hop_size <= 0:
            self.hop_size = 1

        # Ring buffer: size is 2x window size to handle overlap
        self.buffer_size = window_size * 2
        self.buffer = np.zeros((self.buffer_size, n_channels))

        # Current write position in buffer
        self.write_pos = 0

        # Counter for tracking frames
        self.frame_count = 0

        # Ready flag: True when we have enough samples for first window
        self._ready = False
        self._samples_accumulated = 0

    def push(self, samples: np.ndarray) -> None:
        """
        Push new samples into the stream buffer.

        Parameters
        ----------
        samples : np.ndarray
            New samples with shape (n_samples, n_channels) or (n_samples,) for single channel.

        Raises
        ------
        ValueError
            If samples have incorrect shape.
        """
        samples = np.atleast_1d(samples)

        # Handle 1D input for single channel
        if samples.ndim == 1:
            if self.n_channels != 1:
                raise ValueError(
                    f"Expected {self.n_channels} channels, got 1D array"
                )
            samples = samples.reshape(-1, 1)
        elif samples.ndim == 2:
            if samples.shape[1] != self.n_channels:
                raise ValueError(
                    f"Expected {self.n_channels} channels, got {samples.shape[1]}"
                )
        else:
            raise ValueError(f"samples must be 1D or 2D, got {samples.ndim}D")

        # Write samples into circular buffer
        n_samples = samples.shape[0]
        for i in range(n_samples):
            self.buffer[self.write_pos % self.buffer_size] = samples[i]
            self.write_pos += 1
            self._samples_accumulated += 1

        # Set ready flag after first window accumulation
        if not self._ready and self._samples_accumulated >= self.window_size:
            self._ready = True

    def get_window(self, window_num: int = -1) -> np.ndarray:
        """
        Get the current (or specified) window of data.

        Parameters
        ----------
        window_num : int, optional
            Which window to retrieve (-1 for current, default: -1).

        Returns
        -------
        np.ndarray
            Window data with shape (window_size, n_channels).

        Raises
        ------
        RuntimeError
            If stream is not ready (not enough samples accumulated).
        """
        if not self._ready:
            raise RuntimeError(
                f"Stream not ready. Accumulated {self._samples_accumulated}/{self.window_size} samples"
            )

        # Current read position (most recent window)
        read_pos = (self.write_pos - self.window_size) % self.buffer_size

        # Extract window (may wrap around buffer)
        window = np.zeros((self.window_size, self.n_channels))
        for i in range(self.window_size):
            pos = (read_pos + i) % self.buffer_size
            window[i] = self.buffer[pos]

        return window

    def is_ready(self) -> bool:
        """
        Check if stream has enough data for processing.

        Returns
        -------
        bool
            True if stream has accumulated at least window_size samples.
        """
        return self._ready

    def get_features(
        self,
        feature_set: Literal["fast", "full", "frequency", "hudgins"] = "fast",
        preprocess: bool = True,
    ) -> Dict[str, float]:
        """
        Extract features from the current window.

        Parameters
        ----------
        feature_set : {'fast', 'full', 'frequency', 'hudgins'}, optional
            Feature set to extract (default: 'fast').
        preprocess : bool, optional
            Whether to apply preprocessing (if configured, default: True).

        Returns
        -------
        dict
            Dictionary of extracted features.

        Raises
        ------
        RuntimeError
            If stream is not ready.
        """
        if not self._ready:
            raise RuntimeError("Stream not ready")

        # Get window data
        window = self.get_window()

        # Process each channel and extract features
        if self.n_channels == 1:
            # Single channel
            signal_data = window.flatten()

            if preprocess and self.preprocess_config is not None:
                signal_data = sig_module.preprocess_pipeline(
                    signal_data, self.fs, self.preprocess_config
                )

            features = feat_module.extract_features(
                signal_data, self.fs, feature_set=feature_set
            )

        else:
            # Multi-channel: extract features per channel, then average
            all_channel_features = []
            for ch in range(self.n_channels):
                signal_data = window[:, ch]

                if preprocess and self.preprocess_config is not None:
                    signal_data = sig_module.preprocess_pipeline(
                        signal_data, self.fs, self.preprocess_config
                    )

                ch_features = feat_module.extract_features(
                    signal_data, self.fs, feature_set=feature_set
                )
                all_channel_features.append(ch_features)

            # Average across channels
            features = {}
            for key in all_channel_features[0].keys():
                values = [ch_feat[key] for ch_feat in all_channel_features]
                features[key] = float(np.mean(values))

        return features

    def reset(self) -> None:
        """Reset the stream buffer and state."""
        self.buffer.fill(0)
        self.write_pos = 0
        self.frame_count = 0
        self._ready = False
        self._samples_accumulated = 0

    def __len__(self) -> int:
        """Return number of complete windows accumulated."""
        if not self._ready:
            return 0
        return max(0, (self._samples_accumulated - self.window_size) // self.hop_size + 1)

    def __repr__(self) -> str:
        """Return string representation."""
        status = "ready" if self._ready else "not ready"
        return (
            f"EMGStream(fs={self.fs}Hz, window={self.window_size}samples, "
            f"overlap={self.overlap}, n_channels={self.n_channels}, status={status})"
        )
