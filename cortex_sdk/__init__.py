"""
cortex-sdk: EMG Signal Processing for Neuro-Controlled Prosthetics

A production-grade Python package for processing electromyography (EMG) signals,
with support for real-time streaming, feature extraction, and signal decomposition.
"""

__version__ = "0.1.0"
__author__ = "Cortex Dynamics"
__license__ = "MIT"

from . import signal
from . import features
from . import stream
from . import decomposition
from . import utils

__all__ = [
    "signal",
    "features",
    "stream",
    "decomposition",
    "utils",
]
