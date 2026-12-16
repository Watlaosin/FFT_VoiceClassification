
"""Extract fixed-length FFT features for speaker recognition."""

import numpy as np
from scipy.signal import stft

# FFT configuration
FFT_SIZE = 1024
HOP_SIZE = 256
SAMPLE_RATE = 16000


def extract_fft_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extract FFT-based features from a voice recording.

    Returns:
        1026-dimensional feature vector:
        - 513 mean log-magnitude values
        - 513 standard deviation values
    """

    audio = np.asarray(audio, dtype=np.float32)

    # Validate input
    if audio.ndim != 1:
        raise ValueError("Audio must be mono.")

    if len(audio) < FFT_SIZE:
        raise ValueError("Audio recording is too short.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is silent.")

    # Step 1: Short-Time Fourier Transform
    frequencies, times, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=FFT_SIZE,
        noverlap=FFT_SIZE - HOP_SIZE,
        boundary=None,
        padded=False
    )

    # Step 2: Extract magnitude
    magnitude = np.abs(spectrum)

    # Step 3: Logarithmic scaling
    log_magnitude = np.log1p(magnitude)

    # Step 4: Statistical feature extraction
    mean_features = log_magnitude.mean(axis=1)
    std_features = log_magnitude.std(axis=1)

    # Step 5: Combine into one vector
    features = np.concatenate([
        mean_features,
        std_features
    ])

    return features.astype(np.float32)
