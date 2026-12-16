
"""Audio preprocessing for FFT + SVM speaker recognition."""

from pathlib import Path
from math import gcd, ceil
import random

import av
import numpy as np
import soundfile as sf
import noisereduce as nr

from scipy.signal import butter, sosfiltfilt, resample_poly


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "Datasets" / "raw"
TRAIN_DIR = ROOT / "Datasets" / "train"
TEST_DIR = ROOT / "Datasets" / "test"

SAMPLE_RATE = 16000
TEST_RATIO = 0.20
RANDOM_SEED = 42

USE_NOISE_REDUCTION = True
NOISE_REDUCTION_STRENGTH = 0.30

SUPPORTED_FORMATS = {".wav", ".m4a"}


# ==========================================
# 1. LOAD M4A AUDIO
# ==========================================

def read_m4a(path, target_rate=SAMPLE_RATE):
    """Decode M4A using PyAV."""

    samples = []

    resampler = av.AudioResampler(
        format="fltp",
        layout="mono",
        rate=target_rate
    )

    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for output in resampler.resample(frame):
                samples.append(
                    output.to_ndarray().reshape(-1)
                )

        # Flush remaining decoded samples
        for output in resampler.resample(None):
            samples.append(
                output.to_ndarray().reshape(-1)
            )

    if not samples:
        raise ValueError(f"Empty M4A recording: {path}")

    audio = np.concatenate(samples)

    return audio.astype(np.float32), target_rate


# ==========================================
# 2. AUDIO PREPROCESSING
# ==========================================

def load_audio(
    path: str | Path,
    target_rate: int = SAMPLE_RATE,
    *,
    preprocessed: bool = False
):
    """
    Read and preprocess an audio recording.

    Steps:
    1. Read WAV or M4A
    2. Convert to mono and 16 kHz
    3. Remove DC offset
    4. High-pass filtering
    5. Gentle noise reduction
    6. Trim excess silence
    7. Normalize loudness
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    # Already processed WAV: avoid filtering twice
    if preprocessed:
        audio, rate = sf.read(
            str(path),
            dtype="float32"
        )

        if audio.ndim != 1 or rate != target_rate:
            raise ValueError(
                f"Expected mono {target_rate} Hz WAV: {path}"
            )

        return audio, rate

    # -------------------------
    # Step 1: Read audio
    # -------------------------

    if path.suffix.lower() == ".m4a":
        audio, rate = read_m4a(path, target_rate)

    elif path.suffix.lower() == ".wav":
        audio, rate = sf.read(
            str(path),
            dtype="float32"
        )

    else:
        raise ValueError(
            f"Unsupported audio format: {path.suffix}"
        )

    # -------------------------
    # Step 2: Mono and resample
    # -------------------------

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError(f"Invalid recording: {path}")

    if rate != target_rate:
        factor = gcd(int(rate), target_rate)

        audio = resample_poly(
            audio,
            target_rate // factor,
            int(rate) // factor
        ).astype(np.float32)

    if len(audio) < int(0.3 * target_rate):
        raise ValueError(f"Recording too short: {path}")

    # -------------------------
    # Step 3: Remove DC offset
    # -------------------------

    audio = audio - np.mean(audio)

    # -------------------------
    # Step 4: High-pass filter
    # -------------------------

    sos = butter(
        2,
        70,
        btype="highpass",
        fs=target_rate,
        output="sos"
    )

    audio = sosfiltfilt(sos, audio)

    # -------------------------
    # Step 5: Noise reduction
    # -------------------------

    if USE_NOISE_REDUCTION and len(audio) >= target_rate:

        audio = nr.reduce_noise(
            y=audio,
            sr=target_rate,
            stationary=False,
            prop_decrease=NOISE_REDUCTION_STRENGTH
        )

    # -------------------------
    # Step 6: Silence trimming
    # -------------------------

    frame = int(0.020 * target_rate)
    hop = int(0.010 * target_rate)

    rms_values = []

    for start in range(0, len(audio) - frame + 1, hop):
        segment = audio[start:start + frame]

        rms = np.sqrt(
            np.mean(segment ** 2)
        )

        rms_values.append(rms)

    rms_values = np.asarray(rms_values)

    if rms_values.size == 0 or np.max(rms_values) < 1e-5:
        raise ValueError(f"Silent recording: {path}")

    noise_floor = np.percentile(rms_values, 15)
    peak_rms = float(np.max(rms_values))

    threshold = max(
        noise_floor * 1.6,
        peak_rms * 0.06,
        0.0001
    )

    active = np.flatnonzero(
        rms_values >= threshold
    )

    if active.size == 0:
        raise ValueError(f"No speech detected: {path}")

    # Preserve 200 ms at the edges
    padding = int(0.2 * target_rate)

    start = max(
        0,
        int(active[0]) * hop - padding
    )

    end = min(
        len(audio),
        int(active[-1]) * hop + frame + padding
    )

    audio = audio[start:end]

    # -------------------------
    # Step 7: Loudness normalization
    # -------------------------

    rms = float(
        np.sqrt(np.mean(audio ** 2))
    )

    peak = float(
        np.max(np.abs(audio))
    )

    if rms < 1e-5 or peak < 1e-5:
        raise ValueError(f"Silent recording: {path}")

    target_rms = 0.08

    gain = min(
        target_rms / rms,
        0.95 / peak
    )

    audio = audio * gain

    return audio.astype(np.float32), target_rate


# ==========================================
# 3. PREPARE DATASET
# ==========================================

def prepare_dataset():
    """
    Input:
        raw / person / sentence / clip.m4a

    Output:
        train / person / sentence_clip.wav
        test  / person / sentence_clip.wav
    """

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing dataset folder: {RAW_DIR}"
        )

    # Prevent mixing old and new training splits
    for folder in (TRAIN_DIR, TEST_DIR):
        if folder.exists() and any(folder.rglob("*.wav")):
            raise RuntimeError(
                f"{folder} already contains processed files. "
                "Back up or clear them before rebuilding."
            )

    rng = random.Random(RANDOM_SEED)

    train_count = 0
    test_count = 0
    groups_found = 0

    for person_dir in sorted(RAW_DIR.iterdir()):

        if not person_dir.is_dir():
            continue

        for sentence_dir in sorted(person_dir.iterdir()):

            if not sentence_dir.is_dir():
                continue

            # Find WAV and M4A files
            clips = sorted(
                file for file in sentence_dir.iterdir()
                if file.is_file()
                and file.suffix.lower() in SUPPORTED_FORMATS
            )

            if not clips:
                continue

            groups_found += 1

            if len(clips) < 2:
                raise ValueError(
                    f"Need at least 2 clips in {sentence_dir}"
                )

            # Avoid duplicate output names
            stems = [clip.stem for clip in clips]

            if len(stems) != len(set(stems)):
                raise ValueError(
                    f"Duplicate filenames in {sentence_dir}. "
                    "For example, 001.wav and 001.m4a."
                )

            rng.shuffle(clips)

            # 80% training / 20% testing
            n_test = min(
                max(1, ceil(len(clips) * TEST_RATIO)),
                len(clips) - 1
            )

            print(
                f"\nProcessing: "
                f"{person_dir.name}/{sentence_dir.name}"
            )

            for index, clip in enumerate(clips):

                is_test = index < n_test

                output_dir = (
                    TEST_DIR if is_test else TRAIN_DIR
                ) / person_dir.name

                output_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                output_name = (
                    f"{sentence_dir.name}_{clip.stem}.wav"
                )

                output_path = output_dir / output_name

                # Preprocess recording
                audio, sr = load_audio(clip)

                # Save as 16-bit PCM WAV
                sf.write(
                    output_path,
                    audio,
                    sr,
                    subtype="PCM_16"
                )

                if is_test:
                    test_count += 1
                else:
                    train_count += 1

                print(
                    f"  {clip.name} -> "
                    f"{'test' if is_test else 'train'}"
                )

    if groups_found == 0:
        raise ValueError(
            "No WAV or M4A recordings found. "
            "Expected raw/person/sentence/clip.m4a"
        )

    print("\n==============================")
    print("PREPROCESSING COMPLETE")
    print("==============================")
    print(f"Training clips: {train_count}")
    print(f"Testing clips:  {test_count}")
    print(f"Sample rate:   {SAMPLE_RATE} Hz")
    print("Output format: WAV (16-bit PCM)")
    print("==============================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    prepare_dataset()
