"""Draw waveform, full-recording FFT, and STFT spectrogram; save PNGs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # write PNG files, even without a desktop display
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft
from preprocessing import load_audio
from features import FFT_SIZE, HOP_SIZE

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "Datasets" / "raw"
OUTPUT_DIR = ROOT / "Output" / "visualize"


def visualize(filename: str) -> list[Path]:
    path = Path(filename)
    if not path.is_absolute():
        path = INPUT_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"Audio not found: {path}")
    audio, rate = load_audio(path)
    times = np.arange(len(audio)) / rate
    try:
        rel = path.resolve().relative_to(INPUT_DIR.resolve())
        folder = OUTPUT_DIR / rel.parent
    except ValueError:
        folder = OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    saved = []

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, audio, linewidth=0.7)
    ax.set(xlabel="Time (s)", ylabel="Amplitude", title=f"Waveform: {path.name}")
    fig.tight_layout()
    output = folder / f"{path.stem}_waveform.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    saved.append(output)

    fft = np.fft.rfft(audio * np.hanning(len(audio)))
    freqs = np.fft.rfftfreq(len(audio), d=1 / rate)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, np.abs(fft), linewidth=0.7)
    ax.set(xlim=(0, min(4000, rate / 2)), xlabel="Frequency (Hz)",
           ylabel="Magnitude", title=f"Full-recording FFT: {path.name}")
    fig.tight_layout()
    output = folder / f"{path.stem}_fft.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    saved.append(output)

    f, t, s = stft(audio, fs=rate, nperseg=FFT_SIZE,
                   noverlap=FFT_SIZE-HOP_SIZE, boundary=None, padded=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.pcolormesh(t, f, 20 * np.log10(np.maximum(np.abs(s), 1e-8)),
                          shading="auto", cmap="viridis")
    ax.set(ylim=(0, min(4000, rate / 2)), xlabel="Time (s)",
           ylabel="Frequency (Hz)", title=f"STFT spectrogram: {path.name}")
    fig.colorbar(image, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    output = folder / f"{path.stem}_spectrogram.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    saved.append(output)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot a recording from Datasets/raw")
    parser.add_argument("filename", nargs="?", help="e.g. person_A/day1_01.wav")
    args = parser.parse_args()
    filename = args.filename or input("File inside Datasets/raw: ").strip()
    try:
        for output in visualize(filename):
            print(f"Saved: {output.relative_to(ROOT)}")
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
