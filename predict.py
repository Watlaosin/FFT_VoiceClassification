"""Predict which registered speaker produced a WAV recording."""
import argparse
from pathlib import Path
import joblib
from features import extract_fft_features
from preprocessing import load_audio

ROOT = Path(__file__).resolve().parent


def predict(path: str | Path) -> str:
    model_path = ROOT / "models" / "speaker_svm.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run train.py first.")
    # Only load joblib files produced by your own project; pickle-based files can run code.
    model = joblib.load(model_path)
    audio, rate = load_audio(path)
    features = extract_fft_features(audio, rate)
    return str(model.predict(features.reshape(1, -1))[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, help="Path to a WAV recording")
    args = parser.parse_args()
    print(f"Predicted speaker: {predict(args.file)}")
