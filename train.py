
"""Train and evaluate an FFT-based SVM speaker classifier."""

from pathlib import Path
from collections import Counter

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import load_audio
from features import extract_fft_features


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

TRAIN_DIR = ROOT / "Datasets" / "train"
TEST_DIR = ROOT / "Datasets" / "test"

MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "Output" / "evaluation"

MODEL_NAME = "speaker_svm.joblib"


# ==========================================
# 1. LOAD DATASET AND EXTRACT FFT FEATURES
# ==========================================

def read_split(
    directory: Path
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read processed WAV recordings.

    Expected structure:
        directory/
            person_A/
                hello_001.wav
            person_B/
                hello_001.wav

    Returns:
        X: FFT feature matrix
        y: Speaker labels
    """

    files = sorted(directory.glob("*/*.wav"))

    if not files:
        raise ValueError(
            f"No WAV recordings found in {directory}"
        )

    X = []
    y = []

    for path in files:

        # Already processed, so do not filter twice
        audio, rate = load_audio(
            path,
            preprocessed=True
        )

        # Extract 1026 FFT features
        features = extract_fft_features(
            audio,
            rate
        )

        X.append(features)

        # Parent folder is the speaker label
        y.append(path.parent.name)

    X = np.stack(X)
    y = np.array(y)

    return X, y


# ==========================================
# 2. TRAIN AND EVALUATE SVM
# ==========================================

def main():

    print("\n==============================")
    print("FFT + SVM SPEAKER CLASSIFIER")
    print("==============================")

    # Load training and testing data
    print("\nLoading datasets...")

    X_train, y_train = read_split(TRAIN_DIR)
    X_test, y_test = read_split(TEST_DIR)

    speakers = np.unique(y_train)

    # Validate dataset
    if len(speakers) < 2:
        raise ValueError(
            "At least 2 speakers are required."
        )

    if set(y_test) != set(speakers):
        raise ValueError(
            "Train and test must contain the same speakers."
        )

    # Display dataset information
    print("\nDataset information:")
    print(f"Training recordings: {len(X_train)}")
    print(f"Testing recordings:  {len(X_test)}")
    print(f"Number of speakers:  {len(speakers)}")
    print(f"FFT features:        {X_train.shape[1]}")

    print("\nTraining distribution:")
    for speaker, count in sorted(Counter(y_train).items()):
        print(f"  {speaker}: {count}")

    print("\nTesting distribution:")
    for speaker, count in sorted(Counter(y_test).items()):
        print(f"  {speaker}: {count}")

    # --------------------------
    # Create SVM model
    # --------------------------

    print("\nTraining SVM classifier...")

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        )
    )

    # Train model using FFT features
    model.fit(X_train, y_train)

    print("Training completed!")

    # --------------------------
    # Evaluate model
    # --------------------------

    predicted = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predicted
    )

    print("\n==============================")
    print("MODEL EVALUATION")
    print("==============================")

    print(f"\nTest accuracy: {accuracy:.2%}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predicted,
            labels=speakers,
            zero_division=0
        )
    )

    # --------------------------
    # Save trained model
    # --------------------------

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODELS_DIR / MODEL_NAME

    joblib.dump(
        model,
        model_path
    )

    print(f"\nSaved model: {model_path}")

    # --------------------------
    # Save confusion matrix
    # --------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predicted,
        labels=speakers,
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        "FFT + SVM Speaker Classification"
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / "confusion_matrix.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved confusion matrix: {output_path}")

    print("\n==============================")
    print("TRAINING COMPLETE")
    print("==============================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    main()
