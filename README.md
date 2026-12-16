# FFT + SVM Speaker Classifier

**Goal:** Given a short WAV recording, predict which of your registered speakers is talking.
This uses short-time FFT (STFT) log-magnitude summaries, **not** MFCC.

## Quick start (VS Code + uv)

1. Open this folder in VS Code. Install Python 3.12+ and uv.
2. Open the terminal and run `uv sync`.
3. Collect voice recordings with permission. Ask all speakers to say the **same phrase** (e.g. "Please open the window and turn on the light."). Record several separate sessions per speaker. Using the same phone is best initially.
4. Put WAV files under `Datasets/raw/<speaker>/`, e.g. `Datasets/raw/person_A/day1_001.wav`. For `.m4a` phone recordings, convert to WAV first (FFmpeg example: `ffmpeg -i input.m4a -ac 1 -ar 16000 output.wav`).
5. Copy earlier sessions for each speaker into `Datasets/train/<speaker>/`, and reserve a **completely separate session** (ideally another day) for `Datasets/test/<speaker>/`. Never copy parts of the same recording into both splits.
6. Visualize: `uv run python visualizer.py person_A/day1_001.wav` (reads from Datasets/raw). PNGs save to `Output/visualize/person_A/`.
7. Train/evaluate: `uv run python train.py`. The model saves to `models/speaker_svm.joblib` and the confusion matrix to `Output/evaluation/`.
8. Predict: `uv run python predict.py Datasets/test/person_A/day4_001.wav`.

Optional computer microphone recording: `uv run python record.py --speaker person_A --session day1 --count 10 --seconds 4`.

## Architecture

- `preprocessing.py` loads WAV, mixes to mono, resamples to 16 kHz, trims long silence, normalizes amplitude.
- `features.py` computes 1024-point short-time FFT with hop 256 samples, then 513 means and 513 standard deviations = **1026 features per clip**.
- `train.py` standardizes the features with `StandardScaler` then trains an RBF-kernel SVM. It evaluates on separate test sessions, saves the fitted model, and plots confusion matrix.
- `predict.py` loads the fitted model and predicts the most likely known speaker.
- `visualizer.py` saves a waveform, a full-recording FFT plot, and an STFT spectrogram.

## Suggested first experiment

Start with 3–4 consenting speakers, ~30 training and 10 test clips per person, around 3–5 seconds each. The test clips should be recorded in a session not used for training.

**Limits:** A new unknown person will still be classified as one of the speakers in the training set. This starter is not reliable identity verification. Phone or room differences and very short clips can distort results. Training and test sessions must not overlap.

## Dataset folders

```text
Datasets/
  raw/person_A/day1_001.wav
  raw/person_B/day1_001.wav
  train/person_A/day1_001.wav
  train/person_B/day1_001.wav
  test/person_A/day4_001.wav
  test/person_B/day4_001.wav
```

The folders are created for you and initially empty. The program will show an error until you add WAV recordings.
