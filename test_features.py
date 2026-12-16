from preprocessing import load_audio
from features import extract_fft_features

audio, sr = load_audio(
    "Datasets/train/Wat/good_morning_Recording (138).wav",
    preprocessed=True
)

features = extract_fft_features(audio, sr)

print("Feature vector shape:", features.shape)
print("First 10 features:", features[:10])