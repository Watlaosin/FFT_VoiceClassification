
"""Live FFT + SVM speaker recognition with a STOP button."""

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import queue
import time
import tkinter as tk

import joblib
import numpy as np
import sounddevice as sd
import soundfile as sf

from preprocessing import load_audio
from features import extract_fft_features


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "speaker_svm.joblib"

RECORD_SECONDS = 4.0
MIN_RMS = 0.008


# ==========================================
# LIVE TEST APPLICATION
# ==========================================

class LiveTestApp:

    def __init__(self):

        self.window = tk.Tk()
        self.window.title("FFT + SVM Live Test")
        self.window.geometry("360x230")
        self.window.resizable(False, False)
        self.window.configure(bg="#151923")

        self.stop_event = threading.Event()
        self.messages = queue.Queue()

        self.record_start = None

        # Title
        tk.Label(
            self.window,
            text="LIVE SPEAKER RECOGNITION",
            font=("Arial", 15, "bold"),
            fg="white",
            bg="#151923"
        ).pack(pady=(20, 12))

        # Countdown
        self.timer_label = tk.Label(
            self.window,
            text="4.0s",
            font=("Arial", 32, "bold"),
            fg="#00D4FF",
            bg="#151923"
        )
        self.timer_label.pack()

        # Status
        self.status_label = tk.Label(
            self.window,
            text="Initializing...",
            font=("Arial", 11),
            fg="#AAAAAA",
            bg="#151923"
        )
        self.status_label.pack(pady=8)

        # STOP button
        self.stop_button = tk.Button(
            self.window,
            text="■  STOP",
            font=("Arial", 14, "bold"),
            bg="#E63946",
            fg="white",
            activebackground="#B91C1C",
            activeforeground="white",
            width=15,
            command=self.stop
        )
        self.stop_button.pack(pady=8)

        # Also stop when closing the window
        self.window.protocol(
            "WM_DELETE_WINDOW",
            self.stop
        )

        # Start microphone worker
        self.worker = threading.Thread(
            target=self.live_loop,
            daemon=True
        )
        self.worker.start()

        # Update window regularly
        self.window.after(50, self.update_ui)

    # ======================================
    # RECORD AUDIO
    # ======================================

    def record_audio(self, sample_rate):

        total_samples = int(
            RECORD_SECONDS * sample_rate
        )

        chunks = []
        recorded_samples = 0

        self.messages.put(
            ("recording", time.monotonic())
        )

        print("\nRecording... Speak now!")

        # Small blocks allow STOP to respond
        # during an active recording.
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32"
        ) as stream:

            while recorded_samples < total_samples:

                if self.stop_event.is_set():
                    return None

                remaining = (
                    total_samples - recorded_samples
                )

                block_size = min(1024, remaining)

                data, overflowed = stream.read(
                    block_size
                )

                chunks.append(data[:, 0].copy())

                recorded_samples += len(data)

        if self.stop_event.is_set():
            return None

        return np.concatenate(chunks)

    # ======================================
    # PREDICT SPEAKER
    # ======================================

    def predict_speaker(
        self,
        model,
        recording,
        sample_rate
    ):

        rms = float(
            np.sqrt(np.mean(recording ** 2))
        )

        if rms < MIN_RMS:
            print("Audio too quiet. Skipping.")
            return None

        self.messages.put(
            ("status", "Processing audio...")
        )

        # Save temporary recording
        with TemporaryDirectory() as temp_dir:

            temp_path = (
                Path(temp_dir) / "live_audio.wav"
            )

            sf.write(
                temp_path,
                recording,
                sample_rate,
                subtype="PCM_16"
            )

            # Apply the same preprocessing
            # used for training
            audio, sr = load_audio(temp_path)

        if self.stop_event.is_set():
            return None

        # Extract FFT features
        features = extract_fft_features(
            audio,
            sr
        )

        # SVM prediction
        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        return prediction

    # ======================================
    # LIVE RECOGNITION LOOP
    # ======================================

    def live_loop(self):

        try:

            if not MODEL_PATH.is_file():
                raise FileNotFoundError(
                    f"Model not found: {MODEL_PATH}"
                )

            print("Loading SVM model...")

            # Only load models you trust.
            model = joblib.load(MODEL_PATH)

            print("Model loaded successfully!")

            device = sd.query_devices(kind="input")

            sample_rate = int(
                round(device["default_samplerate"])
            )

            print(f"Microphone: {device['name']}")
            print(f"Sample rate: {sample_rate} Hz")

            while not self.stop_event.is_set():

                recording = self.record_audio(
                    sample_rate
                )

                if recording is None:
                    break

                try:
                    prediction = self.predict_speaker(
                        model,
                        recording,
                        sample_rate
                    )

                    if self.stop_event.is_set():
                        break

                    if prediction is not None:

                        print("\n======================")
                        print(
                            f"PREDICTED: {prediction}"
                        )
                        print("======================")

                        self.messages.put(
                            ("status", f"Predicted: {prediction}")
                        )

                    else:
                        self.messages.put(
                            ("status", "Audio too quiet")
                        )

                except ValueError as error:
                    print(f"Skipped: {error}")

        except Exception as error:
            print(f"\nError: {error}")
            self.messages.put(
                ("status", f"Error: {error}")
            )

        finally:
            self.messages.put(("done", None))

    # ======================================
    # STOP BUTTON
    # ======================================

    def stop(self):

        self.stop_event.set()

        self.status_label.config(
            text="Stopping..."
        )

        self.stop_button.config(
            state="disabled"
        )

    # ======================================
    # UPDATE GUI
    # ======================================

    def update_ui(self):

        try:
            while True:

                message, value = (
                    self.messages.get_nowait()
                )

                if message == "recording":

                    self.record_start = value

                    self.status_label.config(
                        text="Recording..."
                    )

                elif message == "status":

                    self.record_start = None

                    self.status_label.config(
                        text=value
                    )

                elif message == "done":

                    self.window.destroy()
                    return

        except queue.Empty:
            pass

        # Update countdown
        if self.record_start is not None:

            elapsed = (
                time.monotonic()
                - self.record_start
            )

            remaining = max(
                0,
                RECORD_SECONDS - elapsed
            )

            self.timer_label.config(
                text=f"{remaining:.1f}s"
            )

        self.window.after(
            50,
            self.update_ui
        )

    # ======================================
    # START
    # ======================================

    def run(self):
        self.window.mainloop()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    app = LiveTestApp()
    app.run()
