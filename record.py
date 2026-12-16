"""Optional: record directly with a computer microphone (phones also work)."""
import argparse
from pathlib import Path
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True, help="e.g. person_A")
    parser.add_argument("--session", required=True, help="e.g. day1")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()
    if args.count < 1 or args.seconds <= 0:
        parser.error("count and seconds must be positive")
    speaker = Path(args.speaker)
    if speaker.name != args.speaker or args.speaker in (".", ".."):
        parser.error("speaker must be a single folder name")
    dest = ROOT / "Datasets" / "raw" / args.speaker
    dest.mkdir(parents=True, exist_ok=True)
    for index in range(1, args.count + 1):
        output = dest / f"{args.session}_{index:03d}.wav"
        if output.exists():
            print(f"Skipping existing file: {output.name}")
            continue
        input(f"Press Enter, then speak (recording {index}/{args.count})...")
        audio = sd.rec(int(args.seconds * 16000), samplerate=16000,
                       channels=1, dtype="float32")
        sd.wait()
        sf.write(output, audio, 16000, subtype="PCM_16")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
