"""Windows Live Transcriber — live speech-to-text for system audio.

Single self-contained app: captures the default output device (WASAPI loopback),
transcribes it locally with Cohere Transcribe 2.0 Nano via transcribe-cpp, prints
the transcript live, writes transcript.txt, and on exit saves a timestamped copy
to output/{timestamp}-transcript.txt.

Note: GGML_VK_VISIBLE_DEVICES must be set before transcribe_cpp is imported —
that import happens inside main() so this module can be imported (and tested)
without touching the GPU or loading the model.
"""

import os

# GPU device selection is set in main() before transcribe_cpp is imported.
import argparse
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

# --- App configuration -------------------------------------------------------
TARGET_SR = 16000          # model expects 16 kHz mono
WINDOW_SECONDS = 8.0       # audio window fed to the model
STEP_SECONDS = 1.5         # how often a window is committed
SILENCE_RMS = 0.003        # RMS below which audio counts as silence
MODEL_FILENAME = "cohere-transcribe-2.0-nano-Q8_0.gguf"


def get_app_dir():
    """Folder the app resolves its model/output against.

    Frozen (PyInstaller EXE): the EXE's own folder. Dev: this script's folder.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def save_transcript(app_dir, transcript_path):
    """Copy the live transcript to output/{timestamp}-transcript.txt on exit.

    Returns the saved path, or None if there was nothing worth saving.
    """
    try:
        with open(transcript_path, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError:
        return None
    if not content.strip():
        return None  # nothing was transcribed — don't create an empty file
    output_dir = os.path.join(app_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = os.path.join(output_dir, f"{timestamp}-transcript.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return out_path


def main():
    # Must run before transcribe_cpp is imported (it reads this at load time).
    # Device 1 is the discrete GPU; override via the environment if needed.
    os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "1")
    import transcribe_cpp

    parser = argparse.ArgumentParser(description="Live system-audio transcriber")
    parser.add_argument("--style", choices=["clean", "verbatim"], default="clean")
    parser.add_argument("--timestamps", action="store_true")
    args = parser.parse_args()

    app_dir = get_app_dir()
    model_path = os.path.join(app_dir, MODEL_FILENAME)
    transcript_file = os.path.join(app_dir, "transcript.txt")

    # Start each session with a fresh live transcript.
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write("")

    audio_buffer = np.zeros(0, dtype=np.float32)
    buffer_lock = threading.Lock()
    has_new_audio = False
    total_samples_captured = 0

    p = pyaudio.PyAudio()
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

    if not default_speakers["isLoopbackDevice"]:
        for loopback in p.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                default_speakers = loopback
                break

    native_sr = int(default_speakers["defaultSampleRate"])
    native_channels = default_speakers["maxInputChannels"]

    def format_time(seconds):
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins:02d}:{secs:05.2f}"

    def audio_callback(in_data, frame_count, time_info, status):
        nonlocal audio_buffer, has_new_audio, total_samples_captured
        audio_np = np.frombuffer(in_data, dtype=np.float32)
        if native_channels > 1:
            audio_np = audio_np.reshape(-1, native_channels).mean(axis=1)
        if native_sr != TARGET_SR:
            audio_np = resample_poly(audio_np, TARGET_SR, native_sr).astype(np.float32)

        with buffer_lock:
            audio_buffer = np.concatenate([audio_buffer, audio_np])
            total_samples_captured += len(audio_np)
            max_samples = int(WINDOW_SECONDS * TARGET_SR)
            if len(audio_buffer) > max_samples:
                audio_buffer = audio_buffer[-max_samples:]
            has_new_audio = True

        return (None, pyaudio.paContinue)

    with transcribe_cpp.Model(model_path) as model, model.session() as session:
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=native_channels,
            rate=native_sr,
            frames_per_buffer=int(native_sr * 0.05),
            input=True,
            input_device_index=default_speakers["index"],
            stream_callback=audio_callback,
        )

        print(
            "Live transcriber running. Play audio on this PC; text appears below and "
            "in transcript.txt. Press Ctrl+C to stop — the transcript is then saved to "
            "output/{timestamp}-transcript.txt.",
            flush=True,
        )

        last_committed = ""
        try:
            while True:
                time.sleep(STEP_SECONDS)

                with buffer_lock:
                    if not has_new_audio or len(audio_buffer) < TARGET_SR:
                        continue
                    pcm = audio_buffer.copy()
                    window_end_sec = total_samples_captured / TARGET_SR
                    has_new_audio = False

                if np.sqrt(np.mean(pcm ** 2)) < SILENCE_RMS:
                    continue

                result = session.run(
                    pcm,
                    language="en",
                    transcript_style=args.style,
                    timestamps="word" if args.timestamps else "none",
                )
                text = result.text.strip()

                if text and len(pcm) >= int(WINDOW_SECONDS * TARGET_SR):
                    if text != last_committed:
                        window_start_sec = max(0.0, window_end_sec - (len(pcm) / TARGET_SR))
                        if args.timestamps and getattr(result, "words", None):
                            formatted_words = []
                            for w in result.words:
                                t0 = format_time(window_start_sec + (w.t0_ms / 1000.0))
                                t1 = format_time(window_start_sec + (w.t1_ms / 1000.0))
                                formatted_words.append(f"[{t0} -> {t1}] {w.text.strip()}")
                            line = " ".join(formatted_words)
                        else:
                            line = text
                        with open(transcript_file, "a", encoding="utf-8") as f:
                            f.write(line + "\n")
                        last_committed = text
                        print(line, flush=True)

                    with buffer_lock:
                        audio_buffer = audio_buffer[-int(STEP_SECONDS * TARGET_SR):]

        except KeyboardInterrupt:
            pass
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
            saved = save_transcript(app_dir, transcript_file)
            if saved:
                print(f"\n[Transcript saved: {saved}]", flush=True)


if __name__ == "__main__":
    main()
