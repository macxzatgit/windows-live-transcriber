import os
os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"  # Must be set BEFORE importing transcribe_cpp

import argparse
import threading
import time
import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly
import transcribe_cpp

parser = argparse.ArgumentParser()
parser.add_argument("--style", choices=["clean", "verbatim"], default="clean")
parser.add_argument("--timestamps", action="store_true")
args = parser.parse_args()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cohere-transcribe-2.0-nano-Q8_0.gguf")
OUTPUT_FILE = os.path.join(BASE_DIR, "transcript.txt")

TARGET_SR = 16000
WINDOW_SECONDS = 8.0
STEP_SECONDS = 1.5
SILENCE_RMS = 0.003

audio_buffer = np.zeros(0, dtype=np.float32)
buffer_lock = threading.Lock()
has_new_audio = False
total_samples_captured = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("")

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
    global audio_buffer, has_new_audio, total_samples_captured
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

with transcribe_cpp.Model(MODEL_PATH) as model, model.session() as session:
    stream = p.open(
        format=pyaudio.paFloat32,
        channels=native_channels,
        rate=native_sr,
        frames_per_buffer=int(native_sr * 0.05),
        input=True,
        input_device_index=default_speakers["index"],
        stream_callback=audio_callback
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
                timestamps="word" if args.timestamps else "none"
            )
            text = result.text.strip()

            if text and len(pcm) >= int(WINDOW_SECONDS * TARGET_SR):
                if text != last_committed:
                    window_start_sec = max(0.0, window_end_sec - (len(pcm) / TARGET_SR))
                    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                        if args.timestamps and getattr(result, "words", None):
                            formatted_words = []
                            for w in result.words:
                                t0 = format_time(window_start_sec + (w.t0_ms / 1000.0))
                                t1 = format_time(window_start_sec + (w.t1_ms / 1000.0))
                                formatted_words.append(f"[{t0} -> {t1}] {w.text.strip()}")
                            f.write(" ".join(formatted_words) + "\n")
                        else:
                            f.write(text + "\n")
                    last_committed = text

                with buffer_lock:
                    audio_buffer = audio_buffer[-int(STEP_SECONDS * TARGET_SR):]

    except KeyboardInterrupt:
        pass
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
