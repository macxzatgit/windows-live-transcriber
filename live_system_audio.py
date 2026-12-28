"""Windows Live Transcriber — live speech-to-text for system audio.

Single self-contained app: captures the default output device (WASAPI loopback),
transcribes it locally with Cohere Transcribe 2.0 Nano via transcribe-cpp, prints
the transcript live, writes transcript.txt, and writes a timestamped copy to
output/{timestamp}-transcript.txt.

Saving is write-through: every committed line is appended to both files as it
appears, and the output file is created lazily on the first line (so empty runs
never create one). The transcript is therefore preserved no matter how the
process ends (Ctrl+C, Ctrl+Break, closing the console window, or a crash).
Ctrl+C still gives a clean stop: it flushes the remaining buffered audio first.

Note: GGML_VK_VISIBLE_DEVICES must be set before transcribe_cpp is imported —
that import happens inside main() so this module can be imported (and tested)
without touching the GPU or loading the model.
"""

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from datetime import datetime

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

# --- App configuration -------------------------------------------------------
TARGET_SR = 16000          # model expects 16 kHz mono
WINDOW_SECONDS = 8.0       # audio window fed to the model
STEP_SECONDS = 1.5         # how often a window is committed
SILENCE_RMS = 0.003        # RMS below which audio counts as silence
MIN_FLUSH_SECONDS = 1.0    # shortest remaining tail transcribed on Ctrl+C
MODEL_FILENAME = "cohere-transcribe-2.0-nano-Q8_0.gguf"


def get_app_dir():
    """Folder the app resolves its model/output against.

    Frozen (PyInstaller EXE): the EXE's own folder. Dev: this script's folder.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def pause_if_frozen():
    """Keep a double-clicked EXE's console open so errors aren't missed."""
    if not getattr(sys, "frozen", False):
        return
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input("Press Enter to exit...")
    except (EOFError, OSError):
        pass


def ensure_model_exists(model_path):
    """Exit with a clear, visible message when the model file is missing."""
    if os.path.isfile(model_path):
        return
    print(
        f"Model file not found: {model_path}\n"
        f"Place {MODEL_FILENAME} in the same folder as the app.",
        file=sys.stderr,
        flush=True,
    )
    pause_if_frozen()
    sys.exit(1)


class TranscriptWriter:
    """Live transcript file + write-through timestamped copy under output/.

    transcript.txt is truncated when the writer is created. The timestamped
    copy is created lazily on the first committed line, so an empty run never
    creates an output file and a killed/crashed run keeps everything already
    committed (each line is flushed to disk as it is written).
    """

    def __init__(self, app_dir, started_at=None):
        self.app_dir = app_dir
        self.transcript_path = os.path.join(app_dir, "transcript.txt")
        self.output_dir = os.path.join(app_dir, "output")
        self.started_at = started_at or datetime.now()
        self.saved_path = None
        with open(self.transcript_path, "w", encoding="utf-8") as f:
            f.write("")

    def _ensure_output_path(self):
        if self.saved_path is None:
            os.makedirs(self.output_dir, exist_ok=True)
            stamp = self.started_at.strftime("%Y-%m-%d_%H-%M-%S")
            candidate = os.path.join(self.output_dir, f"{stamp}-transcript.txt")
            suffix = 2
            while os.path.exists(candidate):
                candidate = os.path.join(
                    self.output_dir, f"{stamp}-{suffix}-transcript.txt"
                )
                suffix += 1
            self.saved_path = candidate
        return self.saved_path

    def append(self, line):
        """Append one non-empty line to both transcript.txt and the copy."""
        if not line.strip():
            return False
        out_path = self._ensure_output_path()
        with open(self.transcript_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return True


def format_time(seconds):
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


def format_result_line(result, timestamps, window_start_sec):
    """Format one model Result as a transcript line, or None if empty."""
    text = result.text.strip()
    if not text:
        return None
    if timestamps and getattr(result, "words", None):
        formatted_words = []
        for w in result.words:
            t0 = format_time(window_start_sec + (w.t0_ms / 1000.0))
            t1 = format_time(window_start_sec + (w.t1_ms / 1000.0))
            formatted_words.append(f"[{t0} -> {t1}] {w.text.strip()}")
        return " ".join(formatted_words)
    return text


def is_silent(pcm):
    """True when the clip is empty or its RMS is below the silence threshold."""
    if len(pcm) == 0:
        return True
    return float(np.sqrt(np.mean(pcm ** 2))) < SILENCE_RMS


def pending_audio_slice(audio_buffer, total_samples_captured,
                        pending_from_sample):
    """Samples in audio_buffer captured at or after pending_from_sample."""
    buffer_start = total_samples_captured - len(audio_buffer)
    start = max(pending_from_sample, buffer_start)
    if start >= total_samples_captured:
        return np.zeros(0, dtype=np.float32)
    return audio_buffer[start - buffer_start:].copy()


def trim_kept_audio(audio_buffer, total_samples_captured, keep_from_sample):
    """Drop buffered samples older than keep_from_sample (keeps newer ones)."""
    buffer_start = total_samples_captured - len(audio_buffer)
    index = max(keep_from_sample - buffer_start, 0)
    return audio_buffer[index:].copy()


def main():
    # Must run before transcribe_cpp is imported (it reads this at load time).
    # Device 1 is the discrete GPU; override via the environment if needed.
    os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "1")

    parser = argparse.ArgumentParser(description="Live system-audio transcriber")
    parser.add_argument("--style", choices=["clean", "verbatim"], default="clean")
    parser.add_argument("--timestamps", action="store_true")
    args = parser.parse_args()

    # Treat Ctrl+Break like Ctrl+C so both stop cleanly and flush the tail.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    app_dir = get_app_dir()
    model_path = os.path.join(app_dir, MODEL_FILENAME)
    ensure_model_exists(model_path)

    import transcribe_cpp

    writer = TranscriptWriter(app_dir)

    audio_buffer = np.zeros(0, dtype=np.float32)
    buffer_lock = threading.Lock()
    has_new_audio = False
    total_samples_captured = 0
    pending_from_sample = 0  # audio before this was already transcribed

    p = None
    stream = None
    try:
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
                "Live transcriber running. Play audio on this PC; text appears below, "
                "in transcript.txt, and in output/{timestamp}-transcript.txt. "
                "Press Ctrl+C to stop.",
                flush=True,
            )

            last_committed = ""

            def commit_result(result, window_end_sec, pcm_len):
                nonlocal last_committed
                text = result.text.strip()
                if not text or text == last_committed:
                    return False
                window_start_sec = max(0.0, window_end_sec - (pcm_len / TARGET_SR))
                line = format_result_line(result, args.timestamps, window_start_sec)
                if not line:
                    return False
                writer.append(line)
                last_committed = text
                print(line, flush=True)
                return True

            interrupted = False
            try:
                while True:
                    time.sleep(STEP_SECONDS)

                    with buffer_lock:
                        if not has_new_audio or len(audio_buffer) < TARGET_SR:
                            continue
                        pcm = audio_buffer.copy()
                        window_end_sample = total_samples_captured
                        window_end_sec = window_end_sample / TARGET_SR
                        has_new_audio = False

                    if is_silent(pcm):
                        continue

                    result = session.run(
                        pcm,
                        language="en",
                        transcript_style=args.style,
                        timestamps="word" if args.timestamps else "none",
                    )
                    text = result.text.strip()

                    if text and len(pcm) >= int(WINDOW_SECONDS * TARGET_SR):
                        commit_result(result, window_end_sec, len(pcm))
                        pending_from_sample = window_end_sample
                        # Keep a short overlap of the processed window plus any
                        # audio captured while the model ran (never drop the latter).
                        keep_from = window_end_sample - int(STEP_SECONDS * TARGET_SR)
                        with buffer_lock:
                            audio_buffer = trim_kept_audio(
                                audio_buffer, total_samples_captured, keep_from
                            )

            except KeyboardInterrupt:
                interrupted = True
            finally:
                if stream is not None:
                    try:
                        stream.stop_stream()
                    finally:
                        stream.close()
                        stream = None

                if interrupted:
                    with buffer_lock:
                        tail = pending_audio_slice(
                            audio_buffer, total_samples_captured, pending_from_sample
                        )
                        window_end_sec = total_samples_captured / TARGET_SR
                    if (len(tail) >= int(MIN_FLUSH_SECONDS * TARGET_SR)
                            and not is_silent(tail)):
                        try:
                            result = session.run(
                                tail,
                                language="en",
                                transcript_style=args.style,
                                timestamps="word" if args.timestamps else "none",
                            )
                            commit_result(result, window_end_sec, len(tail))
                        except Exception as exc:
                            print(
                                f"\n[Warning: could not transcribe the remaining audio: {exc}]",
                                file=sys.stderr,
                                flush=True,
                            )

                if writer.saved_path:
                    print(f"\n[Transcript saved: {writer.saved_path}]", flush=True)
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if p is not None:
            p.terminate()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        pause_if_frozen()
        sys.exit(1)
