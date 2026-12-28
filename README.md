# Windows Live Transcriber

Real-time speech-to-text for **system audio** on Windows. Everything your PC plays — videos, music, calls, game audio — is transcribed live by a local AI model. No cloud, no API keys, no microphone needed.

The app captures your default output device via **WASAPI loopback**, streams it through **Cohere Transcribe 2.0 Nano** (a 450M-parameter open ASR model, Apache 2.0) running on the GPU through [transcribe-cpp](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf), prints the transcript live in the console, appends it to `transcript.txt`, and on a clean exit saves a timestamped copy to `output/`.

## How it works

`live_system_audio.py` is a single self-contained app — there is no separate viewer. It:

1. Captures the default output device (WASAPI loopback) and resamples to 16 kHz mono.
2. Runs the model over an 8-second sliding window (1.5 s step), skipping silence.
3. Prints each committed line live and appends it to `transcript.txt`.
4. On **Ctrl+C**, saves the whole transcript to `output/{timestamp}-transcript.txt`.

| File | Role |
|---|---|
| `live_system_audio.py` | The app — capture, transcribe, live print, `transcript.txt`, auto-save on exit |
| `start_clean_transcript.bat` | One-click launcher: clean mode |
| `start_verbatim_transcript.bat` | One-click launcher: verbatim mode |
| `start_timestamps_transcript.bat` | One-click launcher: clean mode + word-level timestamps |
| `activate-venv.txt` | The venv activation command (`.\.venv\Scripts\Activate.ps1`) |
| `cohere-transcribe-2.0-nano-Q8_0.gguf` | The ASR model (~0.5 GB — **not committed**, see Setup) |
| `output/` | Auto-saved timestamped transcripts (created on exit — **not committed**) |

## Requirements

- Windows 10/11
- Python 3.12 (developed on 3.12.10)
- A GPU with Vulkan support (the model runs on GPU via GGML Vulkan)
- Python packages: `transcribe-cpp`, `PyAudioWPatch`, `numpy`, `scipy`
- The model file `cohere-transcribe-2.0-nano-Q8_0.gguf`

## Setup

1. Create and activate a virtual environment in this folder:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   pip install transcribe-cpp PyAudioWPatch numpy scipy
   ```

3. Download the model and place it in this folder, next to `live_system_audio.py`:

   - [`cohere-transcribe-2.0-nano-Q8_0.gguf`](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf) (~0.5 GB) from the `handy-computer/cohere-transcribe-2.0-nano-gguf` Hugging Face repo (a transcribe.cpp-ready quantization of the official [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) model).
   - The filename must be exactly `cohere-transcribe-2.0-nano-Q8_0.gguf` (other quantizations from the same repo — Q4_K_M, Q5_K_M, Q6_K, F16, BF16 — also work if you rename or update `MODEL_FILENAME`).

## Usage

Play any audio on your PC, then double-click one of the launchers:

| Launcher | Mode |
|---|---|
| `start_clean_transcript.bat` | Clean transcript (filler words and hesitations removed) — default |
| `start_verbatim_transcript.bat` | Verbatim transcript (keeps everything) |
| `start_timestamps_transcript.bat` | Clean transcript with word-level timestamps |

New lines appear in the console window and are appended to `transcript.txt`. Press **Ctrl+C** in the console window to stop — the app shuts down and saves the transcript to `output/{timestamp}-transcript.txt`.

> **Note:** the timestamped copy is only written on a clean **Ctrl+C** exit. Closing the console window with the ✕ button kills the process without saving (the live `transcript.txt` still has the run's text, but no `output/` copy is made). Stop with Ctrl+C.

### Manual / CLI use

```powershell
.\.venv\Scripts\Activate.ps1

python live_system_audio.py                    # clean mode
python live_system_audio.py --style verbatim   # keep filler words
python live_system_audio.py --timestamps       # word-level timestamps
```

Flags: `--style clean|verbatim` (default `clean`) and `--timestamps` (word-level timing). The two flags combine.

## Output

`transcript.txt` is truncated when a run starts, then one line is appended per transcribed audio window:

```
Accurate open model on the main speech to text.
Leaderboard sounds great, but a lot of them just say that...
```

With `--timestamps`, each line carries word-level timing:

```
[00:03.20 -> 00:03.65] hello [00:03.65 -> 00:04.10] world
```

On a clean exit (Ctrl+C), the full transcript is copied to `output/{timestamp}-transcript.txt`, e.g. `output/2025-12-28_14-30-05-transcript.txt`. Empty runs are not saved.

## Standalone EXE (no Python needed)

The app can be packaged into a Windows executable with [PyInstaller](https://pyinstaller.org). Two build recipes are committed; both bundle the app and its native libraries but **not** the 0.5 GB model — place the model next to the EXE.

| Recipe | Output | Trade-off |
|---|---|---|
| `WindowsLiveTranscriber-onefile.spec` | `dist\WindowsLiveTranscriber.exe` — a **single file** | Unpacks ~175 MB to a temp folder on each launch, so startup takes a few seconds |
| `WindowsLiveTranscriber.spec` | `dist\WindowsLiveTranscriber\` — EXE + `_internal` folder | Starts instantly; keep the folder together when copying |

### Build

```powershell
.\.venv\Scripts\Activate.ps1
pip install pyinstaller

# single-file EXE (what most people want):
pyinstaller --noconfirm WindowsLiveTranscriber-onefile.spec

# ...or the faster-starting folder build:
pyinstaller --noconfirm WindowsLiveTranscriber.spec
```

Both specs carry an `excludes` list that strips the unrelated heavy packages that happen to live in the dev venv (`torch`, `transformers`, `librosa`, `numba`, …) — the app only needs `numpy`, `scipy`, `pyaudiowpatch` and `transcribe_cpp`. This keeps the bundle at ~175 MB instead of ~870 MB. If the venv's extra packages change, keep the two `excludes` lists in sync.

### Run the EXE

1. Copy the EXE (and, for the folder build, its `_internal` folder) to any folder.
2. Put `cohere-transcribe-2.0-nano-Q8_0.gguf` in the **same folder** as the EXE.
3. Double-click the EXE, play audio, and press **Ctrl+C** to stop — the transcript is saved to `output\{timestamp}-transcript.txt` next to the EXE.

The EXE resolves the model and `output/` relative to its own folder, so the whole thing is portable.

## Configuration

Tunables live at the top of `live_system_audio.py`:

| Constant | Default | Meaning |
|---|---|---|
| `WINDOW_SECONDS` | 8.0 | Audio window fed to the model |
| `STEP_SECONDS` | 1.5 | How often a window is committed |
| `SILENCE_RMS` | 0.003 | RMS below which audio counts as silence and is skipped |
| `TARGET_SR` | 16000 | Resample rate — keep at 16 kHz (what the model expects) |

Other notes:

- **GPU selection:** `GGML_VK_VISIBLE_DEVICES = "1"` picks Vulkan device #1. On a machine with a single GPU, change it to `"0"` if the model fails to load.
- **Language:** hardcoded to `"en"` in the `session.run(...)` call. The model supports 14 languages (en, fr, de, it, es, pt, el, nl, pl, zh, ja, ko, vi, ar) — edit that line to switch.
- **Paths:** the `.bat` launchers hardcode `C:\AI\projects\live-transcriber` — edit them if the project lives elsewhere. The packaged EXE instead uses its own folder.

## Notes & limitations

- Captures **what the PC plays** (system-audio loopback), not the microphone.
- `transcript.txt` is overwritten at the start of every run; the timestamped `output/` copies accumulate.
- The model file, `.venv/`, `output/`, `transcript.txt` and the PyInstaller `build/`/`dist/` outputs are gitignored — they're large and machine-specific, so clone, run Setup, and you're ready.
- Model license: Apache 2.0 (Cohere).

## Support

If this project saves you time, consider buying me a coffee:

[!["Buy Me A Coffee"](https://www.buymeacoffee.com/assets/img/custom_images/orange_img.png)](https://buymeacoffee.com/deanslist1x)