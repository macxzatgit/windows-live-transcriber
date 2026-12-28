# Windows Live Transcriber

Real-time speech-to-text for **system audio** on Windows. Everything your PC plays — videos, music, calls, game audio — is transcribed live by a local AI model. No cloud, no API keys, no microphone needed.

The app captures your default output device via **WASAPI loopback**, streams it through **Cohere Transcribe 2.0 Nano** (a 450M-parameter open ASR model, Apache 2.0) running on the GPU through [transcribe-cpp](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf), prints the transcript live in the console, appends it to `transcript.txt`, and auto-saves a timestamped copy to `output/` as each line is committed.

## How it works

`live_system_audio.py` is a single self-contained app — there is no separate viewer. It:

1. Captures the default output device (WASAPI loopback) and resamples to 16 kHz mono.
2. Runs the model over an 8-second sliding window (1.5 s step), skipping silence.
3. Prints each committed line live and writes it immediately to both `transcript.txt` and `output/{timestamp}-transcript.txt` (created on the first committed line, so empty runs create no file).
4. On **Ctrl+C** (or **Ctrl+Break**), transcribes the remaining buffered audio and exits cleanly. Because every line is written through as it appears, closing the console window with ✕ or a crash never loses text that was already committed.

| File | Role |
|---|---|
| `live_system_audio.py` | The app — capture, transcribe, live print, `transcript.txt`, write-through auto-save |
| `start_clean_transcript.bat` | One-click launcher: clean mode |
| `start_verbatim_transcript.bat` | One-click launcher: verbatim mode |
| `start_timestamps_transcript.bat` | One-click launcher: clean mode + word-level timestamps |
| `build-exes.ps1` | Builds both EXE variants and places the model beside each output |
| `tests/test_live_transcriber.py` | Unit tests (no model/GPU/audio device required) |
| `CHANGELOG.md` | Change history |
| `activate-venv.txt` | The venv activation command (`.\.venv\Scripts\Activate.ps1`) |
| `cohere-transcribe-2.0-nano-Q8_0.gguf` | The ASR model (~0.5 GB — **not committed**, see Setup) |
| `output/` | Auto-saved timestamped transcripts (created on the first committed line — **not committed**) |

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

New lines appear in the console window and are written immediately to `transcript.txt` and `output/{timestamp}-transcript.txt`. Press **Ctrl+C** in the console window to stop — the app transcribes whatever is still buffered, releases the audio device and model, and exits.

> **Note:** the timestamped copy is saved line-by-line while the app runs, so closing the console window with the ✕ button (or a crash) keeps everything already committed. **Ctrl+C** is still the recommended stop: it also transcribes the final few seconds of buffered audio, whereas ✕ kills the process immediately and skips that tail.

### Manual / CLI use

```powershell
.\.venv\Scripts\Activate.ps1

python live_system_audio.py                    # clean mode
python live_system_audio.py --style verbatim   # keep filler words
python live_system_audio.py --timestamps       # word-level timestamps
```

Flags: `--style clean|verbatim` (default `clean`) and `--timestamps` (word-level timing). The two flags combine.

### Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The unit tests cover the transcript writer/auto-save paths, formatting, buffer helpers and app-path resolution. They do not load the model, touch the GPU, or open an audio device.

## Output

`transcript.txt` is truncated when a run starts, then one line is appended per transcribed audio window (and written to the timestamped copy in `output/` at the same time):

```
Accurate open model on the main speech to text.
Leaderboard sounds great, but a lot of them just say that...
```

With `--timestamps`, each line carries word-level timing:

```
[00:03.20 -> 00:03.65] hello [00:03.65 -> 00:04.10] world
```

The auto-saved copy is named after the run's **start** time, e.g. `output/2025-12-28_14-30-05-transcript.txt`. It is created on the first committed line — a run that transcribes nothing creates no `output/` file. If a run starts in the same second as an existing file, a `-2`, `-3`, … suffix is added so older transcripts are never overwritten.

## Standalone EXE (no Python needed)

The app can be packaged into a Windows executable with [PyInstaller](https://pyinstaller.org). Two build recipes are committed; both bundle the app and its native libraries but **not** the 0.5 GB model — place the model next to the EXE.

| Recipe | Output | Trade-off |
|---|---|---|
| `WindowsLiveTranscriber-onefile.spec` | `dist\WindowsLiveTranscriber.exe` — a **single file** | Unpacks ~175 MB of dependencies to a temp folder on each launch, so startup takes a few seconds |
| `WindowsLiveTranscriber.spec` | `dist\WindowsLiveTranscriber\` — EXE + `_internal` folder | Starts instantly; keep the folder together when copying |

Both `dist\` builds are produced from the current `live_system_audio.py` and committed recipes, with the model placed beside each output by `build-exes.ps1` (a hardlink, so it costs no extra disk space). That means `dist\WindowsLiveTranscriber.exe` runs directly — no copying needed.

### Build

```powershell
# builds both EXEs and puts the model beside each output:
.\build-exes.ps1
```

The script runs both PyInstaller recipes and hardlinks (or copies, if hardlinking fails) `cohere-transcribe-2.0-nano-Q8_0.gguf` next to `dist\WindowsLiveTranscriber.exe` and inside `dist\WindowsLiveTranscriber\`. It needs the model in the project root.

Manual builds (do not forget to place the model next to the results):

```powershell
.\.venv\Scripts\Activate.ps1
pip install pyinstaller

# single-file EXE (what most people want):
pyinstaller --noconfirm WindowsLiveTranscriber-onefile.spec

# ...or the faster-starting folder build:
pyinstaller --noconfirm WindowsLiveTranscriber.spec
```

Both specs carry an `excludes` list that strips the unrelated heavy packages that happen to live in the dev venv (`torch`, `transformers`, `librosa`, `numba`, …) — the app only needs `numpy`, `scipy`, `pyaudiowpatch`, `transcribe_cpp` and `transcribe_cpp_native`. This keeps the folder bundle at ~175 MB instead of ~870 MB. If the venv's extra packages change, keep the two `excludes` lists in sync.

### Run the EXE

1. Double-click `dist\WindowsLiveTranscriber.exe` (the model is already beside it), or copy the EXE and `cohere-transcribe-2.0-nano-Q8_0.gguf` together to any folder.
2. Play audio on your PC and press **Ctrl+C** to stop — the transcript is saved to `output\{timestamp}-transcript.txt` next to the EXE.

The EXE resolves the model and `output/` relative to its own folder, so the whole thing is portable. If the model is missing or the app hits an error, a double-clicked EXE now shows the message and waits for **Enter** instead of closing the window immediately.

## Configuration

Tunables live at the top of `live_system_audio.py`:

| Constant | Default | Meaning |
|---|---|---|
| `WINDOW_SECONDS` | 8.0 | Audio window fed to the model |
| `STEP_SECONDS` | 1.5 | How often a window is committed |
| `SILENCE_RMS` | 0.003 | RMS below which audio counts as silence and is skipped |
| `MIN_FLUSH_SECONDS` | 1.0 | Shortest remaining tail transcribed on Ctrl+C |
| `TARGET_SR` | 16000 | Resample rate — keep at 16 kHz (what the model expects) |

Other notes:

- **GPU selection:** `GGML_VK_VISIBLE_DEVICES = "1"` picks Vulkan device #1. On a machine with a single GPU, change it to `"0"` if the model fails to load.
- **Language:** hardcoded to `"en"` in the `session.run(...)` call. The model supports 14 languages (en, fr, de, it, es, pt, el, nl, pl, zh, ja, ko, vi, ar) — edit that line to switch.
- **Paths:** the `.bat` launchers hardcode `C:\AI\projects\live-transcriber` — edit them if the project lives elsewhere. The packaged EXE instead uses its own folder.

## Notes & limitations

- Captures **what the PC plays** (system-audio loopback), not the microphone.
- `transcript.txt` is overwritten at the start of every run; the timestamped `output/` copies accumulate.
- The model file, `.venv/`, `output/`, `transcript.txt`, `archived/` and the PyInstaller `build/`/`dist/` outputs are gitignored — they're large or machine-specific, so clone, run Setup, and you're ready.
- Model license: Apache 2.0 (Cohere).

## Support

If this project saves you time, consider buying me a coffee:

[!["Buy Me A Coffee"](https://www.buymeacoffee.com/assets/img/custom_images/orange_img.png)](https://buymeacoffee.com/deanslist1x)
