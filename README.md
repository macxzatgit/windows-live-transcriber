# Windows Live Transcriber

Real-time speech-to-text for **system audio** on Windows. Everything your PC plays — videos, music, calls, game audio — is transcribed live by a local AI model. No cloud, no API keys, no microphone needed.

The engine captures your default output device via **WASAPI loopback**, streams it through **Cohere Transcribe 2.0 Nano** (a 450M-parameter open ASR model, Apache 2.0) running on the GPU through [transcribe-cpp](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf), and appends the result to `transcript.txt` while a viewer prints it live in the console.

## How it works

| File | Role |
|---|---|
| `live_system_audio.py` | **Engine** — captures system audio (WASAPI loopback), resamples to 16 kHz mono, runs the model over an 8-second sliding window (1.5 s step), skips silence, and appends each new line to `transcript.txt` |
| `watch_transcript.py` | **Viewer** — launches the engine and tails `transcript.txt`, printing new lines as they arrive. `Ctrl+C` stops both |
| `start_clean_transcript.bat` | One-click launcher: clean mode |
| `start_verbatim_transcript.bat` | One-click launcher: verbatim mode |
| `start_timestamps_transcript.bat` | One-click launcher: clean mode + word-level timestamps |
| `activate-venv.txt` | The venv activation command (`.\.venv\Scripts\Activate.ps1`) |
| `cohere-transcribe-2.0-nano-Q8_0.gguf` | The ASR model (~0.5 GB — **not committed**, see Setup) |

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
   - The filename must be exactly `cohere-transcribe-2.0-nano-Q8_0.gguf` (other quantizations from the same repo — Q4_K_M, Q5_K_M, Q6_K, F16, BF16 — also work if you rename or update `MODEL_PATH`).

## Usage

Play any audio on your PC, then double-click one of the launchers:

| Launcher | Mode |
|---|---|
| `start_clean_transcript.bat` | Clean transcript (filler words and hesitations removed) — default |
| `start_verbatim_transcript.bat` | Verbatim transcript (keeps everything) |
| `start_timestamps_transcript.bat` | Clean transcript with word-level timestamps |

New lines appear in the console window and are appended to `transcript.txt`. Press **Ctrl+C** in the viewer window to stop — the engine shuts down with it.

### Manual / CLI use

```powershell
.\.venv\Scripts\Activate.ps1

python watch_transcript.py                 # clean mode, live viewer
python watch_transcript.py --verbatim      # keep filler words
python watch_transcript.py --timestamps    # word-level timestamps

# Engine only (no viewer), still writes transcript.txt:
python live_system_audio.py --style verbatim --timestamps
```

Engine flags: `--style clean|verbatim` (default `clean`) and `--timestamps` (word-level timing). The two flags combine.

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
- **Paths:** the `.bat` launchers hardcode `C:\AI\projects\live-transcriber` — edit them if the project lives elsewhere.

## Notes & limitations

- Captures **what the PC plays** (system-audio loopback), not the microphone.
- `transcript.txt` is overwritten at the start of every run.
- The model file and `.venv/` are gitignored — they're large and machine-specific, so clone, run Setup, and you're ready.
- Model license: Apache 2.0 (Cohere).

## Support

If this project saves you time, consider buying me a coffee:

[!["Buy Me A Coffee"](https://www.buymeacoffee.com/assets/img/custom_images/orange_img.png)](https://buymeacoffee.com/deanslist1x)
