# Changelog

## Unreleased

### Fixed

- Auto-save is now write-through: every committed line is appended to both
  `transcript.txt` and `output/{timestamp}-transcript.txt` as it appears, and
  the timestamped file is created lazily on the first line. Closing the console
  window with ✕, a crash, or a kill no longer loses the saved copy, and empty
  runs still create no file.
- Ctrl+C / Ctrl+Break now transcribes the remaining buffered audio (down to
  `MIN_FLUSH_SECONDS`) before exiting instead of dropping the tail. This also
  lets sessions shorter than one 8-second window produce a transcript.
- Audio captured while the model is running is no longer dropped when the input
  buffer is trimmed.
- A missing model file now fails with a clear message before truncating the
  previous `transcript.txt`.
- Existing timestamped transcripts are never overwritten when two runs start in
  the same second (`-2`, `-3`, … suffix is used).

- The frozen EXE now checks for the model before loading the native
  library, shows a clear error and waits for Enter when double-clicked
  (`Press Enter to exit...`) instead of silently closing the console window;
  unexpected errors in a double-clicked EXE also keep the window open.

### Added

- `build-exes.ps1`: builds both EXE variants and places the model beside each
  output (hardlink, or copy if hardlinking fails) so
  `dist\WindowsLiveTranscriber.exe` and `dist\WindowsLiveTranscriber\` run
  as-is without duplicating the 500 MB model.
- Committed unit test suite (`tests/test_live_transcriber.py`, stdlib
  `unittest`, no model/GPU/audio device required).
- `CHANGELOG.md`.

### Changed

- README updated for write-through auto-save, the recommended Ctrl+C stop,
  tests, and the `MIN_FLUSH_SECONDS` tunable.
- `archived/` is gitignored.

## 2026-12-28 — 9d48d67

- Merged the viewer and engine into a single self-contained
  `live_system_audio.py`; removed `watch_transcript.py` (it launched the engine
  as a subprocess, which breaks inside a frozen EXE).
- Added auto-save to `output/{timestamp}-transcript.txt` on clean exit.
- Added PyInstaller recipes for the one-file (`dist\WindowsLiveTranscriber.exe`)
  and folder (`dist\WindowsLiveTranscriber\`) builds with heavy ML-package
  excludes (~175 MB bundle instead of ~870 MB).
- Repointed the `.bat` launchers to run `live_system_audio.py` directly.
