"""Unit tests for live_system_audio.py (no model, GPU, or audio device needed).

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import io
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np  # noqa: E402

import live_system_audio as app  # noqa: E402

SCRATCH_ROOT = os.path.join(PROJECT_ROOT, "tests", "_scratch")


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class ScratchTestCase(unittest.TestCase):
    """Uses a scratch folder inside the project (never the system temp dir)."""

    def setUp(self):
        os.makedirs(SCRATCH_ROOT, exist_ok=True)
        self.tmp = tempfile.mkdtemp(prefix="test_", dir=SCRATCH_ROOT)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        try:
            os.rmdir(SCRATCH_ROOT)
        except OSError:
            pass


class TranscriptWriterTests(ScratchTestCase):
    START = datetime(2026, 12, 29, 14, 30, 5)

    def test_truncates_transcript_and_creates_no_output_before_first_line(self):
        transcript = os.path.join(self.tmp, "transcript.txt")
        with open(transcript, "w", encoding="utf-8") as f:
            f.write("stale text\n")

        writer = app.TranscriptWriter(self.tmp, started_at=self.START)

        self.assertEqual(read_text(transcript), "")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "output")))
        self.assertIsNone(writer.saved_path)

    def test_append_writes_both_files_lazily(self):
        writer = app.TranscriptWriter(self.tmp, started_at=self.START)
        transcript = os.path.join(self.tmp, "transcript.txt")

        self.assertTrue(writer.append("hello world"))
        expected = os.path.join(
            self.tmp, "output", "2026-12-29_14-30-05-transcript.txt"
        )
        self.assertEqual(writer.saved_path, expected)
        self.assertEqual(read_text(transcript), "hello world\n")
        self.assertEqual(read_text(expected), "hello world\n")

        self.assertTrue(writer.append("second line"))
        self.assertEqual(read_text(transcript), "hello world\nsecond line\n")
        self.assertEqual(read_text(expected), "hello world\nsecond line\n")

    def test_blank_lines_do_not_create_output(self):
        writer = app.TranscriptWriter(self.tmp, started_at=self.START)

        self.assertFalse(writer.append(""))
        self.assertFalse(writer.append("   "))
        self.assertIsNone(writer.saved_path)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "output")))
        self.assertEqual(read_text(os.path.join(self.tmp, "transcript.txt")), "")

    def test_output_is_already_saved_without_clean_exit(self):
        # Simulates closing the console window with X (no finally runs):
        # dropping the writer must not be needed for the transcript to exist.
        transcript = os.path.join(self.tmp, "transcript.txt")
        writer = app.TranscriptWriter(self.tmp, started_at=self.START)
        writer.append("saved as it was committed")
        expected = writer.saved_path

        del writer

        self.assertEqual(read_text(transcript), "saved as it was committed\n")
        self.assertEqual(read_text(expected), "saved as it was committed\n")

    def test_existing_timestamped_file_is_not_overwritten(self):
        output_dir = os.path.join(self.tmp, "output")
        os.makedirs(output_dir)
        original = os.path.join(output_dir, "2026-12-29_14-30-05-transcript.txt")
        with open(original, "w", encoding="utf-8") as f:
            f.write("older run\n")

        writer = app.TranscriptWriter(self.tmp, started_at=self.START)
        writer.append("new run")

        self.assertEqual(
            writer.saved_path,
            os.path.join(output_dir, "2026-12-29_14-30-05-2-transcript.txt"),
        )
        self.assertEqual(read_text(original), "older run\n")
        self.assertEqual(read_text(writer.saved_path), "new run\n")


class FormattingTests(unittest.TestCase):
    def test_format_time(self):
        self.assertEqual(app.format_time(0), "00:00.00")
        self.assertEqual(app.format_time(75.5), "01:15.50")
        self.assertEqual(app.format_time(600.0), "10:00.00")

    def test_clean_line(self):
        result = SimpleNamespace(text="  Hello there.  ", words=())
        self.assertEqual(app.format_result_line(result, False, 0.0), "Hello there.")

    def test_empty_text_returns_none(self):
        result = SimpleNamespace(text="   ", words=())
        self.assertIsNone(app.format_result_line(result, False, 0.0))
        self.assertIsNone(app.format_result_line(result, True, 0.0))

    def test_word_timestamps_use_window_offset(self):
        words = [
            SimpleNamespace(text=" hello", t0_ms=3200, t1_ms=3650),
            SimpleNamespace(text=" world ", t0_ms=3650, t1_ms=4100),
        ]
        result = SimpleNamespace(text="hello world", words=words)
        line = app.format_result_line(result, True, 10.0)
        self.assertEqual(
            line,
            "[00:13.20 -> 00:13.65] hello [00:13.65 -> 00:14.10] world",
        )

    def test_timestamps_without_words_falls_back_to_text(self):
        result = SimpleNamespace(text="fallback", words=())
        self.assertEqual(app.format_result_line(result, True, 5.0), "fallback")


class AudioHelperTests(unittest.TestCase):
    def test_is_silent(self):
        self.assertTrue(app.is_silent(np.zeros(0, dtype=np.float32)))
        self.assertTrue(app.is_silent(np.zeros(16000, dtype=np.float32)))
        loud = np.full(16000, 0.1, dtype=np.float32)
        self.assertFalse(app.is_silent(loud))

    def test_pending_audio_slice_respects_pending_start_and_buffer_start(self):
        # Buffer holds samples 100..199 (len 100), total captured is 200.
        buf = np.arange(100, 200, dtype=np.float32)
        got = app.pending_audio_slice(buf, 200, 130)
        np.testing.assert_array_equal(got, np.arange(130, 200, dtype=np.float32))

        # pending start older than what the rolling buffer still holds
        got = app.pending_audio_slice(buf, 200, 0)
        np.testing.assert_array_equal(got, buf)

        # nothing pending
        got = app.pending_audio_slice(buf, 200, 200)
        self.assertEqual(len(got), 0)

    def test_trim_kept_audio_keeps_newer_samples(self):
        buf = np.arange(100, 200, dtype=np.float32)
        got = app.trim_kept_audio(buf, 200, 170)
        np.testing.assert_array_equal(got, np.arange(170, 200, dtype=np.float32))

        # keep_from older than buffer start: nothing is dropped
        got = app.trim_kept_audio(buf, 200, 0)
        np.testing.assert_array_equal(got, buf)

        # keep_from at/after the end: everything dropped
        got = app.trim_kept_audio(buf, 200, 250)
        self.assertEqual(len(got), 0)


class AppDirTests(unittest.TestCase):
    def test_dev_mode_uses_script_folder(self):
        self.assertEqual(app.get_app_dir(), PROJECT_ROOT)

    def test_frozen_mode_uses_exe_folder(self):
        exe = r"C:\portable\WindowsLiveTranscriber.exe"
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "executable", exe):
            self.assertEqual(app.get_app_dir(), r"C:\portable")


class ErrorHandlingTests(unittest.TestCase):
    def test_pause_if_frozen_skips_dev_mode(self):
        with mock.patch("builtins.input") as fake_input:
            app.pause_if_frozen()
        fake_input.assert_not_called()

    def test_pause_if_frozen_waits_in_tty(self):
        tty = mock.Mock()
        tty.isatty.return_value = True
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "stdin", tty), \
                mock.patch("builtins.input", return_value="") as fake_input:
            app.pause_if_frozen()
        fake_input.assert_called_once_with("Press Enter to exit...")

    def test_pause_if_frozen_skips_when_stdin_redirected(self):
        pipe = mock.Mock()
        pipe.isatty.return_value = False
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "stdin", pipe), \
                mock.patch("builtins.input") as fake_input:
            app.pause_if_frozen()
        fake_input.assert_not_called()

    def test_existing_model_passes(self):
        app.ensure_model_exists(os.path.join(PROJECT_ROOT, "live_system_audio.py"))

    def test_missing_model_exits_with_message(self):
        missing = os.path.join(PROJECT_ROOT, "no-such-model.gguf")
        self.assertFalse(os.path.exists(missing))
        err = io.StringIO()
        with redirect_stderr(err), \
                mock.patch("builtins.input") as fake_input:
            with self.assertRaises(SystemExit) as ctx:
                app.ensure_model_exists(missing)
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Model file not found", err.getvalue())
        self.assertIn(app.MODEL_FILENAME, err.getvalue())
        fake_input.assert_not_called()

    def test_missing_model_pauses_in_frozen_tty(self):
        missing = os.path.join(PROJECT_ROOT, "no-such-model.gguf")
        tty = mock.Mock()
        tty.isatty.return_value = True
        with redirect_stderr(io.StringIO()), \
                mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "stdin", tty), \
                mock.patch("builtins.input", return_value="") as fake_input:
            with self.assertRaises(SystemExit):
                app.ensure_model_exists(missing)
        fake_input.assert_called_once_with("Press Enter to exit...")


if __name__ == "__main__":
    unittest.main()
