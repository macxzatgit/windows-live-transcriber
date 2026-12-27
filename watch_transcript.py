import argparse
import os
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description="Live system audio transcript viewer")
parser.add_argument(
    "--verbatim",
    action="store_true",
    help="Keep filler words and hesitations (defaults to clean mode)"
)
parser.add_argument(
    "--timestamps",
    action="store_true",
    help="Include word-level timestamps"
)
args = parser.parse_args()

style = "verbatim" if args.verbatim else "clean"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENGINE_SCRIPT = os.path.join(SCRIPT_DIR, "live_system_audio.py")
TRANSCRIPT_FILE = os.path.join(SCRIPT_DIR, "transcript.txt")

cmd = [sys.executable, ENGINE_SCRIPT, "--style", style]
if args.timestamps:
    cmd.append("--timestamps")

engine_proc = subprocess.Popen(
    cmd,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)

while not os.path.exists(TRANSCRIPT_FILE):
    time.sleep(0.2)

try:
    with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if line:
                print(line.strip(), flush=True)
            else:
                time.sleep(0.3)
except KeyboardInterrupt:
    pass
finally:
    engine_proc.terminate()
    engine_proc.wait()
