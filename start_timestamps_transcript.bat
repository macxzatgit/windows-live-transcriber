@echo off
cd /d "C:\AI\projects\live-transcriber"
".venv\Scripts\python.exe" watch_transcript.py --timestamps
pause
