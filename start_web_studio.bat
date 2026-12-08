@echo off
cd /d "%~dp0"
echo Memulai Voice Clarifier Studio di http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m voice_clarifier serve --host 127.0.0.1 --port 8000
pause
