@echo off
REM ============================================================
REM  VedaForge - run locally.
REM  The Python-in-browser runtime cannot start from a double-
REM  clicked file, so this serves the app over http instead.
REM  Keep this window open while using VedaForge.
REM ============================================================
cd /d "%~dp0app"
start "" http://localhost:8177/
python -m http.server 8177
