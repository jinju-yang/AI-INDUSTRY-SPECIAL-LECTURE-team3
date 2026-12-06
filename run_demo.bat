@echo off
rem Demo web: UI (demo_ui) and API (/api/verify) are served by one server -> http://localhost:8000
rem If models/final_model is missing the page still opens and shows a guide message on request (see README).
rem Optional: set DEMO_THRESHOLD=0.5  /  set DEMO_MODEL_DIR=other_model_dir
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUTF8=1
python -m uvicorn webdemo.app:app --host 127.0.0.1 --port 8000
pause
