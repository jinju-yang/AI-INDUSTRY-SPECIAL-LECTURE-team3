@echo off
rem 시연용 웹 실행: 화면(demo_ui)과 API(/api/verify)가 한 서버로 뜬다. 주소: http://localhost:8000
rem 모델 폴더(models\final_model)가 없으면 화면은 뜨지만 검증 요청 시 안내 메시지가 나온다(README 참고).
rem 선택: set DEMO_THRESHOLD=0.5 (판단 불가 임계값), set DEMO_MODEL_DIR=다른모델폴더
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUTF8=1
python -m uvicorn webdemo.app:app --host 127.0.0.1 --port 8000
pause
