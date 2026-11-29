@echo off
REM Start Company Brain Lite (installs the libraries the first time).
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python -m streamlit run app.py
pause
