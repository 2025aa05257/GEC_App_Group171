@echo off
REM One-click setup and start for Windows (GrammarLens - Group 171)
cd /d "%~dp0"
if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
  call venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  python -m spacy download en_core_web_sm
) else (
  call venv\Scripts\activate
)
echo Starting the app - open http://127.0.0.1:5000 in your browser
python app.py
pause
