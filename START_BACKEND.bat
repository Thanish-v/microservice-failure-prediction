@echo off
echo ============================================
echo  NEXUS Backend Setup and Launch
echo ============================================

cd /d "%~dp0backend"

if not exist ".venv" (
    echo [1/4] Creating virtual environment...
    python -m venv .venv
) else (
    echo [1/4] Virtual environment already exists, skipping.
)

echo [2/4] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [3/4] Installing dependencies...
pip install -q -r requirements.txt

echo [4/4] Running migrations and starting server...
python manage.py migrate --run-syncdb
python manage.py runserver 8000

pause
