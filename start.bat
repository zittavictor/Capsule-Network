@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python environment...
  py -3 -m venv .venv || python -m venv .venv || goto failed
)
echo Installing the packages. The first time takes a few minutes...
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || goto failed
echo.
echo The app is ready. Open http://127.0.0.1:5000 in your browser. Press Ctrl+C here to stop.
".venv\Scripts\python.exe" app.py
goto end

:failed
echo.
echo Setup did not finish. Check that Python 3.10 or newer is installed.
:end
pause
