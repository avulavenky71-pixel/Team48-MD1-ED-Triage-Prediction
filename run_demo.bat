@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" test_project.py || goto fail
".venv\Scripts\python.exe" main.py || goto fail
echo Synthetic demo complete. Open runs\synthetic to view the output.
pause
exit /b 0
:fail
echo Check the messages above. Install Python 3.12 and check your internet connection.
pause
exit /b 1
