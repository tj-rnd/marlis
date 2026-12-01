@echo off
setlocal EnableExtensions DisableDelayedExpansion

if not defined LOCALAPPDATA goto :noLocalAppData
set "qaGuiEnv=%LOCALAPPDATA%\QA\gui-venv"
set "qaGuiPython=%qaGuiEnv%\Scripts\python.exe"

pushd "%~dp0."
if errorlevel 1 goto :failed
set "qaGuiPushed=1"
if not exist "requirements-gui.txt" goto :failed

if not exist "%qaGuiPython%" (
    echo Creating the local QA GUI environment...
    py -3.14 -I -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -3.14 -I -m venv "%qaGuiEnv%"
    ) else (
        python -I -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 14))" >nul 2>&1
        if errorlevel 1 goto :noPython
        python -I -m venv "%qaGuiEnv%"
    )
    if errorlevel 1 goto :failed
)

echo Installing the QA GUI requirements...
"%qaGuiPython%" -I -B -m pip --disable-pip-version-check install --no-cache-dir -r "requirements-gui.txt"
if errorlevel 1 goto :failed
"%qaGuiPython%" -I -B "src\gui\setup_config.py"
if errorlevel 1 goto :failed
set "PYTHONPATH=%CD%\src"
set "MPLCONFIGDIR=%LOCALAPPDATA%\QA\matplotlib"
rem Read installed dependency caches. Keep -B to prevent writes in OneDrive.
set "PYTHONPYCACHEPREFIX="
"%qaGuiPython%" -B -m gui %*
if errorlevel 1 goto :failed
popd
exit /b 0

:noLocalAppData
echo Windows Local AppData is unavailable.
goto :failed

:noPython
echo ERROR: This installer could not find Python 3.14 for Windows.
echo Install Python 3.14 for Windows, then run "Install and Open QA GUI.cmd" again.

:failed
if defined qaGuiPushed popd
echo QA GUI setup did not finish. Review the message above and try again.
pause
exit /b 1
