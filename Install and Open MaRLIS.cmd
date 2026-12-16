@echo off
setlocal EnableExtensions DisableDelayedExpansion

if not defined LOCALAPPDATA goto :noLocalAppData
set "marlisEnv=%LOCALAPPDATA%\QA\tx-streaming\gui-venv"
if defined MARLIS_TX_STREAMING_VENV for %%I in ("%MARLIS_TX_STREAMING_VENV%") do set "marlisEnv=%%~fI"
set "marlisPython=%marlisEnv%\Scripts\python.exe"

pushd "%~dp0."
if errorlevel 1 goto :failed
set "marlisPushed=1"
if not exist "requirements-gui.txt" goto :failed

if not exist "%marlisPython%" (
    echo Creating the local MaRLIS environment...
    py -3.14 -I -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -3.14 -I -m venv "%marlisEnv%"
    ) else (
        python -I -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 14))" >nul 2>&1
        if errorlevel 1 goto :noPython
        python -I -m venv "%marlisEnv%"
    )
    if errorlevel 1 goto :failed
)

echo Installing the MaRLIS requirements...
"%marlisPython%" -I -B -m pip --disable-pip-version-check install --no-cache-dir -r "requirements-gui.txt"
if errorlevel 1 goto :failed
"%marlisPython%" -I -B "src\gui\setup_config.py"
if errorlevel 1 goto :failed
"%marlisPython%" -I -B "src\gui\windows_launcher.pyw" --install-shortcut
if errorlevel 1 goto :failed
echo MaRLIS is available from the Start menu.
set "PYTHONPATH=%CD%\src"
set "MPLCONFIGDIR=%LOCALAPPDATA%\QA\tx-streaming\matplotlib"
rem Read installed dependency caches. Keep -B to prevent writes in OneDrive.
set "PYTHONPYCACHEPREFIX="
"%marlisPython%" -B -m gui %*
if errorlevel 1 goto :failed
popd
exit /b 0

:noLocalAppData
echo Windows Local AppData is unavailable.
goto :failed

:noPython
echo ERROR: This installer could not find Python 3.14 for Windows.
echo Install Python 3.14 for Windows, then run "Install and Open MaRLIS.cmd" again.

:failed
if defined marlisPushed popd
echo MaRLIS setup did not finish. Review the message above and try again.
pause
exit /b 1
