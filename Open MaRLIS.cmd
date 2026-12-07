@echo off
setlocal EnableExtensions DisableDelayedExpansion

if not defined LOCALAPPDATA (
    echo Windows Local AppData is unavailable.
    goto :failed
)
set "marlisEnv=%LOCALAPPDATA%\QA\tx-streaming\gui-venv"
if defined MARLIS_TX_STREAMING_VENV for %%I in ("%MARLIS_TX_STREAMING_VENV%") do set "marlisEnv=%%~fI"
set "marlisPython=%marlisEnv%\Scripts\pythonw.exe"
if not exist "%marlisPython%" (
    echo The local MaRLIS TX streaming environment was not found.
    echo Run "Install and Open MaRLIS.cmd" first.
    goto :failed
)

set "PYTHONPATH=%~dp0src"
set "MPLCONFIGDIR=%LOCALAPPDATA%\QA\tx-streaming\matplotlib"
set "PYTHONPYCACHEPREFIX="
start "" /D "%~dp0." "%marlisPython%" -B -m gui %*
if errorlevel 1 (
    echo Windows could not open MaRLIS.
    echo Run "Install and Open MaRLIS.cmd" to see terminal output.
    goto :failed
)
exit /b 0

:failed
pause
exit /b 1
