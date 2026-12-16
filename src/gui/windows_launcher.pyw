"""Register and run the Windows Start menu shortcut."""

import os
from pathlib import Path
from subprocess import CalledProcessError, PIPE, list2cmdline, run
import sys


_LAUNCHER = Path(__file__).resolve()
_CHECKOUT = _LAUNCHER.parents[2]
_CREATE_SHORTCUT = """
$ErrorActionPreference = 'Stop'
try {
    $programs = [Environment]::GetFolderPath('Programs')
    if (-not $programs) { throw 'The Windows Start menu folder is unavailable.' }
    [IO.Directory]::CreateDirectory($programs) | Out-Null
    $shortcutPath = Join-Path $programs 'MaRLIS.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($shortcutPath)
    $link.TargetPath = $env:MARLIS_SHORTCUT_PYTHON
    $link.Arguments = $env:MARLIS_SHORTCUT_ARGUMENTS
    $link.WorkingDirectory = $env:MARLIS_SHORTCUT_CHECKOUT
    $link.IconLocation = $env:MARLIS_SHORTCUT_ICON + ',0'
    $link.Description = 'Open MaRLIS'
    $link.Save()
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    Write-Output $shortcutPath
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


def install_shortcut() -> None:
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.is_file():
        raise OSError("The MaRLIS environment is missing pythonw.exe.")
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    written = run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _CREATE_SHORTCUT],
        env=os.environ | {
            "MARLIS_SHORTCUT_PYTHON": str(pythonw),
            "MARLIS_SHORTCUT_ARGUMENTS": list2cmdline(["-I", "-B", str(_LAUNCHER)]),
            "MARLIS_SHORTCUT_CHECKOUT": str(_CHECKOUT),
            "MARLIS_SHORTCUT_ICON": str(_LAUNCHER.with_name("marlis.ico")),
        },
        stdout=PIPE,
        encoding="utf-8",
        check=True,
    )
    from gui.windows_identity import set_shortcut_app_id

    set_shortcut_app_id(Path(written.stdout.rstrip("\r\n")))


def launch() -> int:
    os.environ["MPLCONFIGDIR"] = str(Path(os.environ["LOCALAPPDATA"]) / "QA" / "tx-streaming" / "matplotlib")
    from gui.__main__ import main

    return main()


if __name__ == "__main__":
    sys.path.insert(0, str(_CHECKOUT / "src"))
    if sys.argv[1:] == ["--install-shortcut"]:
        try:
            install_shortcut()
        except (OSError, CalledProcessError) as error:
            raise SystemExit(f"Could not create the MaRLIS Start menu shortcut. {error}") from None
    else:
        raise SystemExit(launch())
