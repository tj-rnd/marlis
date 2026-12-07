"""Build commands for the bundled MaRCoS deployment and its status check."""

from enum import StrEnum
from pathlib import Path
import re
from shutil import which
import sys

from control_system.marcos.deployment import (
    REMOTE_SERVER, TX_STREAMING_SERVER_FLAG, load_server_manifest,
)
from control_system.marcos.settings import load_hardware_settings


def _status_probe(*, tx_streaming: bool) -> str:
    expected_mode = "tx_streaming" if tx_streaming else "whole"
    return f"""command -v pidof >/dev/null && command -v readlink >/dev/null && command -v sha256sum >/dev/null && command -v tr >/dev/null && command -v grep >/dev/null || exit 1
for pid in $(pidof marcos_server); do
    target=$(readlink "/proc/$pid/exe") || exit 1
    if [ "$target" = "{REMOTE_SERVER}" ]; then
        argv=$(tr '\\000' '\\n' < "/proc/$pid/cmdline") || exit 1
        actual_mode=whole
        if printf '%s\\n' "$argv" | grep -Fxq -- '{TX_STREAMING_SERVER_FLAG}'; then
            actual_mode=tx_streaming
        fi
        if [ "$actual_mode" != "{expected_mode}" ]; then
            continue
        fi
        result=$(sha256sum "/proc/$pid/exe") || exit 1
        printf 'QA-SERVER %s\\n' "${{result%% *}}"
        exit 0
    fi
done
printf 'NO-QA-SERVER\\n'
"""


def initialization_command(deployment_directory: Path | None, controller_settings: Path | None) -> list[str]:
    python = Path(sys.executable)
    if python.name.casefold() == "pythonw.exe":
        python = python.with_name("python.exe")
    command = [str(python), "-u", "-B", "-m", "control_system.marcos.ini_red_pitaya_streaming"]
    if deployment_directory is not None:
        command.append(str(deployment_directory))
    if controller_settings is not None:
        command.extend(("--controller-settings", str(controller_settings)))
    return command


def status_command(
    deployment_directory: Path | None, controller_settings: Path | None,
) -> tuple[list[str], str]:
    settings = load_hardware_settings(controller_settings)
    tx_streaming = settings.transfer_mode == "tx_streaming"
    manifest = load_server_manifest(deployment_directory)
    manifest.require_port(settings.port)
    if tx_streaming:
        manifest.require_tx_streaming()
    ssh = which("ssh")
    if ssh is None:
        raise ValueError("OpenSSH is required to check the board status.")
    command = [
        ssh, "-n", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=2", f"root@{settings.host}", _status_probe(tx_streaming=tx_streaming),
    ]
    return command, manifest.sha256


class BoardStatus(StrEnum):
    RUNNING = "MaRCoS server running"
    NEEDS_INITIALIZATION = "MaRCoS initialization needed"
    UNAVAILABLE = "MaRCoS status unavailable"


def board_status(output: str, expected_digest: str, *, successful: bool) -> BoardStatus:
    if successful:
        for line in output.splitlines():
            if line.strip() == f"QA-SERVER {expected_digest}":
                return BoardStatus.RUNNING
            if line.strip() == "NO-QA-SERVER" or re.fullmatch(r"QA-SERVER [a-f0-9]{64}", line.strip()):
                return BoardStatus.NEEDS_INITIALIZATION
    return BoardStatus.UNAVAILABLE
