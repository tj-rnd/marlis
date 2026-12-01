"""Build commands for the bundled MaRCoS deployment and its status check."""

from enum import StrEnum
from pathlib import Path
import re
from shutil import which
import sys
import tomllib

from control_system.marcos.deployment import REMOTE_SERVER, load_server_manifest
from control_system.marcos.settings import DEFAULT_MARCOS_CONFIG


_STATUS_PROBE = f"""command -v pidof >/dev/null && command -v readlink >/dev/null && command -v sha256sum >/dev/null || exit 1
for pid in $(pidof marcos_server); do
    target=$(readlink "/proc/$pid/exe") || exit 1
    if [ "$target" = "{REMOTE_SERVER}" ]; then
        result=$(sha256sum "/proc/$pid/exe") || exit 1
        printf 'QA-SERVER %s\\n' "${{result%% *}}"
        exit 0
    fi
done
printf 'NO-QA-SERVER\\n'
"""


def _configured_endpoint(controller_settings: Path | None) -> tuple[str, int]:
    config = controller_settings or DEFAULT_MARCOS_CONFIG
    try:
        with config.open("rb") as source:
            marcos = tomllib.load(source)["marcos"]
        host, port = marcos["host"], marcos["port"]
        if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Set a valid MaRCoS host and port.")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Check the MaRCoS host and port in {config}.") from error
    return host.strip(), port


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
    host, port = _configured_endpoint(controller_settings)
    manifest = load_server_manifest(deployment_directory)
    manifest.require_port(port)
    ssh = which("ssh")
    if ssh is None:
        raise ValueError("OpenSSH is required to check the board status.")
    command = [
        ssh, "-n", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=2", f"root@{host}", _STATUS_PROBE,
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
