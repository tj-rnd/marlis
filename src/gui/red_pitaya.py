"""Build commands for the existing local MaRCoS deployment and status check."""

import ast
from enum import StrEnum
import json
from pathlib import Path
import re
from shutil import which
import sys
import tomllib

from control_system.marcos.ini_red_pitaya_streaming import __file__ as initializer_file
from control_system.marcos.settings import DEFAULT_MARCOS_CONFIG


_STATUS_PROBE = """command -v pidof >/dev/null && command -v readlink >/dev/null && command -v sha256sum >/dev/null || exit 1
for pid in $(pidof marcos_server); do
    target=$(readlink "/proc/$pid/exe") || exit 1
    if [ "$target" = /root/marcos_streaming/marcos_server ]; then
        result=$(sha256sum "/proc/$pid/exe") || exit 1
        printf 'QA-SERVER %s\n' "${result%% *}"
        exit 0
    fi
done
printf 'NO-QA-SERVER\n'
"""


def _deployment_endpoint(settings: Path) -> tuple[str, int]:
    fields = {"rp_ip_address", "port"}
    values = {}
    try:
        for statement in ast.parse(settings.read_text(encoding="utf-8-sig")).body:
            if not isinstance(statement, ast.Assign):
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in fields:
                    if target.id in values:
                        raise ValueError(f"Duplicate setting: {target.id}.")
                    values[target.id] = ast.literal_eval(statement.value)
        return _endpoint(values["rp_ip_address"], values["port"])
    except (OSError, SyntaxError, KeyError, ValueError) as error:
        raise ValueError(f"Set the deployment's rp_ip_address and port as literal values in {settings}.") from error


def _endpoint(host, port) -> tuple[str, int]:
    if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Set a valid MaRCoS host and port.")
    return host.strip().casefold(), port


def _deployment_and_host(deployment_directory: Path | None, controller_settings: Path | None) -> tuple[Path, str]:
    wrapper = Path(initializer_file).resolve()
    if deployment_directory is None:
        candidate = DEFAULT_MARCOS_CONFIG.parents[1]
        if candidate.parent.name.casefold() == "code":
            deployment_directory = candidate.parent.parent / "References" / "pulseq_streaming"
    if deployment_directory is None:
        raise ValueError("Launch QA with --deployment-directory pointing to the local pulseq_streaming installation.")
    directory = deployment_directory.resolve()
    original = directory / wrapper.name
    if not original.is_file() or original.samefile(wrapper):
        raise ValueError("Set --deployment-directory to the local installation containing ini_red_pitaya_streaming.py.")

    config = controller_settings or DEFAULT_MARCOS_CONFIG
    try:
        with config.open("rb") as source:
            marcos = tomllib.load(source)["marcos"]
        controller_endpoint = _endpoint(marcos["host"], marcos["port"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Check the MaRCoS host and port in {config}.") from error
    if _deployment_endpoint(directory / "marcos_settings.py") != controller_endpoint:
        raise ValueError("The deployment and QA MaRCoS host or port differ. Check both configurations before connecting.")
    return directory, controller_endpoint[0]


def initialization_command(deployment_directory: Path | None, controller_settings: Path | None) -> list[str]:
    directory, _ = _deployment_and_host(deployment_directory, controller_settings)
    wrapper = Path(initializer_file).resolve()
    python = Path(sys.executable)
    if python.name.casefold() == "pythonw.exe":
        python = python.with_name("python.exe")
    return [str(python), "-u", "-B", str(wrapper), str(directory)]


def status_command(
    deployment_directory: Path | None, controller_settings: Path | None,
) -> tuple[list[str], str]:
    directory, host = _deployment_and_host(deployment_directory, controller_settings)
    manifest = directory / "server" / "manifest.json"
    try:
        values = json.loads(manifest.read_text(encoding="utf-8"))
        digest = values["sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
            raise ValueError("Invalid server SHA-256.")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Check the local MaRCoS server manifest in {manifest}.") from error
    ssh = which("ssh")
    if ssh is None:
        raise ValueError("OpenSSH is required to check the board status.")
    command = [
        ssh, "-n", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=2", f"root@{host}", _STATUS_PROBE,
    ]
    return command, digest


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
