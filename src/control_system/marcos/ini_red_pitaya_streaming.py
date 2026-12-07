"""Install and start the bundled MaRCoS server on an idle Red Pitaya."""

import argparse
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep

if __name__ == "__main__" and not __package__:
    # Keep the direct script invocation working without PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from marcos_client.experiment import Experiment
from marcos_client.tx_stream import query_tx_stream
import numpy as np

from control_system.marcos.deployment import (
    DEFAULT_DEPLOYMENT_DIRECTORY, REMOTE_DIRECTORY, REMOTE_SERVER, REPLY_BUFFER_MIB,
    REQUEST_LIMIT_MIB, TX_STREAMING_PROTOCOL, TX_STREAMING_SERVER_FLAG, load_server_manifest, verify_bundle,
)
from control_system.marcos.settings import MarcosSettings, load_hardware_settings, make_marcos_config
from run_settings import resolve_repository_path


_REQUIRED_MEMORY_MIB = 2 * REQUEST_LIMIT_MIB + REPLY_BUFFER_MIB + 64
_SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=5")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_LOAD_FPGA_MANAGER = """set -e
if [ -d /sys/kernel/config/device-tree/overlays/full ]; then
    rmdir /sys/kernel/config/device-tree/overlays/full
fi
echo 0 > /sys/class/fpga_manager/fpga0/flags
mkdir /sys/kernel/config/device-tree/overlays/full
echo -n marcos_fpga.dtbo > /sys/kernel/config/device-tree/overlays/full/path
"""
_LOAD_XDEVCFG = "set -e; cat /tmp/marcos_streaming.bit > /dev/xdevcfg; rm /tmp/marcos_streaming.bit"


def _available_memory_mib(meminfo: str) -> float:
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB":
                return int(fields[1]) / 1024
            break
    raise ValueError("The Red Pitaya did not report available memory in kB.")


def _start_server(ssh: str, host: str, *, tx_streaming: bool = False) -> None:
    server = f"{REMOTE_SERVER} {TX_STREAMING_SERVER_FLAG}" if tx_streaming else REMOTE_SERVER
    # Keep the detached process from retaining any captured SSH pipes.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as startup_errors:
        result = subprocess.run(
            [ssh, *_SSH_OPTIONS, "-f", "-n", host,
             f"nohup {server} > {REMOTE_DIRECTORY}/server.log 2>&1 < /dev/null &"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=startup_errors,
            timeout=60, creationflags=_NO_WINDOW,
        )
        if result.returncode:
            startup_errors.seek(0)
            raise RuntimeError(startup_errors.read().strip() or "SSH server startup failed.")


def _check_startup(settings: MarcosSettings, *, tx_streaming: bool = False) -> None:
    deadline = monotonic() + 15
    while True:
        try:
            with socket.create_connection((settings.host, settings.port), timeout=1) as status:
                if tx_streaming:
                    capabilities = query_tx_stream(status, prefer_ring=True)
                    if not capabilities.idle:
                        raise RuntimeError("MaRCoS TX streaming started with a busy FPGA.")
                    return
                break
        except OSError:
            if monotonic() >= deadline:
                raise RuntimeError(f"Server did not start. Inspect {REMOTE_DIRECTORY}/server.log.") from None
            sleep(0.5)

    experiment = Experiment(config=make_marcos_config(settings), init_gpa=False,
                            halt_and_reset=True, flush_old_rx=True)
    try:
        experiment.add_flodict({"grad_vx": (np.array([100]), np.array([0]))})
        _, messages = experiment.run()
        if messages.get("errors"):
            raise RuntimeError(f'Startup reported errors: {messages["errors"]}')
    finally:
        experiment._s.close()


def initialize_red_pitaya(settings: MarcosSettings, directory: Path | None = None, *,
                          install_server: bool = False) -> None:
    """Deploy the selected bundle and run the existing startup check on the idle board."""
    tx_streaming = settings.transfer_mode == "tx_streaming"
    if tx_streaming and settings.gradient_board != "gpa-fhdo":
        raise ValueError("MaRCoS TX streaming requires a GPA-FHDO gradient board.")
    bundle = DEFAULT_DEPLOYMENT_DIRECTORY if directory is None else directory
    manifest = load_server_manifest(bundle)
    manifest.require_port(settings.port)
    if tx_streaming:
        manifest.require_tx_streaming()
    binary, images = verify_bundle(bundle, manifest)
    ssh, scp = shutil.which("ssh"), shutil.which("scp")
    if ssh is None or scp is None:
        raise RuntimeError("OpenSSH ssh/scp must be available on PATH.")
    host = f"root@{settings.host}"

    def command(arguments: list[str]) -> str:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=60,
                                creationflags=_NO_WINDOW)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or
                               f"{Path(arguments[0]).name} exited with code {result.returncode}.")
        return result.stdout.strip()

    def remote(script: str) -> str:
        return command([ssh, *_SSH_OPTIONS, "-n", "-T", host, script])

    def copy(source: Path, target: str) -> None:
        command([scp, "-O", *_SSH_OPTIONS, str(source), f"{host}:{target}"])

    hostname = remote("uname -n")
    memory_mib = _available_memory_mib(remote("cat /proc/meminfo"))
    print(f"Available RAM: {memory_mib:.1f} MiB. Preflight minimum: {_REQUIRED_MEMORY_MIB} MiB.", flush=True)
    if memory_mib < _REQUIRED_MEMORY_MIB:
        raise RuntimeError("Insufficient available RAM for the MaRCoS server. The active server was left running.")

    expected_hash = manifest.sha256
    staged_server = f"{REMOTE_SERVER}.new"
    installed = remote(f"if [ -f {REMOTE_SERVER} ]; then sha256sum {REMOTE_SERVER}; else echo missing; fi")
    if install_server or installed.partition(" ")[0] != expected_hash:
        print("Installing the bundled streaming server...", flush=True)
        remote(f"mkdir -p {REMOTE_DIRECTORY}")
        copy(binary, staged_server)
        if remote(f"sha256sum {staged_server}").partition(" ")[0] != expected_hash:
            raise RuntimeError("Uploaded server SHA-256 mismatch. The active server was left running.")
        remote(f"chmod 755 {staged_server} && mv {staged_server} {REMOTE_SERVER}")
    if remote(f"sha256sum {REMOTE_SERVER}").partition(" ")[0] != expected_hash:
        raise RuntimeError("Streaming server SHA-256 mismatch after installation.")
    print("Streaming server verified. Loading FPGA and starting server...", flush=True)

    if hostname == "redpitaya":
        copy(images["bit.bin"], "/lib/firmware/marcos_fpga.bit.bin")
        copy(images["dtbo"], "/lib/firmware/marcos_fpga.dtbo")
        load_fpga = _LOAD_FPGA_MANAGER
    else:
        copy(images["bit"], "/tmp/marcos_streaming.bit")
        load_fpga = _LOAD_XDEVCFG
    remote("if pidof marcos_server >/dev/null; then killall marcos_server; fi")
    sleep(1.5)
    remote(load_fpga)
    _start_server(ssh, host, tx_streaming=tx_streaming)
    _check_startup(settings, tx_streaming=tx_streaming)
    mode = f"TX streaming ({TX_STREAMING_PROTOCOL})" if tx_streaming else "Whole upload"
    print(f"READY: MaRCoS {manifest.version}, {mode}, SHA256 {expected_hash}")
    print(f"Request limit: {REQUEST_LIMIT_MIB} MiB. Reply buffer: {REPLY_BUFFER_MIB} MiB.")
    print(f"Running {REMOTE_SERVER}. The original /root/marcos_server is preserved.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment_directory", nargs="?", type=resolve_repository_path,
                        help="Directory holding a compatible MaRCoS bundle.")
    parser.add_argument("--controller-settings", type=resolve_repository_path,
                        help="Path to the local MaRCoS controller TOML.")
    parser.add_argument("--install-server", action="store_true",
                        help="Force copying the server when the installed SHA-256 matches.")
    args = parser.parse_args()
    try:
        settings = load_hardware_settings(args.controller_settings)
        initialize_red_pitaya(settings, args.deployment_directory, install_server=args.install_server)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
