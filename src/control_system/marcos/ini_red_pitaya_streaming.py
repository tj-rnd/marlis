"""Explicitly launch the existing MaRCoS deployment from its original layout."""

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment_directory", type=Path, help="Directory containing the authorized deployment script.")
    parser.add_argument("--install-server", action="store_true")
    args = parser.parse_args()
    directory = args.deployment_directory.resolve()
    script = directory / "ini_red_pitaya_streaming.py"
    if not script.is_file() or script.samefile(__file__):
        parser.error("Provide the directory containing the original deployment script.")
    command = [sys.executable, "-B", str(script)]
    if args.install_server:
        command.append("--install-server")
    return subprocess.run(command, cwd=directory, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
