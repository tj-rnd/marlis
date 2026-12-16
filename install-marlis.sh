#!/bin/bash
set -eu

if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: bash ./install-marlis.sh [GUI options]' \
        'Install MaRLIS and register its menu entry for the current user.' \
        'GUI options are saved in the menu entry.'
    exit 0
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
if [[ $data_home != /* ]]; then
    data_home=$HOME/.local/share
fi
marlis_data=$data_home/qa-acquisition/tx-streaming
venv=${MARLIS_TX_STREAMING_VENV:-"$marlis_data/gui-venv"}
if [[ $venv != /* ]]; then
    printf '%s\n' 'MARLIS_TX_STREAMING_VENV must be an absolute path.' >&2
    exit 1
fi
gui_python=$venv/bin/python
menu_entry=$data_home/applications/marlis-tx-streaming.desktop

mkdir -p -- "$marlis_data"
exec 9>"$marlis_data/install.lock"
flock 9

if [[ ! -x $gui_python ]] || ! "$gui_python" -I -B -m pip --version >/dev/null 2>&1; then
    if ! python3 -I -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' 2>/dev/null; then
        printf '%s\n' 'MaRLIS needs Python 3.12 or newer.' >&2
        exit 1
    fi
    printf '%s\n' 'Creating the local MaRLIS environment...'
    if ! python3 -I -m venv "$venv"; then
        printf '%s\n' 'Install venv support for your Python (python3-venv on Ubuntu) and retry.' >&2
        exit 1
    fi
fi

printf '%s\n' 'Installing the MaRLIS requirements...'
(
    cd -- "$repo_root"
    "$gui_python" -I -B -m pip --disable-pip-version-check install --no-cache-dir -r requirements-gui.txt
)
"$gui_python" -I -B -m pip check
"$gui_python" -I -B "$repo_root/src/gui/setup_config.py"
/bin/bash "$repo_root/open-marlis.sh" --help >/dev/null

"$gui_python" -I -B - "$repo_root" "$menu_entry" "$venv" "$@" <<'PY'
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def escape_desktop_value(value):
    return value.translate(str.maketrans({"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}))


def quote_exec_argument(value):
    # Exec quoting is applied before the desktop entry's string escapes.
    quoted = "".join("\\" + char if char in '$`"\\' else char for char in value)
    escaped = escape_desktop_value(quoted).replace("%", "%%")
    return f'"{escaped}"'


root, entry, venv = map(Path, sys.argv[1:4])
launcher = root / "open-marlis.sh"
icon = escape_desktop_value(str(root / "src/gui/marlis.png"))
arguments = " ".join(quote_exec_argument(value) for value in (
    f"MARLIS_TX_STREAMING_VENV={venv}", "/bin/bash", str(launcher), *sys.argv[4:],
))
entry.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=".qa-acquisition-", dir=entry.parent) as temp:
    staged = Path(temp) / entry.name
    staged.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=MaRLIS\n"
        f"Icon={icon}\n"
        "StartupWMClass=MaRLIS TX streaming\n"
        f"Exec=/usr/bin/env {arguments}\n"
        "Terminal=false\n",
        encoding="utf-8",
    )
    staged.replace(entry)
PY

printf '%s\n' 'Installed. Open MaRLIS from the Applications menu.'
