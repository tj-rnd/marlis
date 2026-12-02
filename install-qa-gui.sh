#!/bin/bash
set -eu

if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: bash ./install-qa-gui.sh [GUI options]' \
        'Install QA Acquisition and register its menu entry for the current user.' \
        'GUI options are saved in the menu entry.'
    exit 0
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
if [[ $data_home != /* ]]; then
    data_home=$HOME/.local/share
fi
qa_data=$data_home/qa-acquisition
venv=$qa_data/gui-venv
gui_python=$venv/bin/python
menu_entry=$data_home/applications/qa-acquisition.desktop

mkdir -p -- "$qa_data"
exec 9>"$qa_data/install.lock"
flock 9

if [[ ! -x $gui_python ]] || ! "$gui_python" -I -B -m pip --version >/dev/null 2>&1; then
    if ! python3 -I -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' 2>/dev/null; then
        printf '%s\n' 'QA Acquisition needs Python 3.12 or newer.' >&2
        exit 1
    fi
    printf '%s\n' 'Creating the local QA GUI environment...'
    if ! python3 -I -m venv "$venv"; then
        printf '%s\n' 'Install venv support for your Python (python3-venv on Ubuntu) and retry.' >&2
        exit 1
    fi
fi

printf '%s\n' 'Installing the QA GUI requirements...'
(
    cd -- "$repo_root"
    "$gui_python" -I -B -m pip --disable-pip-version-check install --no-cache-dir -r requirements-gui.txt
)
"$gui_python" -I -B -m pip check
"$gui_python" -I -B "$repo_root/src/gui/setup_config.py"
/bin/bash "$repo_root/open-qa-gui.sh" --help >/dev/null

"$gui_python" -I -B - "$repo_root" "$menu_entry" "$@" <<'PY'
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def quote_exec_argument(value):
    # Exec quoting is applied before the desktop entry's string escapes.
    quoted = "".join("\\" + char if char in '$`"\\' else char for char in value)
    escaped = quoted.translate(str.maketrans({"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", "%": "%%"}))
    return f'"{escaped}"'


root, entry = map(Path, sys.argv[1:3])
launcher = root / "open-qa-gui.sh"
arguments = " ".join(quote_exec_argument(value) for value in (str(launcher), *sys.argv[3:]))
entry.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=".qa-acquisition-", dir=entry.parent) as temp:
    staged = Path(temp) / entry.name
    staged.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=QA Acquisition\n"
        f"Exec=/bin/bash {arguments}\n"
        "Terminal=false\n",
        encoding="utf-8",
    )
    staged.replace(entry)
PY

printf '%s\n' 'Installed. Open QA Acquisition from the Applications menu.'
