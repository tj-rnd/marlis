#!/bin/bash
set -eu

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
cache_home=${XDG_CACHE_HOME:-"$HOME/.cache"}
if [[ $data_home != /* ]]; then
    data_home=$HOME/.local/share
fi
if [[ $cache_home != /* ]]; then
    cache_home=$HOME/.cache
fi
gui_python=$data_home/qa-acquisition/gui-venv/bin/python

if [[ ! -x $gui_python ]]; then
    printf 'QA Acquisition is not installed. Run bash "%s/install-qa-gui.sh" first.\n' "$repo_root" >&2
    exit 1
fi

cd -- "$repo_root"
export PYTHONPATH=src
export MPLCONFIGDIR="$cache_home/qa-acquisition/matplotlib"
unset PYTHONHOME PYTHONPYCACHEPREFIX
mkdir -p -- "$MPLCONFIGDIR"
exec "$gui_python" -B -m gui "$@"
