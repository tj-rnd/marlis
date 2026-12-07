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
venv=${MARLIS_TX_STREAMING_VENV:-"$data_home/qa-acquisition/tx-streaming/gui-venv"}
if [[ $venv != /* ]]; then
    printf '%s\n' 'MARLIS_TX_STREAMING_VENV must be an absolute path.' >&2
    exit 1
fi
gui_python=$venv/bin/python

if [[ ! -x $gui_python ]]; then
    printf 'MaRLIS TX streaming is not installed. Run bash "%s/install-marlis.sh" first.\n' "$repo_root" >&2
    exit 1
fi

cd -- "$repo_root"
export PYTHONPATH=src
export MPLCONFIGDIR="$cache_home/qa-acquisition/tx-streaming/matplotlib"
unset PYTHONHOME PYTHONPYCACHEPREFIX
mkdir -p -- "$MPLCONFIGDIR"
exec "$gui_python" -B -m gui "$@"
