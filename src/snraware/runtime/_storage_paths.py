"""Private Windows storage aliases; public names and request identities stay ordinary."""
import os
from pathlib import Path


def io_path(path):
    """Use Win32 extended paths for I/O without changing the registry or moving files."""
    if os.name != 'nt':return Path(path)
    value=os.path.abspath(os.fspath(path))
    if value.startswith(chr(92)*2+'?'+chr(92)):return Path(value)
    prefix=chr(92)*2+'?'+chr(92)
    return Path(prefix+'UNC'+chr(92)+value[2:] if value.startswith(chr(92)*2) else prefix+value)


def display_path(path):
    """Remove a private extended-path alias from user-facing/cache location strings."""
    value=os.fspath(path);prefix=chr(92)*2+'?'+chr(92)
    if value.startswith(prefix+'UNC'+chr(92)):value=chr(92)*2+value[len(prefix)+4:]
    elif value.startswith(prefix):value=value[len(prefix):]
    return Path(value)


def path_units(path):
    """Windows path limits count UTF-16 units, including non-BMP root characters."""
    return len(str(display_path(path)).encode('utf-16-le'))//2



def npy_payload_hash(array):
    """Hash canonical submitted NPY bytes with a streaming sink, not a second buffer."""
    import hashlib
    import numpy as np
    digest=hashlib.sha256()
    class Sink:
        def write(self,data):
            digest.update(data)
            return len(data)
    np.save(Sink(),np.ascontiguousarray(array),allow_pickle=False)
    return digest.hexdigest()
