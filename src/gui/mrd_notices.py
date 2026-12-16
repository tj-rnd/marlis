"""Format references to MRD files in desktop notices."""

from pathlib import Path


def mrd_notice(message: str, path: Path | None = None) -> str:
    """Use only the filename in a diagnostic shown by the desktop."""
    if path is not None:
        for location in (str(path), path.as_posix()):
            message = message.replace(repr(location), repr(path.name)).replace(location, path.name)
    for label in (" MRD: ", " MRD at ", " MRD saved to "):
        detail, separator, filename = message.rpartition(label)
        if separator and Path(filename).suffix.casefold() == ".mrd":
            return f"{detail}{separator}{Path(filename).name}"
    return message
