"""Read an external Pulseq program without altering the source file."""

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from traceback import clear_frames

from pypulseq import Opts, Sequence


_RASTERS = ("grad_raster_time", "rf_raster_time", "adc_raster_time", "block_duration_raster")
_PARSER_ERRORS = (ArithmeticError, AssertionError, AttributeError, IndexError, KeyError, RuntimeError,
                  TypeError, ValueError)


@dataclass(frozen=True)
class ExternalAdcWindow:
    """Requested ADC event in original Pulseq block order."""

    block_id: int
    samples: int
    dwell_s: float
    labels: dict[str, int]
    start_s: float


class ExternalPulseqSequence(Sequence):
    """An imported program with its source identity and requested ADC events."""

    source_name: str
    source_sha256: str
    adc_windows: tuple[ExternalAdcWindow, ...]


def pulseq_files_in_folder(folder: str | Path) -> tuple[Path, ...]:
    """Return file paths in the same order used for review and preview."""
    try:
        directory = Path(folder).expanduser().resolve(strict=True)
        files = sorted(
            (path for path in directory.iterdir() if path.suffix.lower() == ".seq" and path.is_file()),
            key=lambda path: (path.name.casefold(), path.name),
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Choose an accessible Pulseq folder. {folder}") from error
    if not files:
        raise ValueError(f"No .seq files found in {directory}.")
    return tuple(files)


def load_external_sequence(path: str | Path, *, system: Opts) -> ExternalPulseqSequence:
    """Read one file snapshot using its rasters and the controller's other limits."""
    source = Path(path).expanduser()
    if source.suffix.lower() != ".seq" or not source.is_file():
        raise ValueError(f"Select an existing .seq file: {source}")
    data = source.read_bytes()
    sequence = ExternalPulseqSequence(copy(system))
    try:
        with TemporaryDirectory(prefix="qa-pulseq-") as work:
            snapshot = Path(work) / "program.seq"
            snapshot.write_bytes(data)
            _read_external_program(sequence, snapshot)
        valid, errors = sequence.check_timing()
        if not valid:
            raise ValueError(f"Pulseq timing check failed ({len(errors)} errors): {errors[:8]}")
        sequence.adc_windows = _adc_windows(sequence)
    except _PARSER_ERRORS as error:
        raise ValueError(f"Cannot load Pulseq file {source.name}: {error}") from error
    sequence.source_name = source.name
    sequence.source_sha256 = sha256(data).hexdigest()
    return sequence


def load_external_preview(path: Path, *, system: Opts) -> Sequence:
    """Parse one selected file without preparing an acquisition or collecting its ADCs."""
    sequence = Sequence(copy(system))
    try:
        _read_external_program(sequence, path)
        if not sequence.block_events:
            raise ValueError("The sequence contains no blocks.")
    except (OSError, *_PARSER_ERRORS) as error:
        raise ValueError(f"Cannot load Pulseq file {path.name}: {error}") from error
    return sequence


def pulseq_segment(sequence: Sequence, block_ids: tuple[int, ...]) -> Sequence:
    """Expose a bounded block span for plotting, with time local to the span."""
    # Keep original events and their edge amplitudes across continuous gradients.
    # Re-adding the blocks would require the first gradient to start at zero.
    segment = copy(sequence)
    segment.block_events = {block_id: sequence.block_events[block_id] for block_id in block_ids}
    segment.block_durations = {block_id: sequence.block_durations[block_id] for block_id in block_ids}
    if sum(segment.block_durations.values()) <= 0:
        raise ValueError("The selected block span has no duration.")
    segment.block_cache = {}
    segment.definitions = {name: value for name, value in sequence.definitions.items()
                           if name != "PreparationTE"}
    return segment


def _read_external_program(sequence: Sequence, path: Path) -> None:
    try:
        sequence.read(str(path), remove_duplicates=False)
    except _PARSER_ERRORS as error:
        # PyPulseq can leave its file handle in the error frame.
        clear_frames(error.__traceback__)
        raise
    sequence.block_cache.clear()
    for name in _RASTERS:
        value = float(getattr(sequence, name))
        if not isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {name}.")
        setattr(sequence.system, name, value)


def _adc_windows(sequence: Sequence) -> tuple[ExternalAdcWindow, ...]:
    windows = []
    labels: dict[str, int] = {}
    elapsed_ticks = 0
    raster = sequence.block_duration_raster
    for block_id in sequence.block_events:
        block = sequence.get_block(block_id)
        for label in (block.label or {}).values():
            value = int(label.value)
            labels[label.label] = labels.get(label.label, 0) + value if label.type == "labelinc" else value
        adc = block.adc
        if adc is not None:
            if adc.num_samples < 1 or not isfinite(adc.dwell) or adc.dwell <= 0:
                raise ValueError(f"Block {block_id} has an invalid ADC sample count or dwell.")
            start = elapsed_ticks * raster + adc.delay
            windows.append(ExternalAdcWindow(int(block_id), adc.num_samples, float(adc.dwell), labels.copy(), start))
        elapsed_ticks += round(sequence.block_durations[block_id] / raster)
    if not windows:
        raise ValueError("The sequence does not contain any ADC windows.")
    return tuple(windows)
