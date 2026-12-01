"""Read and write ordered QA windows using the MRD Python SDK."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
import os
from pathlib import Path
import re
from stat import S_IMODE
import struct
from tempfile import NamedTemporaryFile, gettempdir
from time import sleep
from types import MethodType
from typing import Literal

import mrd
import numpy as np
from numpy.typing import ArrayLike

from .session import _current_session, calibration_proposals, scanner_profile


if version("mrd-python") != "2.2.1":
    raise ImportError("QA MRD I/O requires mrd-python 2.2.1 for its binary stream adapter.")

_SCHEMA = "qa.schema_version"
_EXPECTED = "qa.expected_adc_windows"
_DWELL = "qa.acquisition_user_int"
_DWELL_LAYOUT = "dwell_s: IEEE754 binary64, high then low signed int32"
_CLOSURE = "qa.run_closure.v1"
_CLOSURE_LAYOUT = "uint32[1,2]: status (0 failed, 1 completed), persisted ADC window count"
_ADAPTIVE_CLOSURE = "qa.run_closure.v2"
_ADAPTIVE_LAYOUT = "uint32[1,3]: status (0 failed, 1 completed), persisted ADC window count, planned ADC window count"
_UINT32_MAX = (1 << 32) - 1


def _sample_time_ns(dwell_s: float) -> int:
    if not isfinite(dwell_s) or not 0.5e-9 <= dwell_s < (1 << 64) / 1e9:
        raise ValueError("Effective dwell is outside the MRD nanosecond range.")
    nanoseconds = round(dwell_s * 1e9)
    if not 0 < nanoseconds < (1 << 64):
        raise ValueError("Effective dwell is outside the MRD nanosecond range.")
    return nanoseconds


def effective_dwell_s(acquisition: mrd.Acquisition) -> float:
    """Decode the exact dwell from the first two QA acquisition words."""
    words = acquisition.head.user_int
    if len(words) < 2:
        raise ValueError("Missing exact QA effective dwell.")
    dwell, = struct.unpack(">d", struct.pack(">ii", *words[:2]))
    if _sample_time_ns(dwell) != acquisition.head.sample_time_ns:
        raise ValueError("Standard and exact QA effective dwell disagree.")
    return dwell


class MrdWriter:
    """Create one new QA file and flush each complete ADC record as it arrives.

    Use as a context manager. Call finish with the terminal controller status.
    An exception or leaving the context without a terminal status closes as
    failed if the output is still writable. The caller owns the output path.
    With expected_windows=None, plan each acquisition's windows before it
    starts and leave the writer open across acquisitions.
    """

    def __init__(self, path: str | Path, header: mrd.Header, *, expected_windows: int | None):
        adaptive = expected_windows is None
        if not adaptive and (type(expected_windows) is not int or not 0 < expected_windows <= _UINT32_MAX):
            raise ValueError("Expected ADC window count must fit a positive uint32.")

        header = copy(header)
        params = header.user_parameters or mrd.UserParametersType()
        if any(p.name in {_SCHEMA, _EXPECTED} for p in params.user_parameter_long):
            raise ValueError("Header already contains reserved QA run parameters.")
        if any(p.name == _DWELL for p in params.user_parameter_string):
            raise ValueError("Header already contains the reserved QA dwell declaration.")
        schema_params = [mrd.UserParameterLongType(name=_SCHEMA, value=2 if adaptive else 1)]
        if expected_windows is not None:
            schema_params.append(mrd.UserParameterLongType(name=_EXPECTED, value=expected_windows))
        self._session = _current_session.get()
        session_fields = self._session._header_fields() if self._session is not None else ()
        session_names = {name for name, _ in session_fields}
        if any(item.name in session_names for item in params.user_parameter_string):
            raise ValueError("Header already contains reserved QA session metadata.")
        self._proposal_field = session_fields[-1][1] if session_fields else None
        header.user_parameters = mrd.UserParametersType(
            user_parameter_long=[*params.user_parameter_long, *schema_params],
            user_parameter_double=params.user_parameter_double,
            user_parameter_string=[
                *params.user_parameter_string,
                mrd.UserParameterStringType(name=_DWELL, value=_DWELL_LAYOUT),
                *(mrd.UserParameterStringType(name=name, value=value) for name, value in session_fields),
            ],
            user_parameter_base64=params.user_parameter_base64,
        )
        if any(info.waveform_name in {_CLOSURE, _ADAPTIVE_CLOSURE} for info in header.waveform_information):
            raise ValueError("Header already contains a QA run closure declaration.")
        self._closure_id = len(header.waveform_information)
        header.waveform_information = [
            *header.waveform_information,
            mrd.WaveformInformationType(
                waveform_name=_ADAPTIVE_CLOSURE if adaptive else _CLOSURE,
                waveform_type=mrd.WaveformType.OTHER,
                user_parameters=mrd.UserParametersType(user_parameter_string=[
                    mrd.UserParameterStringType(
                        name="qa.payload_layout", value=_ADAPTIVE_LAYOUT if adaptive else _CLOSURE_LAYOUT,
                    ),
                ]),
            ),
        ]
        self._path = Path(path)
        self._header = header
        self._adaptive = adaptive
        self._expected = 0 if adaptive else expected_windows
        self._count = 0
        self._finished = False
        self._write_failed = False

    def __enter__(self):
        self._file = self._path.open("xb")
        try:
            self._writer = mrd.BinaryMrdWriter(self._file)
            self._writer.write_header(self._header)
            self._flush()
            if self._session is not None:
                self._session._opened(self._path, self._proposal_field, self._file.tell())
        except BaseException:
            self._file.close()
            raise
        return self

    def _flush(self) -> None:
        # SDK 2.2.1 buffers internally and exposes no public per-record flush.
        self._writer._stream.flush()

    def flush(self) -> None:
        """Make all written records readable before the stream is closed."""
        self._flush()
        self._file.flush()

    def _write(self, item: mrd.StreamItem) -> None:
        # The caller clears this only after recording the write in its state.
        self._write_failed = True
        self._writer.write_data([item])
        self._flush()

    def plan_windows(self, count: int) -> None:
        """Register the next adaptive acquisition's count before receiving it."""
        if not self._adaptive or self._finished or self._write_failed or self._expected != self._count:
            raise RuntimeError("Finish the previous adaptive acquisition before planning another.")
        if type(count) is not int or not 0 < count <= _UINT32_MAX - self._expected:
            raise ValueError("Planned ADC window count must fit a positive uint32.")
        self._expected += count

    def append_window(
        self, index: int, samples: ArrayLike, *, dwell_s: float,
        counters: mrd.EncodingCounters | None = None,
        extra_user_int: tuple[int, ...] = (),
        trajectory: ArrayLike | None = None,
        flags: mrd.AcquisitionFlags = mrd.AcquisitionFlags(0),
    ) -> None:
        """Append an ADC window with axes [channel, sample] at its exact effective dwell."""
        if self._finished or self._write_failed:
            raise RuntimeError("The MRD stream no longer accepts windows.")
        if type(index) is not int or index != self._count or index >= self._expected:
            raise ValueError(f"Unexpected ADC window {index}, expected {self._count}.")
        if extra_user_int and not self._adaptive:
            raise ValueError("Extra acquisition metadata requires the adaptive QA envelope.")
        if any(type(word) is not int or not -(1 << 31) <= word < (1 << 31) for word in extra_user_int):
            raise ValueError("Extra acquisition metadata must use signed int32 words.")
        array = np.asarray(samples)
        if array.ndim != 2 or 0 in array.shape or not np.iscomplexobj(array):
            raise ValueError("ADC data must be complex with axes [channel, sample].")
        with np.errstate(over="ignore", invalid="ignore"):
            array = array.astype(np.complex64, order="C", copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError("ADC samples must be finite and representable as MRD complex64.")
        coordinates = None
        if trajectory is not None:
            coordinates = np.asarray(trajectory)
            if (coordinates.ndim != 2 or not 1 <= coordinates.shape[0] <= 3
                    or coordinates.shape[1] != array.shape[1] or coordinates.dtype.kind not in "fiu"):
                raise ValueError("Trajectory must have axes [coordinate, sample] and match the ADC window.")
            with np.errstate(over="ignore", invalid="ignore"):
                coordinates = coordinates.astype(np.float32, order="C", copy=False)
            if not np.all(np.isfinite(coordinates)):
                raise ValueError("Trajectory must be finite and representable as MRD float32.")
        head = mrd.AcquisitionHeader(
            flags=flags, scan_counter=index, idx=counters, channel_order=list(range(array.shape[0])),
            sample_time_ns=_sample_time_ns(dwell_s),
            user_int=[*struct.unpack(">ii", struct.pack(">d", dwell_s)), *extra_user_int],
        )
        self._write(mrd.StreamItem.Acquisition(mrd.Acquisition(head=head, data=array, trajectory=coordinates)))
        self._count += 1
        self._write_failed = False

    def append_image(self, image: mrd.Image) -> None:
        """Append a standard derived image record before the QA closure."""
        if self._finished or self._write_failed or not self._count:
            raise RuntimeError("The MRD stream cannot accept a derived image.")
        self._write(_image_item(image))
        self._write_failed = False

    def finish(self, status: Literal["completed", "failed"]) -> None:
        """Write the terminal QA record using status and the actual persisted count."""
        if self._finished or self._write_failed:
            raise RuntimeError("The MRD stream cannot be finished.")
        if status not in ("completed", "failed"):
            raise ValueError(f"Unexpected acquisition status {status!r}.")
        complete = status == "completed" and self._count == self._expected and self._count > 0
        values = [int(complete), self._count]
        if self._adaptive:
            values.append(self._expected)
        payload = np.array([values], dtype=np.uint32)
        self._write(mrd.StreamItem.WaveformUint32(mrd.WaveformUint32(
            waveform_id=self._closure_id, scan_counter=self._count, data=payload,
        )))
        self._finished = True
        self._write_failed = False

    def __exit__(self, exc_type, exc, traceback):
        try:
            if not self._write_failed:
                if not self._finished:
                    self.finish("failed")
                self._writer.close()
        except Exception as close_error:
            if exc is None:
                raise
            exc.add_note(f"Finalizing MRD failed: {close_error}")
        finally:
            self._file.close()


@dataclass(frozen=True)
class MrdRun:
    header: mrd.Header
    acquisitions: tuple[mrd.Acquisition, ...]
    status: Literal["completed", "failed", "unclosed"]
    images: tuple[mrd.Image, ...] = ()

    @property
    def scanner_profile(self) -> dict | None:
        return scanner_profile(self.header)

    @property
    def calibration_proposals(self) -> list[dict]:
        return calibration_proposals(self.header) if self.status == "completed" else []


def _refill_mrd_221_input(stream, min_count: int = 0) -> None:
    """Avoid resizing Yardl's exported buffer when an item straddles a refill."""
    remaining = stream._last_read_count - stream._offset
    if remaining > 0:
        # The SDK copies one extra byte here and can raise BufferError instead of EOFError.
        stream._buffer[:remaining] = stream._buffer[stream._offset:stream._last_read_count]
    stream._last_read_count = remaining + stream._stream.readinto(stream._view[remaining:])
    stream._offset = 0
    if stream._last_read_count == 0:
        stream._at_end = True
    if stream._last_read_count < min_count:
        raise EOFError("Unexpected EOF")


def _read_qa_header(reader):
    # Scope the SDK 2.2.1 refill correction to this reader instance.
    reader._stream._fill_buffer = MethodType(_refill_mrd_221_input, reader._stream)
    header = reader.read_header()
    if header is None or header.user_parameters is None:
        raise ValueError("Missing QA MRD header.")
    params = header.user_parameters
    schemas = [p.value for p in params.user_parameter_long if p.name == _SCHEMA]
    counts = [p.value for p in params.user_parameter_long if p.name == _EXPECTED]
    dwell_layouts = [p.value for p in params.user_parameter_string if p.name == _DWELL]
    if schemas == [1] and len(counts) == 1 and 0 < counts[0] <= _UINT32_MAX:
        adaptive = False
        capacity = counts[0]
    elif schemas == [2] and not counts:
        adaptive = True
        capacity = _UINT32_MAX
    else:
        raise ValueError("Missing or unsupported QA MRD window count declaration.")
    closure_name = _ADAPTIVE_CLOSURE if adaptive else _CLOSURE
    closures = [i for i, info in enumerate(header.waveform_information) if info.waveform_name == closure_name]
    if dwell_layouts != [_DWELL_LAYOUT] or len(closures) != 1:
        raise ValueError("Missing or unsupported QA MRD schema declarations.")
    closure_id, = closures
    if header.waveform_information[closure_id].waveform_type != mrd.WaveformType.OTHER:
        raise ValueError("Invalid QA run closure type in header.")
    return header, adaptive, capacity, closure_id


def _closure_status(status, stored, count, planned):
    if (status not in (0, 1) or stored != count or not 0 <= count <= planned <= _UINT32_MAX
            or (status == 1 and (not count or count != planned))):
        raise ValueError("Invalid QA run closure.")
    return "completed" if status == 1 else "failed"


# The QA writer uses one item per Yardl stream block. Locate its final
# WaveformUint32 by the singleton block size, tag, default waveform metadata,
# fixed payload shape and zero stream terminator. Capture only uint32 varints.
_SINGLE_WAVEFORM = bytes((1, mrd.StreamItem.WaveformUint32.index, 0, 0))
_UINT32_VARINT = rb"([\x80-\xff]{0,4}[\x00-\x7f])"
_CLOSURE_TAIL_PATTERNS = tuple(
    re.compile(re.escape(_SINGLE_WAVEFORM) + _UINT32_VARINT + b"\x00\x00"
               + _UINT32_VARINT + bytes((1, width)) + rb"([\x00\x01])"
               + _UINT32_VARINT * (width - 1) + b"\x00\\Z")
    for width in (2, 3)
)


def _decode_varint(data: bytes) -> int:
    return sum((byte & 0x7f) << (index * 7) for index, byte in enumerate(data))


def _data_start(file, reader) -> int:
    stream = reader._stream
    return file.tell() - stream._last_read_count + stream._offset


def _closure_tail(file, data_start, adaptive, capacity, closure_id):
    file.seek(0, 2)
    tail_size = min(64, max(0, file.tell() - data_start))
    file.seek(-tail_size, 2)
    tail_start = file.tell()
    tail = file.read(tail_size)
    match = _CLOSURE_TAIL_PATTERNS[adaptive].search(tail)
    if match is not None:
        count, waveform, status, stored, *adaptive_planned = map(_decode_varint, match.groups())
        if waveform == closure_id:
            state = _closure_status(status, stored, count, adaptive_planned[0] if adaptive else capacity)
            return state, count, tail_start + match.start(), tail[match.start():]
    return "unclosed", 0, None, b""


def read_mrd_header(path: str | Path) -> mrd.Header:
    """Read the QA header without decoding any acquisitions or images."""
    with Path(path).open("rb") as file, mrd.BinaryMrdReader(file, skip_completed_check=True) as reader:
        header, _, _, _ = _read_qa_header(reader)
    return header


def inspect_mrd(path: str | Path) -> tuple[str | None, Literal["completed", "failed", "unclosed"]]:
    """Index the header and QA closure without loading the ADC records.

    This is a directory preview. Use read_mrd to validate or replay the data.
    """
    with Path(path).open("rb") as file, mrd.BinaryMrdReader(file, skip_completed_check=True) as reader:
        header, adaptive, capacity, closure_id = _read_qa_header(reader)
        info = header.measurement_information
        name = info.sequence_name if info is not None else None
        status, _, _, _ = _closure_tail(file, _data_start(file, reader), adaptive, capacity, closure_id)
    return name, status


def _image_item(image: mrd.Image) -> mrd.StreamItem:
    if not isinstance(image, mrd.Image):
        raise TypeError("Supply a standard MRD image.")
    if image.data.dtype == np.dtype(np.complex64):
        item = mrd.StreamItem.ImageComplexFloat(image)
        valid = np.all(np.isfinite(image.data))
    elif image.data.dtype == np.dtype(np.float32):
        item = mrd.StreamItem.ImageFloat(image)
        valid = not np.any(np.isinf(image.data))
    else:
        raise ValueError("Derived MRD images must contain float32 or complex64 data.")
    if image.data.ndim != 4 or not image.data.size or not valid:
        raise ValueError("Invalid derived image with axes [channel, z, y, x].")
    return item


def _read_qa_data(reader, adaptive, capacity, closure_id, on_acquisition, on_image):
    count = 0
    closure = None
    try:
        for item in reader.read_data():
            if closure is not None:
                raise ValueError("The QA closure must be the last stream item.")
            value = item.value
            if isinstance(item, mrd.StreamItem.Acquisition):
                if (value.head.scan_counter != count or count >= capacity
                        or value.data.ndim != 2 or 0 in value.data.shape
                        or value.head.channel_order != list(range(value.data.shape[0]))
                        or (not adaptive and len(value.head.user_int) != 2)
                        or not np.all(np.isfinite(value.data))):
                    raise ValueError("Invalid or out-of-order QA ADC window.")
                effective_dwell_s(value)
                count += 1
                on_acquisition(value)
            elif isinstance(item, (mrd.StreamItem.ImageFloat, mrd.StreamItem.ImageComplexFloat)):
                if (not count or value.data.ndim != 4 or not value.data.size
                        or np.any(np.isinf(value.data))
                        or (np.iscomplexobj(value.data) and not np.all(np.isfinite(value.data)))):
                    raise ValueError("Invalid derived QA MRD image.")
                on_image(value)
            elif isinstance(item, mrd.StreamItem.WaveformUint32) and value.waveform_id == closure_id:
                if value.data.shape != (1, 3 if adaptive else 2) or value.scan_counter != count:
                    raise ValueError("Invalid QA run closure.")
                status, stored = value.data[0, :2]
                planned = int(value.data[0, 2]) if adaptive else capacity
                closure = _closure_status(status, stored, count, planned)
            else:
                raise ValueError("Unexpected item in the QA MRD stream.")
    except EOFError:
        return "unclosed", count
    return closure or "unclosed", count


def read_mrd(path: str | Path) -> MrdRun:
    """Read a fixed or adaptive QA run, including whole windows before a truncated tail.

    Status is completed, failed or unclosed. A malformed header or decoded
    record raises ValueError.
    """
    acquisitions, images = [], []
    with Path(path).open("rb") as file, mrd.BinaryMrdReader(
        file, skip_completed_check=True,
    ) as reader:
        header, adaptive, capacity, closure_id = _read_qa_header(reader)
        status, _ = _read_qa_data(reader, adaptive, capacity, closure_id, acquisitions.append, images.append)
    return MrdRun(header, tuple(acquisitions), status, tuple(images))


class _ImageRecordOutput:
    """Forward only the MRD SDK's image records, between its header and terminator."""

    def __init__(self, file):
        self.file = file
        self.copying = False

    def write(self, data):
        return self.file.write(data) if self.copying else len(data)

    def flush(self):
        if self.copying:
            self.file.flush()


def _write_image_records(file, images):
    output = _ImageRecordOutput(file)
    with mrd.BinaryMrdWriter(output) as writer:
        writer.write_header(None)
        writer._stream.flush()
        output.copying = True
        try:
            writer.write_data(_image_item(image) for image in images)
            writer._stream.flush()
        finally:
            output.copying = False


@contextmanager
def _mrd_update_lock(path):
    key = sha256(os.fsencode(os.path.normcase(path))).hexdigest()
    lock_path = Path(gettempdir()) / f"qa-mrd-update-{key}.lock"
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("The MRD is already being updated.") from error
        yield


def _same_source_revision(original, current):
    return (os.path.samestat(original, current) and original.st_size == current.st_size
            and original.st_mtime_ns == current.st_mtime_ns)


def _require_source_revision(path, original_stat):
    current = path.stat()
    if not _same_source_revision(original_stat, current) or original_stat.st_ctime_ns != current.st_ctime_ns:
        raise ValueError("The source MRD changed while the images were being saved.")


def _replace_mrd(temporary, source, original_stat):
    delays = (0.05, 0.10, 0.20, 0.40, 0.80) if os.name == "nt" else ()
    for delay in (*delays, None):
        _require_source_revision(source, original_stat)
        try:
            os.replace(temporary, source)
        except PermissionError as error:
            # Windows readers may still have a handle without delete sharing.
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
        else:
            return


def _image_count(path, expected_status, expected_count):
    image_count = 0

    def count_image(_):
        nonlocal image_count
        image_count += 1

    with path.open("rb") as file, mrd.BinaryMrdReader(file, skip_completed_check=True) as reader:
        _, adaptive, capacity, closure_id = _read_qa_header(reader)
        status, count = _read_qa_data(reader, adaptive, capacity, closure_id, lambda _: None, count_image)
    if (status, count) != (expected_status, expected_count):
        raise ValueError("The staged MRD has a different acquisition status or window count.")
    return image_count


def _append_mrd_images_atomically(source: Path, build_images, on_acquisition, on_image,
                                  *, expected_measurement_id: str | None) -> None:
    """Insert image records in a closed run without changing its original bytes."""
    source = source.resolve(strict=True)
    with _mrd_update_lock(source):
        _stage_mrd_images(source, build_images, on_acquisition, on_image, expected_measurement_id)


def _stage_mrd_images(source, build_images, on_acquisition, on_image, expected_measurement_id):
    temporary = None
    source_images = added_images = 0

    def inspect_image(image):
        nonlocal source_images
        on_image(image)
        source_images += 1

    def new_images(header, status, count, digest):
        nonlocal added_images
        for image in build_images(header, status, count, digest):
            added_images += 1
            yield image

    try:
        with source.open("rb") as file:
            original_stat = source.stat()
            # On Windows path stat and descriptor stat need not encode ctime alike.
            if not _same_source_revision(original_stat, os.fstat(file.fileno())):
                raise ValueError("The source MRD changed while the images were being saved.")
            with mrd.BinaryMrdReader(file, skip_completed_check=True) as reader:
                header, adaptive, capacity, closure_id = _read_qa_header(reader)
                info = header.measurement_information
                if expected_measurement_id is not None and (info is None or info.measurement_id != expected_measurement_id):
                    raise ValueError("The source MRD belongs to a different measurement.")
                data_start = _data_start(file, reader)
                status, count = _read_qa_data(reader, adaptive, capacity, closure_id, on_acquisition, inspect_image)
            tail_status, tail_count, tail_offset, tail = _closure_tail(file, data_start, adaptive, capacity, closure_id)
            if not count or tail_offset is None or (status, count) != (tail_status, tail_count):
                raise ValueError("The source MRD must have a valid terminal QA closure.")

            with NamedTemporaryFile(mode="wb", dir=source.parent, prefix=".qa-mrd-", suffix=".tmp",
                                    delete=False) as copy_file:
                temporary = Path(copy_file.name)
                digest = sha256()
                file.seek(0)
                remaining = tail_offset
                while remaining:
                    block = file.read(min(1024 * 1024, remaining))
                    if not block:
                        raise ValueError("The source MRD changed while it was being copied.")
                    remaining -= len(block)
                    digest.update(block)
                    copy_file.write(block)
                if file.read(len(tail)) != tail or file.read(1):
                    raise ValueError("The source MRD changed while it was being copied.")
                digest.update(tail)
                _require_source_revision(source, original_stat)
                _write_image_records(copy_file, new_images(header, status, count, digest.hexdigest()))
                copy_file.write(tail)
                copy_file.flush()
                os.fsync(copy_file.fileno())
        if not added_images or _image_count(temporary, status, count) != source_images + added_images:
            raise ValueError("The staged MRD has the wrong number of image records.")
        if os.name != "nt":
            temporary.chmod(S_IMODE(original_stat.st_mode))
        _replace_mrd(temporary, source, original_stat)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
