"""Record workflow inputs, scanner setup and proposals in a desktop MRD."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

from scanner.system_settings import ScannerSettings


_SCANNER = "qa.scanner_profile.v1"
_WORKFLOW_INPUTS = "qa.workflow_inputs.v1"
_PROPOSALS = "qa.calibration_proposals.v1"
_MARKER = "QA-PROPOSALS:"
_DIGEST_SIZE = 64
_PAYLOAD_SIZE = 4096
_SLOT_SIZE = 1 + _DIGEST_SIZE + _PAYLOAD_SIZE
_UNITS = {
    "larmor_hz": "Hz",
    "rf_full_scale_hz": "Hz",
    "gradient_full_scale_t_per_m": "T/m",
    "shims_mt_per_m": "mT/m",
}


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _value(header, name: str) -> str | None:
    params = header.user_parameters
    if params is not None:
        values = [item.value for item in params.user_parameter_string if item.name == name]
        if len(values) == 1:
            return values[0]
    return None


@dataclass(frozen=True)
class WorkflowInputs:
    """The stable workflow ID and original acquisition form values."""

    workflow_id: str
    parameters: dict[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.workflow_id, str) or not self.workflow_id.strip():
            raise ValueError("MRD workflow inputs must identify the workflow.")
        if not isinstance(self.parameters, dict) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str)
            for key, value in self.parameters.items()
        ):
            raise ValueError("MRD workflow inputs must have named text values.")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate keys in the MRD workflow input snapshot.")
    return result


def workflow_inputs(header) -> WorkflowInputs | None:
    """Read the input snapshot, distinguishing absent and invalid metadata."""
    params = header.user_parameters
    if params is None:
        return None
    if any(item.name == _WORKFLOW_INPUTS for entries in
           (params.user_parameter_long, params.user_parameter_double, params.user_parameter_base64)
           for item in entries):
        raise ValueError("MRD workflow input metadata must be stored as text.")
    values = [item.value for item in params.user_parameter_string if item.name == _WORKFLOW_INPUTS]
    if not values:
        return None
    if len(values) != 1:
        raise ValueError("Duplicate workflow input snapshots in the MRD header.")
    try:
        record = json.loads(values[0], object_pairs_hook=_unique_object)
        return WorkflowInputs(**record)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("Invalid MRD workflow input snapshot.") from error


def scanner_profile(header) -> dict | None:
    """Read the baseline scanner parameters when the header records them."""
    encoded = _value(header, _SCANNER)
    if encoded is not None:
        try:
            recorded = json.loads(encoded)
            ScannerSettings(**recorded)
        except (ValueError, TypeError, OverflowError, RecursionError):
            return None
        return recorded
    return None


def _validate_proposals(options, scanner: ScannerSettings) -> None:
    if not isinstance(options, (tuple, list)):
        raise ValueError("Calibration proposals must be a list of choices.")
    for option in options:
        if not isinstance(option, dict) or not isinstance(option.get("label"), str):
            raise ValueError("A calibration choice must identify its label.")
        fields = option.get("fields")
        if not isinstance(fields, (tuple, list)) or not fields:
            raise ValueError("A calibration choice must have fields.")
        changes = {}
        for field in fields:
            if (not isinstance(field, dict)
                    or not all(isinstance(field.get(name), str) for name in ("key", "label", "unit"))
                    or "value" not in field
                    or _UNITS.get(field["key"]) != field["unit"]
                    or field["key"] in changes):
                raise ValueError("Invalid calibration proposal field.")
            changes[field["key"]] = field["value"]
        replace(scanner, **changes)


def calibration_proposals(header) -> list[dict]:
    """Return published proposals, or an empty list for old or interrupted metadata."""
    encoded = _value(header, _PROPOSALS)
    recorded = scanner_profile(header)
    if encoded is None or recorded is None or not encoded.startswith(_MARKER):
        return []
    _, separator, slot = encoded[len(_MARKER):].partition(":")
    if not separator or len(slot) != _SLOT_SIZE or slot[0] != "1":
        return []
    digest, payload = slot[1:1 + _DIGEST_SIZE], slot[1 + _DIGEST_SIZE:].rstrip(" ")
    try:
        if sha256(payload.encode("ascii")).hexdigest() != digest:
            return []
        proposals = json.loads(payload)
        _validate_proposals(proposals, ScannerSettings(**recorded))
    except (ValueError, TypeError, OverflowError, RecursionError):
        return []
    return proposals


@dataclass(frozen=True)
class _ProposalSlot:
    path: Path
    marker: bytes
    header_size: int

    def write(self, payload: bytes) -> None:
        digest = sha256(payload).hexdigest().encode("ascii")
        with self.path.open("r+b") as output:
            # Search only within the original header, from its end where the
            # slot normally sits. Acquisition payloads are never rewritten.
            end = self.header_size
            while end:
                start = max(0, end - 65536)
                output.seek(start)
                offset = output.read(end - start).rfind(self.marker)
                if offset >= 0:
                    break
                end = start + len(self.marker) - 1 if start else 0
            else:
                raise ValueError("The MRD calibration proposal slot is missing.")
            state_offset = start + offset + len(self.marker)
            if state_offset + _SLOT_SIZE > self.header_size:
                raise ValueError("Malformed MRD calibration proposal slot.")
            output.seek(state_offset)
            if output.read(1) != b"0":
                raise ValueError("The MRD calibration proposal slot is already published or invalid.")
            output.write(digest + payload.ljust(_PAYLOAD_SIZE, b" "))
            output.flush()
            os.fsync(output.fileno())
            # Publish only after the payload is durable. Its digest protects
            # readers against a torn write without changing MRD framing.
            output.seek(state_offset)
            output.write(b"1")
            output.flush()
            os.fsync(output.fileno())


class MrdSession:
    """Metadata supplied by one operator run, scoped to its acquisition thread."""

    def __init__(self, scanner: ScannerSettings, on_open: Callable[[Path], None] | None,
                 workflow_inputs: WorkflowInputs | None = None):
        self._scanner = scanner
        self._on_open = on_open
        self._workflow_inputs = _encode(asdict(workflow_inputs)) if workflow_inputs is not None else None
        self._slots: list[_ProposalSlot] = []

    def _header_fields(self) -> tuple[tuple[str, str], ...]:
        marker = f"{_MARKER}{uuid4().hex}:"
        fields = ((_SCANNER, _encode(asdict(self._scanner))),)
        if self._workflow_inputs is not None:
            fields += ((_WORKFLOW_INPUTS, self._workflow_inputs),)
        return (*fields, (_PROPOSALS, marker + "0" + " " * (_SLOT_SIZE - 1)))

    def _opened(self, path: Path, proposal_field: str, header_size: int) -> None:
        marker = proposal_field[:-_SLOT_SIZE].encode("ascii")
        self._slots.append(_ProposalSlot(path, marker, header_size))
        if self._on_open is not None:
            self._on_open(path)

    def save_calibration_proposals(self, options: list[dict]) -> None:
        """Publish reviewed-run candidates after the primary writer has closed."""
        if not options:
            return
        if len(self._slots) != 1:
            raise ValueError("Calibration proposals require exactly one primary MRD.")
        _validate_proposals(options, self._scanner)
        payload = _encode(options).encode("ascii")
        if len(payload) > _PAYLOAD_SIZE:
            raise ValueError("Calibration proposals exceed the MRD metadata capacity.")
        self._slots[0].write(payload)


_current_session: ContextVar[MrdSession | None] = ContextVar("qa_mrd_session", default=None)


@contextmanager
def record_mrd_session(
    scanner: ScannerSettings, on_open: Callable[[Path], None] | None = None,
    *, workflow_inputs: WorkflowInputs | None = None,
) -> Iterator[MrdSession]:
    """Include the profile and optional workflow inputs in desktop run writers."""
    session = MrdSession(scanner, on_open, workflow_inputs)
    token = _current_session.set(session)
    try:
        yield session
    finally:
        _current_session.reset(token)
