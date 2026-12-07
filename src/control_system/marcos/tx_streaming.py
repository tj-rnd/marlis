"""Choose a TXS2 startup reserve from the incremental compiler bounds."""

from collections.abc import Iterator
from math import ceil
from struct import iter_unpack
from threading import Event
import warnings

from marcos_client.incremental import IncrementalPlan
from marcos_client.marmachine import MarGradWarning, MarRemovedInstructionWarning
from marcos_client.tx_stream import TxStreamCancelled, TxStreamCapabilities


# Provisional budget from the disconnected MaRCoS streaming bench. TXS2
# independently enforces the real FPGA reserve and every committed refill.
_COMPILE_WORDS_PER_S = 75_000
_LINK_BYTES_PER_S = 20_000_000
_FRAME_SERVICE_S = 0.005
_REFILL_MARGIN_S = 1.05


def _startup_count(plan: IncrementalPlan, caps: TxStreamCapabilities, clock_hz: float) -> int:
    available_at: list[float] = []
    elapsed = 0.0
    seconds_per_word = 1 / _COMPILE_WORDS_PER_S + 4 / _LINK_BYTES_PER_S
    for words in plan.piece_word_limits:
        elapsed += words * seconds_per_word + ceil(words / caps.max_frame_words) * _FRAME_SERVICE_S
        available_at.append(elapsed)

    # Work backward so each candidate satisfies the deadlines for every
    # remaining piece, including dense intervals later in the acquisition.
    lead = float("inf")
    count = plan.piece_count
    for index in range(plan.piece_count - 2, -1, -1):
        ticks = plan.piece_end_ticks[index]
        lead = min(lead, ticks / clock_hz - available_at[index + 1])
        if ticks >= caps.min_start_ticks and available_at[index] + lead >= _REFILL_MARGIN_S:
            count = index + 1
    return count


def _encode(plan: IncrementalPlan, cancel: Event) -> Iterator[bytes]:
    pieces = plan.iter_bytes()
    while not cancel.is_set():
        # The iterator can move from the startup caller to the TXS2 worker.
        # Apply the warning filters within one piece and one thread.
        with warnings.catch_warnings():
            warnings.simplefilter("error", MarGradWarning)
            warnings.simplefilter("error", MarRemovedInstructionWarning)
            try:
                payload = next(pieces)
            except StopIteration:
                return
        yield payload
    raise TxStreamCancelled("Instruction production was canceled.")


def _require_fpga_reserve(startup: bytes, caps: TxStreamCapabilities, *, complete: bool) -> None:
    words = len(startup) // 4
    prefill_words = min(words, caps.max_prefill_words)
    if complete and words <= prefill_words:
        return
    ticks = sum(
        (word & 0xFFFFFF) + 3 if word >> 24 == 2 else 1
        for (word,) in iter_unpack("<I", startup[:prefill_words * 4])
    )
    if ticks < caps.min_start_ticks:
        raise ValueError("The startup instructions do not cover the required TXS2 FPGA prefill time.")


def _compiled_tail(code: bytes, offset: int, frame_bytes: int, cancel: Event) -> Iterator[bytes]:
    for start in range(offset, len(code), frame_bytes):
        if cancel.is_set():
            raise TxStreamCancelled("Instruction production was canceled.")
        yield code[start:start + frame_bytes]


def prepare_startup(machine_code: bytes | None, plan: IncrementalPlan | None,
                    caps: TxStreamCapabilities, clock_hz: float,
                    cancel: Event) -> tuple[bytes, Iterator[bytes] | None, int]:
    if cancel.is_set():
        raise TxStreamCancelled("Acquisition was canceled before staging instructions.")
    if caps.protocol != "TXS2" or caps.buffer_words is None or caps.max_prefill_words is None:
        raise ValueError("MaRCoS TX streaming requires TXS2 circular-buffer capabilities.")
    buffer_bytes = caps.buffer_words * 4
    if plan is None:
        if machine_code is None:
            raise ValueError("No prepared MaRCoS program.")
        words = len(machine_code) // 4
        if words > caps.max_words:
            raise ValueError("MaRCoS program exceeds the TXS2 word limit.")
        startup = machine_code[:buffer_bytes]
        complete = words <= caps.buffer_words
        _require_fpga_reserve(startup, caps, complete=complete)
        tail = None if complete else _compiled_tail(machine_code, buffer_bytes,
                                                    caps.max_frame_words * 4, cancel)
        return startup, tail, words

    if plan.maximum_words > caps.max_words:
        raise ValueError("The incremental program bound exceeds the TXS2 word limit.")
    count = _startup_count(plan, caps, clock_hz)
    pieces = _encode(plan, cancel)
    try:
        prefix = bytearray()
        for _ in range(count):
            payload = next(pieces)
            if len(prefix) + len(payload) > buffer_bytes:
                raise ValueError("The planned TXS2 startup prefix exceeds the ARM ring capacity.")
            prefix.extend(payload)
        startup = bytes(prefix)
        complete = count == plan.piece_count
        _require_fpga_reserve(startup, caps, complete=complete)
    except BaseException:
        pieces.close()
        raise
    if complete:
        pieces.close()
        return startup, None, len(startup) // 4
    return startup, pieces, plan.maximum_words
