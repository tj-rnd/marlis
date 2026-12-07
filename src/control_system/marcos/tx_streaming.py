"""Choose a TXS1 startup reserve from the incremental compiler bounds."""

from collections.abc import Iterator
from math import ceil
from threading import Event
import warnings

from marcos_client.incremental import IncrementalPlan
from marcos_client.marmachine import MarGradWarning, MarRemovedInstructionWarning
from marcos_client.tx_stream import TxStreamCancelled, TxStreamCapabilities


# Provisional budget from the disconnected MaRCoS streaming bench. TXS1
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
        # The iterator can move from the startup caller to the TXS1 worker.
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


def prepare_startup(machine_code: bytes | None, plan: IncrementalPlan | None,
                    caps: TxStreamCapabilities, clock_hz: float,
                    cancel: Event) -> tuple[bytes, Iterator[bytes] | None, int]:
    if cancel.is_set():
        raise TxStreamCancelled("Acquisition was canceled before staging instructions.")
    if plan is None:
        if machine_code is None:
            raise ValueError("No prepared MaRCoS program.")
        words = len(machine_code) // 4
        if words > caps.max_words:
            raise ValueError("MaRCoS program exceeds the TXS1 word limit.")
        return machine_code, None, words

    if plan.maximum_words > caps.max_words:
        raise ValueError("The incremental program bound exceeds the TXS1 word limit.")
    count = _startup_count(plan, caps, clock_hz)
    pieces = _encode(plan, cancel)
    try:
        startup = b"".join(next(pieces) for _ in range(count))
    except BaseException:
        pieces.close()
        raise
    if count == plan.piece_count:
        pieces.close()
        return startup, None, len(startup) // 4
    return startup, pieces, plan.maximum_words
