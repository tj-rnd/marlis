"""Prepare and run supported Pulseq programs with the MaRCoS client."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from itertools import pairwise
from math import isclose, isfinite
import re
import socket
from threading import Event
from time import monotonic
import warnings

from marcos_client import server_comms
from marcos_client.experiment import Experiment
from marcos_client.incremental import IncrementalPlan, IncrementalUnavailable, plan_incremental
from marcos_client.marcos_config import GradBoard
from marcos_client.marmachine import MarGradWarning, MarRemovedInstructionWarning
from marcos_client.tx_stream import (
    TxStreamCancelled, TxStreamError, TxStreamIncomplete, query_tx_stream, run_tx_stream,
)
import msgpack
import numpy as np
from numpy.typing import NDArray
from pypulseq import Opts, Sequence

from control_system.interface import AdcWindow, RunOutcome, WindowCallback
from control_system.marcos.deployment import REQUEST_LIMIT_MIB
from control_system.marcos.preparation import pulseq_events, make_waveforms
from control_system.marcos.receiver import decimate
from control_system.marcos.tx_streaming import prepare_startup
from control_system.marcos.settings import MarcosSettings, make_marcos_config
from control_system.marcos.stop import confirm_stop, interrupt_stream, register_gradient_zeros
from control_system.run_control import STOPPED_BY_USER, RunControl, SequenceTiming
from scanner.system_settings import ScannerSettings
from sequences.external.pulseq_file import ExternalPulseqSequence


REQUEST_LIMIT_BYTES = REQUEST_LIMIT_MIB * 1024**2


class OfflineConnection:
    def sendall(self, *_):
        raise RuntimeError("Network I/O is disabled during preparation.")

    recv = sendall


class _UploadTimingSocket(socket.socket):
    """Time the program write while the original socket owns the connection."""

    def __init__(self, connection: socket.socket, report: Callable[[float], None]):
        # The MaRCoS client requires a socket instance for streaming.
        super().__init__()
        self._connection = connection
        self._report = report

    def sendall(self, data: bytes, *args) -> None:
        started = monotonic()
        self._connection.sendall(data, *args)
        self._report(monotonic() - started)

    def recv(self, size: int, *args) -> bytes:
        return self._connection.recv(size, *args)


@dataclass(frozen=True)
class PreparedMarcos:
    adapter: "MarcosAdapter"
    machine_code: bytes | None
    cic_factors: tuple[float, float]
    request_bytes: int | None
    requested_dwell_s: float
    raw_dwell_s: float
    effective_dwell_s: float
    useful_samples: int
    raw_samples: int
    phases_rad: tuple[float, ...]
    frequency_hz: float
    timing: SequenceTiming
    decimation_mode: str
    effective_frequency_hz: float
    park_words: tuple[int, int, int, int]
    tx_plan: IncrementalPlan | None = None


class _WindowAssembler:
    """Emit complete ADC windows independently of transport packet boundaries."""

    def __init__(self, raw_samples, expected_windows, adc_mv_per_unit, dwell_s, transform, on_window):
        self._raw = np.empty(raw_samples, dtype=np.complex128)
        self._expected_windows = expected_windows
        self._adc_mv_per_unit = adc_mv_per_unit
        self._dwell_s = dwell_s
        self._transform = transform
        self._on_window = on_window
        self._filled = 0
        self.index = 0

    @property
    def complete(self) -> bool:
        return self.index == self._expected_windows and self._filled == 0

    def add(self, chunk) -> None:
        remaining = (self._expected_windows - self.index) * self._raw.size - self._filled
        if chunk.size > remaining:
            raise ValueError("MaRCoS returned more RX0 samples than expected.")
        cursor = 0
        while cursor < chunk.size:
            count = min(self._raw.size - self._filled, chunk.size - cursor)
            self._raw[self._filled:self._filled + count] = (
                self._adc_mv_per_unit * np.conjugate(chunk[cursor:cursor + count])
            )
            cursor += count
            self._filled += count
            if self._filled == self._raw.size:
                useful = self._transform(self._raw, self.index)
                self._on_window(AdcWindow(self.index, useful, self._dwell_s))
                self.index += 1
                self._filled = 0


class MarcosAdapter:
    def __init__(self, settings: tuple[MarcosSettings, Opts, ScannerSettings]):
        if version("marcos-client") not in ("1.1.0", "1.2.0"):
            raise ValueError("The MaRCoS adapter requires marcos-client 1.1.0 or 1.2.0.")
        self._settings, self._system, self._scanner = settings
        self._config = make_marcos_config(self._settings)
        if self._settings.transfer_mode == "tx_streaming" and self._config.grad_board != GradBoard.GPA_FHDO:
            raise ValueError("MaRCoS TX streaming requires a GPA-FHDO controller profile.")

    @property
    def system(self) -> Opts:
        return self._system

    @property
    def rf_full_scale_hz(self) -> float:
        return self._scanner.rf_full_scale_hz

    def _experiment(self, connection, frequency_hz: float, dwell_s: float) -> Experiment:
        return Experiment(
            config=self._config, prev_socket=connection, lo_freq=frequency_hz * 1e-6,
            rx_t=dwell_s * 1e6 / self._settings.oversampling,
            grad_max_update_rate=self._settings.gradient_update_msps,
            gpa_fhdo_offset_time=self._settings.gpa_channel_offset_us,
            set_cic_shift=self._settings.set_cic_shift, fix_cic_scale=True,
            assert_errors=False, init_gpa=False, halt_and_reset=False, flush_old_rx=False,
        )

    def prepare(self, sequence: Sequence) -> PreparedMarcos:
        settings = self._settings
        events = pulseq_events(sequence, system=self._system)
        external = isinstance(sequence, ExternalPulseqSequence)
        name = None if external else sequence.definitions.get("Name")
        if external and events.has_gradients and sequence.grad_raster_time * 1e6 < 1 / settings.gradient_update_msps - 1e-6:
            raise ValueError("The file gradient raster exceeds the configured MaRCoS gradient update rate.")
        count, dwell_s = events.sample_count, events.dwell_s
        if settings.oversampling != settings.fir_factor and (count + 2 * settings.margin_points) % 2:
            raise ValueError("MaRGE FFT decimation requires an even padded ADC length.")
        frequency_hz = self._scanner.larmor_hz + events.frequency_offset_hz
        if not 0 < frequency_hz < settings.fpga_clock_mhz * 1e6 / 2:
            raise ValueError("The MaRCoS receive frequency is outside the supported clock range.")
        experiment = self._experiment(OfflineConnection(), frequency_hz, dwell_s)
        raw_dwell_us = float(experiment.get_rx_ts()[0])
        if raw_dwell_us <= 0:
            raise ValueError("Requested dwell rounds to zero on the MaRCoS clock.")
        effective_dwell_s = raw_dwell_us * settings.oversampling * 1e-6
        if name == "spgr" and count * effective_dwell_s > count * dwell_s + 1e-12:
            raise ValueError("Effective ADC exceeds the SPGR flat readout. Choose a compatible dwell.")
        waveforms = make_waveforms(sequence, events, settings, self._scanner, raw_dwell_us)
        tx_plan = None
        machine_code = request_bytes = None
        with warnings.catch_warnings():
            warnings.simplefilter("error", MarGradWarning)
            warnings.simplefilter("error", MarRemovedInstructionWarning)
            experiment.add_flodict(waveforms)
            if settings.transfer_mode == "tx_streaming":
                inputs = experiment.prepare_compiler_inputs()
                try:
                    tx_plan = plan_incremental(inputs.channels, inputs.grad_board,
                                               inputs.initial_bufs, inputs.latencies)
                except IncrementalUnavailable:
                    # TXS2 can also stream a compiled program in bounded pieces.
                    pass
                cic_factors = inputs.rx_cic_factors
                effective_hz = inputs.lo_frequencies_mhz[0] * 1e6
            else:
                experiment.compile()
                cic_factors = (float(experiment._rx0_cic_factor), float(experiment._rx1_cic_factor))
                effective_hz = float(experiment._lo_freqs[0] * 1e6)

            if tx_plan is None:
                if settings.transfer_mode == "tx_streaming":
                    experiment.compile()
                # Experiment has no public compiled-program export.
                machine_code = experiment._machine_code.astype("<u4", copy=False).tobytes()
                if settings.transfer_mode == "whole":
                    packet = server_comms.construct_packet(
                        {"run_seq": machine_code}, params={"stream_response": True},
                    )
                    request_bytes = len(msgpack.packb(packet))
                    if request_bytes > REQUEST_LIMIT_BYTES:
                        raise ValueError(f"MaRCoS request is {request_bytes} bytes, above the 160 MiB QA cap.")

        normal_decimation = not events.rf_windows_us or name in (
            "spin_echo_1d", "spds", "spafi", "spds_afi", "rare_echo_train", "dwi_echo_train",
            "dwi_navigator_parity", "spgr",
        )
        return PreparedMarcos(
            self, machine_code, cic_factors,
            request_bytes, dwell_s, raw_dwell_us * 1e-6, effective_dwell_s,
            count, (count + 2 * settings.margin_points) * settings.oversampling,
            events.adc_phase_rad, frequency_hz,
            SequenceTiming(events.duration_us * 1e-6,
                           tuple(start * 1e-6 + count * dwell_s for start in events.adc_starts_us)),
            "Normal" if normal_decimation else settings.decimation_mode,
            effective_hz, tuple(map(int, experiment.gradb._GRAD_ZERO_WORDS)), tx_plan,
        )

    def run(self, prepared: object, on_window: WindowCallback) -> RunOutcome:
        return self._run(prepared, on_window, None)

    def run_controlled(
        self, prepared: object, on_window: WindowCallback, control: RunControl,
        *, on_upload: Callable[[float], None] | None = None,
    ) -> RunOutcome:
        return self._run(prepared, on_window, control, on_upload=on_upload)

    def _run(
        self, prepared: object, on_window: WindowCallback, control: RunControl | None,
        *, on_upload: Callable[[float], None] | None = None,
    ) -> RunOutcome:
        if not isinstance(prepared, PreparedMarcos) or prepared.adapter is not self:
            raise TypeError("Prepare the sequence with this MaRCoS adapter first.")
        if control is not None and control.requested:
            return RunOutcome("failed", "Acquisition stopped before connecting to MaRCoS.")
        settings = self._settings
        endpoint = (settings.host, settings.port)
        if settings.transfer_mode == "tx_streaming":
            return self._run_tx_stream(prepared, on_window, control, endpoint)
        try:
            connection = socket.create_connection(endpoint, settings.socket_timeout_s)
        except OSError as error:
            return RunOutcome("failed", f"MaRCoS connection failed: {error}")
        cancelled = False
        try:
            with connection, ExitStack() as resources:
                if control is not None and control.requested:
                    return RunOutcome("failed", "Acquisition stopped before sending instructions.")
                stream = connection
                if on_upload is not None:
                    stream = resources.enter_context(_UploadTimingSocket(connection, on_upload))
                experiment = self._experiment(stream, prepared.frequency_hz, prepared.requested_dwell_s)
                if not isclose(experiment.get_rx_ts()[0] * 1e-6, prepared.raw_dwell_s, rel_tol=0, abs_tol=1e-15):
                    return RunOutcome("failed", "MaRCoS receive clock differs from offline preparation.")
                experiment._machine_code = np.frombuffer(prepared.machine_code, dtype="<u4")
                experiment._rx0_cic_factor, experiment._rx1_cic_factor = prepared.cic_factors
                experiment._seq_compiled = True
                if control is not None:
                    words = list(map(int, experiment.gradb._GRAD_ZERO_WORDS))
                    connection.settimeout(3.0)
                    try:
                        register_gradient_zeros(connection, words)
                    except (OSError, EOFError, RuntimeError, ValueError, TypeError, AssertionError) as error:
                        return RunOutcome("failed", f"Could not arm MaRCoS stop before sending instructions: {error}")
                connection.settimeout(None)
                if control is not None and not control.begin(lambda: interrupt_stream(connection)):
                    return RunOutcome("failed", "Acquisition stopped before sending instructions.")
                try:
                    outcome = self._receive(experiment, prepared, on_window)
                finally:
                    if control is not None:
                        cancelled = control.end()
        finally:
            if cancelled:
                control.stop_error = "MaRCoS did not confirm idle."
                try:
                    confirm_stop(endpoint, words)
                except (OSError, EOFError, RuntimeError, KeyError, TypeError, ValueError, AssertionError) as error:
                    control.stop_error = str(error) or type(error).__name__
                else:
                    control.stop_error = None
                    control.stop_confirmed = True
        if cancelled:
            return RunOutcome("failed", "MaRCoS stop unconfirmed." if control.stop_error else "MaRCoS stop confirmed.")
        return outcome

    def _receive(
        self, experiment: Experiment, prepared: PreparedMarcos, on_window: WindowCallback,
    ) -> RunOutcome:
        windows = self._window_assembler(prepared, on_window)
        final = None
        messages = iter(experiment.run_streamed())
        while True:
            try:
                message = next(messages)
            except StopIteration:
                break
            except (OSError, EOFError, RuntimeError, ValueError, AssertionError, KeyError) as error:
                return RunOutcome("failed", f"MaRCoS streaming failed: {error}")
            if final is not None:
                return RunOutcome("failed", "Received data after the terminal MaRCoS reply.")
            if isinstance(message, tuple):
                samples, final = message
                if any(np.size(value) for value in samples.values()):
                    return RunOutcome("failed", "Unexpected samples in the final MaRCoS reply.")
                continue
            if np.size(message.get("rx1", [])):
                return RunOutcome("failed", "Unexpected RX1 samples in an RX0 acquisition.")
            try:
                windows.add(np.asarray(message.get("rx0", [])))
            except ValueError as error:
                return RunOutcome("failed", str(error))
        if final is None:
            return RunOutcome("failed", "Missing terminal MaRCoS reply.")
        if final.get("errors"):
            return RunOutcome("failed", f"MaRCoS reported errors: {final['errors']}")
        return self._receive_outcome(windows, prepared.effective_frequency_hz)

    def _window_assembler(self, prepared: PreparedMarcos, on_window: WindowCallback) -> _WindowAssembler:
        return _WindowAssembler(
            prepared.raw_samples, len(prepared.phases_rad), self._settings.adc_mv_per_unit,
            prepared.effective_dwell_s, lambda raw, index: self._useful_samples(raw, prepared, index),
            on_window,
        )

    @staticmethod
    def _receive_outcome(windows: _WindowAssembler, effective_hz: float) -> RunOutcome:
        if not windows.complete:
            return RunOutcome("failed", f"Received {windows.index} complete MaRCoS ADC window(s) before the final reply.")
        if not isfinite(effective_hz) or effective_hz <= 0:
            return RunOutcome("failed", "MaRCoS returned an invalid effective receive frequency.")
        return RunOutcome("completed", effective_rx_frequency_hz=effective_hz)

    def _query_tx_stream(self, endpoint: tuple[str, int]):
        timeout = self._settings.socket_timeout_s
        with socket.create_connection(endpoint, timeout) as status:
            return query_tx_stream(status, timeout=min(timeout, 2.0), prefer_ring=True)

    def _run_tx_stream(
        self, prepared: PreparedMarcos, on_window: WindowCallback, control: RunControl | None,
        endpoint: tuple[str, int],
    ) -> RunOutcome:
        cancel = Event()
        if control is not None and not control.begin(cancel.set):
            return RunOutcome("failed", "Acquisition stopped before connecting to MaRCoS.")
        windows = self._window_assembler(prepared, on_window)

        def receive(_index, samples):
            if samples.get("rx1_i") or samples.get("rx1_q"):
                raise ValueError("Unexpected RX1 samples in an RX0 acquisition.")
            # Preserve the signed 32-bit wire representation accepted by MaRCoS.
            i = np.asarray(samples.get("rx0_i", ()), dtype=np.int64).astype(np.int32)
            q = np.asarray(samples.get("rx0_q", ()), dtype=np.int64).astype(np.int32)
            windows.add((i + 1j * q) * (prepared.cic_factors[0] / (1 << 24)))

        try:
            caps = self._query_tx_stream(endpoint)
            if not caps.idle:
                detail = "MaRCoS TX streaming reported a busy FPGA."
                if control is not None:
                    control.stop_error = detail
                return RunOutcome("failed", detail)
            if prepared.park_words != caps.park_words:
                return RunOutcome("failed", "The MaRCoS gradient park profile differs from the TXS2 endpoint.")
            startup, tail, capacity = prepare_startup(
                prepared.machine_code, prepared.tx_plan, caps, self._settings.fpga_clock_mhz * 1e6, cancel,
            )
            intervals = (0.0, *prepared.timing.adc_end_s, prepared.timing.duration_s)
            receive_timeout = max(30.0, max(end - start for start, end in pairwise(intervals)) + 10.0)
            with socket.create_connection(endpoint, self._settings.socket_timeout_s) as connection:
                result = run_tx_stream(
                    connection, startup, tail=tail, capacity_words=capacity, capabilities=caps,
                    park_words=prepared.park_words, expected_pairs=(prepared.raw_samples * len(prepared.phases_rad), 0),
                    on_rx=receive, cancel=cancel, receive_timeout=receive_timeout,
                )
        except TxStreamCancelled:
            return RunOutcome("failed", "Acquisition stopped before Start.")
        except TxStreamIncomplete as error:
            detail = f"MaRCoS TX streaming run {error.run_id} has an unconfirmed outcome: {error}"
            return self._failed_tx_stream(endpoint, control, detail)
        except (OSError, EOFError, TxStreamError, ValueError, MarGradWarning, MarRemovedInstructionWarning) as error:
            return RunOutcome("failed", f"MaRCoS TX streaming failed before Start: {error}")
        finally:
            if control is not None:
                control.end()

        if not result.completed:
            messages = (*result.status.get("errors", ()), *result.client_errors)
            if cancel.is_set():
                messages += tuple(result.status.get("warnings", ()))
            # The server may also report instructions left uncopied after an early stop.
            cancelled_by_user = (
                cancel.is_set()
                and not result.client_errors and not result.status.get("warnings")
                and messages[:1] == ("TX streaming Cancel received",)
                and (len(messages) == 1 or (
                    len(messages) == 2 and re.fullmatch(r"didn't copy [0-9]+ bytes before FSM halted", messages[1])
                ))
            )
            reason = "; ".join(messages) or "The terminal reply reported failure."
            detail = f"MaRCoS TX streaming run {result.ready.run_id} failed: {reason}"
            return self._failed_tx_stream(endpoint, control, detail, cancelled_by_user=cancelled_by_user)
        return self._receive_outcome(windows, prepared.effective_frequency_hz)

    def _failed_tx_stream(self, endpoint, control, detail: str, *, cancelled_by_user: bool = False) -> RunOutcome:
        try:
            idle = self._query_tx_stream(endpoint).idle
        except (OSError, EOFError, TxStreamError):
            idle = False
        if not idle:
            detail += " MaRCoS did not confirm idle; check the board before running again."
            if control is not None:
                control.stop_error = detail
        elif control is not None and control.requested:
            control.stop_confirmed = True
            if cancelled_by_user:
                detail = STOPPED_BY_USER
        return RunOutcome("failed", detail)

    def _useful_samples(self, raw: NDArray, prepared: PreparedMarcos, index: int) -> NDArray:
        settings = self._settings
        useful = decimate(
            raw, 1, settings.oversampling, settings.margin_points,
            prepared.decimation_mode, settings.fir_factor,
        )
        if useful.size != prepared.useful_samples:
            raise RuntimeError("MaRCoS decimation returned the wrong window length.")
        return useful * np.exp(1j * settings.adc_phase_sign * prepared.phases_rad[index])
