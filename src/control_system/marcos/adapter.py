"""Prepare and run supported Pulseq programs with marcos-client 1.1.0."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from math import isclose, isfinite
import socket
from time import monotonic
import warnings

from marcos_client import server_comms
from marcos_client.experiment import Experiment
from marcos_client.marcos_config import MarcosConfig
from marcos_client.marmachine import MarGradWarning, MarRemovedInstructionWarning
import msgpack
import numpy as np
from numpy.typing import NDArray
from pypulseq import Opts, Sequence

from control_system.interface import AdcWindow, RunOutcome, WindowCallback
from control_system.marcos.preparation import pulseq_events, make_waveforms
from control_system.marcos.receiver import decimate
from control_system.marcos.settings import MarcosSettings
from control_system.marcos.stop import confirm_stop, interrupt_stream, register_gradient_zeros
from control_system.run_control import RunControl, SequenceTiming
from scanner.system_settings import ScannerSettings
from sequences.external.pulseq_file import ExternalPulseqSequence


REQUEST_LIMIT_BYTES = 160 * 1024**2


class OfflineConnection:
    def sendall(self, *_):
        raise RuntimeError("Network I/O is disabled during preparation.")

    recv = sendall


class _UploadTimingSocket(socket.socket):
    """Time the program write while the original socket owns the connection."""

    def __init__(self, connection: socket.socket, report: Callable[[float], None]):
        # marcos-client 1.1.0 requires a socket instance for streaming.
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
    machine_code: bytes
    cic_factors: tuple[float, float]
    request_bytes: int
    requested_dwell_s: float
    raw_dwell_s: float
    effective_dwell_s: float
    useful_samples: int
    raw_samples: int
    phases_rad: tuple[float, ...]
    frequency_hz: float
    timing: SequenceTiming
    decimation_mode: str


class MarcosAdapter:
    def __init__(self, settings: tuple[MarcosSettings, Opts, ScannerSettings]):
        if version("marcos-client") != "1.1.0":
            raise ValueError("The MaRCoS adapter requires marcos-client==1.1.0.")
        self._settings, self._system, self._scanner = settings
        self._config = MarcosConfig(
            ip_address=self._settings.host,
            port=self._settings.port,
            grad_board=self._settings.gradient_board,
            fpga_clk_freq_MHz=self._settings.fpga_clock_mhz,
            gpa_fhdo_current_per_volt=self._settings.gpa_current_per_volt,
        )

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
        with warnings.catch_warnings():
            warnings.simplefilter("error", MarGradWarning)
            warnings.simplefilter("error", MarRemovedInstructionWarning)
            experiment.add_flodict(waveforms)
            experiment.compile()
        # The 1.1.0 public API has no compiled-program export/import operation.
        machine_code = experiment._machine_code.tobytes()
        packet = server_comms.construct_packet(
            {"run_seq": machine_code}, params={"stream_response": True},
        )
        request_bytes = len(msgpack.packb(packet))
        if request_bytes > REQUEST_LIMIT_BYTES:
            raise ValueError(f"MaRCoS request is {request_bytes} bytes, above the 160 MiB QA cap.")
        normal_decimation = not events.rf_windows_us or name in (
            "spin_echo_1d", "spds", "rare_echo_train", "dwi_echo_train", "spgr",
        )
        return PreparedMarcos(
            self, machine_code, (float(experiment._rx0_cic_factor), float(experiment._rx1_cic_factor)),
            request_bytes, dwell_s, raw_dwell_us * 1e-6, effective_dwell_s,
            count, (count + 2 * settings.margin_points) * settings.oversampling,
            events.adc_phase_rad, frequency_hz,
            SequenceTiming(events.duration_us * 1e-6,
                           tuple(start * 1e-6 + count * dwell_s for start in events.adc_starts_us)),
            "Normal" if normal_decimation else settings.decimation_mode,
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
                experiment._machine_code = np.frombuffer(prepared.machine_code, dtype=np.uint32)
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
        settings = self._settings
        raw = np.empty(prepared.raw_samples, dtype=np.complex128)
        index = filled = 0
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
            chunk = np.asarray(message.get("rx0", []))
            remaining = (len(prepared.phases_rad) - index) * raw.size - filled
            if chunk.size > remaining:
                return RunOutcome("failed", "MaRCoS returned more RX0 samples than expected.")
            cursor = 0
            while cursor < chunk.size:
                count = min(raw.size - filled, chunk.size - cursor)
                raw[filled:filled + count] = settings.adc_mv_per_unit * np.conjugate(chunk[cursor:cursor + count])
                cursor += count
                filled += count
                if filled == raw.size:
                    useful = self._useful_samples(raw, prepared, index)
                    on_window(AdcWindow(index, useful, prepared.effective_dwell_s))
                    index += 1
                    filled = 0
        if final is None:
            return RunOutcome("failed", "Missing terminal MaRCoS reply.")
        if final.get("errors"):
            return RunOutcome("failed", f"MaRCoS reported errors: {final['errors']}")
        if index != len(prepared.phases_rad) or filled:
            return RunOutcome("failed", f"Received {index} complete MaRCoS ADC window(s) before the final reply.")
        # marcos-client 1.1.0 records the DDS-quantized carrier in MHz.
        effective_hz = float(experiment._lo_freqs[0] * 1e6)
        if not isfinite(effective_hz) or effective_hz <= 0:
            return RunOutcome("failed", "MaRCoS returned an invalid effective receive frequency.")
        return RunOutcome("completed", effective_rx_frequency_hz=effective_hz)

    def _useful_samples(self, raw: NDArray, prepared: PreparedMarcos, index: int) -> NDArray:
        settings = self._settings
        useful = decimate(
            raw, 1, settings.oversampling, settings.margin_points,
            prepared.decimation_mode, settings.fir_factor,
        )
        if useful.size != prepared.useful_samples:
            raise RuntimeError("MaRCoS decimation returned the wrong window length.")
        return useful * np.exp(1j * settings.adc_phase_sign * prepared.phases_rad[index])
