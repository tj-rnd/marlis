"""Offline MaRLIS coverage for the MaRCoS TX streaming adapter."""

from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
from marcos_client.tx_stream import (
    TxStreamCancelled,
    TxStreamCapabilities,
    TxStreamIncomplete,
    TxStreamReady,
    TxStreamRejected,
    TxStreamResult,
)

from control_system.marcos import adapter as marcos
from control_system.marcos.receiver import decimate
from control_system.marcos.settings import load_settings
from control_system.marcos.tx_streaming import prepare_startup
from control_system.run_control import RunControl
from sequences.noise.noise import build_noise


EXAMPLES = Path(__file__).resolve().parents[1] / "config" / "examples"
PARK_WORDS = (0x00088000, 0x00098000, 0x000A8000, 0x000B8000)


class TxStreamingTests(TestCase):
    def setUp(self):
        hardware, self.system, self.scanner = load_settings(
            EXAMPLES / "control_system_marcos.toml", scanner_path=EXAMPLES / "scanner.toml",
        )
        self.assertEqual(hardware.transfer_mode, "whole")
        self.whole_settings = replace(hardware, host="127.0.0.1")
        self.stream_settings = replace(self.whole_settings, transfer_mode="tx_streaming")
        self.controller = marcos.MarcosAdapter((self.stream_settings, self.system, self.scanner))
        self.sequence = build_noise(
            system=self.system, n_readout=16, n_scans=2, dwell=49.5e-6, freq_offset=123.25,
        )
        self.status_socket = MagicMock(name="status connection")
        self.run_socket = MagicMock(name="run connection")
        self.recheck_socket = MagicMock(name="recovery status connection")
        for connection in (self.status_socket, self.run_socket, self.recheck_socket):
            connection.__enter__.return_value = connection
        self.connect = self.enterContext(patch.object(
            marcos.socket, "create_connection", side_effect=[
                self.status_socket, self.run_socket, self.recheck_socket,
            ],
        ))
        self.query = self.enterContext(patch.object(marcos, "query_tx_stream", autospec=True))
        self.query.return_value = TxStreamCapabilities(
            max_words=16_777_216, max_frame_words=16_384, min_start_ticks=6_250_000,
            park_words=PARK_WORDS, idle=True,
        )
        self.run_stream = self.enterContext(patch.object(marcos, "run_tx_stream", autospec=True))

    def test_receives_legacy_equivalent_windows_on_dedicated_connection(self):
        prepared = self.controller.prepare(self.sequence)
        legacy = marcos.MarcosAdapter((self.whole_settings, self.system, self.scanner))
        legacy_prepared = legacy.prepare(self.sequence)
        self.connect.assert_not_called()
        self.query.assert_not_called()

        raw_count = prepared.raw_samples
        raw_i = np.resize([0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x1234, -1234], 2 * raw_count)
        raw_q = np.resize([0x7FFFFFFF, 0xFFFFFFFF, 0x80000000, -9876, 0x4321], 2 * raw_count)
        windows = []

        def exchange(connection, startup, *, on_rx, expected_pairs, **kwargs):
            self.assertIs(connection, self.run_socket)
            self.status_socket.__exit__.assert_called_once()
            self.assertEqual(expected_pairs, (2 * raw_count, 0))
            self.assertEqual(tuple(kwargs["park_words"]), PARK_WORDS)
            self.assertEqual(startup, legacy_prepared.machine_code)
            self.assertIsNone(kwargs.get("tail"))
            for index, (first, last) in enumerate((
                (0, raw_count - 3), (raw_count - 3, raw_count + 4), (raw_count + 4, 2 * raw_count),
            )):
                on_rx(index, {"rx0_i": raw_i[first:last].tolist(), "rx0_q": raw_q[first:last].tolist()})
                self.assertEqual(len(windows), index)
            return self._reply(startup, chunks=3, pairs=expected_pairs)

        self.run_stream.side_effect = exchange
        result = self.controller.run(prepared, windows.append)
        self.assertEqual(result.status, "completed", result.detail)
        self.assertEqual(self.connect.call_count, 2)
        self.assertIs(self.query.call_args.args[0], self.status_socket)
        self.run_stream.assert_called_once()

        clock_hz = self.whole_settings.fpga_clock_mhz * 1e6
        expected_hz = round(prepared.frequency_hz * (2**31 / clock_hz)) * clock_hz / 2**31
        self.assertNotEqual(expected_hz, prepared.frequency_hz)
        self.assertAlmostEqual(result.effective_rx_frequency_hz, expected_hz, places=8)
        self.assertEqual([window.index for window in windows], [0, 1])

        normalized = (raw_i.astype(np.int32) + 1j * raw_q.astype(np.int32)) * (
            legacy_prepared.cic_factors[0] / (1 << 24)
        )
        for index, window in enumerate(windows):
            expected = decimate(
                self.whole_settings.adc_mv_per_unit
                * np.conjugate(normalized[index * raw_count:(index + 1) * raw_count]),
                1, self.whole_settings.oversampling, self.whole_settings.margin_points,
                legacy_prepared.decimation_mode, self.whole_settings.fir_factor,
            )
            expected *= np.exp(
                1j * self.whole_settings.adc_phase_sign * legacy_prepared.phases_rad[index]
            )
            np.testing.assert_allclose(window.samples, expected, rtol=1e-13, atol=1e-12)
            self.assertEqual(window.dwell_s, legacy_prepared.effective_dwell_s)

    def test_whole_remains_default_and_uses_legacy_receive(self):
        controller = marcos.MarcosAdapter((self.whole_settings, self.system, self.scanner))
        prepared = controller.prepare(self.sequence)
        self.connect.assert_not_called()
        packet = {"rx0": np.ones(2 * prepared.raw_samples, dtype=np.complex128)}
        with patch.object(marcos.Experiment, "run_streamed", autospec=True,
                          return_value=iter((packet, ({}, {})))) as receive:
            windows = []
            result = controller.run(prepared, windows.append)
        self.assertEqual(result.status, "completed", result.detail)
        self.assertEqual(len(windows), 2)
        receive.assert_called_once()
        self.query.assert_not_called()
        self.run_stream.assert_not_called()
        self.connect.assert_called_once()

    def test_explicit_mode_rejects_missing_capability_without_running_legacy(self):
        prepared = self.controller.prepare(self.sequence)
        self.query.side_effect = TxStreamRejected("MaRCoS does not advertise TX streaming.")
        windows = []
        result = self.controller.run(prepared, windows.append)
        self.assertEqual(result.status, "failed")
        self.assertIn("does not advertise", result.detail)
        self.assertEqual(windows, [])
        self.run_stream.assert_not_called()
        self.connect.assert_called_once()

    def test_incomplete_preserves_only_complete_windows_without_retrying(self):
        prepared = self.controller.prepare(self.sequence)
        control = RunControl()
        run_id = "1234567890abcdef1234567890abcdef"
        known = self.query.return_value
        self.query.side_effect = [known, replace(known, idle=False)]

        def exchange(_connection, _startup, *, on_rx, **_kwargs):
            pairs = prepared.raw_samples + 5
            on_rx(0, {"rx0_i": [31] * pairs, "rx0_q": [-11] * pairs})
            raise TxStreamIncomplete("The outcome is unconfirmed after Start.", run_id, (pairs, 0))

        self.run_stream.side_effect = exchange
        windows = []
        result = self.controller.run_controlled(prepared, windows.append, control)
        self.assertEqual(result.status, "failed")
        self.assertIn(run_id, result.detail)
        self.assertEqual([window.index for window in windows], [0])
        self.assertFalse(control.stop_confirmed)
        self.assertIsNotNone(control.stop_error)
        self.run_stream.assert_called_once()
        self.assertEqual(self.connect.call_count, 3)
        self.assertIs(self.query.call_args.args[0], self.recheck_socket)

    def test_cancel_before_start_is_forwarded_to_the_client(self):
        prepared = self.controller.prepare(self.sequence)
        control = RunControl()

        def exchange(_connection, _startup, *, cancel, **_kwargs):
            self.assertFalse(cancel.is_set())
            control.request()
            self.assertTrue(cancel.is_set())
            raise TxStreamCancelled("Canceled before Start.")

        self.run_stream.side_effect = exchange
        windows = []
        result = self.controller.run_controlled(prepared, windows.append, control)
        self.assertEqual(result.status, "failed")
        self.assertEqual(windows, [])
        self.assertTrue(control.requested)
        self.run_stream.assert_called_once()

    def test_startup_keeps_the_rest_of_the_compiler_lazy(self):
        chunks = (
            bytes.fromhex("01000000 02000000"),
            bytes.fromhex("03000000 04000000"),
            bytes.fromhex("05000000 00000001"),
        )
        consumed = []

        def produce():
            for chunk in chunks:
                consumed.append(chunk)
                yield chunk

        plan = SimpleNamespace(
            piece_count=3, piece_word_limits=(2, 2, 2),
            piece_end_ticks=(250_000_000, 500_000_000, 750_000_000),
            maximum_words=6, iter_bytes=produce,
        )
        prefix, tail, capacity = prepare_startup(None, plan, self.query.return_value, 125e6, Event())

        self.assertEqual(prefix, chunks[0])
        self.assertEqual(consumed, [chunks[0]])
        self.assertEqual(capacity, plan.maximum_words)
        self.assertEqual(tuple(tail), chunks[1:])
        self.assertEqual(consumed, list(chunks))

    def _reply(self, startup, *, chunks, pairs):
        return TxStreamResult(
            ready=TxStreamReady("0" * 32, len(startup) // 4, 6_250_000),
            rx_chunks=chunks, verified_pairs=pairs,
            replies={"run_seq": 0, "set_gpa_zero_words": 0}, status={}, client_errors=(),
        )
