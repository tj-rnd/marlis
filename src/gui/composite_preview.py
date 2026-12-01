"""Preview one DWI repetition or a bounded span of an external program."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from sequences.dwi.adc import ADC_DEFAULT_PHASE2, DEFAULT_AMPLITUDES_MTM, adc_series_amplitudes
from sequences.dwi.dwi import plan_dwi_trs
from sequences.dwi.rapid import DIRECTIONS, direction_label, rapid_series_schedule
from sequences.external.pulseq_file import load_external_preview, pulseq_files_in_folder, pulseq_segment

from .cartesian_workflows import cartesian_parameters
from .external_dialogs import existing_pulseq_file
from .preview_plan import PreviewSelection, SequencePreviewPlan

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pypulseq import Opts
    from scanner.system_settings import ScannerSettings
    from sequences.dwi.dwi import DwiTrPlan

    from .workflows import Values


_SPAN_LENGTHS = (32, 8, 1)


def _dwi_series_preview(labels: tuple[str, ...], plan_volume: Callable[[int], DwiTrPlan]) -> SequencePreviewPlan:
    selected_plan = lru_cache(maxsize=1)(plan_volume)

    def kinds(prefix):
        return ("Image TR", "Dummy TR") if selected_plan(prefix[0]).dummy_count else ("Image TR",)

    def count(prefix):
        volume, kind = prefix
        plan = selected_plan(volume)
        return plan.dummy_count if kind else plan.image_count

    def build(selection):
        volume, kind, tr = selection
        return selected_plan(volume).build_tr(tr, dummy=bool(kind))

    return SequencePreviewPlan(
        (PreviewSelection("Acquisition", labels), PreviewSelection("TR type", kinds), PreviewSelection("TR number", count)),
        build,
    )


def preview_adc_map(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    parameters = cartesian_parameters({"n_ph2": ADC_DEFAULT_PHASE2, **values})
    amplitudes = adc_series_amplitudes(parameters.pop("amplitudes_mtm", DEFAULT_AMPLITUDES_MTM))

    def plan_volume(index):
        return plan_dwi_trs(system=system, diff_grad_amplitude=amplitudes[index], **parameters)

    return _dwi_series_preview(tuple(f"{amplitude:g} mT/m" for amplitude in amplitudes), plan_volume)


def preview_rapid(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    parameters, schedule = rapid_series_schedule(**cartesian_parameters(values))

    def plan_volume(index):
        direction, amplitude = schedule[index]
        return plan_dwi_trs(
            system=system, diff_grad_amplitude=amplitude,
            diff_direction=DIRECTIONS[max(0, direction - 1)], **parameters,
        )

    labels = (
        "Reference · Start",
        *(f"{direction_label(direction)} · {amplitude:g} mT/m" for direction, amplitude in schedule[1:-1]),
        "Reference · End",
    )
    return _dwi_series_preview(labels, plan_volume)


def preview_external_file(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    return _file_preview(system, (existing_pulseq_file(values["seq_file"]),))


def preview_external_folder(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    return _file_preview(system, pulseq_files_in_folder(values["seq_folder"]))


def _file_preview(system: Opts, paths: tuple[Path, ...]) -> SequencePreviewPlan:
    @lru_cache(maxsize=1)
    def selected_program(index):
        sequence = load_external_preview(paths[index], system=system)
        return sequence, tuple(sequence.block_events)

    def count(prefix):
        return len(selected_program(prefix[0])[1])

    def build(selection):
        file, start, span = selection
        sequence, block_ids = selected_program(file)
        return pulseq_segment(sequence, block_ids[start:start + _SPAN_LENGTHS[span]])

    return SequencePreviewPlan(
        (
            PreviewSelection("Pulseq file", tuple(path.name for path in paths)),
            PreviewSelection("First block", count),
            PreviewSelection("Span", ("Up to 32 blocks", "Up to 8 blocks", "1 block")),
        ),
        build,
        range_label="Full segment",
        preserve_boundary=True,
    )
