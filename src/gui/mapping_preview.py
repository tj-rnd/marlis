"""Adapt SPDS and SPGR pulse plans to the common waveform viewer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sequences.spds.spds import plan_spds_trs
from sequences.spgr.spgr import build_spgr, plan_spgr_trs

from .preview_plan import PreviewSelection, SequencePreviewPlan

if TYPE_CHECKING:
    from pypulseq import Opts

    from scanner.system_settings import ScannerSettings

    from .workflows import Values


def preview_spds(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    parameters = dict(values)
    parameters.pop("threshold_fraction", None)
    plan = plan_spds_trs(system=system, **parameters)
    delays = tuple(f"{name} · {delay * 1e6:.6g} µs" for name, delay in zip("AB", plan.delays_s, strict=True))
    kinds = ("Imaging point", "Dummy TR") if plan.n_dummies else ("Imaging point",)
    return SequencePreviewPlan(
        (
            PreviewSelection("Delay", delays),
            PreviewSelection("TR type", kinds),
            PreviewSelection("Index", lambda selected: plan.n_dummies if selected[1] else plan.point_count),
        ),
        lambda selected: plan.build_tr(selected[0], selected[2], dummy=bool(selected[1])),
    )


def preview_spgr(system: Opts, values: Values, scanner: ScannerSettings | None = None) -> SequencePreviewPlan:
    parameters = dict(values)
    parameters.pop("discard_repetitions", None)
    parameters.pop("snr_threshold", None)
    plan = plan_spgr_trs(system=system, **parameters)
    axes = tuple(axis.upper() for axis in plan.projection_axes)
    labels = ("Short TR", "Long TR (two echoes)", "Dummy TR")
    kinds = ("short", "long", "dummy")
    return SequencePreviewPlan(
        (
            PreviewSelection("TR type", labels if plan.n_dummies else labels[:2]),
            PreviewSelection("Axis", lambda selected: ("—",) if selected[0] == 2 else axes),
        ),
        lambda selected: plan.build_tr(kinds[selected[0]], selected[1]),
        build_full=lambda: build_spgr(system=system, **parameters),
    )
