"""Describe one offline waveform selection independently of Qt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from pypulseq import Sequence


SelectionItems = tuple[str, ...] | int


@dataclass(frozen=True)
class PreviewSelection:
    label: str
    items: SelectionItems | Callable[[tuple[int, ...]], SelectionItems]


@dataclass(frozen=True)
class SequencePreviewPlan:
    selections: tuple[PreviewSelection, ...]
    build: Callable[[tuple[int, ...]], Sequence]
    range_label: str = "Full TR"
    preserve_boundary: bool = False
    build_full: Callable[[], Sequence] | None = None


class TrPreviewPlan(Protocol):
    @property
    def image_count(self) -> int: ...

    @property
    def dummy_count(self) -> int: ...

    def build_tr(self, index: int, *, dummy: bool = False) -> Sequence: ...


def tr_preview_selections(plan: TrPreviewPlan) -> tuple[PreviewSelection, ...]:
    kinds = ("Image TR", "Dummy TR") if plan.dummy_count else ("Image TR",)
    return (
        PreviewSelection("TR type", kinds),
        PreviewSelection("TR number", lambda selected: plan.dummy_count if selected[0] else plan.image_count),
    )


def cartesian_preview(
    plan: TrPreviewPlan, *, build_full: Callable[[], Sequence] | None = None,
) -> SequencePreviewPlan:
    return SequencePreviewPlan(
        tr_preview_selections(plan),
        lambda selected: plan.build_tr(selected[1], dummy=bool(selected[0])),
        build_full=build_full,
    )
