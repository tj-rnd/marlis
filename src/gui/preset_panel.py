"""Browse named presets and validate their inputs against the current catalog."""

from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from math import isfinite
from pathlib import Path, PureWindowsPath

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from .external_dialogs import existing_pulseq_file
from .presets import Preset, load_presets
from .workflows import Values, Workflow


@dataclass(frozen=True)
class PreparedPreset:
    preset: Preset
    workflow: Workflow | None
    parameter_text: dict[str, str]
    values: Values | None
    estimate_s: float | None
    error: str


def _preset_path(text: str, project_directory: Path, label: str) -> Path:
    # Interpret either separator consistently on Windows and POSIX.
    relative = PureWindowsPath(text)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"{label} must use a path relative to the project directory.")
    root = project_directory.resolve()
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} must point inside the project directory.")
    return path


def restore_rabiflops_time_ratio(workflow: Workflow, parameter_text: dict[str, str]) -> None:
    """Restore the fixed ratio used by early Spin Echo duration sweeps."""
    if workflow.preset_id == "spin_echo_rabiflops_time":
        parameter_text.setdefault("refocusing_ratio", "2")


def restore_raw_echo_duration(workflow: Workflow, parameter_text: dict[str, str]) -> None:
    """Restore the shared RF duration saved before Raw pulses had separate widths."""
    if workflow.preset_id == "spin_echo_raw" and "rf_duration" in parameter_text:
        parameter_text.setdefault("rf_ref_duration_s", parameter_text["rf_duration"])


def restore_raw_larmor(workflow: Workflow, parameter_text: dict[str, str],
                       reference_hz: Callable[[], float | None] | None = None) -> None:
    """Recover an absolute raw carrier from a saved offset and its scanner reference."""
    if workflow.preset_id not in ("fid_raw", "spin_echo_raw") or "freq_offset" not in parameter_text:
        return
    if "larmor_hz" not in parameter_text:
        if reference_hz is None:
            return
        try:
            target_hz = reference_hz() + float(parameter_text["freq_offset"])
        except (OSError, ValueError, TypeError, OverflowError):
            return
        if not isfinite(target_hz) or target_hz <= 0:
            return
        parameter_text["larmor_hz"] = format(target_hz / 1e6, ".15g")
    del parameter_text["freq_offset"]


def prepare_preset(preset: Preset, workflows: dict[str, Workflow], project_directory: Path, *,
                   reference_hz: Callable[[], float | None] | None = None) -> PreparedPreset:
    """Validate saved values and fill newly added inputs when their value is known."""
    workflow = workflows.get(preset.workflow_id)
    if workflow is None:
        return PreparedPreset(preset, None, {}, None, None, f"Sequence unavailable: {preset.workflow_id}.")

    params = {parameter.key: parameter for parameter in workflow.parameters}
    recorded = preset.parameters.copy()
    restore_raw_larmor(workflow, recorded, reference_hz)
    parameter_text = {key: value for key, value in recorded.items() if key in params}
    for key in ("start_from_zero", "double_refocus_duration"):
        if key in params:
            parameter_text.setdefault(key, params[key].initial_text())
    restore_rabiflops_time_ratio(workflow, parameter_text)
    restore_raw_echo_duration(workflow, parameter_text)
    missing = [parameter.label for key, parameter in params.items() if key not in parameter_text]
    obsolete = sorted(recorded.keys() - params.keys())
    errors = []
    if missing:
        errors.append(f"Missing parameters: {', '.join(missing)}.")
    if obsolete:
        errors.append(f"Obsolete parameters: {', '.join(obsolete)}.")

    values: Values = {}
    for key, text in parameter_text.items():
        parameter = params[key]
        try:
            value = parameter.parse(text)
            if parameter.kind in ("seq_file", "directory"):
                path = _preset_path(str(value), project_directory, parameter.label)
                parameter_text[key] = str(path)
                if parameter.kind == "seq_file":
                    path = existing_pulseq_file(path)
                elif not path.is_dir():
                    raise ValueError(f"Choose an accessible Pulseq folder. {path}")
                value = str(path)
            values[key] = value
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(str(error))

    estimate_s = None
    if not errors and workflow.estimate_s is not None:
        try:
            estimate = workflow.estimate_s(values)
            if not isfinite(estimate) or estimate <= 0:
                raise ValueError("Scan time must be positive and finite.")
            estimate_s = estimate
        except (ArithmeticError, KeyError, MemoryError, TypeError, ValueError) as error:
            detail = str(error)
            errors.append(f"Cannot estimate scan time: {detail}" if detail else "Cannot estimate scan time.")

    return PreparedPreset(preset, workflow, parameter_text, None if errors else values, estimate_s, " ".join(errors))


class SavedPresets(QWidget):
    selection_changed = Signal()
    copy_requested = Signal()
    delete_requested = Signal()

    def __init__(self, directory: Path, project_directory: Path, workflows: dict[str, Workflow],
                 format_duration: Callable[[float], str], parent=None, *,
                 reference_hz: Callable[[], float | None] | None = None):
        super().__init__(parent)
        self._directory = directory
        self._project_directory = project_directory
        self._workflows = workflows
        self._format_duration = format_duration
        self._reference_hz = reference_hz
        self._entries: list[PreparedPreset] = []
        self._load_errors: list[str] = []

        self.items = QTreeWidget()
        self.items.setAccessibleName("Saved presets")
        self.items.setHeaderLabels(["Preset", "Est. time"])
        self.items.setRootIsDecorated(False)
        self.items.setUniformRowHeights(True)
        header = self.items.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        self.status = QLabel("No saved presets.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.copy_button = QPushButton("Copy to Custom")
        self.copy_button.setEnabled(False)
        self.delete_button = QPushButton("Delete…")
        self.delete_button.setAccessibleName("Delete preset")
        self.delete_button.setEnabled(False)
        self.import_button = QPushButton("Import from MRD…")
        actions = QHBoxLayout()
        actions.addWidget(self.copy_button)
        actions.addStretch()
        actions.addWidget(self.delete_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.items, 1)
        layout.addWidget(self.status)
        layout.addLayout(actions)

        self.items.currentItemChanged.connect(self._update_selection)
        self.copy_button.clicked.connect(self.copy_requested)
        self.delete_button.clicked.connect(self.delete_requested)

    @property
    def selected(self) -> PreparedPreset | None:
        item = self.items.currentItem()
        if item is None:
            return None
        return self._entries[item.data(0, Qt.ItemDataRole.UserRole)]

    def reload(self, workflow_id: str, *, preferred_name: str | None = None):
        previous = self.selected
        wanted = preferred_name or (previous.preset.name if previous is not None else None)
        presets, self._load_errors = load_presets(self._directory)
        workflow_ids = {key for key, workflow in self._workflows.items() if workflow.preset_id == workflow_id}
        workflow_ids.add(workflow_id)
        prepared = [
            prepare_preset(preset, self._workflows, self._project_directory, reference_hz=self._reference_hz)
            for preset in presets if preset.workflow_id in workflow_ids
        ]

        with QSignalBlocker(self.items):
            self.items.clear()
            self._entries = prepared
            selected = None
            for index, entry in enumerate(prepared):
                name = entry.preset.name
                try:
                    duration = self._format_duration(entry.estimate_s) if entry.estimate_s is not None else "—"
                except OverflowError:
                    duration = "—"
                item = QTreeWidgetItem([name, duration])
                item.setData(0, Qt.ItemDataRole.UserRole, index)
                tooltip = escape(name)
                if entry.error:
                    tooltip += f"<br>{escape(entry.error)}"
                item.setToolTip(0, f"<qt>{tooltip}</qt>")
                self.items.addTopLevelItem(item)
                if wanted is not None and name.casefold() == wanted.casefold():
                    selected = item
            if self.items.topLevelItemCount():
                self.items.setCurrentItem(selected if selected is not None else self.items.topLevelItem(0))
        self._update_selection()

    def _update_selection(self):
        selected = self.selected
        self.copy_button.setEnabled(selected is not None and selected.workflow is not None)
        self.delete_button.setEnabled(selected is not None)
        messages = []
        if not self._entries:
            messages.append("No saved presets.")
        if selected is not None and selected.error:
            messages.append(selected.error)
        if self._load_errors:
            messages.append("Some presets could not be loaded.")
        self.status.setText(" ".join(messages))
        self.status.setVisible(bool(messages))
        self.status.setToolTip(f"<qt>{'<br>'.join(map(escape, self._load_errors))}</qt>" if self._load_errors else "")
        self.selection_changed.emit()
