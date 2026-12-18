"""Qt window and worker for the common acquisition screen."""

from collections import deque
from dataclasses import dataclass, replace
from hashlib import file_digest
from html import escape
from math import isfinite
from os import pathsep
from pathlib import Path
from struct import error as StructError
from time import monotonic
from weakref import ref

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QSignalBlocker, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedLayout,
    QStyleFactory, QTabWidget, QVBoxLayout, QWidget,
)

from control_system.registry import create_controller
from control_system.run_control import STOPPED_BY_USER, RunControl
from mrd_io import read_mrd_header
from mrd_io.session import WorkflowInputs, record_mrd_session, scanner_profile, workflow_inputs as read_workflow_inputs
from run_settings import RunSettings, repository_path_text, resolve_repository_path
from scanner.system_settings import DEFAULT_SCANNER_PROFILE, ScannerSettings, load_scanner_settings
from snraware import MIN_READOUT_SAMPLES
from snraware.desktop_worker import AdcSnrawareStream, SnrawareWorker, T1SnrawareStream
from snraware.resources import DEFAULT_RESOURCE_LABEL, available_snraware_resources

from .catalog import EXTERNAL_FILE, EXTERNAL_FOLDER, PRESET_WORKFLOWS, SAVED_PRESET_WORKFLOWS, WORKFLOWS
from .error_details import ErrorStatusLabel, error_summary, show_error_details
from .external_dialogs import PulseqFolderReview, choose_pulseq_path, existing_pulseq_file
from .history import AcquisitionHistory, serialize_calibration
from .mrd_notices import mrd_notice
from .preset_legacy import external_pulseq_identity, recover_legacy_inputs
from .preset_panel import (
    SavedPresets, prepare_preset, restore_rabiflops_time_ratio, restore_raw_echo_duration, restore_raw_larmor,
)
from .presets import PRESETS_DIRECTORY, Preset, delete_preset, save_preset
from .profile_view import edit_scanner_parameters, format_calibration_review, show_scanner_parameters
from .profile_writeback import save_calibration
from .raw_starting_values import review_raw_starting_values
from .red_pitaya import BoardStatus, board_status, initialization_command, status_command
from .result_navigation import ResultNavigation
from .result_plots import ResultPlots
from .run_control import AcquisitionTiming, RunController, RunTiming, TimingUpdate
from .run_queue import InterruptedRun, QueuedRun, QueuePanel
from .style import apply_window_style
from .workflows import Execution, Progress, ResultView, RunResult, VolumeView, Workflow


_DATA_FOLDER_PREFERENCE = "output/data-folder"
_SNRAWARE_RESOURCE_PREFERENCE = "compute/snraware-tool"
_PROJECT_DIRECTORY = PRESETS_DIRECTORY.parent
_DEFAULT_DATA_DIRECTORY = _PROJECT_DIRECTORY / "data"
_IMAGE_PLAN_STATUS = {"spds": "Preparing SPDS plan…", "t1_map": "Preparing T₁ plan…"}
_LiveSnrawareStream = AdcSnrawareStream | T1SnrawareStream


@dataclass(frozen=True)
class CompletedRun:
    result: RunResult
    profile: Path
    snapshot: bytes
    scanner: ScannerSettings


def _format_run_time(seconds: float, *, compact: bool = False) -> str:
    minutes, tenths = divmod(round(seconds * 10), 600)
    if minutes:
        seconds_text = f"{tenths / 10:04.1f}"
        return f"{minutes}:{seconds_text}" if compact else f"{minutes} min {seconds_text} s"
    return f"{tenths / 10:.1f} s"


def _form_field_text(field) -> str:
    return str(field.isChecked()) if isinstance(field, QCheckBox) else field.text()


def _set_form_field_text(field, text: str) -> None:
    if isinstance(field, QCheckBox):
        field.setChecked(text.casefold() == "true")
    else:
        field.setText(text)


class RunWorker(QThread):
    progress = Signal(object)
    mrd_opened = Signal(object)
    received_window = Signal()
    timing = Signal(object)
    acquisition_timing = Signal(object)
    preparation_timing = Signal(float)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, workflow: Workflow, values, settings, profile, controller_settings, spectrum_sign, parent=None,
                 *, workflow_inputs: WorkflowInputs | None = None):
        super().__init__(parent)
        self.workflow = workflow
        self.values = values
        self.settings = settings
        self.profile = profile
        self.controller_settings = controller_settings
        self.spectrum_sign = spectrum_sign
        self.workflow_inputs = workflow_inputs
        self.control = RunControl()

    def run(self):
        try:
            if self.settings.data_dir is None:
                raise ValueError("Set output.data_dir in the run configuration to an acquisition directory.")
            if self.settings.controller != "marcos":
                raise ValueError("The desktop GUI requires the configured MaRCoS controller.")
            profile = self.profile.resolve(strict=True)
            snapshot = profile.read_bytes()
            scanner = load_scanner_settings(profile)
            count = self.workflow.acquisition_count
            run_timing = RunTiming(
                self.timing.emit, count(self.values) if count else 1,
                report_acquisition=self.acquisition_timing.emit if self.workflow.preset_id in _IMAGE_PLAN_STATUS else None,
            )
            controller_for_offsets = None
            if self.workflow.adjusts_shims:
                from control_system.marcos.adapter import MarcosAdapter
                from control_system.marcos.settings import load_settings

                hardware, system, calibration = load_settings(self.controller_settings, scanner_path=profile)
                controller = MarcosAdapter((hardware, system, calibration))

                def controller_for_offsets(offsets):
                    adapter = MarcosAdapter((hardware, system, replace(calibration, shims_mt_per_m=offsets)))
                    return RunController(adapter, self.control, run_timing,
                                         self.received_window.emit, self.preparation_timing.emit)
            else:
                controller = create_controller(self.settings.controller, self.controller_settings, scanner_profile=profile)
            if profile.read_bytes() != snapshot:
                raise ValueError("The scanner profile changed while it was being loaded. Try again.")
            controller = RunController(controller, self.control, run_timing,
                                       self.received_window.emit, self.preparation_timing.emit)
            execution = Execution(controller, self.settings, scanner, self.spectrum_sign, self.progress.emit,
                                  controller_for_offsets)
            acquisition_scanner = scanner
            if (manual_shims := self.values.get("shims_mt_per_m")) is not None:
                acquisition_scanner = replace(scanner, shims_mt_per_m=manual_shims)
            workflow_inputs = self.workflow_inputs
            if (workflow_inputs is not None and "larmor_hz" in workflow_inputs.parameters
                    and self.values["larmor_hz"] is None):
                parameters = {**workflow_inputs.parameters, "larmor_hz": format(scanner.larmor_hz / 1e6, ".15g")}
                workflow_inputs = replace(workflow_inputs, parameters=parameters)
            with record_mrd_session(acquisition_scanner, on_open=self.mrd_opened.emit,
                                    workflow_inputs=workflow_inputs) as session:
                result = self.workflow.run(execution, self.values)
                proposals = serialize_calibration(result)
                if proposals and not self.control.requested:
                    session.save_calibration_proposals(proposals)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, ArithmeticError) as error:
            message = str(error) or type(error).__name__
            if isinstance(error, OSError):
                for filename in (error.filename, error.filename2):
                    if isinstance(filename, str) and Path(filename).suffix.casefold() == ".mrd":
                        message = mrd_notice(message, Path(filename))
            self.failed.emit(message)
        else:
            self.completed.emit(CompletedRun(result, profile, snapshot, scanner))


class MainWindow(QMainWindow, ResultPlots):
    def __init__(self, settings: RunSettings, profile: Path = DEFAULT_SCANNER_PROFILE, controller_settings=None,
                 spectrum_sign=None, *, deployment_directory: Path | None = None,
                 preferences: QSettings | None = None, presets_directory: Path = PRESETS_DIRECTORY,
                 acquisition_control: bool = True):
        super().__init__()
        self.settings = settings
        self.profile = resolve_repository_path(profile)
        self.controller_settings = controller_settings
        self.spectrum_sign = spectrum_sign
        self.deployment_directory = deployment_directory
        self._presets_directory = presets_directory
        self._acquisition_control = acquisition_control
        self._initializer_output = ""
        self._expected_board_digest = None
        self._board_ready = False
        self._scanner_profile_ready = False
        self._worker = None
        self._active_job: QueuedRun | None = None
        self._result_workflow: Workflow | None = None
        self._queued_jobs: list[QueuedRun] = []
        self._queue_hold = None
        self._active_success = False
        self._active_failure = ""
        self._active_mrd = None
        self._displayed_mrd = None
        self._snraware_selection = {}
        self._snraware_jobs: deque[tuple[Path, _LiveSnrawareStream | None, str | None]] = deque()
        self._snraware_worker: SnrawareWorker | None = None
        self._active_snraware_stream: _LiveSnrawareStream | None = None
        self._closing_snraware = False
        self._interrupted_runs: list[InterruptedRun] = []
        self._accepted_run = None
        self._started = 0.0
        self._timing: TimingUpdate | None = None
        self._acquisition_timing: AcquisitionTiming | None = None
        self._preparation_s = 0.0
        # Preserve the storage key for existing desktop preferences.
        self._preferences = preferences if preferences is not None else QSettings(
            QSettings.Format.NativeFormat, QSettings.Scope.UserScope, "QA", "QA Acquisition",
        )
        self._default_data_error = ""
        saved_folder = self._preferences.value(_DATA_FOLDER_PREFERENCE)
        if isinstance(saved_folder, str) and saved_folder:
            try:
                folder = resolve_repository_path(saved_folder)
            except (OSError, RuntimeError, ValueError):
                pass
            else:
                self.settings = replace(self.settings, data_dir=folder)
                path_text = repository_path_text(folder)
                if saved_folder != path_text:
                    self._preferences.setValue(_DATA_FOLDER_PREFERENCE, path_text)
        if self.settings.data_dir is None:
            self.settings = replace(self.settings, data_dir=_DEFAULT_DATA_DIRECTORY)
        if self.settings.data_dir == _DEFAULT_DATA_DIRECTORY:
            try:
                _DEFAULT_DATA_DIRECTORY.mkdir(exist_ok=True)
            except OSError as error:
                self._default_data_error = f"Could not create the default data folder. {error}"
        self._fields = {}
        self._import_pending: set[str] = set()
        self._import_obsolete: list[str] = []
        self._charts = []
        self._image_colorbar = None
        self._acquisition_views: list[ResultView] = []
        self._workflow: Workflow | None = None
        self._families = tuple(dict.fromkeys(workflow.family for workflow in WORKFLOWS))
        self._family_workflows = ()
        self._family_selection = {}

        self.setWindowTitle("MaRLIS")
        apply_window_style(self)
        self.resize(1100, 730)
        self.family = QComboBox()
        self.family.addItems(self._families)
        self.family.setAccessibleName("Category")
        self.sequence = QComboBox()
        self.sequence.setAccessibleName("Sequence / routine")
        self.category_label = QLabel(self.family.accessibleName())
        self.sequence_label = QLabel("Sequence / routine")
        self.calibration_badge = QFrame()
        self.calibration_badge.setObjectName("calibrationBadge")
        calibration_badge_layout = QHBoxLayout(self.calibration_badge)
        calibration_badge_layout.setContentsMargins(8, 3, 8, 3)
        calibration_badge_layout.setSpacing(5)
        self.calibration_label = QLabel("Calibration")
        self.pause_calibration = QCheckBox()
        self.pause_calibration.setChecked(True)
        self.pause_calibration.setToolTip("Pause queue for calibration review")
        self.pause_calibration.setAccessibleName("Pause queue for calibration review")
        calibration_badge_layout.addWidget(self.calibration_label)
        calibration_badge_layout.addWidget(self.pause_calibration)
        self.qa_label = QLabel("QA")
        self.qa_label.setObjectName("qaBadge")
        self.snraware_check = QCheckBox("SNRAware")
        self.snraware_check.setObjectName("snrawareCheck")
        self.snraware_check.setAccessibleName("Run SNRAware denoising")
        snraware_style = QStyleFactory.create("Fusion")
        snraware_style.setParent(self.snraware_check)
        self.snraware_check.setStyle(snraware_style)
        self.view_profile_button = QPushButton("View scanner parameters")
        self.scanner_profile_hint = QLabel(
            "Complete the scanner profile in View scanner parameters before running an acquisition."
        )
        self.scanner_profile_hint.setObjectName("scannerProfileHint")
        self.scanner_profile_hint.setWordWrap(True)
        self.scanner_profile_hint.hide()
        self.choose_folder_button = QPushButton("Save data to…")
        self.data_folder_label = QLabel()
        self.data_folder_label.setTextFormat(Qt.TextFormat.PlainText)
        self.data_folder_label.setWordWrap(True)
        self.data_folder_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._refresh_data_folder()
        self.compute_resources = QPushButton("Compute resources…")
        self.compute_resources.setToolTip("Select the compute resource for SNRAware.")
        self.connect_board = QPushButton("Connect to Red Pitaya")
        self.connect_board.setToolTip("Start MaRCoS on the configured board and reload its FPGA. Use while the board is idle.")
        self.board_status = QLabel("Checking MaRCoS status…")
        self.board_status.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.board_status.setMaximumWidth(260)
        self.run_button = QPushButton("Run")
        self.run_button.setObjectName("runButton")
        self.preview_button = QPushButton("Preview sequence")
        self.preview_button.setToolTip("Plot the selected TR or segment without connecting to the scanner.")
        self.preview_button.hide()
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip("Request an acquisition stop and wait for confirmation from MaRCoS.")
        self.save_button = QPushButton("Save to scanner profile")
        self.save_button.setEnabled(False)
        self.calibration_choice = QComboBox()
        self.calibration_choice.setAccessibleName("Reference axis")
        self.calibration_choice.hide()
        self.estimate_label = QLabel()
        self.bandwidth_label = QLabel()
        self.acq_time_label = QLabel()
        self.nominal_b_label = QLabel()
        self.elapsed_label = QLabel("Elapsed: —")
        self.preparation_label = QLabel()
        self.preparation_label.setToolTip("Controller preparation time. SPDS B₀ and T₁ Map show per-image timing.")
        self.preparation_label.hide()
        self.status_label = ErrorStatusLabel("Ready")
        self.error_details_button = QPushButton("Error details")
        self.error_details_button.hide()
        self.error_details_button.clicked.connect(self._show_error_details)
        self.result_label = QLabel()
        self.snraware_status = QLabel()
        self.snraware_status.setObjectName("snrawareStatus")
        self.snraware_status.hide()
        self.result_acquisition = QComboBox()
        self.result_acquisition.setAccessibleName("Acquisition to display")
        self.result_acquisition.addItem("Latest acquisition")
        self.result_navigation = ResultNavigation()
        self.result_navigation.view_changed.connect(self._render)
        self.review_label = QLabel()
        for label in (self.board_status, self.status_label, self.result_label, self.review_label, self.snraware_status):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        inputs = QWidget()
        inputs.setObjectName("parameterFields")
        self.form = QFormLayout(inputs)
        self.form.setContentsMargins(11, 10, 11, 10)
        self.form.setVerticalSpacing(7)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        scroll = QScrollArea()
        scroll.setObjectName("inputPanel")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inputs)
        scroll.setMinimumWidth(290)
        custom = QWidget()
        custom_layout = QVBoxLayout(custom)
        custom_layout.setContentsMargins(5, 7, 5, 5)
        self.import_review_label = QLabel()
        self.import_review_label.setTextFormat(Qt.TextFormat.PlainText)
        self.import_review_label.setWordWrap(True)
        self.import_review_label.hide()
        self.import_defaults_button = QPushButton("Use defaults")
        self.import_defaults_button.setToolTip("Fill the flagged fields with this sequence’s built-in defaults.")
        self.import_defaults_button.hide()
        import_controls = QHBoxLayout()
        import_controls.addWidget(self.import_review_label, 1)
        import_controls.addWidget(self.import_defaults_button)
        custom_layout.addLayout(import_controls)
        custom_layout.addWidget(scroll, 1)
        estimates_panel = QFrame()
        estimates_panel.setObjectName("estimatesPanel")
        self.estimates_form = QFormLayout(estimates_panel)
        self.estimates_form.setContentsMargins(11, 8, 11, 8)
        self.estimates_form.setVerticalSpacing(5)
        for title, value, hint in (
            ("BW (kHz)", self.bandwidth_label, "Requested total sampling bandwidth."),
            ("Acq. time (ms)", self.acq_time_label, "Requested duration of one ADC window."),
            ("Nominal prep. b (s/mm²)", self.nominal_b_label, "Nominal b from the diffusion preparation."),
            ("Estimated scan time (s)", self.estimate_label, ""),
        ):
            value.setProperty("estimateValue", True)
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            heading = QLabel(title)
            if hint:
                heading.setToolTip(hint)
                value.setToolTip(hint)
            self.estimates_form.addRow(heading, value)
        custom_layout.addWidget(estimates_panel)
        self.save_preset_button = QPushButton("Save preset…")
        self.save_preset_button.setAccessibleName("Save preset")
        self.save_preset_button.setToolTip("Save the current sequence parameters as a preset.")
        self.saved_presets = SavedPresets(
            presets_directory, _PROJECT_DIRECTORY, SAVED_PRESET_WORKFLOWS, _format_run_time,
            reference_hz=lambda: load_scanner_settings(self.profile).larmor_hz,
        )
        preset_tab_corner = QWidget()
        self.preset_tab_actions = QStackedLayout(preset_tab_corner)
        self.preset_tab_actions.setContentsMargins(0, 2, 2, 0)
        # Reserve the larger width in the corner and right-align each button at its own width.
        for action in (self.save_preset_button, self.saved_presets.import_button):
            action.setProperty("tabHeaderAction", True)
            action.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            action_page = QWidget()
            action_layout = QHBoxLayout(action_page)
            action_layout.setContentsMargins(0, 0, 0, 0)
            action_layout.addWidget(action, alignment=Qt.AlignmentFlag.AlignRight)
            self.preset_tab_actions.addWidget(action_page)
        self.input_tabs = QTabWidget()
        self.input_tabs.addTab(custom, "Custom")
        self.input_tabs.addTab(self.saved_presets, "Saved")
        self.input_tabs.tabBar().setUsesScrollButtons(False)
        self.input_tabs.setCornerWidget(preset_tab_corner, Qt.Corner.TopRightCorner)

        results = QWidget()
        self.plots = QVBoxLayout(results)
        self.plots.setContentsMargins(0, 0, 0, 0)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(5, 0, 0, 0)
        right_layout.addWidget(self.result_acquisition)
        right_layout.addWidget(self.result_navigation)
        right_layout.addWidget(results, 1)
        right_layout.addWidget(self.result_label)
        right_layout.addWidget(self.snraware_status)
        right_layout.addWidget(self.calibration_choice, alignment=Qt.AlignmentFlag.AlignLeft)
        right_layout.addWidget(self.review_label)
        right_layout.addWidget(self.save_button)
        split = QSplitter()
        split.addWidget(self.input_tabs)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([325, 735])

        setup_panel = QFrame()
        setup_panel.setObjectName("setupPanel")
        header = QHBoxLayout(setup_panel)
        header.setContentsMargins(12, 10, 12, 10)
        header.setSpacing(8)
        header.addWidget(self.view_profile_button)
        header.addWidget(self.choose_folder_button)
        header.addWidget(self.data_folder_label, 1)
        header.addWidget(self.compute_resources)
        header.addWidget(self.connect_board)
        header.addWidget(self.board_status)

        run_panel = QFrame()
        run_panel.setObjectName("runPanel")
        workflow_row = QHBoxLayout(run_panel)
        workflow_row.setContentsMargins(12, 10, 12, 10)
        workflow_row.setSpacing(10)
        workflow_row.addWidget(self.category_label)
        workflow_row.addWidget(self.family)
        workflow_row.addWidget(self.sequence_label)
        workflow_row.addWidget(self.sequence, 1)
        workflow_row.addWidget(self.snraware_check)
        workflow_row.addWidget(self.qa_label)
        workflow_row.addWidget(self.calibration_badge)
        workflow_row.addWidget(self.preview_button)
        workflow_row.addWidget(self.run_button)
        workflow_row.addWidget(self.stop_button)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(11)
        layout.addWidget(setup_panel)
        layout.addWidget(self.scanner_profile_hint)
        layout.addWidget(run_panel)
        scan_panel = QWidget()
        scan_layout = QVBoxLayout(scan_panel)
        scan_layout.setContentsMargins(0, 0, 0, 0)
        scan_layout.setSpacing(11)
        scan_layout.addWidget(split, 1)
        status = QHBoxLayout()
        status.addWidget(self.status_label, 1)
        status.addWidget(self.error_details_button)
        times = QVBoxLayout()
        times.addWidget(self.elapsed_label, alignment=Qt.AlignmentFlag.AlignRight)
        times.addWidget(self.preparation_label, alignment=Qt.AlignmentFlag.AlignRight)
        status.addLayout(times)
        scan_layout.addLayout(status)
        scan_layout.addWidget(self.progress_bar)
        window_ref = ref(self)
        self.history = AcquisitionHistory(
            profile=self.profile, can_save=lambda: (window := window_ref()) is not None and window._worker is None,
            parent=self,
        )
        self.history.set_folder(self.settings.data_dir)
        self.queue_panel = QueuePanel(self)
        self.session_tabs = QTabWidget()
        self.session_tabs.addTab(self.history, "Acquisitions")
        self.session_tabs.addTab(self.queue_panel, "Queue")
        self.session_splitter = QSplitter(Qt.Orientation.Vertical)
        self.session_splitter.setObjectName("sessionSplitter")
        self.session_splitter.setChildrenCollapsible(False)
        self.session_splitter.setHandleWidth(9)
        self.session_splitter.addWidget(scan_panel)
        self.session_splitter.addWidget(self.session_tabs)
        self.session_splitter.handle(1).setToolTip("Drag to resize Acquisitions and Queue.")
        self.session_splitter.setSizes([450, 165])
        layout.addWidget(self.session_splitter, 1)
        self.setCentralWidget(body)

        self._timer = QTimer(self, interval=200)
        self._timer.timeout.connect(self._update_elapsed)
        self._initializer = QProcess(self)
        self._initializer.setStandardInputFile(QProcess.nullDevice())
        self._initializer.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        source = str(Path(__file__).resolve().parents[1])
        inherited = environment.value("PYTHONPATH")
        environment.insert("PYTHONPATH", pathsep.join((source, inherited)) if inherited else source)
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("PYTHONIOENCODING", "utf-8")
        self._initializer.setProcessEnvironment(environment)
        self._initializer.readyReadStandardOutput.connect(self._read_initializer_output)
        self._initializer.errorOccurred.connect(self._initializer_error)
        self._initializer.finished.connect(self._initializer_finished)
        self._status_start = QTimer(self)
        self._status_start.setSingleShot(True)
        self._status_start.timeout.connect(self._check_board_status)
        self._status_timeout = QTimer(self)
        self._status_timeout.setSingleShot(True)
        self._status_timeout.timeout.connect(self._initializer.kill)
        self.family.currentIndexChanged.connect(self._choose_family)
        self.sequence.currentIndexChanged.connect(self._choose_workflow)
        self.input_tabs.currentChanged.connect(self._input_tab_changed)
        self.save_preset_button.clicked.connect(self._save_preset)
        self.saved_presets.selection_changed.connect(self._saved_selection_changed)
        self.saved_presets.copy_requested.connect(self._copy_preset)
        self.saved_presets.delete_requested.connect(self._delete_preset)
        self.saved_presets.import_button.clicked.connect(self._import_from_mrd)
        self.import_defaults_button.clicked.connect(self._use_import_defaults)
        self.snraware_check.toggled.connect(self._remember_snraware)
        self.result_acquisition.currentIndexChanged.connect(self._show_acquisition)
        self.view_profile_button.clicked.connect(self._view_scanner_profile)
        self.choose_folder_button.clicked.connect(self._choose_data_folder)
        self.compute_resources.clicked.connect(self._choose_compute_resources)
        self.connect_board.clicked.connect(self._connect_red_pitaya)
        self.preview_button.clicked.connect(self._preview_sequence)
        self.run_button.clicked.connect(self._run)
        self.stop_button.clicked.connect(self._stop)
        self.queue_panel.remove_requested.connect(self._remove_queued)
        self.queue_panel.clear_interrupted_requested.connect(self._clear_interrupted_runs)
        self.queue_panel.continue_requested.connect(self._continue_queue)
        self.queue_panel.open_requested.connect(self.history.open)
        self.calibration_choice.currentIndexChanged.connect(self._refresh_calibration)
        self.result_navigation.mode.currentIndexChanged.connect(self._refresh_calibration)
        self.save_button.clicked.connect(self._save)
        self._choose_family(0)
        if self._acquisition_control:
            self._status_start.start(0)
        else:
            self.connect_board.setEnabled(False)
            self.board_status.setText("Acquisition disabled in this window.")
            self.board_status.setWordWrap(True)

    @property
    def workflow(self):
        return self._workflow

    def _using_saved(self):
        return self.input_tabs.currentWidget() is self.saved_presets

    def _execution_workflow(self):
        if not self._using_saved():
            return self.workflow
        selected = self.saved_presets.selected
        return selected.workflow if selected is not None else None

    def _input_tab_changed(self, index):
        saved = self._using_saved()
        self.preset_tab_actions.setCurrentIndex(index)
        if saved:
            self.saved_presets.reload(self.workflow.preset_id)
        else:
            self._show_workflow_options(self.workflow)
            self._refresh_inputs()
            self._refresh_queue()

    def _saved_selection_changed(self):
        if not self._using_saved():
            return
        selected = self.saved_presets.selected
        workflow = selected.workflow if selected is not None else None
        self._show_workflow_options(workflow)
        if workflow is not None:
            self._refresh_snraware_availability(workflow, selected.values or {})
        self._refresh_queue()

    def _custom_parameter_text(self):
        parameters = {key: _form_field_text(field) for key, field in self._fields.items()}
        if ("inversion_spoiler_flattop" in parameters and "inversion_time" in parameters
                and not parameters["inversion_time"].strip()):
            spoiler = next(field for field in self.workflow.parameters
                           if field.key == "inversion_spoiler_flattop")
            parameters[spoiler.key] = spoiler.initial_text()
        return parameters

    def _parse_custom_parameters(self, parameter_text):
        return {field.key: field.parse(parameter_text[field.key]) for field in self.workflow.parameters}

    def _save_preset(self):
        if self._import_pending:
            return
        workflow = self.workflow
        parameters = self._custom_parameter_text()
        try:
            for parameter in workflow.parameters:
                if parameter.kind in ("seq_file", "directory"):
                    source = Path(parameter.parse(parameters[parameter.key])).expanduser().resolve()
                    if not source.is_relative_to(_PROJECT_DIRECTORY):
                        raise ValueError("Choose a Pulseq source inside the project for a shared preset.")
                    parameters[parameter.key] = source.relative_to(_PROJECT_DIRECTORY).as_posix()
            preset = Preset("", workflow.preset_id, parameters)
            prepared = prepare_preset(preset, PRESET_WORKFLOWS, _PROJECT_DIRECTORY)
            if prepared.error:
                raise ValueError(prepared.error)
            name, accepted = QInputDialog.getText(self, "Save preset", "Preset name")
            if not accepted:
                return
            save_preset(self._presets_directory, replace(preset, name=name))
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.warning(self, "Save preset", str(error))
            return
        self.saved_presets.reload(workflow.preset_id, preferred_name=name.strip())
        if self._worker is None and self._queue_hold is None:
            self.status_label.setText(f"Preset saved · {name.strip()}")

    def _copy_preset(self):
        selected = self.saved_presets.selected
        if selected is None or selected.workflow is None:
            return
        self._load_custom_inputs(selected.workflow, selected.parameter_text)

    def _delete_preset(self):
        selected = self.saved_presets.selected
        if selected is None:
            return
        preset = selected.preset
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Delete preset")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"Permanently delete the saved preset “{preset.name}”?")
        dialog.setStandardButtons(QMessageBox.StandardButton.Cancel)
        delete_button = dialog.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        confirmed = dialog.clickedButton() is delete_button
        dialog.deleteLater()
        if not confirmed:
            return
        try:
            delete_preset(self._presets_directory, preset)
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.warning(self, "Delete preset", str(error))
        else:
            if self._worker is None and self._queue_hold is None:
                self.status_label.setText(f"Preset deleted · {preset.name}")
        self.saved_presets.reload(self.workflow.preset_id)

    def _import_from_mrd(self):
        initial = self.settings.data_dir or Path.home()
        selected, _ = QFileDialog.getOpenFileName(self, "Import from MRD", str(initial), "MRD files (*.mrd *.MRD)")
        if not selected:
            return
        path = Path(selected)
        try:
            header = read_mrd_header(path)
            snapshot = read_workflow_inputs(header)
            if snapshot is None:
                workflow_id, parameters = recover_legacy_inputs(header, PRESET_WORKFLOWS)
            else:
                workflow_id, parameters = snapshot.workflow_id, snapshot.parameters.copy()
            workflow = PRESET_WORKFLOWS.get(workflow_id)
            if workflow is None:
                raise ValueError(f"Sequence unavailable: {workflow_id}.")
            if snapshot is not None:
                for parameter in workflow.parameters:
                    if parameter.key == "double_refocus_duration":
                        parameters.setdefault(parameter.key, parameter.initial_text())
                restore_rabiflops_time_ratio(workflow, parameters)
            restore_raw_echo_duration(workflow, parameters)
            restore_raw_larmor(workflow, parameters, lambda: (scanner_profile(header) or {}).get("larmor_hz"))
            if workflow is EXTERNAL_FILE:
                name, expected_digest = external_pulseq_identity(header)
                selected_source, _ = QFileDialog.getOpenFileName(
                    self, f"Select original Pulseq file ({name})", str(path.parent / name), "Pulseq files (*.seq *.SEQ)",
                )
                if not selected_source:
                    return
                source = existing_pulseq_file(selected_source)
                with source.open("rb") as stream:
                    digest = file_digest(stream, "sha256").hexdigest()
                if digest != expected_digest:
                    raise ValueError("The selected Pulseq file does not match the SHA-256 recorded in the MRD.")
                parameters["seq_file"] = str(source)
        except (OSError, EOFError, RuntimeError, ValueError, TypeError, OverflowError, StructError) as error:
            message = mrd_notice(str(error) or type(error).__name__, path)
            QMessageBox.warning(self, "Import from MRD", message)
            return

        self._load_custom_inputs(workflow, parameters, from_mrd=True)
        if self._worker is None and self._queue_hold is None:
            self.status_label.setText(f"Parameters imported · {path.name}")

    def _load_custom_inputs(self, workflow, parameters, *, from_mrd=False):
        self.input_tabs.setCurrentIndex(0)
        self.family.setCurrentText(workflow.family)
        self.sequence.setCurrentText(workflow.name)
        self._import_pending.clear()
        self._import_obsolete = sorted(parameters.keys() - self._fields.keys()) if from_mrd else []
        for parameter in workflow.parameters:
            key = parameter.key
            field = self._fields[key]
            text = parameters.get(key, "")
            with QSignalBlocker(field):
                _set_form_field_text(field, text)
            needs_review = from_mrd and (key not in parameters or not self._valid_parameter_text(parameter, text))
            if needs_review:
                self._import_pending.add(key)
            self._mark_import_field(field, needs_review)
        self._refresh_inputs()
        self._refresh_import_review()
        self._refresh_queue()

    @staticmethod
    def _valid_parameter_text(parameter, text):
        try:
            parameter.parse(text)
        except ValueError:
            return False
        return True

    @staticmethod
    def _mark_import_field(field, needs_review):
        if bool(field.property("importReview")) != needs_review:
            field.setProperty("importReview", needs_review)
            field.setToolTip("Review this parameter from the MRD import." if needs_review else "")
            field.style().unpolish(field)
            field.style().polish(field)
            field.update()

    def _refresh_import_review(self):
        messages, details = [], []
        if self._import_pending:
            messages.append("Review the highlighted parameters before running or saving.")
            details.extend(parameter.label for parameter in self.workflow.parameters
                           if parameter.key in self._import_pending)
        if self._import_obsolete:
            messages.append("Some recorded parameters are absent from the current form.")
            details.append("Unavailable fields: " + ", ".join(self._import_obsolete))
        self.import_review_label.setText(" ".join(messages))
        self.import_review_label.setToolTip("\n".join(details))
        self.import_review_label.setVisible(bool(messages))
        self.import_defaults_button.setVisible(bool(self._import_pending))
        self.save_preset_button.setEnabled(not self._import_pending)

    def _use_import_defaults(self):
        for parameter in self.workflow.parameters:
            if parameter.key not in self._import_pending:
                continue
            value = parameter.initial_text()
            if not self._valid_parameter_text(parameter, value):
                continue
            field = self._fields[parameter.key]
            with QSignalBlocker(field):
                _set_form_field_text(field, value)
            self._import_pending.remove(parameter.key)
            self._mark_import_field(field, False)
        self._refresh_inputs()
        self._refresh_import_review()
        self._refresh_queue()

    def _custom_field_changed(self, parameter, text):
        self._refresh_inputs()
        if parameter.key in self._import_pending and self._valid_parameter_text(parameter, text):
            self._import_pending.remove(parameter.key)
            self._mark_import_field(self._fields[parameter.key], False)
            self._refresh_import_review()
            self.run_button.setEnabled(self._can_run())
            self._refresh_preview_button()

    def _load_scanner_profile(self) -> ScannerSettings | None:
        try:
            scanner = load_scanner_settings(self.profile)
        except (OSError, ValueError) as error:
            self._scanner_profile_ready = False
            self.scanner_profile_hint.setToolTip(str(error))
            self.scanner_profile_hint.show()
            return None
        self._scanner_profile_ready = True
        self.scanner_profile_hint.setToolTip("")
        self.scanner_profile_hint.hide()
        return scanner

    def _view_scanner_profile(self):
        scanner = self._load_scanner_profile()

        def can_edit():
            return self._worker is None

        if scanner is None:
            edit_scanner_parameters(self, self.profile, can_save=can_edit)
        else:
            show_scanner_parameters(
                self, scanner, title="Scanner parameters", profile_path=self.profile, can_edit=can_edit,
            )
        if self._worker is None:
            self._refresh_queue()

    def _refresh_data_folder(self):
        folder = self.settings.data_dir
        path_text = repository_path_text(folder) if folder is not None else ""
        self.data_folder_label.setText(path_text or "No data folder selected")
        self.data_folder_label.setToolTip("\n".join(filter(None, (path_text, self._default_data_error))))

    def _choose_data_folder(self):
        folder = self.settings.data_dir
        initial = folder if folder is not None and folder.is_dir() else Path.home()
        dialog = QFileDialog(self)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setWindowTitle("Select data save folder")
        dialog.setDirectory(str(initial))
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            folder = Path(dialog.selectedFiles()[0])
            self.settings = replace(self.settings, data_dir=folder)
            self._default_data_error = ""
            self._preferences.setValue(_DATA_FOLDER_PREFERENCE, repository_path_text(folder))
            self._preferences.sync()
            self._refresh_data_folder()
            self.history.set_folder(folder)
        dialog.deleteLater()

    def _choose_family(self, index):
        family = self._families[index]
        self._family_workflows = tuple(workflow for workflow in WORKFLOWS if workflow.family == family)
        self.sequence.blockSignals(True)
        self.sequence.clear()
        self.sequence.addItems(workflow.name for workflow in self._family_workflows)
        self.sequence.setCurrentIndex(self._family_selection.get(family, 0))
        self.sequence.blockSignals(False)
        self._choose_workflow(self.sequence.currentIndex())

    @staticmethod
    def _parameter_history_key(workflow):
        name = workflow.preference_name or workflow.name
        return f"last-run/v1/{workflow.family}/{name}"

    @Slot()
    def _remember_parameters(self):
        job = self._active_job
        if job is None:
            return
        self._preferences.setValue(self._parameter_history_key(job.workflow), job.parameter_text)
        self._preferences.sync()

    def _choose_workflow(self, index):
        self._workflow = self._family_workflows[index]
        self._family_selection[self.workflow.family] = index
        self._import_pending.clear()
        self._import_obsolete.clear()
        self._refresh_import_review()
        saved = self._preferences.value(self._parameter_history_key(self.workflow))
        if saved is None and self.workflow.name == "Noise Profile":
            saved = self._preferences.value("last-run/v1/Noise/Noise calibration")
        if not isinstance(saved, dict):
            saved = {}
        restore_raw_echo_duration(self.workflow, saved)
        restore_raw_larmor(self.workflow, saved, lambda: load_scanner_settings(self.profile).larmor_hz)
        self._fields.clear()
        while self.form.rowCount():
            self.form.removeRow(0)
        for parameter in self.workflow.parameters:
            text = saved.get(parameter.key)
            if isinstance(text, str):
                try:
                    parameter.parse(text)
                except ValueError:
                    text = None
            text = text if isinstance(text, str) else parameter.initial_text()
            is_path = parameter.kind in ("seq_file", "directory")
            if parameter.key in ("start_from_zero", "swap_navigator_pairs", "navigators", "double_refocus_duration"):
                field = QCheckBox()
                field.setAccessibleName(parameter.label)
                _set_form_field_text(field, text)
                field.toggled.connect(lambda checked, parameter=parameter:
                                      self._custom_field_changed(parameter, str(checked)))
            else:
                field = QLineEdit(text)
                if parameter.key == "larmor_hz":
                    field.setPlaceholderText("Use scanner profile")
                elif parameter.default is None and (is_path or parameter.kind in ("number", "tuple", "number_or_tuple")):
                    field.setPlaceholderText("Required")
                field.textChanged.connect(lambda text, parameter=parameter: self._custom_field_changed(parameter, text))
            field.setObjectName(parameter.key)
            self._fields[parameter.key] = field
            if is_path:
                row = QHBoxLayout()
                row.addWidget(field, 1)
                browse = QPushButton("Browse…")
                browse.setAccessibleName(f"Browse for {parameter.label.lower()}")
                browse.clicked.connect(
                    lambda checked=False, field=field, directory=parameter.kind == "directory":
                    self._browse_pulseq_path(field, directory=directory)
                )
                row.addWidget(browse)
                self.form.addRow(parameter.label, row)
            else:
                self.form.addRow(parameter.label, field)
        if not self._using_saved():
            self._show_workflow_options(self.workflow)
        if self._worker is None and self._queue_hold is None:
            self._clear_result(self.workflow)
        else:
            self._show_effective_sampling(None)
        self._refresh_inputs()
        available = self.workflow.run is not None or self.workflow is EXTERNAL_FOLDER
        if self._using_saved():
            self.saved_presets.reload(self.workflow.preset_id)
        else:
            self._refresh_queue()
        if self._worker is None and self._queue_hold is None:
            if not available:
                self.status_label.setText(self.workflow.unavailable)
            elif self.workflow.requires_spectrum_sign and self.spectrum_sign is None:
                self.status_label.setText(f"{self.workflow.name} requires a verified spectrum-to-RF sign.")

    def _browse_pulseq_path(self, field, *, directory: bool):
        selected = choose_pulseq_path(self, field.text(), directory=directory)
        if selected is not None:
            field.setText(selected)

    @Slot(bool)
    def _choose_compute_resources(self):
        try:
            resources = available_snraware_resources()
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.warning(self, "Compute resources", str(error))
            return
        selected = self._preferences.value(_SNRAWARE_RESOURCE_PREFERENCE)
        keys = [None, *(resource.key for resource in resources)]
        labels = [DEFAULT_RESOURCE_LABEL, *(resource.label for resource in resources)]
        index = keys.index(selected) if selected in keys else 0
        label, accepted = QInputDialog.getItem(
            self, "Compute resources", "SNRAware tool", labels, index, False,
        )
        if accepted:
            key = keys[labels.index(label)]
            if key is None:
                self._preferences.remove(_SNRAWARE_RESOURCE_PREFERENCE)
            else:
                self._preferences.setValue(_SNRAWARE_RESOURCE_PREFERENCE, key)
            self._preferences.sync()
            self.compute_resources.setToolTip(f"SNRAware tool: {label}")

    def _remember_snraware(self, checked):
        workflow = self._execution_workflow()
        if workflow is not None:
            self._snraware_selection[workflow.name] = checked

    def _show_workflow_options(self, workflow):
        self.calibration_badge.setVisible(workflow is not None and workflow.calibration)
        self.qa_label.setVisible(workflow is not None and workflow.qa)
        snraware_default = workflow.snraware_default if workflow is not None else None
        self.snraware_check.setVisible(snraware_default is not None)
        if snraware_default is not None:
            with QSignalBlocker(self.snraware_check):
                self.snraware_check.setChecked(self._snraware_selection.get(workflow.name, snraware_default))

    def _refresh_snraware_availability(self, workflow, values):
        if workflow.snraware_default is None:
            return
        valid_matrix = (values.get("n_readout", 0) >= MIN_READOUT_SAMPLES
                        and values.get("n_ph1", 0) > 1 and values.get("n_ph2", 0) > 1)
        has_noise = values.get("n_noise", 0) > 0
        self.snraware_check.setEnabled(valid_matrix and has_noise)
        if not valid_matrix:
            hint = f"SNRAware requires a 3D acquisition and at least {MIN_READOUT_SAMPLES} readout samples."
        elif not has_noise:
            hint = "SNRAware requires at least one acquired noise window."
        else:
            hint = "Denoise the complete volume on Tyger TEP using an acquired noise window."
        self.snraware_check.setToolTip(hint)

    def _refresh_inputs(self):
        spoiler_key = "inversion_spoiler_flattop"
        spoiler = self._fields.get(spoiler_key)
        if spoiler is not None:
            inversion_time = self._fields.get("inversion_time")
            inversion_enabled = inversion_time is None or bool(inversion_time.text().strip())
            self.form.setRowVisible(spoiler, inversion_enabled)
            if not inversion_enabled and spoiler_key in self._import_pending:
                parameter = next(field for field in self.workflow.parameters if field.key == spoiler_key)
                with QSignalBlocker(spoiler):
                    spoiler.setText(parameter.initial_text())
                self._import_pending.remove(spoiler_key)
                self._mark_import_field(spoiler, False)
                self._refresh_import_review()
                self.run_button.setEnabled(self._can_run())
                self._refresh_preview_button()

        values = {}
        for parameter in self.workflow.parameters:
            try:
                values[parameter.key] = parameter.parse(_form_field_text(self._fields[parameter.key]))
            except ValueError:
                continue
        if not self._using_saved():
            self._refresh_snraware_availability(self.workflow, values)
        time_label = "Estimated routine time" if self.workflow.acquisition_count else "Estimated sequence time"
        hint = f"{time_label}. Controller, I/O and analysis add time."
        estimate_heading = self.estimates_form.labelForField(self.estimate_label)
        self.estimate_label.setToolTip(hint)
        estimate_heading.setToolTip(hint)
        estimate_unit = "s"
        try:
            estimate = self.workflow.estimate_s(values) if self.workflow.estimate_s else 0
            if not isfinite(estimate) or estimate <= 0:
                raise ValueError
            if estimate > 60:
                estimate_text = _format_run_time(estimate, compact=True)
                estimate_unit = "min:s"
            else:
                estimate_text = f"{estimate:.5g}"
        except (KeyError, ValueError, OverflowError, MemoryError):
            estimate = None
            estimate_text = "—"
        self._scan_estimate_s = estimate
        estimate_heading.setText(f"Estimated scan time ({estimate_unit})")
        self.estimate_label.setText(estimate_text)
        for label in (self.bandwidth_label, self.acq_time_label):
            self.estimates_form.setRowVisible(label, self.workflow.sampling is not None)
        if self.workflow.sampling is not None:
            try:
                bandwidth, duration = self.workflow.sampling(values)
                self.bandwidth_label.setText(f"{bandwidth:.5g}")
                self.acq_time_label.setText(f"{duration:.5g}")
            except (KeyError, ValueError, OverflowError):
                self.bandwidth_label.setText("—")
                self.acq_time_label.setText("—")
        self.estimates_form.setRowVisible(self.nominal_b_label, self.workflow.nominal_b is not None)
        if self.workflow.nominal_b is not None:
            try:
                nominal = self.workflow.nominal_b(values)
                self.nominal_b_label.setText(", ".join(f"{value:.4g}" for value in nominal))
            except (KeyError, TypeError, ValueError, OverflowError):
                self.nominal_b_label.setText("—")

    def _clear_result(self, workflow):
        self._result_workflow = workflow
        self._displayed_mrd = None
        self._reset_charts()
        self._acquisition_views.clear()
        self.result_navigation.clear()
        self.result_acquisition.hide()
        while self.result_acquisition.count() > 1:
            self.result_acquisition.removeItem(self.result_acquisition.count() - 1)
        self.result_acquisition.setItemText(0, "Latest acquisition")
        self._accepted_run = None
        self.calibration_choice.hide()
        self.calibration_choice.clear()
        self.calibration_choice.addItem("Select a reference axis…")
        self.save_button.setText("Save to scanner profile")
        self.save_button.setVisible(workflow.calibration)
        self.save_button.setEnabled(False)
        self._show_effective_sampling(None)
        self.result_label.clear()
        self.result_label.hide()
        self.snraware_status.clear()
        self.snraware_status.hide()
        self.review_label.clear()
        self.review_label.hide()
        self._set_progress(0)
        self.status_label.setText("Ready")
        self.status_label.setToolTip("")
        self.error_details_button.hide()
        self.elapsed_label.setText("Elapsed: —")
        self._timing = None
        self._acquisition_timing = None
        self._preparation_s = 0.0
        self.preparation_label.clear()
        self.preparation_label.hide()

    def _board_is_ready(self):
        return (
            self._acquisition_control
            and self._board_ready
            and self._initializer.state() == QProcess.ProcessState.NotRunning
        )

    def _can_run(self):
        workflow = self._execution_workflow()
        if workflow is None or (self._using_saved() and self.saved_presets.selected.values is None):
            return False
        if not self._using_saved() and self._import_pending:
            return False
        return (
            not self._closing_snraware and self._board_is_ready() and self._scanner_profile_ready
            and (workflow.run is not None or workflow is EXTERNAL_FOLDER)
            and (self._worker is None or not self._worker.control.requested)
        )

    def _refresh_queue(self):
        self._load_scanner_profile()
        count = len(self._queued_jobs)
        self.session_tabs.setTabText(1, f"Queue ({count})" if count else "Queue")
        if self._execution_workflow() is EXTERNAL_FOLDER:
            self.run_button.setText("Review files…")
        else:
            self.run_button.setText("Add to queue" if self._worker is not None or count else "Run")
        self.run_button.setEnabled(self._can_run())
        self._refresh_preview_button()
        self.queue_panel.update_queue(self._active_job, self._queued_jobs, self._queue_hold, self._interrupted_runs,
                                      board_ready=(self._board_is_ready() and self._scanner_profile_ready
                                                   and self._worker is None))
        self._refresh_queue_estimate(monotonic())

    def _refresh_preview_button(self):
        available = self.workflow.preview is not None
        self.preview_button.setVisible(available)
        if self._using_saved():
            selected = self.saved_presets.selected
            ready = selected is not None and selected.values is not None
        else:
            ready = not self._import_pending
        self.preview_button.setEnabled(available and ready)

    def _refresh_queue_estimate(self, now: float):
        active = self._active_job
        if self._worker is not None and self._worker.control.requested:
            active = None
        count = len(self._queued_jobs) + int(active is not None)
        if count < 2:
            self.queue_panel.set_estimate("")
            return

        durations = [job.estimate_s for job in self._queued_jobs if job.estimate_s is not None]
        if active is not None:
            remaining = self._timing.remaining_s(now) if self._timing is not None else active.estimate_s
            if remaining is not None:
                durations.append(remaining)
        text = "unavailable"
        if durations:
            try:
                text = _format_run_time(sum(durations))
            except (OverflowError, ValueError):
                pass
            else:
                if len(durations) < count:
                    text += " + unknown"
        self.queue_panel.set_estimate(f"Estimated remaining: {text}")

    @Slot(int)
    def _remove_queued(self, index):
        if 0 <= index < len(self._queued_jobs):
            self._queued_jobs.pop(index)
        if not self._queued_jobs:
            self._queue_hold = None
        self._refresh_queue()

    @Slot()
    def _clear_interrupted_runs(self):
        self._interrupted_runs.clear()
        self._refresh_queue()

    @Slot()
    def _continue_queue(self):
        if self._worker is None and self._board_is_ready():
            self._queue_hold = None
            self._advance_queue()

    def _advance_queue(self):
        if (self._queued_jobs and self._queue_hold is None and self._worker is None
                and self._board_is_ready() and self.isVisible() and self._load_scanner_profile() is not None):
            self._start_job(self._queued_jobs.pop(0))
        else:
            self._refresh_queue()

    def _check_board_status(self):
        if not self._acquisition_control:
            return
        try:
            (program, *arguments), digest = status_command(self.deployment_directory, self.controller_settings)
        except (OSError, ValueError) as error:
            self._initializer_output = str(error)
            self._finish_initializer(BoardStatus.UNAVAILABLE.value)
            return
        self._expected_board_digest = digest
        self._start_board_process(program, arguments, "Checking MaRCoS status…")
        if self._expected_board_digest is not None:
            self._status_timeout.start(4000)

    def _connect_red_pitaya(self):
        if (not self._acquisition_control or self._worker is not None
                or self._initializer.state() != QProcess.ProcessState.NotRunning):
            return
        self._status_start.stop()
        try:
            program, *arguments = initialization_command(self.deployment_directory, self.controller_settings)
        except (OSError, ValueError) as error:
            self._initializer_output = ""
            self._finish_initializer(f"Initialization failed: {error}")
            return
        self._start_board_process(program, arguments, "Initializing MaRCoS…")

    def _start_board_process(self, program, arguments, message):
        self._board_ready = False
        self._initializer_output = ""
        self.board_status.setText(message)
        self.board_status.setToolTip("")
        self.connect_board.setEnabled(False)
        self._initializer.start(program, arguments)
        self._refresh_queue()

    @Slot()
    def _read_initializer_output(self):
        output = bytes(self._initializer.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._initializer_output = (self._initializer_output + output)[-12000:]

    @Slot(QProcess.ProcessError)
    def _initializer_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            if self._expected_board_digest is not None:
                self._initializer_output = self._initializer.errorString()
                self._finish_initializer(BoardStatus.UNAVAILABLE.value)
            else:
                self._finish_initializer(f"Initialization failed: {self._initializer.errorString()}")

    @Slot(int, QProcess.ExitStatus)
    def _initializer_finished(self, exit_code, exit_status):
        self._read_initializer_output()
        successful = exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0
        if self._expected_board_digest is not None:
            status = board_status(self._initializer_output, self._expected_board_digest, successful=successful)
            if not successful and not self._initializer_output.strip():
                self._initializer_output = self._initializer.errorString()
            self._finish_initializer(status.value, ready=status is BoardStatus.RUNNING)
        elif successful:
            self._finish_initializer("MaRCoS ready", ready=True)
        else:
            lines = self._initializer_output.strip().splitlines()
            detail = lines[-1].strip() if lines else self._initializer.errorString()
            self._finish_initializer(f"Initialization failed (exit {exit_code}): {detail}")

    def _finish_initializer(self, message, *, ready=False):
        self._status_timeout.stop()
        self._expected_board_digest = None
        self._board_ready = ready
        self.board_status.setText(message)
        self.board_status.setToolTip(f"<pre>{escape(self._initializer_output.strip())}</pre>" if self._initializer_output else "")
        self.connect_board.setEnabled(self._acquisition_control)
        self._refresh_queue()

    def _preview_sequence(self):
        workflow = self._execution_workflow()
        if workflow is None or workflow.preview is None or not self.preview_button.isEnabled():
            return
        from control_system.marcos.settings import load_pulseq_system

        from .sequence_preview import SequencePreviewDialog

        try:
            selected = self.saved_presets.selected if self._using_saved() else None
            values = (selected.values.copy() if selected is not None
                      else self._parse_custom_parameters(self._custom_parameter_text()))
            system = load_pulseq_system(self.controller_settings)
            uses_profile_carrier = "larmor_hz" in values and values["larmor_hz"] is None
            needs_scanner = workflow.preview_needs_scanner and not uses_profile_carrier
            scanner = self._load_scanner_profile() if needs_scanner else None
            if needs_scanner and scanner is None:
                self._refresh_queue()
                raise ValueError("Complete the scanner profile in View scanner parameters to preview this sequence.")
            plan = workflow.preview(system, values, scanner)
            if scanner is None:
                try:
                    scanner = load_scanner_settings(self.profile)
                except (OSError, ValueError):
                    pass
        except (OSError, RuntimeError, TypeError, ValueError, Warning, ArithmeticError, MemoryError) as error:
            QMessageBox.warning(self, "Preview sequence", str(error) or type(error).__name__)
            return
        dialog = SequencePreviewDialog(
            workflow.name, plan, self, data_directory=self.settings.data_dir, export_name=workflow.preset_id,
            rf_full_scale_hz=scanner.rf_full_scale_hz if scanner is not None else None,
            gradient_full_scale_t_per_m=scanner.gradient_full_scale_t_per_m if scanner is not None else None,
        )
        dialog.show()

    def _run(self):
        if self._load_scanner_profile() is None or not self._can_run():
            self._refresh_queue()
            return
        self._status_start.stop()
        workflow = self._execution_workflow()
        selected = self.saved_presets.selected if self._using_saved() else None
        preset_name = selected.preset.name if selected is not None else None
        try:
            if workflow.requires_spectrum_sign and self.spectrum_sign is None:
                raise ValueError(f"{workflow.name} requires a verified spectrum-to-RF sign. See the GUI launch instructions.")
            if selected is None:
                parameter_text = self._custom_parameter_text()
                values = self._parse_custom_parameters(parameter_text)
                estimate_s = self._scan_estimate_s
            else:
                parameter_text = selected.parameter_text.copy()
                values = selected.values.copy()
                estimate_s = selected.estimate_s
            if workflow is EXTERNAL_FOLDER:
                self._queue_pulseq_folder(values["seq_folder"], preset_name=preset_name)
                return
            if workflow is EXTERNAL_FILE:
                source = str(existing_pulseq_file(values["seq_file"]))
                values["seq_file"] = parameter_text["seq_file"] = source
        except ValueError as error:
            if self._worker is not None or self._queue_hold is not None:
                QMessageBox.warning(self, "Sequence parameters", str(error))
            else:
                self.status_label.setText(str(error))
            return
        job = QueuedRun(workflow, values, parameter_text, self.settings,
                        workflow.calibration and self.pause_calibration.isChecked(),
                        snraware=(workflow.snraware_default is not None and self.snraware_check.isEnabled()
                                  and self.snraware_check.isChecked()),
                        estimate_s=estimate_s, preset_name=preset_name,
                        snraware_resource=self._preferences.value(_SNRAWARE_RESOURCE_PREFERENCE))
        if self._worker is not None or self._queued_jobs:
            self._queued_jobs.append(job)
            self._advance_queue()
        else:
            self._start_job(job)

    def _queue_pulseq_folder(self, folder: str, *, preset_name: str | None = None):
        review = PulseqFolderReview(folder, self)
        try:
            if review.exec() != QDialog.DialogCode.Accepted:
                return
            entries = review.entries()
        finally:
            review.deleteLater()
        for path, scans in entries:
            values = {"seq_file": str(path), "n_scans": scans}
            text = {name: str(value) for name, value in values.items()}
            self._queued_jobs.append(QueuedRun(EXTERNAL_FILE, values, text, self.settings, False, preset_name=preset_name))
        self._preferences.setValue(self._parameter_history_key(EXTERNAL_FOLDER), {"seq_folder": folder})
        self._preferences.sync()
        self._advance_queue()

    def _start_job(self, job):
        if not self._acquisition_control:
            return
        self._active_job = job
        self._active_success = False
        self._active_failure = ""
        self._active_mrd = None
        self._clear_result(job.workflow)
        self._set_progress(None)
        plan_status = _IMAGE_PLAN_STATUS.get(job.workflow.preset_id)
        self.status_label.setText(plan_status or "Preparing…")
        self._started = monotonic()
        self._update_elapsed()
        self._timer.start()
        self.connect_board.setEnabled(False)
        form_parameters = {parameter.key: job.parameter_text[parameter.key] for parameter in job.workflow.parameters
                           if parameter.kind not in ("seq_file", "directory")}
        self._worker = RunWorker(job.workflow, job.values, job.settings, self.profile,
                                 self.controller_settings, self.spectrum_sign, parent=self,
                                 workflow_inputs=WorkflowInputs(job.workflow.preset_id, form_parameters))
        self._worker.progress.connect(self._update_progress)
        self._worker.mrd_opened.connect(self._mrd_opened, Qt.ConnectionType.QueuedConnection)
        self._worker.received_window.connect(self._remember_parameters, Qt.ConnectionType.SingleShotConnection)
        self._worker.timing.connect(self._update_timing)
        if plan_status:
            self._worker.acquisition_timing.connect(self._update_acquisition_timing)
        else:
            self._worker.preparation_timing.connect(self._update_preparation)
        self._worker.completed.connect(self._complete)
        self._worker.failed.connect(self._fail)
        self._worker.finished.connect(self._worker_finished)
        self.stop_button.setEnabled(True)
        self.history.refresh_save_state()
        self._refresh_queue()
        self._worker.start()

    @Slot(object)
    def _mrd_opened(self, path):
        self._active_mrd = path
        self._displayed_mrd = path
        self.history.set_running(path)

    def _stop(self):
        if self._worker is None or not self._worker.isRunning():
            return
        self._worker.control.request()
        self.stop_button.setEnabled(False)
        self._refresh_queue()
        self.status_label.setText("Stopping acquisition…")
        self._update_elapsed()

    def _set_progress(self, value):
        self.progress_bar.setRange(0, 0 if value is None else 100)
        if value is not None:
            self.progress_bar.setValue(value)

    @Slot(object)
    def _update_progress(self, progress: Progress):
        if self._worker is not None and self._worker.control.requested:
            return
        ready_volume = progress.adc_weighting if progress.t1_weighting is None else progress.t1_weighting
        if (ready_volume is not None and self._active_job is not None
                and self._active_job.snraware and self._active_mrd is not None):
            index, total, image = ready_volume
            stream = self._active_snraware_stream
            if stream is None:
                stream = AdcSnrawareStream(total) if progress.t1_weighting is None else T1SnrawareStream(total)
                stream.add(index, image)
                self._active_snraware_stream = stream
                self._queue_snraware(self._active_mrd, stream, resource=self._active_job.snraware_resource)
            else:
                stream.add(index, image)
        self.status_label.setToolTip(progress.detail)
        if progress.total:
            self._set_progress(min(99, 100 * progress.completed // progress.total))
        if progress.window_series is not None:
            self.result_navigation.show_window_series(progress.window_series)
        elif progress.acquisition_view is not None:
            if isinstance(progress.acquisition_view, VolumeView):
                label = progress.acquisition_label or progress.detail
                if progress.acquisition_group is None:
                    self.result_navigation.add_series_volume(label, progress.acquisition_view)
                else:
                    self.result_navigation.add_group_volume(progress.acquisition_group, label, progress.acquisition_view)
                return
            if self._result_workflow.indexed_results:
                label = progress.acquisition_label or progress.detail
                self.result_navigation.add_acquisition(label, progress.acquisition_view)
                return
            self._acquisition_views.append(progress.acquisition_view)
            label = progress.acquisition_label or f"Acquisition {len(self._acquisition_views)}"
            self.result_acquisition.addItem(label)
            self.result_acquisition.setItemText(0, f"Latest ({label})")
            self.result_acquisition.show()
            if self.result_acquisition.currentIndex() == 0:
                self._show_acquisition(0)
        elif progress.view is not None:
            self._show_result(progress.view)

    @Slot(int)
    def _show_acquisition(self, index: int):
        if self._acquisition_views and 0 <= index <= len(self._acquisition_views):
            view_index = -1 if index == 0 else index - 1
            self._render(self._acquisition_views[view_index])

    def _show_result(self, view):
        if isinstance(view, VolumeView):
            self.result_navigation.show_volume(view)
        else:
            self._render(view)

    def _render(self, view):
        if view.figure is not None:
            self._render_figure(view.figure)
        elif view.denoised_image is not None:
            self._render_comparison(view.image, view.denoised_image, view.snraware_qc,
                                    q_corrected=view.q_corrected_image)
        elif view.image is not None:
            self._render_image(view.image)
        else:
            self._render_curves(view.curves)
        self._show_effective_sampling(view.effective_sampling if self.workflow is self._result_workflow else None)
        self.result_label.setText(view.detail)
        self.result_label.setVisible(bool(view.detail))

    def _show_effective_sampling(self, sampling):
        fields = (self.bandwidth_label, self.acq_time_label)
        for index, (field, unit) in enumerate(zip(fields, ("kHz", "ms"), strict=True)):
            hint = self.estimates_form.labelForField(field).toolTip()
            if sampling is not None:
                hint += f"\nEffective: {sampling[index]:.8g} {unit}"
            field.setToolTip(hint)

    @Slot(object)
    def _complete(self, completed: CompletedRun):
        if self._worker is not None and self._worker.control.requested:
            self._fail(f"The acquisition finished before it could be stopped. {completed.result.detail}")
            return
        result = completed.result
        self._active_success = True
        if result.window_series is not None:
            self.result_navigation.show_window_series(result.window_series)
        elif result.overview is not None:
            self.result_navigation.show_summaries(
                ((result.overview, result.view), *result.additional_overviews),
                replace_acquisitions=result.replace_acquisitions,
                initial_summary=result.initial_summary,
            )
        elif not (self._acquisition_views or self.result_navigation.has_acquisitions
                  or self.result_navigation.has_volume_series):
            self._show_result(result.view)
        self._set_progress(100)
        self.status_label.setText(result.detail)
        self.status_label.setToolTip("")
        if (result.starting_values is not None or result.calibration
                or (result.calibration_choices is not None and result.calibration_choices.options)):
            self._accepted_run = completed
            if result.calibration_choices is not None:
                self.calibration_choice.addItems([name for name, _ in result.calibration_choices.options])
            self._refresh_calibration()

    def _selected_calibration(self):
        run = self._accepted_run
        if run is None:
            return ()
        choices = run.result.calibration_choices
        if choices is None:
            return run.result.calibration
        index = self.calibration_choice.currentIndex() - 1
        if self.result_navigation.mode.currentText() == choices.overview and 0 <= index < len(choices.options):
            return (choices.options[index][1],)
        return ()

    @Slot()
    def _refresh_calibration(self):
        run = self._accepted_run
        if run is None:
            return
        if run.result.starting_values is not None:
            self.save_button.setText("Save starting values…")
            self.save_button.show()
            self.save_button.setEnabled(self._worker is None)
            return
        choices = run.result.calibration_choices
        if choices is not None:
            visible = bool(choices.options) and self.result_navigation.mode.currentText() == choices.overview
            self.calibration_choice.setVisible(visible)
            self.save_button.setVisible(visible)
        fields = self._selected_calibration()
        self.save_button.setEnabled(self._worker is None and bool(fields))
        lines = [format_calibration_review(field.key, getattr(run.scanner, field.key), proposed=field.value)
                 for field in fields]
        self.review_label.setText("\n".join(lines))
        self.review_label.setVisible(bool(lines))

    @Slot(str)
    def _fail(self, message):
        message = mrd_notice(message, self._active_mrd)
        for partial in (f"{STOPPED_BY_USER} Partial MRD: ", f"{STOPPED_BY_USER} Partial MRD at "):
            if message.startswith(partial):
                filename = message.removeprefix(partial)
                message = f"{STOPPED_BY_USER} · Partial MRD saved to {filename}"
                break
        self._active_failure = message
        self._set_progress(max(0, self.progress_bar.value()))
        stopped = self._worker is not None and self._worker.control.requested
        summary = error_summary(message)
        self.status_label.set_error(summary if stopped else f"Failed: {summary}")
        self.status_label.setToolTip("")
        self.error_details_button.setVisible(
            not stopped or self._worker.control.stop_error is not None or summary != message.strip()
        )
        if self._charts and not self._acquisition_views:
            detail = self.result_label.text()
            self.result_label.setText(f"Partial result · {detail}" if detail else "Partial result")
            self.result_label.show()

    @Slot()
    def _show_error_details(self):
        if self._active_failure:
            show_error_details(self, self._active_failure)

    @Slot()
    def _worker_finished(self):
        worker = self._worker
        worker.wait()
        self._timer.stop()
        if self._timing is not None:
            self._timing = replace(self._timing, expected_end=None, pending_s=0.0)
        if self._acquisition_timing is not None:
            self._acquisition_timing = replace(self._acquisition_timing, phase="ended", started_at=None, expected_end=None)
        self._update_elapsed()
        self._worker = None
        job, self._active_job = self._active_job, None
        self.stop_button.setEnabled(False)
        if worker.control.stop_error is not None:
            self._board_ready = False
            self.board_status.setText("Stop unconfirmed. Initialize MaRCoS before running again.")
            self.board_status.setToolTip(worker.control.stop_error)
        elif worker.control.stop_confirmed:
            self.board_status.setText("MaRCoS idle. Ready to run.")
            self.board_status.setToolTip("")
        self.connect_board.setEnabled(self._acquisition_control)
        self.history.set_running(None)
        interrupted = not self._active_success or worker.control.requested
        stream, self._active_snraware_stream = self._active_snraware_stream, None
        if stream is not None:
            stream.finish(not interrupted)
        if interrupted:
            stopped = worker.control.requested and worker.control.stop_error is None and self._active_failure.startswith((
                STOPPED_BY_USER, "MaRCoS stop confirmed.", "Acquisition stopped before ",
                "The acquisition finished before it could be stopped.",
            ))
            status = "Stopped" if stopped else "Failed"
            detail = self._active_failure or (
                "The acquisition finished before it could be stopped."
                if self._active_success else "The run ended without a result."
            )
            self._interrupted_runs.append(InterruptedRun(job, status, detail, self._active_mrd))
        elif stream is None and job.snraware and self._active_mrd is not None:
            self._queue_snraware(self._active_mrd, resource=job.snraware_resource)
        if self._queued_jobs:
            if interrupted:
                self._queue_hold = "interrupted"
            elif job.pause_for_calibration and self._accepted_run is not None:
                self._queue_hold = "calibration"
        if self._queue_hold is not None or (interrupted and self._active_mrd is None):
            self.session_tabs.setCurrentWidget(self.queue_panel)
        worker.deleteLater()
        self._refresh_calibration()
        self._refresh_queue()
        if self._queued_jobs and self._queue_hold is None:
            QTimer.singleShot(0, self, self._advance_queue)

    def _queue_snraware(self, path: Path, stream: _LiveSnrawareStream | None = None,
                        *, resource: str | None = None):
        self._snraware_jobs.append((path, stream, resource))
        self._update_snraware_status(path, "SNRAware queued…")
        self._advance_snraware()

    def _advance_snraware(self):
        if self._snraware_worker is not None or not self._snraware_jobs:
            return
        path, stream, resource = self._snraware_jobs.popleft()
        options = {"t1_stream": stream} if isinstance(stream, T1SnrawareStream) else {"adc_stream": stream}
        worker = SnrawareWorker(path, self, resource=resource, **options)
        self._snraware_worker = worker
        worker.status.connect(self._update_snraware_status)
        worker.comparison.connect(self._add_snraware_comparison)
        worker.finished.connect(self._snraware_finished)
        worker.start()

    @Slot(object, str)
    def _update_snraware_status(self, path, message):
        message = mrd_notice(message, path)
        self.history.set_snraware_status(path, message)
        if self._displayed_mrd == path:
            self.snraware_status.setText(message)
            self.snraware_status.show()

    @Slot(object, object, object)
    def _add_snraware_comparison(self, path, key, comparison):
        comparisons = self.history.add_snraware_comparison(path, key, comparison)
        if self._displayed_mrd == path:
            self.result_navigation.show_snraware(comparisons)

    @Slot()
    def _snraware_finished(self):
        worker, self._snraware_worker = self._snraware_worker, None
        worker.wait()
        worker.deleteLater()
        if self._closing_snraware:
            QTimer.singleShot(0, self, self.close)
        else:
            self._advance_snraware()

    @Slot(object)
    def _update_timing(self, timing: TimingUpdate):
        self._timing = timing
        if (self._acquisition_timing is None and timing.active_since is not None and self._worker is not None
                and not self._worker.control.requested):
            self.status_label.setText("Running…")
        self._update_elapsed()

    @Slot(object)
    def _update_acquisition_timing(self, timing: AcquisitionTiming):
        self._acquisition_timing = timing
        if (self._worker is not None and not self._worker.control.requested
                and not self._active_success and not self._active_failure and timing.phase != "ended"):
            if self._result_workflow.preset_id == "t1_map":
                ti_ms = self._active_job.values["inversion_times_s"][timing.index] * 1000
                label = f"image {timing.index + 1} of {timing.total} · TI = {ti_ms:.7g} ms"
                map_suffix = " and fitting T₁ map" if timing.index + 1 == timing.total else ""
            else:
                label = f"Image {'AB'[timing.index]}"
                map_suffix = " and field map" if timing.index == 1 else ""
            messages = {
                "preparing": f"Preparing {label}…",
                "starting": f"Starting {label}…",
                "running": f"Running {label}…",
                "processing": f"Reconstructing {label}{map_suffix}…",
            }
            self.status_label.setText(messages[timing.phase])
        self._update_elapsed()

    def _update_image_elapsed(self, timing: AcquisitionTiming, now: float, stopping: bool):
        t1_map = self._result_workflow.preset_id == "t1_map"
        if timing.started_at is not None:
            text = f"Elapsed: {_format_run_time(max(0.0, now - timing.started_at))}"
            if timing.expected_end is not None and not stopping:
                remaining = max(0.0, timing.expected_end - now)
                text += f"  ·  Remaining: {_format_run_time(remaining)}"
        elif t1_map:
            if timing.phase == "ended" and timing.elapsed_s:
                text = f"Total acquisition: {_format_run_time(sum(timing.elapsed_s))}"
            elif timing.elapsed_s:
                text = f"Image {len(timing.elapsed_s)} of {timing.total}: {_format_run_time(timing.elapsed_s[-1])}"
            else:
                text = "Elapsed: —"
        else:
            text = "  ·  ".join(f"Image {letter}: {_format_run_time(seconds)}"
                                for letter, seconds in zip("AB", timing.elapsed_s)) or "Elapsed: —"
        self.elapsed_label.setText(text)
        if t1_map:
            preparation = (f"image {len(timing.preparation_s)} of {timing.total}: "
                           f"{_format_run_time(timing.preparation_s[-1])}") if timing.preparation_s else ""
        else:
            preparation = "  ·  ".join(f"{letter}: {_format_run_time(seconds)}"
                                       for letter, seconds in zip("AB", timing.preparation_s))
        self.preparation_label.setText(f"Preparation {preparation}" if preparation else "")
        self.preparation_label.setVisible(bool(preparation))

    def _update_elapsed(self):
        now = monotonic()
        stopping = self._worker is not None and self._worker.control.requested
        if self._acquisition_timing is not None:
            self._update_image_elapsed(self._acquisition_timing, now, stopping)
        else:
            timing = self._timing
            elapsed_s = timing.elapsed_s(now) if timing is not None else None
            text = f"Elapsed: {_format_run_time(now - self._started if elapsed_s is None else elapsed_s)}"
            if (elapsed_s is not None and (timing.expected_end is not None or timing.pending_s > 0) and not stopping):
                text += f"  ·  Remaining: {_format_run_time(timing.remaining_s(now))}"
            self.elapsed_label.setText(text)
        self._refresh_queue_estimate(now)

    @Slot(float)
    def _update_preparation(self, seconds: float):
        self._preparation_s += seconds
        self.preparation_label.setText(f"Preparation: {self._preparation_s:.3f} s")
        self.preparation_label.show()

    def _save(self):
        run = self._accepted_run
        if run is None or self._worker is not None:
            return
        starting_values = run.result.starting_values
        fields = self._selected_calibration()
        if starting_values is not None:
            changes = review_raw_starting_values(self, run.scanner, starting_values)
            if not changes:
                return
            if self._accepted_run is not run or self._worker is not None:
                QMessageBox.warning(self, "Scanner profile", "The acquisition result changed before saving.")
                return
        else:
            changes = {field.key: field.value for field in fields}
            if not changes:
                return
        try:
            save_calibration(run.profile, expected=run.snapshot, changes=changes)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            QMessageBox.critical(self, "Scanner profile", str(error))
            return
        self._accepted_run = None
        self.save_button.setEnabled(False)
        if starting_values is not None:
            self.save_button.hide()
            self.status_label.setText(f"Starting values saved to {repository_path_text(run.profile)}")
            return
        if run.result.calibration_choices is not None:
            self.calibration_choice.hide()
            self.save_button.hide()
        self.status_label.setText(f"Calibration saved to {repository_path_text(run.profile)}")
        self.review_label.setText("\n".join(format_calibration_review(field.key, field.value)
                                           for field in fields))
        if self._queue_hold == "calibration":
            self._continue_queue()

    def closeEvent(self, event):
        from .sequence_preview import SequencePreviewDialog

        for preview in self.findChildren(SequencePreviewDialog):
            if preview.export_in_progress:
                preview.raise_()
                preview.activateWindow()
                event.ignore()
                return
        self._status_start.stop()
        if self._expected_board_digest is not None:
            self._initializer.kill()
            event.accept()
        elif self._initializer.state() != QProcess.ProcessState.NotRunning:
            self.board_status.setText("MaRCoS initialization is still running.")
            event.ignore()
        elif self._worker is not None:
            self.status_label.setText("The acquisition is still running.")
            event.ignore()
        else:
            event.accept()
        if event.isAccepted() and self._snraware_worker is not None:
            self._closing_snraware = True
            self._snraware_jobs.clear()
            self._snraware_worker.cancel.set()
            self.run_button.setEnabled(False)
            self.connect_board.setEnabled(False)
            self.snraware_status.setText("Stopping SNRAware…")
            self.snraware_status.show()
            event.ignore()
        if event.isAccepted():
            self._queued_jobs.clear()
            self.history.shutdown()
            self._reset_charts()
