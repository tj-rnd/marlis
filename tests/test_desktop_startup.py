"""Regression checks for the desktop startup before the acquisition window opens."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QLabel

from gui.startup import LoadingWindow, StartupGuard


class DesktopStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.application = QApplication.instance() or QApplication([])

    def test_loading_window_copy_is_english(self):
        loading = LoadingWindow()
        self.assertEqual(loading.windowTitle(), "MaRLIS")
        self.assertEqual(loading.findChild(QLabel).text(), "Loading MaRLIS\u2026")

    def test_importing_entry_point_defers_scientific_and_window_imports(self):
        subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; import gui.__main__; "
             "assert {'pypulseq', 'gui.window', 'control_system.marcos.adapter'}.isdisjoint(sys.modules)"],
            check=True,
        )

    def test_duplicate_activates_loading_window_and_other_checkout_can_start(self):
        with TemporaryDirectory() as local_data, patch("gui.startup.QStandardPaths") as paths:
            paths.writableLocation.return_value = local_data
            checkout = Path(local_data) / "streaming"
            owner = StartupGuard(checkout)
            duplicate = StartupGuard(checkout)
            other_checkout = StartupGuard(Path(local_data) / "other")
            try:
                owner.window = Mock()
                owner.window.isMinimized.return_value = True
                owner.window.isActiveWindow.return_value = True

                self.assertTrue(owner.claim())
                self.assertFalse(duplicate.claim())
                self.assertTrue(other_checkout.claim())

                owner._activate()
                owner.window.showNormal.assert_called_once_with()
                owner.window.activateWindow.assert_called_once_with()
                owner._activate()
                owner.window.activateWindow.assert_called_once_with()

                # Showing the first desktop releases only the startup guard.
                owner.close()
                self.assertTrue(duplicate.claim())
            finally:
                other_checkout.close()
                duplicate.close()
                owner.close()

    def test_acquisition_control_outlives_startup_and_excludes_later_windows(self):
        with TemporaryDirectory() as local_data, patch("gui.startup.QStandardPaths") as paths:
            paths.writableLocation.return_value = local_data
            checkout = Path(local_data) / "streaming"
            first, second, third = (StartupGuard(checkout) for _ in range(3))
            self.assertTrue(first.claim())
            try:
                with first.acquisition_control() as first_can_run:
                    self.assertTrue(first_can_run)
                    first.close()
                    self.assertTrue(second.claim())
                    with second.acquisition_control() as second_can_run, third.acquisition_control() as third_can_run:
                        self.assertFalse(second_can_run)
                        self.assertFalse(third_can_run)
                    second.close()
                with third.acquisition_control() as next_can_run:
                    self.assertTrue(next_can_run)
            finally:
                first.close()
                second.close()
                third.close()

    def test_secondary_window_rejects_acquisition_and_board_initialization(self):
        from gui.window import MainWindow
        from run_settings import RunSettings

        with (
            TemporaryDirectory() as temporary,
            patch("gui.window.status_command") as status,
            patch("gui.window.initialization_command") as initialize,
            patch("gui.window.RunWorker") as worker,
        ):
            root = Path(temporary)
            profile = root / "scanner.toml"
            profile.write_text(
                "[scanner]\n"
                "larmor_hz = 2000000.0\n"
                "rf_full_scale_hz = 9000.0\n"
                "gradient_full_scale_t_per_m = [0.02, 0.03, 0.04]\n"
                "shims_mt_per_m = [0.0, 0.0, 0.0]\n",
                encoding="utf-8",
            )
            settings = RunSettings(controller="marcos", data_dir=root)
            primary = MainWindow(
                settings, profile=profile, presets_directory=root,
                preferences=QSettings(str(root / "primary.ini"), QSettings.Format.IniFormat),
            )
            secondary = MainWindow(
                settings, profile=profile, presets_directory=root, acquisition_control=False,
                preferences=QSettings(str(root / "secondary.ini"), QSettings.Format.IniFormat),
            )
            try:
                primary._status_start.stop()
                primary._finish_initializer("MaRCoS ready", ready=True)
                self.assertTrue(primary.run_button.isEnabled())
                self.assertTrue(primary.connect_board.isEnabled())
                self.assertFalse(secondary._status_start.isActive())

                # Even a ready notification cannot give a secondary window control.
                secondary._finish_initializer("MaRCoS ready", ready=True)
                self.assertFalse(secondary.run_button.isEnabled())
                self.assertFalse(secondary.connect_board.isEnabled())
                secondary._check_board_status()
                secondary._connect_red_pitaya()
                secondary._run()
                secondary._start_job(None)
                status.assert_not_called()
                initialize.assert_not_called()
                worker.assert_not_called()
            finally:
                secondary.close()
                primary.close()

    def test_stop_status_reports_partial_mrd_and_preserves_a_real_error(self):
        from gui.window import MainWindow

        window = Mock()
        window._worker.control.requested = True
        window._worker.control.stop_error = None
        window._active_mrd = None
        window._charts = []
        window.progress_bar.value.return_value = 12

        path = Path.cwd() / "scan data" / "spds_20261215_171911.mrd"
        for partial in ("Partial MRD: ", "Partial MRD at "):
            with self.subTest(partial=partial):
                MainWindow._fail(window, f"Acquisition stopped by user {partial}{path}")
                expected = f"Acquisition stopped by user \u00b7 Partial MRD saved to {path.name}"
                window.status_label.set_error.assert_called_with(expected)
                window.error_details_button.setVisible.assert_called_with(False)
        diagnostic = "TX streaming gradient serializer did not confirm idle during software park"
        window._worker.control.stop_error = diagnostic
        MainWindow._fail(window, f"{diagnostic} Partial MRD: {path}")
        expected = f"{diagnostic} Partial MRD: {path.name}"
        window.status_label.set_error.assert_called_with(expected)
        window.error_details_button.setVisible.assert_called_with(True)
        with patch("gui.window.show_error_details") as show_details:
            MainWindow._show_error_details(window)
        show_details.assert_called_once_with(window, expected)

    def test_failed_run_shortens_all_mrd_notice_formats(self):
        from gui.window import MainWindow

        window = Mock()
        window._worker.control.requested = False
        window._active_mrd = None
        window._charts = []
        window.progress_bar.value.return_value = 0
        path = Path.cwd() / "data folder" / "scan.MRD"
        summary = "Reconstruction failed."
        for label in ("Partial MRD:", "Partial MRD at", "Saved MRD:", "MRD saved to", "MRD:"):
            with self.subTest(label=label):
                MainWindow._fail(window, f"{summary}\nProcessing interrupted. {label} {path}")
                expected = f"{summary}\nProcessing interrupted. {label} {path.name}"
                window.status_label.set_error.assert_called_with(f"Failed: {summary}")
                window.error_details_button.setVisible.assert_called_with(True)
                with patch("gui.window.show_error_details") as show_details:
                    MainWindow._show_error_details(window)
                show_details.assert_called_once_with(window, expected)

    def test_mrd_import_history_and_snraware_errors_show_only_filename(self):
        from gui.history import _HistoryViewer
        from gui.window import MainWindow

        path = Path.cwd() / "data folder" / "scan.mrd"
        error = FileNotFoundError(2, "File not found", str(path))
        detail = str(FileNotFoundError(2, "File not found", path.name))
        window = Mock()
        window.settings.data_dir = path.parent
        with (
            patch("gui.window.QFileDialog.getOpenFileName", return_value=(str(path), "")),
            patch("gui.window.read_mrd_header", side_effect=error),
            patch("gui.window.QMessageBox.warning") as warning,
        ):
            MainWindow._import_from_mrd(window)
        warning.assert_called_once_with(window, "Import from MRD", detail)

        viewer = Mock(path=path, _loading=path, _threshold_original=None, _refresh_pending=False)
        _HistoryViewer._finish_load(viewer, None, str(error))
        viewer.status.setText.assert_called_once_with(f"Could not read MRD: {detail}")
        _HistoryViewer._finish_map_save(viewer, path, str(error))
        viewer.threshold_status.setText.assert_called_once_with(f"Could not save map version: {detail}")

        window._displayed_mrd = path
        MainWindow._update_snraware_status(window, path, f"SNRAware unavailable: {error}")
        window.snraware_status.setText.assert_called_once_with(f"SNRAware unavailable: {detail}")
        window.history.set_snraware_status.assert_called_once_with(path, f"SNRAware unavailable: {detail}")

    def test_interrupted_mrd_queue_shows_filename_and_opens_full_path(self):
        from gui.run_queue import InterruptedRun, QueuePanel

        path = Path.cwd() / "data folder" / "scan.mrd"
        panel = QueuePanel()
        interrupted = InterruptedRun(Mock(label="RARE"), "Stopped", "Acquisition stopped by user", path)
        receiver = Mock()
        panel.open_requested.connect(receiver)
        try:
            panel.update_queue(None, [], None, [interrupted], board_ready=True)
            item = panel.items.topLevelItem(0)
            self.assertEqual(item.text(2), path.name)
            self.assertEqual(item.toolTip(2), path.name)
            panel.items.itemActivated.emit(item, 2)
            receiver.assert_called_once_with(path)
        finally:
            panel.close()
