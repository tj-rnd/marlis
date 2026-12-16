"""Launch the desktop acquisition interface."""

import argparse
from pathlib import Path
import sys

from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from run_settings import load_run_settings, resolve_repository_path

from .startup import StartupGuard, LoadingWindow, SequenceImports


def _open_desktop(
    application: QApplication, args: argparse.Namespace, startup: StartupGuard, *, acquisition_control: bool,
) -> int:
    loading = LoadingWindow()
    startup.window = loading
    loading.show()
    imports = SequenceImports()
    window = None

    def finish_startup() -> None:
        nonlocal window
        try:
            if imports.error is not None:
                raise imports.error
            settings = load_run_settings(args.config)
            if settings.controller != "marcos":
                raise ValueError("Set run.controller to marcos in the run configuration to use the desktop GUI.")

            from .window import MainWindow

            application_name = application.applicationName()
            preferences = QSettings(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, "QA", application_name)
            window = MainWindow(settings, controller_settings=args.controller_settings, spectrum_sign=args.spectrum_to_rf_sign,
                                deployment_directory=args.deployment_directory, preferences=preferences,
                                acquisition_control=acquisition_control)
        except Exception as error:
            QMessageBox.critical(loading, application.applicationDisplayName(), str(error))
            application.exit(1)
            return

        window.setWindowTitle(application.applicationDisplayName())
        window.show()
        loading.hide()
        startup.close()

    imports.finished.connect(finish_startup, Qt.ConnectionType.QueuedConnection)
    QTimer.singleShot(0, imports.start)
    try:
        return application.exec()
    finally:
        imports.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the MaRLIS desktop acquisition interface.")
    parser.add_argument("--config", type=resolve_repository_path,
                        help="Run configuration path, absolute or relative to the repository.")
    parser.add_argument("--controller-settings", type=resolve_repository_path,
                        help="Controller configuration path, absolute or relative to the repository.")
    parser.add_argument("--deployment-directory", type=resolve_repository_path,
                        help="Override the bundled MaRCoS artifacts with a directory of compatible artifacts and manifests.")
    parser.add_argument("--spectrum-to-rf-sign", type=int, choices=(-1, 1), default=-1,
                        help="Receiver sign for Find Larmor, SPDS and spgr (default: -1 for MaRCoS streaming).")
    args = parser.parse_args()
    if sys.platform == "win32":
        from ctypes import c_long, c_wchar_p, windll

        from .windows_identity import WINDOWS_APP_ID

        set_app_id = windll.shell32.SetCurrentProcessExplicitAppUserModelID
        set_app_id.argtypes = (c_wchar_p,)
        set_app_id.restype = c_long
        set_app_id(WINDOWS_APP_ID)

    application = QApplication(sys.argv[:1])
    application.setApplicationName("MaRLIS TX streaming")
    application.setApplicationDisplayName("MaRLIS")
    if sys.platform.startswith("linux"):
        application.setDesktopFileName("marlis-tx-streaming")
    application.setWindowIcon(QIcon(str(Path(__file__).with_name("marlis.ico"))))
    try:
        startup = StartupGuard(Path(__file__).resolve().parents[2])
    except OSError as error:
        QMessageBox.critical(None, application.applicationDisplayName(), str(error))
        return 1
    try:
        if not startup.claim():
            return 0
        with startup.acquisition_control() as acquisition_control:
            return _open_desktop(application, args, startup, acquisition_control=acquisition_control)
    except OSError as error:
        QMessageBox.critical(None, application.applicationDisplayName(), str(error))
        return 1
    finally:
        startup.close()


if __name__ == "__main__":
    raise SystemExit(main())
