"""Launch the desktop acquisition interface."""

import argparse
import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from run_settings import load_run_settings, resolve_repository_path

from .window import MainWindow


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
    application = QApplication(sys.argv[:1])
    application_name = "MaRLIS TX streaming"
    application.setApplicationName(application_name)
    try:
        settings = load_run_settings(args.config)
        if settings.controller != "marcos":
            raise ValueError("Set run.controller to marcos in the run configuration to use the desktop GUI.")
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, "MaRLIS", str(error))
        return 1
    preferences = QSettings(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, "QA", application_name)
    window = MainWindow(settings, controller_settings=args.controller_settings, spectrum_sign=args.spectrum_to_rf_sign,
                        deployment_directory=args.deployment_directory, preferences=preferences)
    window.setWindowTitle(application_name)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
