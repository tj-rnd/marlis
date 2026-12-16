"""Show startup progress and coalesce concurrent launches of this checkout."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from logging import getLogger
from os.path import normcase
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QThread, QTimer, Qt, Slot
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QProgressBar, QVBoxLayout, QWidget


class StartupGuard(QObject):
    def __init__(self, checkout: Path):
        super().__init__()
        local_data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        if not local_data:
            raise OSError("MaRLIS needs a local application data directory.")
        directory = Path(local_data).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        checkout_id = normcase(str(checkout.resolve()))
        identity = sha256(f"{normcase(str(directory))}\n{checkout_id}".encode()).hexdigest()[:24]
        self._lock = QLockFile(str(directory / f"marlis-{identity}.lock"))
        self._lock.setStaleLockTime(0)
        self._acquisition_lock = QLockFile(str(directory / "acquisition-control.lock"))
        self._acquisition_lock.setStaleLockTime(0)
        self._activation = directory / f"marlis-{identity}.activate"
        self._activation_timer = QTimer(self)
        self._activation_timer.setInterval(200)
        self._activation_timer.timeout.connect(self._activate)
        self.window: QWidget | None = None

    def claim(self) -> bool:
        """Reserve startup, or bring the existing loading window forward."""
        if self._lock.tryLock(0):
            self._activation_timer.start()
            return True
        if self._lock.error() != QLockFile.LockError.LockFailedError:
            raise OSError("Could not reserve the MaRLIS desktop for this checkout.")

        self._activation.touch()
        return False

    @Slot()
    def _activate(self) -> None:
        try:
            self._activation.unlink()
        except FileNotFoundError:
            return
        except OSError:
            # A second launch may still have the file open. Retry on the next tick.
            return
        if self.window is None:
            return
        if self.window.isMinimized():
            self.window.showNormal()
        self.window.raise_()
        self.window.activateWindow()
        if not self.window.isActiveWindow():
            QApplication.alert(self.window, 2000)

    @contextmanager
    def acquisition_control(self) -> Iterator[bool]:
        """Reserve acquisition controls for one window for its full lifetime."""
        owns_control = self._acquisition_lock.tryLock(0)
        try:
            yield owns_control
        finally:
            if owns_control:
                self._acquisition_lock.unlock()

    def close(self) -> None:
        self._activation_timer.stop()
        self.window = None
        if self._lock.isLocked():
            self._lock.unlock()


class LoadingWindow(QDialog):
    def __init__(self):
        super().__init__(None, Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint)
        self.setWindowTitle("MaRLIS")
        self.setMinimumWidth(310)
        content = QVBoxLayout(self)
        content.addWidget(QLabel("Loading MaRLIS…"))
        progress = QProgressBar()
        progress.setRange(0, 0)
        content.addWidget(progress)

    def reject(self) -> None:
        # Keep the startup window visible until it can hand over to the desktop.
        pass


class SequenceImports(QThread):
    """Load scientific dependencies without constructing Qt widgets."""

    def __init__(self):
        super().__init__()
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            # Importing PyPulseq pulls in SciPy and Matplotlib. The application
            # selects plot widgets on the GUI thread after this worker finishes.
            import_module("pypulseq")
        except Exception as error:
            self.error = error
            return

        try:
            # Prime the module used by the first Run without creating a controller.
            import_module("control_system.marcos.adapter")
        except Exception:
            # History remains usable when the acquisition client cannot be loaded.
            getLogger(__name__).debug("MaRCoS adapter unavailable during startup", exc_info=True)
