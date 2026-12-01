"""Choose external Pulseq sources and review the folder scan counts."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHeaderView, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from sequences.external.pulseq_file import pulseq_files_in_folder


def choose_pulseq_path(parent, text: str, *, directory: bool) -> str | None:
    """Open a file or directory chooser from the current field's location."""
    try:
        current = Path(text).expanduser() if text else Path.home()
        start = current if current.is_dir() else current.parent
    except (OSError, RuntimeError, ValueError):
        start = Path.home()
    dialog = QFileDialog(parent)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    dialog.setDirectory(str(start if start.is_dir() else Path.home()))
    if directory:
        dialog.setWindowTitle("Select Pulseq folder")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly)
    else:
        dialog.setWindowTitle("Select Pulseq file")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilter("Pulseq files (*.[sS][eE][qQ])")
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            files = dialog.selectedFiles()
            return files[0] if files else None
        return None
    finally:
        dialog.deleteLater()


def existing_pulseq_file(text: str | Path) -> Path:
    """Return the absolute path of an existing .seq file."""
    try:
        path = Path(text).expanduser().resolve(strict=True)
        if path.suffix.lower() == ".seq" and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise ValueError(f"Choose an existing Pulseq (.seq) file. {text}")


class PulseqFolderReview(QDialog):
    """List the folder's .seq files in the order they will enter the queue."""

    def __init__(self, folder: str, parent=None):
        files = list(pulseq_files_in_folder(folder))

        super().__init__(parent)
        self.setWindowTitle("Review Pulseq files")
        self.resize(520, 380)
        self.files = files
        self.table = QTableWidget(len(files), 2)
        self.table.setAccessibleName("Pulseq files and scan counts")
        self.table.setHorizontalHeaderLabels(["Pulseq file", "Scans"])
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for row, path in enumerate(files):
            name = QTableWidgetItem(path.name)
            name.setToolTip(str(path))
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, name)
            scans = QSpinBox()
            scans.setAccessibleName(f"Scans for {path.name}")
            scans.setRange(1, 2_147_483_647)
            self.table.setCellWidget(row, 1, scans)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        add = buttons.addButton("Add to queue", QDialogButtonBox.ButtonRole.AcceptRole)
        add.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addWidget(buttons)

    def entries(self) -> list[tuple[Path, int]]:
        """Validate all files before adding any jobs."""
        return [
            (existing_pulseq_file(path), self.table.cellWidget(row, 1).value())
            for row, path in enumerate(self.files)
        ]
