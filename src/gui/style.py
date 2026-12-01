"""Apply the desktop palette and visible control boundaries."""

from PySide6.QtGui import QColor, QPalette


_CONTROLS = """
QPushButton, QComboBox, QLineEdit {
    border: 1px solid #697989;
    border-radius: 5px;
    background: #ffffff;
    color: #13283b;
}
QPushButton { padding: 5px 11px; }
QPushButton:hover, QComboBox:hover { background: #f0f4f8; border-color: #405a72; }
QPushButton:pressed, QComboBox:on { background: #e2eaf2; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus {
    border: 2px solid #173c62;
}
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled {
    background: #f0f2f5;
    color: #606d7b;
    border: 1px solid #a4afbb;
}
QPushButton[tabHeaderAction="true"] {
    padding: 0 11px;
    min-height: 1.2em;
}
QPushButton[tabHeaderAction="true"]:enabled {
    background: #f6f8fa;
    border-color: #a6b7c7;
    color: #364d62;
}
QPushButton[tabHeaderAction="true"]:enabled:hover {
    background: #edf2f6;
    border-color: #8493a2;
}
QPushButton[tabHeaderAction="true"]:enabled:pressed { background: #e4ebf2; }
QPushButton[tabHeaderAction="true"]:enabled:focus { border-color: #647e95; }
QPushButton#runButton:enabled {
    background: #164876;
    color: #ffffff;
    border-color: #0d3358;
    font-weight: bold;
}
QPushButton#runButton:enabled:hover { background: #205c90; }
QPushButton#runButton:enabled:pressed { background: #103a61; }
QPushButton#runButton:enabled:focus { border: 2px solid #c9e1f7; }
QComboBox {
    padding: 4px 22px 4px 7px;
    combobox-popup: 0;
}
QComboBox QAbstractItemView {
    border: 1px solid #697989;
    background: #ffffff;
    color: #13283b;
    selection-background-color: #164876;
    selection-color: #ffffff;
}
QComboBox QAbstractItemView::item:selected {
    background: #164876;
    color: #ffffff;
}
QLineEdit {
    padding: 3px 6px;
    selection-background-color: #164876;
    selection-color: #ffffff;
}
QLineEdit[importReview="true"] { background: #fff4df; border-color: #98631e; }
QSlider::groove:horizontal {
    height: 3px;
    background: #8493a2;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #52697f;
    border: 1px solid #405a72;
    border-radius: 6px;
    width: 13px;
    margin: -5px 0;
}
QSlider::handle:horizontal:focus { border: 2px solid #c9e1f7; }
QSlider::handle:horizontal:disabled { background: #aab4bf; border-color: #697786; }
QProgressBar {
    min-height: 6px;
    max-height: 6px;
    border: 1px solid #a4afbb;
    border-radius: 4px;
    background: #e3e9ef;
}
QProgressBar::chunk { background: #205c90; border-radius: 3px; }
QFrame#setupPanel, QScrollArea#inputPanel, QFrame#estimatesPanel {
    border: 1px solid #d6dee6;
    border-radius: 8px;
    background: #fafbfc;
}
QLabel[estimateValue="true"] {
    padding: 3px 6px;
    background: #eef2f6;
    border: 1px solid #c4cfd9;
    border-radius: 4px;
}
QFrame#runPanel {
    border: 1px solid #a6b7c7;
    border-radius: 8px;
    background: #ffffff;
}
QFrame#runPanel QLabel { font-weight: bold; }
QFrame#runPanel QComboBox { padding-top: 6px; padding-bottom: 6px; }
QFrame#runPanel QPushButton#runButton { min-width: 64px; padding-top: 7px; padding-bottom: 7px; }
QSplitter#sessionSplitter::handle:vertical {
    background: #c8d3dd;
    border-top: 3px solid #f3f5f7;
    border-bottom: 3px solid #f3f5f7;
}
QSplitter#sessionSplitter::handle:vertical:hover { background: #71879a; }
QWidget#parameterFields { background: #fafbfc; }
QFrame#calibrationBadge, QLabel#qaBadge {
    background: #e7edf3;
    border-radius: 8px;
}
QFrame#calibrationBadge QLabel, QLabel#qaBadge { color: #364d62; }
QLabel#qaBadge { padding: 3px 8px; }
QCheckBox#snrawareCheck {
    border-left: 2px solid #008575;
    padding: 4px 8px;
    spacing: 5px;
    color: #115e55;
}
QCheckBox#snrawareCheck:disabled { color: #606d7b; border-left-color: #a4afbb; }
QLabel#snrawareStatus { color: #115e55; }
"""


def apply_window_style(window):
    palette = window.palette()
    for role, color in (
        (QPalette.ColorRole.Window, "#f3f5f7"),
        (QPalette.ColorRole.WindowText, "#13283b"),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.AlternateBase, "#e4edf6"),
        (QPalette.ColorRole.Text, "#13283b"),
        (QPalette.ColorRole.Button, "#ffffff"),
        (QPalette.ColorRole.ButtonText, "#13283b"),
        (QPalette.ColorRole.Mid, "#647e95"),
        (QPalette.ColorRole.Highlight, "#164876"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.PlaceholderText, "#4c5d70"),
    ):
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText, QPalette.ColorRole.Text):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#566270"))
    window.setPalette(palette)
    window.setStyleSheet(_CONTROLS)
