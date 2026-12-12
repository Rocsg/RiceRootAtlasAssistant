"""Screen-aware sizing for wizard image editors."""
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QLabel, QSizePolicy


def maximizable(dialog):
    dialog.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
    dialog.setSizeGripEnabled(True)


def size_editor(dialog):
    maximizable(dialog)
    area = dialog.parentWidget().screen().availableGeometry()
    dialog.resize(round(area.width()*.88), round(area.height()*.86))


class PreviewLabel(QLabel):
    resized = Signal()

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(120, 90)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()
