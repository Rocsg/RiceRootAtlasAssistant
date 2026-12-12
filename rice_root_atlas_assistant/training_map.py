"""Anatomical legend with real, keyboard-accessible training buttons."""
from pathlib import Path

from qtpy.QtCore import QPointF, QRectF
from qtpy.QtGui import QColor, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QGridLayout, QWidget


class TrainingMap(QWidget):
    def __init__(self, rows):
        super().__init__()
        self.setAccessibleName("Rice plant training map")
        self.plant = QPixmap(str(Path(__file__).with_name("training_plant.png")))
        if self.plant.isNull():
            raise RuntimeError("The training plant image could not be loaded.")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(8, 8, 8, 8)
        self.grid.setColumnMinimumWidth(1, 180)
        self.grid.setColumnStretch(1, 1)
        self.setMinimumHeight(190)
        self.links = []
        for i, pair in enumerate(rows):
            for col, (button, anchor) in zip((0, 2), pair):
                self.grid.addWidget(button, i, col)
                if anchor is not None:
                    self.links.append((button, col, anchor))

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        area = self.grid.cellRect(0, 1)
        scale = min(area.width()/self.plant.width(), (self.height()-16)/self.plant.height())
        if scale <= 0:
            return
        w, h = self.plant.width()*scale, self.plant.height()*scale
        frame = QRectF(area.center().x()-w/2, (self.height()-h)/2, w, h)
        p.drawPixmap(frame, self.plant, QRectF(self.plant.rect()))
        for button, col, (x, y) in self.links:
            tip = QPointF(frame.left()+x*scale, frame.top()+y*scale)
            rect = button.geometry()
            end = QPointF(rect.right() if col == 0 else rect.left(), rect.center().y())
            for color, width in ((QColor(20, 20, 20, 190), 3), (QColor("#f4de99"), 1)):
                p.setPen(QPen(color, width))
                p.drawLine(tip, end)
            p.setBrush(QColor("#f4de99"))
            p.drawEllipse(tip, 2.5, 2.5)
