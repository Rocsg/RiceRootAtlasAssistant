"""Orthogonal review of the proposed shoot boundary."""
import numpy as np
from qtpy.QtCore import QPointF, Qt
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .junction_views import JunctionSlice
from .ray_pick import section_masks
from .shoot_transition import WIDTH_UM, search_bounds


class ScorePlot(QWidget):
    def __init__(self, lo, hi):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.z, self.scores = lo, {}
        self.setMinimumHeight(78)
        self.setToolTip("Scores for the sampled cuts. Dashed line: decision threshold 0.5.")
        self.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width, height = self.width()-36, self.height()-20

        def point(z, score):
            return QPointF(28+width*(z-self.lo)/max(1, self.hi-self.lo), 8+height*(1-score))

        for score in (0., .5, 1.):
            painter.setPen(QPen(QColor("#888888"), 1, Qt.DashLine if score == .5 else Qt.SolidLine))
            p = point(self.lo, score)
            painter.drawText(QPointF(1, p.y()+4), f"{score:g}")
            painter.drawLine(p, point(self.hi, score))
        painter.setPen(QPen(QColor("#45c9e8"), 1))
        painter.drawLine(point(self.z, 0), point(self.z, 1))
        painter.setPen(QPen(QColor("#df9d41"), 2))
        previous = None
        for z, score in sorted(self.scores.items()):
            current = point(z, score)
            painter.drawEllipse(current, 2, 2)
            if previous is not None:
                painter.drawLine(previous, current)
            previous = current
        painter.end()


class ShootViews(QWidget):
    def __init__(self, volume, t0, voxel_um, limits, masks, noise, z):
        super().__init__()
        self.t0 = t0
        self.voxel_um = voxel_um
        self.lo, self.hi = search_bounds(volume.shape[0], t0[0], voxel_um)
        self.anchor = tuple(np.rint(t0).astype(int))
        self.cursor = (self.lo if z is None else z, *self.anchor[1:])
        half = WIDTH_UM/(2*voxel_um)
        _, y, x = t0
        lower = np.clip(np.ceil([self.lo, y-half, x-half]).astype(int), 0, np.array(volume.shape)-1)
        upper = np.clip(np.floor([self.hi, y+half, x+half]).astype(int), lower, np.array(volume.shape)-1)
        self.lower, self.upper = lower, upper
        masks = section_masks(masks, volume.shape[0])
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        layout.addLayout(row, 1)
        self.planes = tuple(JunctionSlice(volume, axis, name, limits, masks, noise,
                                          bounds=(lower, upper+1), boundary=True)
                            for axis, name in enumerate(("XY", "XZ", "YZ")))
        for plane in self.planes:
            row.addWidget(plane)
            plane.slider.setRange(int(lower[plane.axis]), int(upper[plane.axis]))
            plane.slider.valueChanged.connect(lambda value, axis=plane.axis: self.browse(axis, value))
            plane.picked.connect(self.pick)
        self.position = QLabel()
        layout.addWidget(self.position)
        self.plot = ScorePlot(self.lo, self.hi)
        layout.addWidget(self.plot)
        self.render()

    @property
    def z(self):
        return self.cursor[0]

    def browse(self, axis, value):
        point = list(self.cursor)
        point[axis] = value
        self.pick(point)

    def pick(self, point):
        self.cursor = tuple(int(v) for v in np.clip(point, self.lower, self.upper))
        self.render()

    def render(self):
        for plane in self.planes:
            plane.render(self.cursor, self.anchor)
        self.position.setText(f"Boundary Z={self.z}  ·  "
                              f"{(self.z-self.t0[0])*self.voxel_um/1000:+.3f} mm above T0")
        self.plot.z = self.z
        self.plot.update()

    def show_proposal(self, proposal):
        self.plot.scores = proposal.scores
        self.plot.show()
        if proposal.z is not None:
            self.browse(0, proposal.z)
        else:
            self.plot.update()
