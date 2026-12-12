"""Synchronized orthogonal slices for reviewing and correcting the junction."""
import numpy as np
from qtpy.QtCore import QPoint, QSignalBlocker, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget
from scipy.ndimage import map_coordinates

from .junction import JunctionHeatmap
from .ray_pick import section_masks
from .stake import display_block
from .stake_ellipse_editor import SLICE_NAVIGATION, StakePreview


_HEAT_STOPS = [(18, 7, 42), (90, 22, 111), (175, 47, 105),
               (244, 115, 59), (252, 248, 169)]
_HEAT_COLORS = np.stack([
    np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_HEAT_STOPS)), channel)
    for channel in zip(*_HEAT_STOPS)
], axis=1).astype(np.uint8)


def heatmap_limits(scores):
    hi = float(scores.max())
    lo = float(np.percentile(scores, 5))
    return (lo if lo < hi else float(scores.min())), hi


def heatmap_slice(heatmap, axis, start, size, limits):
    """Interpolate only the displayed crop, on the same native grid as the scan."""
    coords = [(np.arange(s, s+n)-o)/heatmap.step for s, n, o in zip(start, size, heatmap.origin)]
    values = map_coordinates(heatmap.scores, np.meshgrid(*coords, indexing="ij"),
                             order=1, mode="nearest")
    # Allow for half a native voxel of rounding at either end of the score grid.
    pad = .5/heatmap.step
    valid = [(c >= -pad) & (c <= n-1+pad)
             for c, n in zip(np.ix_(*coords), heatmap.scores.shape)]
    lo, hi = limits
    levels = np.clip((values.astype(np.float64)-lo)/(hi-lo), 0, 1)
    rgb = _HEAT_COLORS[np.rint(255*levels.squeeze(axis)).astype(np.uint8)]
    rgb[~(valid[0] & valid[1] & valid[2]).squeeze(axis)] = 0
    return rgb


class ScrollSlice(StakePreview):
    scrolled = Signal(int)
    clicked = Signal(QPoint)

    def __init__(self):
        super().__init__()
        self.control_scrolled.connect(self.browse)
        self.wheel_delta = 0.

    def browse(self, steps):
        if self.wheel_delta*steps < 0:
            self.wheel_delta = 0.
        self.wheel_delta += steps
        count = int(self.wheel_delta)
        self.wheel_delta -= count
        if count:
            self.scrolled.emit(count)

    def mousePressEvent(self, event):
        if self.start_pan(event):
            return
        if event.button() == Qt.LeftButton:
            self.clicked.emit(event.pos())
            event.accept()
        else:
            super().mousePressEvent(event)

class JunctionSlice(QWidget):
    picked = Signal(object)

    def __init__(self, volume, axis, name, limits, masks, noise, *, heatmap=None,
                 score_limits=None, bounds=None, boundary=False):
        super().__init__()
        self.volume, self.axis = volume, axis
        self.plane_axes = tuple(i for i in range(3) if i != axis)
        self.name, self.limits, self.masks, self.noise = name, limits, masks, noise
        self.bounds, self.boundary = bounds, boundary
        self.zoom_level = 0.
        self.pan_offset = np.zeros(3)
        self.label = QLabel()
        self.image = ScrollSlice()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, volume.shape[axis]-1)
        self.image.scrolled.connect(lambda steps: self.slider.setValue(self.slider.value()+steps))
        self.image.zoomed.connect(self.zoom)
        self.image.panned.connect(lambda dy, dx: self.pan(self.image, dy, dx))
        self.image.clicked.connect(self.pick)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.image, 1)
        layout.addWidget(self.slider)
        self.image.resized.connect(self.display_raw)
        self.heatmap, self.score_limits = heatmap, score_limits
        if heatmap is not None:
            self.score_image = ScrollSlice()
            self.score_image.setAccessibleName(f"{name} junction heatmap")
            self.score_image.setToolTip(
                f"{SLICE_NAVIGATION}. Black: outside the score grid.")
            self.score_image.scrolled.connect(lambda steps: self.slider.setValue(self.slider.value()+steps))
            self.score_image.zoomed.connect(self.zoom)
            self.score_image.panned.connect(lambda dy, dx: self.pan(self.score_image, dy, dx))
            layout.addWidget(self.score_image, 1)
            self.score_image.resized.connect(self.display_score)

    def native_point(self, pos):
        if not self.image_rect.contains(pos):
            return
        row = (pos.y()-self.image_rect.top())*self.plane_shape[0]//self.image_rect.height()
        col = (pos.x()-self.image_rect.left())*self.plane_shape[1]//self.image_rect.width()
        point = list(self.cursor)
        i, k = self.plane_axes
        point[i], point[k] = int(self.start[i])+row, int(self.start[k])+col
        return tuple(point)

    def pick(self, pos):
        point = self.native_point(pos)
        if point is not None:
            self.picked.emit(point)

    def zoom(self, steps):
        level = max(0., min(6., self.zoom_level+steps))
        if level != self.zoom_level:
            self.zoom_level = level
            self.render(self.cursor, self.point)

    def pan(self, image, dy, dx):
        pixmap = image.pixmap()
        if pixmap is None or pixmap.isNull():
            return
        axes = list(self.plane_axes)
        self.pan_offset[axes] -= np.array([dy, dx])*self.plane_shape/[pixmap.height(), pixmap.width()]
        self.render(self.cursor, self.point)

    def render(self, cursor, point):
        self.cursor, self.point = cursor, point
        index = cursor[self.axis]
        with QSignalBlocker(self.slider):
            self.slider.setValue(index)
        axis_name = "ZYX"[self.axis]
        delta = index-point[self.axis]
        offset = f"{delta:+d} from junction" if delta else "at junction"
        self.label.setText(f"{self.name} · {axis_name}={index} ({offset})")
        # A local, native-resolution crop keeps long stacks readable and avoids
        # reading an entire XZ/YZ plane from disk on every scroll step.
        lo, hi = self.bounds if self.bounds is not None else (0, np.asarray(self.volume.shape))
        extent = hi-lo
        frame = extent if self.bounds is not None else np.minimum(extent, 321)
        size = np.maximum(1, np.rint(frame*2**(-self.zoom_level/2)).astype(int))
        base = np.asarray(cursor)-size//2
        start = np.clip(np.rint(base+self.pan_offset).astype(int), lo, hi-size)
        self.pan_offset = np.clip(self.pan_offset, np.minimum(0, lo-base), np.maximum(0, hi-size-base))
        start[self.axis], size[self.axis] = index, 1
        self.start = start
        plane = display_block(self.volume, self.masks, start, start+size, noise=self.noise)
        plane = plane.squeeze(axis=self.axis)
        lo, hi = self.limits
        gray = np.clip((plane.astype(np.float32)-lo)*(255/max(hi-lo, 1e-12)), 0, 255).astype(np.uint8)
        gray = np.ascontiguousarray(gray)
        h, w = gray.shape
        image = QImage(gray.data, w, h, gray.strides[0], QImage.Format_Grayscale8)
        self.raw_frame = image.copy()
        self.plane_shape = (h, w)
        self.display_raw()
        if self.heatmap is not None:
            rgb = heatmap_slice(self.heatmap, self.axis, start, size, self.score_limits)
            self.score_frame = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
            self.display_score()

    def display_raw(self):
        if not hasattr(self, "raw_frame"):
            return
        pixmap = self.marked_pixmap(self.raw_frame, self.image.size(), self.cursor, self.point)
        self.image_rect = self.image.style().itemPixmapRect(
            self.image.contentsRect(), self.image.alignment(), pixmap)
        self.image.setPixmap(pixmap)

    def display_score(self):
        if hasattr(self, "score_frame"):
            self.score_image.setPixmap(self.marked_pixmap(self.score_frame, self.score_image.size(),
                                                         self.cursor, self.point))

    def marked_pixmap(self, image, size, cursor, point):
        h, w = image.height(), image.width()
        pixmap = QPixmap.fromImage(image).scaled(size, Qt.KeepAspectRatio)
        painter = QPainter(pixmap)
        if self.boundary and self.axis != 0:
            y = int((cursor[0]-self.start[0]+.5)*pixmap.height()/h)
            painter.setPen(QPen(QColor("#5de5ff"), 2))
            painter.drawLine(0, y, pixmap.width(), y)
        marks = [(cursor, QColor("#5de5ff"))] if cursor != point else []
        if cursor[self.axis] == point[self.axis]:
            marks.append((point, QColor(0, 255, 0)))
        for marker, foreground in marks:
            row, col = np.delete(marker-self.start, self.axis)
            if not (0 <= row < h and 0 <= col < w):
                continue
            y = int((row+.5)*pixmap.height()/h)
            x = int((col+.5)*pixmap.width()/w)
            for color, width in ((Qt.black, 5), (foreground, 3)):
                painter.setPen(QPen(color, width))
                painter.drawLine(x-13, y, x+13, y)
                painter.drawLine(x, y-13, x, y+13)
        painter.end()
        return pixmap


class JunctionViews(QWidget):
    point_changed = Signal(object)

    def __init__(self, volume, point, limits, masks, noise, parent=None, *, editable=True,
                 heatmap: JunctionHeatmap | None = None):
        super().__init__(parent)
        self.initial_point = self.point = self.cursor = tuple(point)
        self.editable = editable
        masks = section_masks(masks, volume.shape[0])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row, 1)
        score_limits = heatmap_limits(heatmap.scores) if heatmap is not None else None
        self.planes = tuple(JunctionSlice(volume, axis, name, limits, masks, noise,
                                          heatmap=heatmap, score_limits=score_limits)
                            for axis, name in enumerate(("XY", "XZ", "YZ")))
        for plane in self.planes:
            row.addWidget(plane)
            plane.picked.connect(self.pick)
            plane.slider.valueChanged.connect(lambda value, axis=plane.axis: self.browse(axis, value))
        if score_limits is not None:
            lo, hi = score_limits
            legend = QLabel(f"Junction heatmap · purple: ≤ {lo:.3g} · yellow: {hi:.3g} (peak score)")
            legend.setAlignment(Qt.AlignCenter)
            layout.addWidget(legend)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        reset = QPushButton("Reset slices to junction")
        reset.clicked.connect(self.reset)
        buttons.addWidget(reset)
        if editable and heatmap is not None:
            restore = QPushButton("Restore model proposal")
            restore.clicked.connect(lambda: self.pick(self.initial_point))
            buttons.addWidget(restore)
        self.render()

    def render(self):
        for plane in self.planes:
            plane.render(self.cursor, self.point)

    def browse(self, axis, value):
        cursor = list(self.cursor)
        cursor[axis] = value
        self.cursor = tuple(cursor)
        self.render()

    def pick(self, point):
        self.cursor = point
        if self.editable:
            self.point = point
            self.point_changed.emit(point)
        self.render()

    def reset(self):
        self.cursor = self.point
        self.render()
