"""Drag handles for the wizard's single-slice ellipse editor."""
import numpy as np
from qtpy.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from qtpy.QtWidgets import QApplication, QSizePolicy, QWidget

from .wizard_layout import PreviewLabel


SLICE_NAVIGATION = "Wheel: zoom · Ctrl+wheel: slices · Middle drag or Space+left drag: pan"


def wheel_steps(event):
    delta = event.angleDelta().y()
    return delta/120 if delta else event.pixelDelta().y()/40


class NapariSlicePan(QObject):
    def __init__(self, canvas, scene, *, space_enabled=None):
        super().__init__(canvas.native)
        self.canvas, self.scene = canvas, scene
        self.space_enabled = space_enabled or (lambda: True)
        self.space_held = False
        self.pointer = None
        self.button = Qt.NoButton
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):
        kind = event.type()
        native = self.canvas.native
        if ((watched is native and kind in (QEvent.Hide, QEvent.UngrabMouse))
                or (kind == QEvent.WindowDeactivate and watched is native.window())):
            self.space_held = False
            self.pointer = None
            self.button = Qt.NoButton
        if self.scene.dims.ndisplay != 2:
            return False
        if kind in (QEvent.ShortcutOverride, QEvent.KeyPress, QEvent.KeyRelease) and event.key() == Qt.Key_Space:
            if kind == QEvent.KeyRelease and self.space_held:
                if not event.isAutoRepeat():
                    self.space_held = False
                return True
            if self.space_enabled() and (watched is native or (native.underMouse() and native.window().isActiveWindow())):
                if kind == QEvent.KeyPress:
                    self.space_held = True
                event.accept()
                return True
        if watched is not native:
            return False
        if kind == QEvent.MouseButtonPress and (event.button() == Qt.MiddleButton
                or (event.button() == Qt.LeftButton and self.space_held and self.space_enabled())):
            self.button = event.button()
            self.pointer = event.position()
            return True
        release = kind == QEvent.MouseButtonRelease and event.button() == self.button
        if self.pointer is not None and (kind == QEvent.MouseMove or release):
            def world(p):
                return np.asarray(self.canvas._map_canvas2world((p.x(), p.y()), self.canvas.view)[-2:])

            p = event.position()
            center = np.array(self.scene.camera.center, dtype=float)
            center[-2:] += world(self.pointer)-world(p)
            self.scene.camera.center = tuple(center)
            self.pointer = None if release else p
            if release:
                self.button = Qt.NoButton
            return True
        return False


class PanDrag:
    def init_pan(self):
        self.space_held = False
        self.pan_pointer = None
        self.pan_button = Qt.NoButton
        self.installEventFilter(self)

    def showEvent(self, event):
        self.removeEventFilter(self)
        QApplication.instance().installEventFilter(self)
        super().showEvent(event)

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.installEventFilter(self)
        self.space_held = False
        self.pan_pointer = None
        self.pan_button = Qt.NoButton
        self.unsetCursor()
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.WindowDeactivate and watched is self.window():
            self.space_held = False
        if kind in (QEvent.ShortcutOverride, QEvent.KeyPress, QEvent.KeyRelease) and event.key() == Qt.Key_Space:
            if kind == QEvent.KeyRelease and self.space_held:
                if not event.isAutoRepeat():
                    self.space_held = False
                return True
            if watched is self or (self.underMouse() and self.window().isActiveWindow()):
                if kind == QEvent.KeyPress:
                    self.space_held = True
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def start_pan(self, event):
        button = event.button()
        if button == Qt.MiddleButton or (
                button == Qt.LeftButton and (self.space_held or event.modifiers() & Qt.ShiftModifier)):
            self.pan_pointer = event.localPos()
            self.pan_button = button
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return True
        return False

    def move_pan(self, event):
        if self.pan_pointer is None:
            return False
        point = event.localPos()
        delta = point-self.pan_pointer
        self.pan_pointer = point
        if not delta.isNull():
            self.pan_by(delta.y(), delta.x())
        event.accept()
        return True

    def finish_pan(self, event):
        if event.button() == self.pan_button and self.move_pan(event):
            self.pan_pointer = None
            self.pan_button = Qt.NoButton
            self.unsetCursor()
            return True
        return False


class StakePreview(PanDrag, PreviewLabel):
    zoomed = Signal(float)
    control_scrolled = Signal(float)
    panned = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.init_pan()
        self.setToolTip(SLICE_NAVIGATION)

    def pan_by(self, dy, dx):
        self.panned.emit(dy, dx)

    def mousePressEvent(self, event):
        if not self.start_pan(event):
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not self.move_pan(event):
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if not self.finish_pan(event):
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        steps = wheel_steps(event)
        if steps:
            if event.modifiers() & Qt.ControlModifier:
                self.control_scrolled.emit(steps)
            else:
                self.zoomed.emit(steps)
            event.accept()
        else:
            super().wheelEvent(event)


class EllipseHandles(PanDrag, QWidget):
    moved = Signal(float, float, float, float)

    def __init__(self, plane, center, radii, contrast, limit, parent=None):
        super().__init__(parent)
        self.init_pan()
        self.setMinimumSize(240, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.limit = limit
        self.drag = None
        self.selected = None
        self.plane, self.contrast = plane, contrast
        self.base_span = max(8., 1.65*max(radii))
        self.zoom_level = 0.
        self.set_geometry(*center, *radii, 0)
        self.frame_center = self.center.copy()
        self.frame_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.frame_image()

    def frame_image(self):
        plane = self.plane
        span = max(2., self.base_span * 1.25**(-self.zoom_level))
        frame_low = self.frame_center-span-.5
        frame_high = self.frame_center+span+.5
        low = np.clip(np.floor(frame_low+.5).astype(int), 0, plane.shape)
        high = np.clip(np.ceil(frame_high+.5).astype(int), 0, plane.shape)
        y, x = low
        yy, xx = high
        native = plane[y:yy, x:xx].astype(np.float32)
        lo, hi = self.contrast
        grey = np.ascontiguousarray(np.clip((native-lo)*(255/max(hi-lo, 1e-12)), 0, 255), dtype=np.uint8)
        self.image = (QImage(grey.data, grey.shape[1], grey.shape[0], grey.strides[0],
                             QImage.Format_Grayscale8).copy() if grey.size else QImage())
        extent = frame_high-frame_low
        viewport = np.array([self.height(), self.width()])
        self.scale = min(viewport/extent)
        self.offset = (viewport-extent*self.scale)/2
        self.origin = frame_low
        y, x = self.to_screen(low-.5)
        h, w = (high-low)*self.scale
        self.image_rect = QRectF(x, y, w, h)

    def wheelEvent(self, event):
        steps = wheel_steps(event)
        if (steps and not (event.modifiers() & Qt.ControlModifier)
                and self.drag is None and self.pan_pointer is None):
            self.zoom_level = float(np.clip(self.zoom_level+steps, -8, 8))
            self.frame_image()
            self.update()
        event.accept()

    def pan_by(self, dy, dx):
        self.frame_center = np.clip(self.frame_center-np.array([dy, dx])/self.scale,
                                    np.minimum(self.center, 0),
                                    np.maximum(self.center, np.array(self.plane.shape)-1))
        self.frame_image()
        self.update()

    def set_geometry(self, y, x, r, s, angle):
        self.center = np.array([y, x], dtype=float)
        self.radii = np.array([r, s], dtype=float)
        c, t = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        self.axes = np.array([[c, -t], [t, c]])
        self.update()

    def to_screen(self, points):
        return (points-self.origin)*self.scale+self.offset

    def handle_positions(self):
        ends = self.axes.T*self.radii[:, None]
        return self.to_screen(np.vstack((self.center, self.center+ends, self.center-ends)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if not self.image.isNull():
            painter.drawImage(self.image_rect, self.image)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#ffac33"), 2))
        angles = np.linspace(0, 2*np.pi, 96, endpoint=False)
        points = self.center + (np.column_stack((np.cos(angles), np.sin(angles)))*self.radii) @ self.axes.T
        painter.drawPolygon(QPolygonF([QPointF(x, y) for y, x in self.to_screen(points)]))
        painter.setPen(QPen(Qt.black, 1))
        for i, (y, x) in enumerate(self.handle_positions()):
            painter.setBrush(QColor("#62e6ff" if i == 0 else "#ffac33"))
            painter.drawEllipse(QPointF(x, y), 5, 5)

    @staticmethod
    def pointer(event):
        p = event.localPos()
        return np.array([p.y(), p.x()])

    def mousePressEvent(self, event):
        if self.start_pan(event) or event.button() != Qt.LeftButton:
            return
        distance = np.linalg.norm(self.handle_positions()-self.pointer(event), axis=1)
        selected = int(distance.argmin())
        if distance[selected] <= 12:
            self.selected = selected
            self.drag = (self.pointer(event), self.center.copy(), self.radii.copy())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.move_pan(event) or self.drag is None:
            return
        original, center, radii = self.drag
        delta = (self.pointer(event)-original)/self.scale
        if self.selected == 0:
            center = np.clip(center+delta, -self.limit, self.limit)
        else:
            axis = (self.selected-1) % 2
            sign = 1 if self.selected < 3 else -1
            radii = radii.copy()
            radii[axis] = np.clip(radii[axis]+sign*(delta @ self.axes[:, axis]), .5, self.limit)
        self.moved.emit(*center, *radii)

    def mouseReleaseEvent(self, event):
        if not self.finish_pan(event) and event.button() == Qt.LeftButton and self.drag is not None:
            self.mouseMoveEvent(event)
            self.drag = None
            self.unsetCursor()
