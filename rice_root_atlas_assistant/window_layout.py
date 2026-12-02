"""Persist top-level window positions without restoring them off-screen."""
from qtpy.QtCore import QEvent, QObject, QRect, Qt, QTimer
from qtpy.QtGui import QGuiApplication


def window_geometry(window):
    state = window.windowState()
    normal = window.normalGeometry() if state & (Qt.WindowMaximized | Qt.WindowMinimized | Qt.WindowFullScreen) else window.geometry()
    mode = "fullscreen" if state & Qt.WindowFullScreen else "maximized" if state & Qt.WindowMaximized else "normal"
    return dict(rect=[normal.x(), normal.y(), normal.width(), normal.height()], mode=mode)


def visible_geometry(rect, areas):
    if not areas:
        raise ValueError("No screen is available to restore the windows.")
    title = QRect(rect.x(), rect.y(), rect.width(), min(24, rect.height()))
    for area in areas:
        part = title.intersected(area)
        if part.width() >= min(80, rect.width()) and part.height() >= min(24, rect.height()):
            return rect
    screen = max(areas, key=lambda area: area.intersected(rect).width()*area.intersected(rect).height())
    width, height = min(rect.width(),screen.width()), min(rect.height(),screen.height())
    x = max(screen.left(), min(rect.x(), screen.right()-width+1))
    y = max(screen.top(), min(rect.y(), screen.bottom()-height+1))
    return QRect(x,y,width,height)


def restore_window(window, data):
    if (not isinstance(data, dict) or not isinstance(data.get("rect"), list)
            or len(data["rect"]) != 4 or any(type(v) is not int for v in data["rect"])
            or min(data["rect"][2:]) <= 0 or data.get("mode") not in ("normal","maximized","fullscreen")):
        raise ValueError("Saved window layout is invalid.")
    areas = [screen.availableGeometry() for screen in QGuiApplication.screens()]
    rect = visible_geometry(QRect(*data["rect"]), areas)
    state = window.windowState() & ~(Qt.WindowMinimized | Qt.WindowMaximized | Qt.WindowFullScreen)
    window.setWindowState(state)
    window.setGeometry(rect)
    if data["mode"] == "maximized":
        window.setWindowState(state | Qt.WindowMaximized)
    elif data["mode"] == "fullscreen":
        window.setWindowState(state | Qt.WindowFullScreen)


class WindowCloseTracker(QObject):
    def __init__(self, owner, windows, save):
        super().__init__(owner)
        self.windows = windows
        self.save = save
        for window in windows:
            window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Close and watched in self.windows:
            self.save()
        return False

    def detach(self):
        for window in self.windows:
            window.removeEventFilter(self)
        self.windows = []


class DockResizeTracker(QObject):
    def __init__(self, window, dock):
        super().__init__(window)
        self.window = window
        self.dock = dock
        self.target = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.resize_dock)
        window.installEventFilter(self)

    def eventFilter(self, watched, event):
        if (watched is self.window and event.type() == QEvent.Resize and
                self.dock.isVisible() and not self.dock.isFloating() and
                self.window.dockWidgetArea(self.dock) in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea) and
                event.oldSize().width() > 0):
            change = event.size().width()-event.oldSize().width()
            if change:
                self.target = (self.target if self.timer.isActive() else self.dock.width()) + round(change/2)
                self.timer.start(0)
        return False

    def resize_dock(self):
        if self.target is not None and self.dock.isVisible() and not self.dock.isFloating():
            self.window.resizeDocks([self.dock], [max(1, self.target)], Qt.Horizontal)
        self.target = None
