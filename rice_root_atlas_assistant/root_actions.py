"""Contextual controls embedded in the companion's 3D canvas."""
from functools import partial

import numpy as np
from napari.qt.threading import create_worker
from qtpy.QtCore import QEvent, QObject, QPoint, QSize, Qt, QTimer
from qtpy.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from qtpy.QtWidgets import QToolButton
from vispy.scene.visuals import Mesh

from .ray_pick import overview_masks
from .root_target import find_target, repair_side


def _icon(action):
    image = QPixmap(80, 80)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor("#f5ce87"), 9, Qt.SolidLine, Qt.RoundCap))
    if action == "target":
        root = QPainterPath()
        root.moveTo(52, 7)
        root.cubicTo(22, 24, 58, 55, 27, 73)
        painter.drawPath(root)
        painter.setPen(QPen(QColor("#7ff7ff"), 3))
        painter.drawEllipse(16, 16, 48, 48)
        for _ in range(4):
            painter.drawLine(40, 8, 40, 27)
            painter.translate(40, 40)
            painter.rotate(90)
            painter.translate(-40, -40)
    elif action == "accept":
        painter.setPen(QPen(QColor("#58ef91"), 8, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(12, 41, 31, 60)
        painter.drawLine(31, 60, 68, 19)
    else:
        if action == -1:
            painter.translate(0, 80)
            painter.scale(1, -1)
        painter.drawLine(40, 14, 40, 65)
        painter.drawLine(18, 36, 40, 14)
        painter.drawLine(62, 36, 40, 14)
    painter.end()
    return QIcon(image)


class RootActions(QObject):
    def __init__(self, editor):
        self.editor = editor
        self.view = editor.companion
        self.canvas = self.view.canvas.canvas.native
        super().__init__(self.canvas)
        self.canvas.installEventFilter(self)
        self.buttons = {}
        for key, text in (("target", "Find the root center near this point"),
                          (1, "Track upward from the original center"),
                          (-1, "Track downward from the original center"),
                          ("accept", "Accept and save this root path")):
            button = QToolButton(self.canvas)
            button.setFixedSize(100, 100)
            button.setIcon(_icon(key))
            button.setIconSize(QSize(76, 76))
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.setStyleSheet("QToolButton { background: rgba(15, 25, 40, 218); "
                                 "border: 1px solid #7994aa; border-radius: 14px; }"
                                 "QToolButton:hover { border: 2px solid #7ff7ff; }")
            button.clicked.connect(partial(self.activate, key))
            button.hide()
            self.buttons[key] = button
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.expire)
        self.cylinder = Mesh(parent=self.view.canvas.canvas.view.scene, color=(.1, .95, 1., .34))
        self.cylinder.order = 10004
        self.cylinder.set_gl_state("translucent", depth_test=False, cull_face=False)
        self.worker = None
        self.reset()

    def reset(self):
        self.timer.stop()
        self.worker = None
        self.seed = self.correction = self.pending = self.click = None
        self.used = set()
        self.cylinder.visible = False
        for button in self.buttons.values():
            button.hide()

    def dispose(self):
        self.reset()
        self.canvas.removeEventFilter(self)
        self.cylinder.parent = None
        for button in self.buttons.values():
            button.deleteLater()
        self.deleteLater()

    def offer(self, pos):
        e = self.editor
        if (not e.junction_slot or e.pending_tiller is not None or e.stake_points is not None
                or self.worker is not None or (e.center_flow.cancel is not None and not self.used)
                or (e.proposal is not None and (not self.used or e.directional_inward_z is None))):
            return
        self.pending = np.asarray(pos).copy()
        if self.used:
            self.activate("target")
            return
        self.timer.start(5000)
        self.refresh()

    def expire(self):
        self.pending = None
        self.refresh()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.position()
        elif event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            if self.used:
                self.correction = None
                self.refresh()
            else:
                self.reset()
        return False

    def position(self):
        rect = self.canvas.rect()
        center = rect.center() if self.used else self.click
        if self.pending is not None:
            center = QPoint(*map(int, self.pending[:2]))
        if center is None:
            return
        width = 206 if len(self.used) == 2 and self.pending is None else 100
        x = center.x()+50
        if x+width > rect.width():
            x = center.x()-50-width
        x = max(0, min(x, rect.width()-width))
        y = max(0, min(center.y()-103, rect.height()-206))
        self.buttons["target"].move(x, max(0, min(center.y()-50, rect.height()-100)))
        self.buttons[1].move(x, y)
        self.buttons[-1].move(x, y+106)
        self.buttons["accept"].move(x+106, y+53)

    def refresh(self):
        e = self.editor
        if self.used and e.proposal is None:
            self.reset()
            return
        if self.pending is None and self.seed is None:
            self.buttons["target"].hide()
            return
        busy = e.center_flow.cancel is not None or self.worker is not None
        choosing = self.pending is not None
        self.position()
        self.buttons["target"].setVisible(choosing and not busy)
        ready = not busy and not choosing and self.seed is not None
        for sign in (1, -1):
            button = self.buttons[sign]
            side = "upward" if sign == 1 else "downward"
            text = (f"Restart {side} from the new center" if sign in self.used
                    else f"Track {side} from the original center")
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.setVisible(ready and (sign not in self.used or self.correction is not None))
        self.buttons["accept"].setVisible(ready and len(self.used) == 2)
        self.buttons["accept"].setEnabled(e.accept_button.isEnabled())
        self.cylinder.visible = ready and (not self.used or self.correction is not None)
        for button in self.buttons.values():
            if not button.isHidden():
                button.raise_()

    def activate(self, key, checked=False):
        e = self.editor
        if key == "target":
            self.timer.stop()
            pos, self.pending = self.pending, None
            try:
                point = self.view.voxel_at(pos)
            except (OSError, ValueError) as exc:
                e.message(f"Cannot pick the root: {exc}")
                self.refresh()
                return
            if point is None:
                e.message("No visible root at this position.")
                self.refresh()
                return
            if self.used:
                e.center_flow.stop_growth()
            self.click = QPoint(*map(int, pos[:2]))
            masks = overview_masks(self.view.masks, e.volume.shape[0], self.view.extend.isChecked())
            worker = create_worker(find_target, e.volume, point, np.asarray(e.tillers[e.junction_slot-1]),
                                   e.fit_fields[0].value(), masks, _ignore_errors=True)
            self.worker = worker
            worker.returned.connect(partial(self.matched, worker))
            worker.errored.connect(partial(self.failed, worker))
            e.message("Finding the local root center…")
            self.refresh()
            worker.start()
        elif key == "accept":
            e.accept_button.click()
        else:
            e.run_action(self.track, key)
            self.refresh()

    def failed(self, worker, error):
        if self.worker is worker:
            self.worker = None
            self.editor.message(f"Root search failed: {error}")
            self.refresh()

    def matched(self, worker, target):
        if self.worker is not worker:
            return
        self.worker = None
        if (self.editor.proposal is not None) != bool(self.used):
            self.reset()
            return
        if self.used:
            self.correction = target
        else:
            self.seed = target
        vertices, faces = target.mesh()
        self.cylinder.set_data(vertices=vertices, faces=faces, color=(.1, .95, 1., .34))
        self.editor.set_focus(target.center)
        self.editor.message("Check the 2 mm cylinder, then choose a tracking direction.")
        self.refresh()

    def track(self, sign):
        e = self.editor
        if e.proposal is None:
            e._propose(interior=False, z_sign=sign, target=self.seed)
        else:
            if not self.used or e.directional_inward_z is None:
                raise ValueError("Accept or discard the current draft first.")
            inward = sign == e.directional_inward_z
            if sign in self.used:
                repair_side(e, self.correction.center, inward)
            elif np.array_equal(e.proposal[0 if inward else -1], self.seed.center):
                extra = e.directional_start(self.seed.center, sign, inward, self.seed.heading(sign))[1:]
                if inward:
                    path = np.vstack((extra[::-1], e.proposal))
                    corrections = [dict(c, index=c["index"]+len(extra)) for c in e.center_corrections]
                    origin = np.rint(path[0]).astype(int), e.directional_guess(path[0])
                    e.replace(path, [i+len(extra) for i in e.anchors], corrections=corrections, origin=origin)
                else:
                    e.replace(np.vstack((e.proposal, extra)))
            e.follow_z(sign)
        self.used.add(sign)
        self.correction = None
