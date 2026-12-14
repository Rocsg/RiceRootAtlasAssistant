"""Slice editor for the draft junction mask."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from qtpy.QtCore import QPointF, QRect, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                            QSlider, QSpinBox, QTabWidget, QVBoxLayout, QWidget)
from scipy.ndimage import binary_erosion

from . import junction_mask, shoot_brush
from .diagnostics import wizard_log
from .junction_views import ScrollSlice


class JunctionMaskViews(QWidget):
    changed = Signal()

    def __init__(self, volume, limits, t0, voxel_um, shoot_z, origin, step, size, saved, *, detectors=(),
                 editor=None):
        super().__init__()
        self.volume, self.limits = volume, limits
        self.t0, self.voxel_um, self.shoot_z = t0, voxel_um, shoot_z
        self.origin, self.step, self.size = origin, step, size
        self.zs, self.ys, self.xs = junction_mask.axes(origin, step, size)
        if saved:
            mask = junction_mask.decode(saved)
            old_step = saved["step"]
            self.mask = (junction_mask.resample_mask(mask, saved["origin_zyx"], old_step, origin, step, size)
                         if old_step != step else mask)
            self.anchors = {z*old_step//step for z in saved["manual_slices"]}
            if old_step != step and len(self.anchors) >= 2:
                junction_mask.interpolate(self.mask, self.anchors)
        else:
            self.mask = np.zeros(size, dtype=bool)
            self.anchors = set()
        self.drafts = {}
        self.mask_dirty = False
        self.brush = None
        self.recovery_path = None
        self.recovery_dirty = False
        self.recovery_timer = QTimer(self)
        self.recovery_timer.setSingleShot(True)
        self.recovery_timer.timeout.connect(self.checkpoint)
        self.scores = {}
        self.has_junction_mask = bool(self.mask.any())
        self.last_plane = None
        self.image_rect = QRect()
        self.viewport_origin = np.zeros(2, dtype=int)
        self.viewport_shape = (len(self.ys), len(self.xs))
        self.pan_offset = np.zeros(2)
        self.zoom_level = 0.
        self.image = ScrollSlice()
        self.image.setFocusPolicy(Qt.ClickFocus)
        self.image.setToolTip(f"Click to place contour vertices. {self.image.toolTip()}.")
        self.image.clicked.connect(self.add_vertex)
        self.image.zoomed.connect(self.zoom)
        self.image.panned.connect(self.pan)
        self.image.resized.connect(self.render)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, size[0]-1)
        self.slider.setValue(self.nearest_z(t0[0]))
        self.slider.valueChanged.connect(self.refresh)
        self.image.scrolled.connect(lambda n: self.slider.setValue(self.index+n))
        self.show_mask = QCheckBox("Show mask")
        self.show_mask.setChecked(True)
        self.show_mask.toggled.connect(self.render)
        self.position = QLabel()
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.recovery_feedback = QLabel()
        self.recovery_feedback.setWordWrap(True)
        self.recovery_feedback.hide()
        self.apply_outline = QPushButton("Apply contour")
        self.apply_outline.setToolTip("Enter: apply the contour on this slice.")
        self.apply_outline.clicked.connect(self.apply_contour)
        self.remove_vertex = QPushButton("Undo vertex")
        self.remove_vertex.clicked.connect(self.undo_vertex)
        self.empty = QPushButton("Mark slice empty")
        self.empty.clicked.connect(self.empty_slice)
        self.fill = QPushButton("Interpolate manual slices")
        self.fill.clicked.connect(self.interpolate)
        self.run_detectors = QPushButton("Run learned detectors")
        self.run_joint = QPushButton("Run lightweight tissue pilot", self)
        self.run_joint_net = QPushButton("Predict segmentation", self)
        self.run_joint_net.setStyleSheet("QPushButton { padding: 6px; font-weight: bold; } "
                                         "QPushButton:enabled { color: white; background: #186c87; }")
        trained = "joint_segformer3d" in detectors
        self.run_joint_net.setEnabled(trained)
        self.run_joint_net.setToolTip("Show predicted tissues without changing saved annotations." if trained
                          else "Train segmentation in Shared models first.")
        self.score_choice = QComboBox()
        self.score_choice.addItem("No learned overlay", None)
        self.root_threshold = QSpinBox()
        self.root_threshold.setRange(1, 100)
        self.root_threshold.setValue(50)
        self.root_threshold.setPrefix("Axis display: ")
        self.root_threshold.setSuffix(" %")
        self.root_threshold.setToolTip("Only affects axis scores outside the junction, not the junction mask.")
        self.root_threshold.hide()
        self.root_threshold.valueChanged.connect(self.render)
        self.score_choice.currentIndexChanged.connect(self.change_overlay)
        self.use_tissue = QPushButton("Replace mask with tissue prediction")
        self.use_tissue.clicked.connect(self.use_learned_mask)
        self.use_tissue.setEnabled(False)
        jump_t0 = QPushButton("Go to T0")
        jump_t0.clicked.connect(lambda: self.slider.setValue(self.nearest_z(t0[0])))
        jump_shoot = QPushButton("Go to shoot boundary")
        jump_shoot.setEnabled(shoot_z is not None)
        jump_shoot.clicked.connect(lambda: self.slider.setValue(self.nearest_z(shoot_z)))

        layout = QVBoxLayout(self)
        layout.addWidget(self.run_joint_net)
        legend = QLabel(
            '<span style="color:#ff41c8">■</span> Root &nbsp; '
            '<span style="color:#ffdc28">■</span> Junction &nbsp; '
            '<span style="color:#28ef50">■</span> Grain &nbsp; '
            '<span style="color:#ff7814">■</span> Tillers and leaves &nbsp; '
            '<span style="color:#418cff">■</span> Background'
            if trained or editor is not None else "Not trained yet: Shared models → Train segmentation")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        if editor is not None:
            from .shoot_brush_views import JointBrush
            self.tabs = QTabWidget()
            layout.addWidget(self.tabs, 1)
            self.brush = JointBrush(editor, saved)
            self.brush.changed.connect(self.brush_edited)
            self.tabs.addTab(self.brush, "Paint tissues")
            contours = QWidget()
            self.tabs.addTab(contours, "Junction contours")
            layout.addWidget(self.recovery_feedback)
            layout = QVBoxLayout(contours)
        layout.addWidget(self.image, 1)
        layout.addWidget(self.position)
        layout.addWidget(self.slider)
        for controls in ((self.show_mask, jump_t0, jump_shoot),
                         (self.apply_outline, self.remove_vertex, self.empty, self.fill)):
            row = QHBoxLayout()
            for control in controls:
                row.addWidget(control)
            layout.addLayout(row)
        layout.addWidget(self.score_choice)
        self.score_choice.hide()
        self.other_models = QPushButton("Compare other models…")
        self.other_models.setCheckable(True)
        self.other_models.setVisible(any(k != "joint_segformer3d" for k in detectors))
        layout.addWidget(self.other_models)
        comparison = QWidget()
        row = QHBoxLayout(comparison)
        row.setContentsMargins(0, 0, 0, 0)
        for control in (self.run_detectors, self.run_joint, self.root_threshold, self.use_tissue):
            row.addWidget(control)
        self.run_detectors.setVisible(any(k in ("root_axes", "junction_tissue") for k in detectors))
        self.run_joint.setVisible("joint_tissue" in detectors)
        self.use_tissue.setVisible("junction_tissue" in detectors)
        layout.addWidget(comparison)
        comparison.hide()
        self.other_models.toggled.connect(comparison.setVisible)
        layout.addWidget(self.feedback)
        if self.brush is None:
            layout.addWidget(self.recovery_feedback)
        self.refresh()

    def recovery_key(self):
        return [list(self.t0), self.voxel_um, self.shoot_z, list(self.origin), self.step, list(self.size)]

    def enable_recovery(self, path):
        self.recovery_path = path = Path(path)
        if not path.is_file():
            return False
        try:
            with np.load(path, allow_pickle=False) as archive:
                data = json.loads(archive["metadata"].item())
                if data["grid"] != self.recovery_key():
                    self.recovery_notice("A draft exists for a different junction grid and was not loaded.")
                    return False
                if self.brush is not None and "brush" in data:
                    shoot_brush.validate(data["brush"], self.volume.shape, segmentation=True)
                mask = archive["mask"]
                if mask.shape != tuple(self.size) or mask.dtype != np.bool_:
                    raise ValueError("Invalid junction draft mask.")
                anchors = set(data["anchors"])
                drafts = {int(i): points for i, points in data["drafts"].items()}
                if any(not 0 <= i < self.size[0] for i in anchors | drafts.keys()):
                    raise ValueError("A junction draft slice is outside the editing grid.")
                if any(not points or np.asarray(points).shape != (len(points), 2) or not np.isfinite(points).all()
                       for points in drafts.values()):
                    raise ValueError("Invalid junction draft vertices.")
                index = next(iter(sorted(drafts)), data["index"])
                if type(index) is not int or not 0 <= index < self.size[0]:
                    raise ValueError("Invalid junction draft position.")
        except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as exc:
            self.recovery_notice(f"Could not restore junction draft: {exc}")
            return False
        if len(anchors) >= 2:
            junction_mask.interpolate(mask, anchors)
        self.mask, self.anchors, self.drafts = mask, anchors, drafts
        self.mask_dirty = data.get("mask_dirty", True)
        if self.brush is not None and "brush" in data:
            self.brush.stamps = data["brush"]
            self.brush.redraw()
        if self.brush is not None and drafts:
            self.tabs.setCurrentIndex(1)
        self.slider.setValue(index)
        self.refresh()
        return True

    def recovery_notice(self, message):
        self.recovery_feedback.setText(message)
        self.recovery_feedback.show()
        wizard_log.warning(message)

    def edited(self):
        self.mask_dirty = True
        self.schedule_recovery()
        self.refresh()

    def brush_edited(self):
        self.schedule_recovery()
        self.changed.emit()

    def schedule_recovery(self):
        if self.recovery_path is not None:
            self.recovery_dirty = True
            self.recovery_timer.start(500)

    def checkpoint(self):
        if not self.recovery_dirty:
            return
        self.recovery_timer.stop()
        data = dict(grid=self.recovery_key(), anchors=sorted(self.anchors), mask_dirty=self.mask_dirty,
                    drafts=self.drafts, index=self.index)
        if self.brush_dirty:
            data["brush"] = self.brush.stamps
        metadata = json.dumps(data)
        try:
            with NamedTemporaryFile(dir=self.recovery_path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.savez_compressed(stream, metadata=metadata, mask=self.mask)
                    stream.flush()
                    temporary.replace(self.recovery_path)
                    self.recovery_dirty = False
                finally:
                    temporary.unlink(missing_ok=True)
        except OSError as exc:
            self.recovery_notice(f"Could not save junction draft: {exc}")

    def clear_recovery(self):
        self.recovery_timer.stop()
        self.recovery_dirty = False
        if self.recovery_path is not None:
            try:
                self.recovery_path.unlink(missing_ok=True)
            except OSError as exc:
                self.recovery_notice(f"Could not remove the junction draft after confirmation: {exc}")

    @property
    def index(self):
        return self.slider.value()

    @property
    def can_save(self):
        return not self.drafts and bool(self.mask.any())

    @property
    def can_review_save(self):
        return self.brush_dirty or bool(self.drafts) or self.can_save

    @property
    def brush_dirty(self):
        return (self.brush is not None and
                self.brush.stamps != self.brush.editor.loaded_state.get(shoot_brush.SEGMENTATION, []))

    def apply_pending_contours(self):
        contours = {}
        for i, points in sorted(self.drafts.items()):
            try:
                contours[i] = junction_mask.rasterize(points, self.size[1:])
            except ValueError as exc:
                self.slider.setValue(i)
                raise ValueError(f"Contour at Z={self.zs[i]}: {exc}") from exc
        for i, contour in contours.items():
            self.mask[i] = contour
        self.anchors.update(contours)
        self.drafts.clear()
        self.update_between_anchors()

    def nearest_z(self, z):
        return int(np.argmin(np.abs(self.zs-z)))

    def refresh(self):
        self.has_junction_mask = bool(self.mask.any())
        points = self.drafts.get(self.index, ())
        self.apply_outline.setEnabled(len(points) >= 3)
        self.remove_vertex.setEnabled(bool(points))
        self.empty.setEnabled(not points)
        self.fill.setEnabled(len(self.anchors) >= 2 and not self.drafts)
        self.use_tissue.setEnabled("junction_tissue" in self.scores and not self.drafts)
        self.render()
        self.changed.emit()

    def add_vertex(self, pos):
        rect = self.image_rect
        if not rect.contains(pos):
            return
        h, w = self.viewport_shape
        y = self.viewport_origin[0]+(pos.y()-rect.top()+.5)*h/rect.height()-.5
        x = self.viewport_origin[1]+(pos.x()-rect.left()+.5)*w/rect.width()-.5
        self.drafts.setdefault(self.index, []).append((y, x))
        self.feedback.clear()
        self.edited()

    def undo_vertex(self):
        points = self.drafts[self.index]
        points.pop()
        if not points:
            del self.drafts[self.index]
        self.feedback.clear()
        self.edited()

    def apply_contour(self):
        try:
            contour = junction_mask.rasterize(self.drafts[self.index], self.size[1:])
        except ValueError as exc:
            self.feedback.setText(str(exc))
            return
        self.mask[self.index] = contour
        del self.drafts[self.index]
        self.anchors.add(self.index)
        self.update_between_anchors("Replaced the mask on this slice.")

    def empty_slice(self):
        self.mask[self.index] = False
        self.anchors.add(self.index)
        self.update_between_anchors("Marked this slice empty.")

    def update_between_anchors(self, message="Applied pending contours."):
        if len(self.anchors) >= 2:
            junction_mask.interpolate(self.mask, self.anchors)
            message += " Interpolated between marked slices."
        self.feedback.setText(message)
        self.edited()

    def interpolate(self):
        junction_mask.interpolate(self.mask, self.anchors)
        self.feedback.setText("Replaced intermediate slices between manual anchors. Review before saving.")
        self.edited()

    def show_scores(self, scores):
        labels = {"root_axes": "Root-axis contact cue (magenta)", "junction_tissue": "Junction score (yellow)",
                  "joint_tissue": "Pilot: root (magenta), junction (yellow), grain (green)",
                  "joint_segformer3d": "SegFormer3D: root, junction, grain, tillers and leaves"}
        self.scores.update(scores)
        self.score_choice.clear()
        self.score_choice.addItem("No learned overlay", None)
        for kind in self.scores:
            self.score_choice.addItem(labels[kind], kind)
        self.score_choice.setVisible(bool(self.scores))
        for kind in ("joint_tissue", "joint_segformer3d"):
            if kind in scores:
                self.score_choice.setCurrentIndex(self.score_choice.findData(kind))
        if "junction_tissue" in scores and not (self.mask.any() or self.anchors or self.drafts):
            if self.use_learned_mask():
                return "Tissue mask ready to review and save."
            self.refresh()
            return "The tissue prediction has no voxels at the mask threshold."
        self.refresh()
        return "Scores ready. Your current mask is unchanged."

    def change_overlay(self):
        self.root_threshold.setVisible(self.score_choice.currentData() == "root_axes")
        self.render()

    def axis_scores_on_slice(self, i):
        values = self.scores["root_axes"][i]
        if self.has_junction_mask:
            return np.where(self.mask[i], 0, values)
        if "junction_tissue" in self.scores:
            return np.where(self.scores["junction_tissue"][i] >= .5, 0, values)
        return values

    def use_learned_mask(self):
        predicted = self.scores["junction_tissue"] >= .5
        if not predicted.any():
            self.feedback.setText("No tissue voxels at the 50% mask threshold; mask unchanged.")
            return False
        if (self.mask.any() or self.anchors) and QMessageBox.question(
                self, "Replace draft?",
                "Replace the current draft with the learned proposal? Manual slices are kept. "
                "The saved project is unchanged until you confirm the mask.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return False
        for i in self.anchors:
            predicted[i] = self.mask[i]
        self.mask = predicted
        self.show_mask.setChecked(True)
        self.score_choice.setCurrentIndex(0)
        self.update_between_anchors("Tissue mask shown in cyan. Review it, then use the green Save button.")
        return True

    def zoom(self, steps):
        self.zoom_level = float(np.clip(self.zoom_level+steps, 0, 10))
        self.render()

    def pan(self, dy, dx):
        if self.image_rect.isEmpty():
            return
        self.pan_offset -= (np.array([dy, dx])*self.viewport_shape
                            / [self.image_rect.height(), self.image_rect.width()])
        self.render()

    def render(self):
        i = self.index
        z = self.zs[i]
        if self.last_plane is None or self.last_plane[0] != z:
            raw = np.asarray(self.volume[z, self.ys[0]:self.ys[-1]+1:self.step,
                                        self.xs[0]:self.xs[-1]+1:self.step], dtype=float)
            low, high = self.limits
            scaled = np.clip((raw-low)/max(high-low, 1.e-12), 0, 1)
            gray = (255*np.nan_to_num(scaled)).astype(np.uint8)
            self.last_plane = z, gray
        rgb = np.repeat(self.last_plane[1][..., None], 3, axis=2)
        section = self.mask[i]
        kind = self.score_choice.currentData()
        if kind in ("joint_tissue", "joint_segformer3d") and kind in self.scores:
            labels = self.scores[kind][i]
            for k, color in enumerate(((255, 65, 200), (255, 220, 40), (40, 255, 80), (255, 120, 20)), start=1):
                hit = labels == k
                rgb[hit] = .35*rgb[hit]+.65*np.asarray(color)
        elif kind in self.scores:
            color = (255, 65, 200) if kind == "root_axes" else (255, 220, 40)
            if kind == "root_axes":
                values = self.axis_scores_on_slice(i)
                alpha = np.where(values >= self.root_threshold.value()/100, .75*values, 0)[..., None]
            else:
                values = self.scores[kind][i]
                alpha = .75*np.clip((values-.25)/.75, 0, 1)[..., None]
            rgb[:] = (1-alpha)*rgb + alpha*np.asarray(color)
        if self.show_mask.isChecked():
            cyan = np.array([0, 220, 255])
            rgb[section] = .7*rgb[section]+.3*cyan
            rgb[section & ~binary_erosion(section)] = cyan
        shape = np.array(section.shape)
        h, w = self.viewport_shape = np.maximum(1, np.rint(shape*1.25**(-self.zoom_level)).astype(int))
        base = (shape-self.viewport_shape)//2
        self.pan_offset = np.clip(self.pan_offset, -base, shape-self.viewport_shape-base)
        y0, x0 = self.viewport_origin = np.rint(base+self.pan_offset).astype(int)
        rgb = np.ascontiguousarray(rgb[y0:y0+h, x0:x0+w])
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(self.image.size(), Qt.KeepAspectRatio)
        self.image_rect = QRect(0, 0, pixmap.width(), pixmap.height())
        self.image_rect.moveCenter(self.image.rect().center())

        def display(y, x):
            return QPointF((x-x0+.5)*pixmap.width()/w, (y-y0+.5)*pixmap.height()/h)

        painter = QPainter(pixmap)
        if i == self.nearest_z(self.t0[0]):
            center = display((self.t0[1]-self.ys[0])/self.step, (self.t0[2]-self.xs[0])/self.step)
            painter.setPen(QPen(QColor("#ffac3a"), 2))
            painter.drawLine(center-QPointF(7, 0), center+QPointF(7, 0))
            painter.drawLine(center-QPointF(0, 7), center+QPointF(0, 7))
        painter.setPen(QPen(QColor("#ffac3a"), 2))
        points = [display(*p) for p in self.drafts.get(i, ())]
        for p in points:
            painter.drawEllipse(p, 3, 3)
        for a, b in zip(points, points[1:]):
            painter.drawLine(a, b)
        if len(points) > 2:
            painter.setPen(QPen(QColor("#ffac3a"), 1, Qt.DashLine))
            painter.drawLine(points[-1], points[0])
        painter.end()
        self.image.setPixmap(pixmap)
        context = "manual slice" if i in self.anchors else "review slice"
        pending = f" · Unapplied contours: {len(self.drafts)}" if self.drafts else ""
        shoot = "not set" if self.shoot_z is None else str(self.shoot_z)
        self.position.setText(f"Raw XY · Z = {z} · Shoot boundary Z = {shoot} · {context} · "
                              f"Grid spacing {self.step*self.voxel_um:g} µm{pending}")

    def annotation(self):
        if self.drafts:
            raise ValueError("Apply or undo the unfinished contours before saving.")
        return junction_mask.annotation(self.mask, self.origin, self.step, self.t0, self.voxel_um,
                                        self.shoot_z, self.anchors)
