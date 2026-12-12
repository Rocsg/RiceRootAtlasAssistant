"""Linked 3D and native XY views for editing the wizard grain surface."""
import numpy as np
from napari.components import ViewerModel
from napari.qt import QtViewer
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QEvent, QSignalBlocker, Qt, QTimer
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout,
                            QLabel, QMessageBox, QPushButton, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget)
from scipy.spatial.transform import Rotation
from vispy.scene.visuals import Line, Markers

from .diagnostics import wizard_log
from .grain import (EDITOR_ABOVE_T0_MM, annotation_bounds, bounds, ellipsoid, outside_crop, refine, sphere,
                    validate_annotation, xy_intersections)
from .grain_brush import correct_surface
from .grain_redraw import close_drawn_outline, contour_surface, exterior_outline, redraw_surface
from .lighting import install_lighting
from .ray_pick import section_masks
from .stake import display_block
from .stake_ellipse_editor import NapariSlicePan, wheel_steps
from .views import VOLUME_DISPLAY, volume_render_settings, volume_surface_threshold


INITIAL_COLOR = Colormap(["#eb9634", "#eb9634"])
FITTED_COLOR = Colormap(["#48e2dd", "#48e2dd"])
REDRAWN_COLOR = Colormap(["#94f663", "#94f663"])


def overlay(canvas, connect, width):
    line = Line(parent=canvas.canvas.view.scene, method="gl", connect=connect, width=width)
    line.order = 10000
    line.set_gl_state("translucent", depth_test=False)
    line.visible = False
    return line


class GrainViews(QWidget):
    def __init__(self, editor, t0, voxel_um, saved):
        super().__init__()
        self.anchor = dict(t0_zyx=list(t0), voxel_um=voxel_um, crop_above_t0_mm=EDITOR_ABOVE_T0_MM)
        self.volume = editor.volume
        self.shape = self.volume.shape
        self.lo, self.hi = annotation_bounds(self.shape, self.anchor)
        initial_center = (self.lo + bounds(self.shape, t0, voxel_um)[1])/2
        self.masks = section_masks(editor.stakes, self.shape[0])
        self.noise = editor.background_noise
        self.faces = sphere()[1]
        self.stride = max(1, int(np.ceil(max(self.hi-self.lo+1)/288)))
        self.image = display_block(self.volume, self.masks, self.lo, self.hi+1, self.stride,
                                   noise=self.noise)
        if min(self.image.shape) < 3:
            raise ValueError("Too little volume around T0 to edit a grain surface.")
        hi = self.hi
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Drag the grain to rotate it. Shift-drag to move it. Drag outside to rotate the view."))
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        self.scene = ViewerModel(ndisplay=3)
        self.canvas = QtViewer(self.scene)
        self.canvas.setMinimumSize(280, 260)
        splitter.addWidget(self.canvas)
        limits = editor.image.contrast_limits
        companion = editor.companion
        style = companion.render_settings() if companion is not None else volume_render_settings(self.volume, limits)
        threshold = companion.surface_threshold() if companion is not None else volume_surface_threshold(limits)
        self.volume_layer = self.scene.add_image(self.image, name="Grain window around T0", scale=(self.stride,)*3,
                                                 translate=self.lo, iso_threshold=threshold,
                                                 **VOLUME_DISPLAY, **style)
        install_lighting(self.canvas.canvas.layer_to_visual[self.volume_layer].node)
        self.volume_layer.events.iso_threshold()
        self.xy_frame = overlay(self.canvas, "strip", 1)

        xy_panel = QWidget()
        xy_layout = QVBoxLayout(xy_panel)
        xy_layout.setContentsMargins(0, 0, 0, 0)
        self.xy_label = QLabel()
        xy_layout.addWidget(self.xy_label)
        self.xy_scene = ViewerModel(ndisplay=2)
        self.xy_canvas = QtViewer(self.xy_scene)
        self.xy_canvas.setMinimumSize(260, 230)
        self.xy_canvas.canvas.native.setMouseTracking(True)
        self.slice_pan = NapariSlicePan(self.xy_canvas.canvas, self.xy_scene,
                                       space_enabled=lambda: self.active_brush_mode() is None)
        xy_layout.addWidget(self.xy_canvas, 1)
        self.xy_z = QSlider(Qt.Horizontal)
        self.xy_z.setRange(int(self.lo[0]), int(self.hi[0]))
        self.xy_z.setValue(round(float(initial_center[0])))
        self.xy_layer = self.xy_scene.add_image(self.xy_slice(self.xy_z.value()), name="Native XY",
                                                translate=self.lo[1:], colormap=style["colormap"],
                                                contrast_limits=style["contrast_limits"], interpolation2d="nearest")
        self.xy_outline = overlay(self.xy_canvas, "segments", 2)
        self.xy_uncertain = overlay(self.xy_canvas, "segments", 2)
        self.brush_circle = overlay(self.xy_canvas, "strip", 2)
        self.redraw_line = overlay(self.xy_canvas, "strip", 2)
        self.redraw_draft = None
        self.redrawn_slices, self.redraw_undo = [], []
        self.contours = None
        self.contour_undo = []
        self.brush_xy = None
        self.brush_marks = Markers(parent=self.xy_canvas.canvas.view.scene)
        self.brush_marks.order = 10001
        self.brush_marks.set_gl_state("translucent", depth_test=False)
        self.strokes, self.queued_strokes, self.brush_undo = [], [], []
        self.pending_stroke = None
        self.brush_timer = QTimer(self)
        self.brush_timer.setInterval(25)
        self.brush_timer.timeout.connect(self.update_brush_pointer)
        xy_layout.addWidget(self.xy_z)
        brush_controls = QHBoxLayout()
        self.brush_mode = QComboBox()
        self.brush_mode.addItem("Navigate", None)
        self.brush_mode.addItem("IN · Include", "in")
        self.brush_mode.addItem("OUT · Exclude", "out")
        self.brush_mode.addItem("Redraw contour on slice", "redraw")
        self.brush_mode.setToolTip("Hold Space and move the pointer over XY to paint.")
        self.brush_mode.currentIndexChanged.connect(self.update_brush_marks)
        brush_controls.addWidget(self.brush_mode)
        self.brush_diameter = QDoubleSpinBox()
        self.brush_diameter.setRange(.10, 1.0)
        self.brush_diameter.setSingleStep(.05)
        self.brush_diameter.setValue(.30)
        self.brush_diameter.setPrefix("Diameter: ")
        self.brush_diameter.setSuffix(" mm")
        self.brush_diameter.valueChanged.connect(self.update_brush_marks)
        brush_controls.addWidget(self.brush_diameter)
        self.undo_stroke = QPushButton("Undo stroke")
        self.undo_stroke.clicked.connect(self.undo_brush)
        brush_controls.addWidget(self.undo_stroke)
        xy_layout.addLayout(brush_controls)
        self.apply_strokes = QPushButton("Apply strokes")
        self.apply_strokes.clicked.connect(self.apply_brush_strokes)
        xy_layout.addWidget(self.apply_strokes)
        redraw_controls = QHBoxLayout()
        self.redraw_reach = QSpinBox()
        self.redraw_reach.setRange(1, 100)
        self.redraw_reach.setValue(10)
        self.redraw_reach.setPrefix("± ")
        self.redraw_reach.setSuffix(" slices")
        redraw_controls.addWidget(self.redraw_reach)
        self.apply_redraw = QPushButton("Apply contour")
        self.apply_redraw.clicked.connect(self.apply_slice_contour)
        redraw_controls.addWidget(self.apply_redraw)
        self.undo_redraw = QPushButton("Undo contour")
        self.undo_redraw.clicked.connect(self.undo_slice_contour)
        redraw_controls.addWidget(self.undo_redraw)
        xy_layout.addLayout(redraw_controls)
        self.contour_mode = QPushButton("Work from contour only")
        self.contour_mode.clicked.connect(self.toggle_contour_mode)
        xy_layout.addWidget(self.contour_mode)
        splitter.addWidget(xy_panel)
        splitter.setSizes([520, 460])
        grid = QGridLayout()
        layout.addLayout(grid)
        for i, axis in enumerate("ZYX", 1):
            grid.addWidget(QLabel(axis), 0, i)

        ell = saved if saved and saved.get("status") == "confirmed" else {}
        self.fields = []
        for row, (label, values, mins, maxs, step) in enumerate((
                ("Center (native voxels)", ell.get("center_zyx", initial_center),
                 self.lo, hi, max(1, round(100/voxel_um))),
                ("Semi-axes (voxels)", ell.get("radii", np.minimum(np.array([3000, 1300, 1300])
                 /voxel_um, (hi-self.lo)/4)), [.01]*3, [max(hi-self.lo)]*3, max(1, round(50/voxel_um))),
                ("Rotation (degrees)", ell.get("angles", [0]*3), [-180]*3, [180]*3, 5)), 1):
            grid.addWidget(QLabel(label), row, 0)
            fields = []
            for i, value in enumerate(values):
                box = QDoubleSpinBox()
                box.setDecimals(4)
                box.setRange(float(mins[i]), float(maxs[i]))
                box.setSingleStep(step)
                box.setValue(value)
                box.setKeyboardTracking(False)
                grid.addWidget(box, row, i+1)
                fields.append(box)
            self.fields.append(fields)
        self.layer = None
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(36)
        layout.insertWidget(1, self.note)
        self.reach = QDoubleSpinBox()
        self.reach.setRange(.05, 2)
        self.reach.setSuffix(" mm")
        self.reach.setValue(.5)
        self.reach.setSingleStep(.05)
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0, 12)
        self.smooth.setValue(2)
        self.smooth.setPrefix("Smoothing: ")
        self.fit_button = QPushButton("Fit surface")
        self.fit_button.clicked.connect(self.fit)
        grid.addWidget(QLabel("Search each side"), 4, 0)
        for i, widget in enumerate((self.reach, self.smooth, self.fit_button), 1):
            grid.addWidget(widget, 4, i)
        self.show_surface = QCheckBox("Show surface")
        self.show_surface.setChecked(True)
        self.show_surface.toggled.connect(self.toggle_surface)
        layout.addWidget(self.show_surface)
        self.compare = QCheckBox("Show initial ellipsoid instead")
        self.compare.toggled.connect(self.display_surface)
        layout.addWidget(self.compare)
        self.reset_surface()
        self.xy_z.valueChanged.connect(self.update_xy_slice)
        self.update_xy_slice(self.xy_z.value())
        for row in self.fields:
            for box in row:
                box.valueChanged.connect(self.reset_surface)
        if ell:
            self.show_record(ell, "Previously confirmed surface.")
        elif saved:
            self.note.setText("Previously marked as having no identifiable grain.")
        self.scene.reset_view()
        self.xy_scene.reset_view()
        self.drag = None

    def showEvent(self, event):
        QApplication.instance().installEventFilter(self)
        super().showEvent(event)
        self.update_brush_marks()

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.brush_timer.stop()
        self.pending_stroke = self.brush_xy = None
        super().hideEvent(event)

    def show_record(self, record, message):
        for row, key in zip(self.fields, ("center_zyx", "radii", "angles")):
            for box, value in zip(row, record[key]):
                with QSignalBlocker(box):
                    box.setValue(value)
        self.fitted_vertices = np.asarray(record["vertices_zyx"])
        self.faces = np.asarray(record["faces"], dtype=int)
        self.redrawn_slices = list(record.get("redrawn_slices", []))
        self.contours = (dict(zip(self.redrawn_slices, map(np.asarray, record["contours_yx"])))
                         if "contours_yx" in record else None)
        self.contour_undo.clear()
        self.redraw_draft = None
        self.redraw_undo.clear()
        self.supported = np.asarray(record["supported"])
        self.strokes = list(record.get("brush_strokes", []))
        self.queued_strokes = list(record.get("pending_brush_strokes", []))
        self.brush_undo.clear()
        self.fitted = True
        self.sync_contour_controls()
        with QSignalBlocker(self.compare):
            self.compare.setChecked(False)
        self.show_surface.setChecked(True)
        self.display_surface()
        center_z = round(record["center_zyx"][0])
        self.xy_z.setValue(min(self.redrawn_slices, key=lambda z: abs(z-center_z))
                           if self.redrawn_slices else center_z)
        partial = " Partial annotation: any surface outside the crop is extrapolated." if record.get("truncated") else ""
        redrawn = (f" Restored {len(self.redrawn_slices)} redrawn slice(s); the reviewed mesh is green."
                   if self.redrawn_slices else "")
        self.note.setText(message+redrawn+partial)

    def begin_drag(self, pos, translate):
        if self.contours is not None or not self.layer.visible:
            return False
        transform = self.canvas.canvas.layer_to_visual[self.layer].node.get_transform("visual", "canvas")
        clip = transform.map(self.vertices[:, ::-1])
        xy = clip[:, :2]/clip[:, 3:4]
        tri = xy[self.display_faces]
        edges = np.roll(tri, -1, axis=1)-tri
        rel = pos-tri
        side = edges[:, :, 0]*rel[:, :, 1]-edges[:, :, 1]*rel[:, :, 0]
        if not ((side.min(axis=1) > 0) | (side.max(axis=1) < 0)).any():
            return False
        center, _, angles = self.params()
        pivot = transform.map(center[::-1])
        pixel = pivot[:2]/pivot[3]
        basis = np.tile(pivot, (2, 1))
        basis[:, :2] += np.eye(2)*pivot[3]
        world = transform.imap(basis)
        right, down = (world[:, :3]/world[:, 3:4])[:, ::-1]-center
        radius = max(8., np.linalg.norm(xy-pixel, axis=1).max())
        self.drag = (translate, pos, center, angles, pixel, right, down, radius)
        return True

    def move_drag(self, pos):
        translate, start, center, angles, pivot, right, down, radius = self.drag
        delta = pos-start
        if translate:
            values = center + right*delta[0] + down*delta[1]
            row = self.fields[0]
        else:
            def arcball(p):
                x, y = (p-pivot)/radius
                v = (right/np.linalg.norm(right)*x + down/np.linalg.norm(down)*y
                     - np.asarray(self.scene.camera.view_direction)*np.sqrt(max(0., 1-x*x-y*y)))
                return v/np.linalg.norm(v)
            a, b = arcball(start), arcball(pos)
            axis = np.cross(a, b)
            sine = np.linalg.norm(axis)
            if sine < 1e-8:
                values = angles
            else:
                rotation = Rotation.from_rotvec(axis*np.arctan2(sine, a@b)/sine)
                values = (rotation*Rotation.from_euler("xyz", angles, degrees=True)).as_euler("xyz", degrees=True)
            row = self.fields[2]
        before = [box.value() for box in row]
        for box, value in zip(row, values):
            with QSignalBlocker(box):
                box.setValue(value)
        if before != [box.value() for box in row]:
            self.reset_surface()

    def active_brush_mode(self):
        mode = self.brush_mode.currentData() if self.brush_mode.isEnabled() else None
        if self.contours is not None and mode != "redraw":
            return None
        if self.redrawn_slices and mode in ("in", "out"):
            return None
        return mode

    def brush_position(self):
        native = self.xy_canvas.canvas.native
        pos = native.mapFromGlobal(QCursor.pos())
        if native.isVisible() and self.window().isActiveWindow() and native.rect().contains(pos):
            return pos
        return None

    def update_brush_pointer(self):
        pos = self.brush_position()
        if pos is not None:
            self.point_brush(pos)
        elif self.brush_xy is not None:
            self.brush_xy = None
            self.update_brush_marks()

    def eventFilter(self, obj, event):
        kind = event.type()
        native = self.xy_canvas.canvas.native
        if kind == QEvent.WindowDeactivate and obj is self.window():
            self.pending_stroke = self.brush_xy = None
            self.update_brush_marks()
        if kind in (QEvent.ShortcutOverride, QEvent.KeyPress, QEvent.KeyRelease) and event.key() == Qt.Key_Space:
            if self.pending_stroke is not None:
                if kind == QEvent.KeyRelease and not event.isAutoRepeat():
                    self.update_brush_pointer()
                    self.finish_brush()
                event.accept()
                return True
            mode = self.active_brush_mode()
            pos = self.brush_position() if mode is not None and kind != QEvent.KeyRelease else None
            if pos is not None and event.modifiers() == Qt.NoModifier:
                if kind == QEvent.KeyPress and not event.isAutoRepeat():
                    self.pending_stroke = dict(mode=mode, points_zyx=[], diameter_mm=self.brush_diameter.value())
                    self.point_brush(pos)
                event.accept()
                return True
        if obj is native:
            if (self.pending_stroke is not None and kind in
                    (QEvent.Wheel, QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)):
                return True
            if kind == QEvent.Wheel and event.modifiers() & Qt.ControlModifier:
                steps = wheel_steps(event)
                if steps:
                    self.xy_z.setValue(self.xy_z.value()+int(np.sign(steps))*max(1, round(abs(steps))))
                    return True
        if obj is self.canvas.canvas.native:
            if (kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton
                    and event.modifiers() in (Qt.NoModifier, Qt.ShiftModifier)
                    and self.active_brush_mode() is None):
                p = event.position()
                if self.begin_drag(np.array([p.x(), p.y()]), event.modifiers() == Qt.ShiftModifier):
                    return True
            if self.drag is not None:
                release = kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
                if kind == QEvent.MouseMove or release:
                    p = event.position()
                    self.move_drag(np.array([p.x(), p.y()]))
                    if release:
                        self.drag = None
                    return True
                if kind in (QEvent.Hide, QEvent.UngrabMouse, QEvent.WindowDeactivate):
                    self.drag = None
        return super().eventFilter(obj, event)

    def params(self):
        return [np.array([box.value() for box in row]) for row in self.fields]

    def toggle_surface(self, visible):
        self.layer.visible = visible and (self.contours is None or self.fitted)
        self.update_xy_outline()
        self.update_brush_marks()

    def point_brush(self, pos):
        canvas = self.xy_canvas.canvas
        y, x = canvas._map_canvas2world((pos.x(), pos.y()), canvas.view)[-2:]
        point = np.array([self.xy_z.value(), y, x])
        previous, self.brush_xy = self.brush_xy, None
        if np.isfinite(point).all() and not outside_crop(point, self.lo, self.hi):
            self.brush_xy = (x, y)
            if self.pending_stroke is not None:
                self.sample_brush(point)
        if self.brush_xy != previous:
            self.update_brush_marks()

    def sample_brush(self, point):
        points = self.pending_stroke["points_zyx"]
        spacing = (max(1, 35/self.anchor["voxel_um"]) if self.pending_stroke["mode"] == "redraw"
                   else max(1, min(100, 250*self.pending_stroke["diameter_mm"])/self.anchor["voxel_um"]))
        if not points:
            points.append(point.tolist())
        else:
            last = np.asarray(points[-1])
            length = np.linalg.norm(point-last)
            if length < spacing/2:
                return
            count = 1 if self.pending_stroke["mode"] == "redraw" else int(np.ceil(length/spacing))
            points.extend((last+(point-last)*np.arange(1, count+1)[:, None]/count).tolist())

    def finish_brush(self):
        stroke, self.pending_stroke = self.pending_stroke, None
        if stroke["mode"] == "redraw":
            points = np.asarray(stroke["points_zyx"])
            self.redraw_draft = None
            if len(points) >= 3:
                outline = close_drawn_outline(points[:, 1:], max(2, 100/self.anchor["voxel_um"]))
                z = int(points[0, 0])
                try:
                    perimeter = exterior_outline(outline)
                except ValueError as exc:
                    self.note.setText(f"Contour not recorded at Z={z}: {exc}")
                    wizard_log.info("Grain trace at Z=%d rejected: %s", z, exc)
                else:
                    self.redraw_draft = np.column_stack((np.full(len(perimeter), z), perimeter))
                    self.note.setText("Outer contour extracted from the crossed trace. Review it, then use Apply contour."
                                      if perimeter is not outline else
                                      "Contour recorded. Use Apply contour to add it to the surface.")
            else:
                self.note.setText("Draw one complete loop while holding Space.")
            self.update_brush_marks()
            return
        if stroke["points_zyx"]:
            self.queued_strokes.append(stroke)
            self.note.setText("Stroke recorded. Use Apply strokes to update the mesh.")
        self.update_brush_marks()

    def apply_slice_contour(self):
        if self.redraw_draft is None or self.queued_strokes:
            return
        z = int(self.redraw_draft[0, 0])
        if self.contours is not None:
            self.apply_loft_contour(z)
            return
        before = self.fitted_vertices, self.faces, self.supported, self.redrawn_slices
        try:
            result = redraw_surface(*before[:3], z, self.redraw_draft[:, 1:], self.redraw_reach.value(),
                                    self.redrawn_slices, self.lo, self.hi)
        except ValueError as exc:
            wizard_log.info("Grain redraw at Z=%d rejected: %s", z, exc)
            self.note.setText(f"Contour not applied at Z={z}: {exc}")
            QMessageBox.warning(self, "Contour not applied",
                                f"Z={z}: {exc}\n\nThe mesh is unchanged.")
            return
        self.redraw_undo.append(before)
        self.fitted_vertices, self.faces, self.supported = result
        self.redrawn_slices = sorted({*self.redrawn_slices, z})
        self.redraw_draft = None
        self.display_surface()
        self.xy_z.setValue(z)
        outside = outside_crop(self.fitted_vertices, self.lo, self.hi)
        partial = " Surface outside the crop is extrapolated, not CT-confirmed." if outside.any() else ""
        self.note.setText(f"Contour applied at Z={z}. The updated mesh is green. "
                          f"Review neighbouring slices before saving.{partial}")
        wizard_log.info("Grain redraw at Z=%d applied: %d vertices, %d faces", z, len(result[0]), len(result[1]))

    def undo_slice_contour(self):
        if self.redraw_draft is not None:
            self.redraw_draft = None
        elif self.contours is not None and self.contour_undo:
            self.set_loft(*self.contour_undo.pop())
        elif self.redraw_undo:
            self.fitted_vertices, self.faces, self.supported, self.redrawn_slices = self.redraw_undo.pop()
        self.display_surface()
        self.note.setText("Last contour edit undone.")

    def toggle_contour_mode(self):
        if self.contours is None:
            if self.fitted and QMessageBox.question(
                    self, "Start a new contour-only surface?",
                    "Start from an empty surface? Unsaved edits to the current surface will be discarded.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self.contours = {}
            self.reset_surface()
            self.show_surface.setChecked(True)
            self.note.setText("Hold Space over native XY and trace the first contour, then click Apply contour.")
        else:
            if (self.contours or self.has_redraw_draft) and QMessageBox.question(
                    self, "Leave contour-only mode?",
                    "Return to the ellipsoid? Unsaved contours will be discarded.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self.contours = None
            self.reset_surface()

    def sync_contour_controls(self):
        contour_only = self.contours is not None
        self.contour_mode.setText("Back to ellipsoid" if contour_only else "Work from contour only")
        for widget in (*[box for row in self.fields for box in row], self.reach, self.smooth, self.fit_button):
            widget.setEnabled(not contour_only)
        self.compare.setEnabled(not contour_only and self.fitted)
        if contour_only:
            with QSignalBlocker(self.brush_mode):
                self.brush_mode.setCurrentIndex(self.brush_mode.findData("redraw"))

    def set_loft(self, contours, mesh):
        self.contours = contours
        self.redrawn_slices = sorted(contours)
        self.fitted = mesh is not None
        if mesh is not None:
            self.fitted_vertices, self.faces, self.supported = mesh

    def apply_loft_contour(self, z):
        contours = dict(self.contours)
        contours[z] = self.redraw_draft[:, 1:].copy()
        try:
            mesh = contour_surface(contours) if len(contours) >= 2 else None
        except ValueError as exc:
            wizard_log.info("Grain loft at Z=%d rejected: %s", z, exc)
            self.note.setText(f"Contour not applied at Z={z}: {exc}")
            QMessageBox.warning(self, "Contour not applied", f"Z={z}: {exc}\n\nThe mesh is unchanged.")
            return
        previous = (self.fitted_vertices, self.faces, self.supported) if self.fitted else None
        self.contour_undo.append((self.contours, previous))
        self.set_loft(contours, mesh)
        self.redraw_draft = None
        self.display_surface()
        self.xy_z.setValue(z)
        self.note.setText(f"Mesh rebuilt from {len(contours)} contours. Review both ends before saving."
                          if mesh is not None else "First contour applied. Draw another one on a different slice.")

    def apply_brush_strokes(self):
        center = self.params()[0]
        locked = outside_crop(ellipsoid(*self.params())[0], self.lo, self.hi)
        vertices, applied, undo = self.fitted_vertices, self.strokes.copy(), []
        try:
            for index, stroke in enumerate(self.queued_strokes, 1):
                undo.append(vertices)
                applied.append(stroke)
                vertices = correct_surface(vertices, self.faces, center, self.lo, self.hi,
                                           locked, applied, self.anchor["voxel_um"])
        except ValueError as exc:
            mode = stroke["mode"].upper()
            self.note.setText(f"Stroke {index} ({mode}) could not be applied: {exc} No changes applied.")
            wizard_log.info("Grain brush stroke %d (%s) rejected: %s", index, mode, exc)
            return
        self.brush_undo.extend(undo)
        self.strokes = applied
        self.queued_strokes.clear()
        self.fitted_vertices = vertices
        self.display_surface()
        changed = not np.array_equal(vertices, undo[0]) if undo else False
        self.note.setText("Mesh updated. Review neighbouring XY slices before saving." if changed else
                          "No mesh change: the surface already satisfies these strokes.")

    def undo_brush(self):
        if self.queued_strokes:
            self.queued_strokes.pop()
            self.update_brush_marks()
            self.note.setText("Last unapplied stroke removed.")
        elif self.brush_undo:
            self.fitted_vertices = self.brush_undo.pop()
            self.strokes.pop()
            self.display_surface()
            self.note.setText("Last stroke undone.")

    def update_brush_marks(self, *_):
        contour_only = self.contours is not None
        editing = (self.fitted or contour_only) and not self.compare.isChecked() and self.show_surface.isChecked()
        self.brush_mode.setEnabled(editing)
        self.brush_mode.model().item(0).setEnabled(not contour_only)
        for i in (1, 2):
            self.brush_mode.model().item(i).setEnabled(not contour_only and not self.redrawn_slices)
        mode = self.active_brush_mode()
        if mode is not None and not self.brush_timer.isActive():
            self.brush_timer.start()
        elif mode is None:
            self.brush_timer.stop()
            self.brush_xy = None
        self.brush_diameter.setEnabled(mode in ("in", "out") and self.pending_stroke is None)
        idle = editing and self.pending_stroke is None
        self.undo_stroke.setEnabled(idle and not self.redrawn_slices and bool(self.queued_strokes or self.brush_undo))
        self.apply_strokes.setEnabled(idle and not self.redrawn_slices and bool(self.queued_strokes))
        self.apply_strokes.setText(f"Apply strokes ({len(self.queued_strokes)})")
        self.brush_circle.visible = mode in ("in", "out") and self.brush_xy is not None
        if self.brush_circle.visible:
            diameter = (self.pending_stroke["diameter_mm"] if self.pending_stroke
                        else self.brush_diameter.value())
            radius = diameter*500/self.anchor["voxel_um"]
            theta = np.linspace(0, 2*np.pi, 49)
            circle = np.asarray(self.brush_xy)+radius*np.column_stack((np.cos(theta), np.sin(theta)))
            self.brush_circle.set_data(pos=circle.astype(np.float32), color=self.brush_color(mode))
        z = self.xy_z.value()
        drawing = self.pending_stroke
        if drawing is not None and drawing["mode"] == "redraw":
            preview = np.asarray(drawing["points_zyx"]).reshape(-1, 3)
            drawing = None
        else:
            preview = self.redraw_draft
            if preview is not None:
                preview = np.vstack((preview, preview[0]))
        self.redraw_line.visible = bool(editing and preview is not None and len(preview) > 1 and preview[0, 0] == z)
        if self.redraw_line.visible:
            self.redraw_line.set_data(pos=np.ascontiguousarray(preview[:, :0:-1], dtype=np.float32),
                                      color=(1., .94, .40, 1.))
        self.apply_redraw.setEnabled(idle and self.redraw_draft is not None and not self.queued_strokes)
        self.apply_redraw.setToolTip("Apply or undo the queued IN/OUT strokes first." if self.queued_strokes else "")
        undo = self.contour_undo if contour_only else self.redraw_undo
        self.undo_redraw.setEnabled(idle and (self.redraw_draft is not None or bool(undo)))
        self.redraw_reach.setEnabled(idle and not contour_only)
        xy, colors = [], []
        for stroke in self.strokes + self.queued_strokes + ([drawing] if drawing else []):
            for pz, y, x in stroke["points_zyx"]:
                if pz == z:
                    xy.append((x, y))
                    colors.append(self.brush_color(stroke["mode"]))
        self.brush_marks.visible = editing and bool(xy)
        if self.brush_marks.visible:
            self.brush_marks.set_data(np.asarray(xy, dtype=np.float32), face_color=np.asarray(colors),
                                      edge_width=0, size=6)

    @staticmethod
    def brush_color(mode):
        return (.25, 1, .4, 1) if mode == "in" else (1, .25, .6, 1)

    def xy_slice(self, z):
        lo, hi = self.lo.copy(), self.hi+1
        lo[0], hi[0] = z, z+1
        return display_block(self.volume, self.masks, lo, hi, noise=self.noise)[0]

    def update_xy_slice(self, z):
        self.pending_stroke = None
        self.xy_label.setText(f"Native XY · Z = {z} · Wheel: zoom · Ctrl+wheel: slices")
        self.xy_layer.data = self.xy_slice(z)
        ymin, xmin = self.lo[1:]-.5
        ymax, xmax = self.hi[1:]+.5
        self.xy_frame.set_data(pos=np.array([[xmin, ymin, z], [xmax, ymin, z], [xmax, ymax, z],
                                            [xmin, ymax, z], [xmin, ymin, z]], dtype=np.float32),
                               color=(.82, .88, 1., .65))
        self.xy_frame.visible = True
        self.update_xy_outline()
        self.update_brush_marks()

    def update_xy_outline(self):
        if not self.show_surface.isChecked():
            self.xy_outline.visible = False
            self.xy_uncertain.visible = False
            return
        if self.contours is not None and not self.fitted:
            trace = self.contours.get(self.xy_z.value())
            self.xy_uncertain.visible = False
            self.xy_outline.visible = trace is not None
            if trace is not None:
                edges = np.stack((trace, np.roll(trace, -1, axis=0)), axis=1)
                self.xy_outline.set_data(pos=np.ascontiguousarray(edges.reshape(-1, 2)[:, ::-1], dtype=np.float32),
                                         color=REDRAWN_COLOR.colors[0])
            return
        ids, segments = xy_intersections(self.vertices[self.display_faces], self.xy_z.value())
        certain = (self.supported[self.display_faces[ids]].all(axis=1)
                   if self.fitted and not self.compare.isChecked() else np.ones(len(ids), bool))
        dashed = segments[~certain]
        if len(dashed):
            a, b = dashed.transpose(1, 0, 2)
            dashed = np.stack((a, a+.35*(b-a), a+.65*(b-a), b), axis=1)
        for line, parts in ((self.xy_outline, segments[certain]), (self.xy_uncertain, dashed)):
            line.visible = bool(len(parts))
            if len(parts):
                xy = np.ascontiguousarray(parts.reshape(-1, 2)[:, ::-1], dtype=np.float32)
                line.set_data(pos=xy, color=self.surface_color.colors[0])

    def display_surface(self):
        if self.contours is not None and not self.fitted:
            self.layer.visible = False
            self.update_xy_outline()
            self.update_brush_marks()
            return
        show_fit = self.fitted and not self.compare.isChecked()
        vertices = self.fitted_vertices if show_fit else ellipsoid(*self.params())[0]
        self.vertices = vertices
        self.display_faces = self.faces if show_fit else sphere()[1]
        data = (vertices, self.display_faces)
        color = (REDRAWN_COLOR if self.redrawn_slices else FITTED_COLOR) if show_fit else INITIAL_COLOR
        self.surface_color = color
        if self.layer is None:
            self.layer = self.scene.add_surface(data, name="Grain", opacity=.5, colormap=color)
        else:
            self.layer.data = data
            self.layer.colormap = color
        self.layer.visible = self.show_surface.isChecked()
        self.update_xy_outline()
        self.update_brush_marks()

    def reset_surface(self, *_):
        self.fitted = False
        self.faces = sphere()[1]
        self.redrawn_slices.clear()
        self.redraw_undo.clear()
        self.contour_undo.clear()
        self.redraw_draft = None
        self.strokes.clear()
        self.queued_strokes.clear()
        self.brush_undo.clear()
        with QSignalBlocker(self.compare):
            self.compare.setChecked(False)
        self.sync_contour_controls()
        self.display_surface()
        self.note.setText("Initial ellipsoid (orange). Position it, then click Fit surface.")

    def fit(self):
        params = self.params()
        voxel_um = self.anchor["voxel_um"]
        reach_mm = min(self.reach.value(), .8*min(params[1])*voxel_um/1000)
        try:
            vertices, valid = refine(self.volume, self.lo, self.hi, *params,
                                     self.reach.value()*1000/voxel_um, self.smooth.value(),
                                     masks=self.masks, voxel_um=voxel_um)
        except ValueError as exc:
            previous = " Previous fit kept." if self.fitted else ""
            self.note.setText(f"Fit failed (±{reach_mm:.2f} mm): {exc}{previous}")
            wizard_log.info("Grain fit failed (reach ±%.2f mm): %s", reach_mm, exc)
            return
        self.fitted_vertices = vertices
        self.faces = sphere()[1]
        self.redrawn_slices.clear()
        self.redraw_undo.clear()
        self.redraw_draft = None
        self.supported = valid
        self.strokes.clear()
        self.queued_strokes.clear()
        self.brush_undo.clear()
        self.fitted = True
        self.compare.setEnabled(True)
        with QSignalBlocker(self.compare):
            self.compare.setChecked(False)
        self.show_surface.setChecked(True)
        self.display_surface()
        base = ellipsoid(*params)[0]
        missing = outside_crop(base, self.lo, self.hi)
        movement_mm = np.linalg.norm(vertices[~missing]-base[~missing], axis=1)*voxel_um/1000
        partial = f" Partial fit: {missing.sum()} outside vertices unchanged." if missing.any() else ""
        self.note.setText(f"Fitted surface (cyan): {valid.sum()}/300 normals supported. Dashed XY: uncertain. "
                          f"Displacement: {np.median(movement_mm):.2f} mm median, "
                          f"{movement_mm.max():.2f} mm max.{partial} Review before saving.")
        wizard_log.info("Grain 3D edge fit: %d/300 normals, reach ±%.2f mm, median/max displacement %.3f/%.3f mm",
                        valid.sum(), reach_mm, np.median(movement_mm), movement_mm.max())

    @property
    def has_redraw_draft(self):
        return (self.redraw_draft is not None
                or (self.pending_stroke is not None and self.pending_stroke["mode"] == "redraw"))

    def discard_redraw_draft(self):
        self.redraw_draft = None
        if self.pending_stroke is not None and self.pending_stroke["mode"] == "redraw":
            self.pending_stroke = None
        self.update_brush_marks()

    def annotation(self, *, ignore_redraw_draft=False):
        if not self.fitted:
            if self.contours is not None:
                raise ValueError("Apply contours on at least two different slices before saving.")
            raise ValueError("Fit and review the grain surface first.")
        if self.has_redraw_draft and not ignore_redraw_draft:
            raise ValueError("Apply contour or undo the draft before saving.")
        if self.contours is not None:
            low, high = self.fitted_vertices.min(axis=0), self.fitted_vertices.max(axis=0)
            center, radii, angles = (low+high)/2, (high-low)/2, np.zeros(3)
            truncated = False
        else:
            center, radii, angles = self.params()
            truncated = bool(outside_crop(ellipsoid(center, radii, angles)[0], self.lo, self.hi).any())
        record = dict(self.anchor, status="confirmed", center_zyx=center.tolist(),
                      radii=radii.tolist(), angles=angles.tolist(), vertices_zyx=self.fitted_vertices.tolist(),
                      faces=self.faces.tolist(), supported=self.supported.tolist(),
                      truncated=truncated)
        if self.strokes:
            record["brush_strokes"] = self.strokes
        if self.queued_strokes:
            record["pending_brush_strokes"] = self.queued_strokes
        if self.redrawn_slices:
            record["redrawn_slices"] = list(self.redrawn_slices)
        if self.contours is not None:
            record["contours_yx"] = [self.contours[z].tolist() for z in self.redrawn_slices]
        validate_annotation(record, self.shape)
        return record
