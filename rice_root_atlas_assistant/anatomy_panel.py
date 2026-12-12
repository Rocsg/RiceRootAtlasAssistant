"""Review controls for the second, translated image in the unrolled canvas."""
import numpy as np
from vispy.scene.visuals import Line, Markers
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QLabel, QPushButton, QWidget

from .anatomy import (CONTOUR_COLORS, RootContours, calibration_midpoint, cortical_mask,
                      inner_rim, section_overlay, xylem_preview)
from .population import iodine_protocol


class AnatomyPanel(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.layer = None
        self.outlines = []
        self.contours = None
        self.handles = None
        self.directions = np.eye(2)  # XY: horizontal for stele, vertical for root.
        self.drag = None
        self.index = None
        self.automatic = None
        self.scan_timer = QTimer(self)
        self.scan_timer.setSingleShot(True)
        self.scan_timer.timeout.connect(lambda: self.select(editor.slider.value()))
        self.controls = []
        self.edited = False
        self.dirty = False
        grid = QGridLayout(self)
        for row, name in enumerate(("Stele / endodermis", "Root")):
            grid.addWidget(QLabel(name), row, 0)
            for col, label in enumerate(("Y", "X", "Radius")):
                field = QDoubleSpinBox()
                field.setPrefix(label+" ")
                field.setRange(1 if col == 2 else 0, 2*editor.half-1)
                field.setDecimals(3 if col == 2 else 1)
                field.setSingleStep(.5)
                self.controls.append(field)
                field.valueChanged.connect(self.edit)
                grid.addWidget(field, row, col+1)
        grid.addWidget(QLabel("Inner sclerenchyma edge"), 6, 0)
        self.inner_percent = QDoubleSpinBox()
        self.inner_percent.setRange(.01, 99.99)
        self.inner_percent.setSuffix("% of outer radius")
        self.inner_percent.valueChanged.connect(self.edit_inner)
        grid.addWidget(self.inner_percent, 6, 1, 1, 2)
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(4)
        self.threshold.setRange(-1e30, 1e30)
        lo, hi = editor.owner.image.contrast_limits
        locked = editor.owner.anatomy_threshold
        self.threshold.setValue(locked if locked is not None else
                                getattr(editor.owner, "calibration_preview", (lo+hi)/2))
        self.threshold.setEnabled(locked is None)
        self.threshold.setPrefix("Dark threshold ≤ ")
        self.threshold.valueChanged.connect(self.preview_threshold)
        grid.addWidget(self.threshold, 0, 4)
        self.save = QPushButton("Save this measurement")
        self.save.clicked.connect(self.record)
        grid.addWidget(self.save, 1, 4)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        grid.addWidget(self.summary, 2, 0, 1, 5)
        self.lock = QPushButton("Lock threshold for entire acquisition")
        self.lock.setEnabled(locked is None)
        self.lock.clicked.connect(self.lock_threshold)
        grid.addWidget(self.lock, 3, 0, 1, 3)
        self.brush = QComboBox()
        self.brush.addItems(["Navigate", "Paint: cavity", "Paint: tissue", "Paint: unreadable", "Erase"])
        self.brush.setToolTip("Navigate: drag a handle to adjust the circle while keeping the opposite handle fixed.")
        self.brush.currentIndexChanged.connect(self.draw)
        grid.addWidget(self.brush, 3, 3)
        self.blind = QCheckBox("Hide prediction")
        self.blind.toggled.connect(self.draw)
        grid.addWidget(self.blind, 3, 4)
        self.review = QPushButton("Show largest unchecked radius deviation")
        self.review.clicked.connect(self.review_worst)
        grid.addWidget(self.review, 4, 0, 1, 5)
        self.references = editor.owner.anatomy_references
        marked = iodine_protocol(editor.owner.project)
        self.iodinated = QCheckBox("Detect Iodinated xylems")
        self.cavitated = QCheckBox("Detect cavitated xylems")
        for col, box in enumerate((self.iodinated, self.cavitated)):
            box.setChecked(marked)
            box.setEnabled(self.references is not None)
            if self.references is None:
                box.setToolTip("Requires background and water calibration references.")
            box.toggled.connect(self.draw)
            grid.addWidget(box, 7, col*2, 1, 2)
        if self.references is not None:
            calibration = QLabel(f"Background: {self.references['background']:g} · Water: {self.references['water']:g}")
            grid.addWidget(calibration, 5, 0, 1, 5)
        self.last_point = None

    def preview_threshold(self, value):
        self.editor.owner.calibration_preview = value
        self.draw()

    def lock_threshold(self):
        owner = self.editor.owner
        affected = [root for root in owner.roots if root.get("review", {}).get("aerenchyma")]
        for root in affected:
            root["review"]["aerenchyma"] = False
        owner.anatomy_threshold = self.threshold.value()
        try:
            owner.save_project()
        except (OSError, ValueError) as exc:
            owner.anatomy_threshold = None
            for root in affected:
                root["review"]["aerenchyma"] = True
            self.summary.setText(f"Save failed: {exc}")
            return
        self.threshold.setEnabled(False)
        if affected:
            owner.count_roots()
        self.lock.setEnabled(False)
        self.draw()

    def edit(self):
        self.dirty = True
        self.edited = True
        self.draw()

    def edit_inner(self):
        self.inner_source = "manual"
        self.dirty = True
        self.draw()

    def select(self, index):
        e = self.editor
        records = e.root.get("anatomy", {})
        if self.automatic is None or self.automatic.stack is not e.image.data:
            outer_level = calibration_midpoint(self.references) if self.references is not None else None
            self.automatic = RootContours(e.image.data, e.half, outer_level)
        if self.automatic.trend is None:
            self.automatic.scan(16 if len(e.image.data)>64 else 64)
            if self.automatic.trend is None:
                self.setEnabled(False)
                self.summary.setText(f"Analyzing edges: {self.automatic.cursor}/{len(e.image.data)} slices…")
                self.scan_timer.start(1)
                return
            self.automatic.refit(records)
            self.setEnabled(True)
            self.review.setEnabled(self.automatic.worst(records) is not None)
        if self.index != index:
            self.index = index
            self.drag = None
            self.directions = np.eye(2)
            self.edited = False
            self.dirty = False
            record = e.root.get("anatomy", {}).get(str(index))
            self.origin = ""
            self.labels = np.zeros(e.image.data.shape[1:], np.uint8)
            self.last_point = None
            if record:
                geometry = record["geometry"]
                self.detected = True
                for value, indices in record.get("annotations", {}).items():
                    self.labels.flat[indices] = int(value)
            else:
                geometry, self.origin = self.automatic.proposal(records, e.distance, index)
                self.detected = self.origin != "Not detected"
            for field, value in zip(self.controls, geometry):
                field.blockSignals(True)
                field.setValue(value)
                field.blockSignals(False)
            center, row, col = (axis[index] for axis in e.frames)
            y, x = np.mgrid[-e.half:e.half, -e.half:e.half]
            coords = center + y[..., None]*row + x[..., None]*col
            self.valid = ((coords >= 0) & (coords <= np.array(e.owner.volume.shape)-1)).all(axis=-1)
            self.rim_geometry = None
            if record and "inner_rim" in record:
                self.inner_source = record["inner_rim"]["source"]
                self.inner_percent.blockSignals(True)
                self.inner_percent.setValue(record["inner_rim"]["percent"])
                self.inner_percent.blockSignals(False)
                self.rim_geometry = [f.value() for f in self.controls]
            else:
                self.inner_source = None
        self.draw()

    def review_worst(self):
        i = self.automatic.worst(self.editor.root.get("anatomy", {}))
        if i is not None:
            self.editor.slider.setValue(i)

    def handle_event(self, event):
        kind = event.type()
        pos = np.array([event.position().x(), event.position().y()])
        transform = self.handles.get_transform("visual", "canvas")
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            mapped = transform.map(self.handle_xy)
            distances = np.linalg.norm(mapped[:,:2]/mapped[:,3:] - pos, axis=1)
            hit = int(np.argmin(distances))
            if distances[hit] > 7:
                return False
            self.drag = (hit, self.handle_xy[hit ^ 1].copy(), pos, self.handle_xy[hit].copy())
            return True
        if self.drag is None:
            return False
        hit, fixed, press, initial = self.drag
        if kind == QEvent.MouseButtonRelease:
            self.drag = None
        elif kind != QEvent.MouseMove:
            return False
        coords = transform.imap(np.array([press, pos]))
        delta = np.diff(coords[:,:2]/coords[:,3:], axis=0)[0]
        if not delta.any() and kind == QEvent.MouseButtonRelease and not self.edited:
            return True
        end = initial+delta
        end -= [self.layer.translate[-1], 0]
        end = np.clip(end, 0, np.array(self.labels.shape[::-1])-1)
        end += [self.layer.translate[-1], 0]
        diameter = end-fixed
        length = np.linalg.norm(diameter)
        if length >= 2:
            circle = hit//2
            self.directions[circle] = diameter/length * (1 if hit%2 else -1)
            cx, cy = (end+fixed)/2
            for field, value in zip(self.controls[3*circle:3*circle+3],
                                    (cy, cx-self.layer.translate[-1], length/2)):
                field.blockSignals(True)
                field.setValue(value)
                field.blockSignals(False)
            self.edit()
        return True

    def paint_event(self, event):
        if self.layer is None or not self.isEnabled():
            return False
        if not self.brush.currentIndex():
            return self.handle_event(event)
        kind = event.type()
        if kind == QEvent.MouseButtonRelease and self.last_point is not None:
            self.last_point = None
            return True
        if not ((kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton)
                or (kind == QEvent.MouseMove and self.last_point is not None and event.buttons() & Qt.LeftButton)):
            return False
        canvas = self.editor.canvas.canvas
        pos = event.position()
        world = canvas._map_canvas2world((pos.x(), pos.y()), canvas.view)
        point = np.asarray(self.layer.world_to_data(world)[-2:])
        if kind == QEvent.MouseButtonPress and not ((point >= 0) & (point < self.labels.shape)).all():
            return False
        start = self.last_point if kind == QEvent.MouseMove else point
        self.last_point = point
        y, x = np.indices(self.labels.shape)
        dy, dx = point-start
        t = np.clip(((y-start[0])*dy+(x-start[1])*dx)/max(dy*dy+dx*dx, 1e-12), 0, 1)
        stroke = ((y-start[0]-t*dy)**2 + (x-start[1]-t*dx)**2 <= 2.25)
        self.labels[stroke & self.usable] = self.brush.currentIndex() % 4
        self.dirty = True
        self.draw()
        return True

    def draw(self):
        if self.index is None:
            return
        e = self.editor
        plane = e.image.data[self.index]
        geometry = [f.value() for f in self.controls]
        if self.rim_geometry != geometry and self.inner_source != "manual":
            fraction, self.inner_source = inner_rim(plane, self.valid, geometry)
            self.inner_percent.blockSignals(True)
            self.inner_percent.setValue(100*fraction)
            self.inner_percent.blockSignals(False)
        self.rim_geometry = geometry
        inner_radius = geometry[5]*self.inner_percent.value()/100
        threshold = self.threshold.value()
        self.usable = cortical_mask(plane.shape, geometry)[2] & self.valid
        predicted = int(np.count_nonzero(self.usable & (plane <= threshold)))
        unreadable = bool(np.any(self.usable & (self.labels == 3)))
        overlay, area, dark, reason = section_overlay(plane, self.valid, geometry, threshold,
                                                     self.labels, self.blind.isChecked())
        xylem = ""
        cavitated, iodinated = self.cavitated.isChecked(), self.iodinated.isChecked()
        if self.references is not None and not self.blind.isChecked() and (cavitated or iodinated):
            empty, iodine, bright_threshold = xylem_preview(plane, self.valid, geometry, self.references,
                                                            cavitated=cavitated, iodinated=iodinated)
            details = []
            if cavitated:
                overlay[empty] = (55, 215, 210, 170)
                details.append(f"presumed void (cyan) {empty.sum()} px")
            if iodinated:
                overlay[iodine] = (255, 170, 45, 185)
                bright = f"{iodine.sum()} px (threshold ≥ {bright_threshold:.4g})" if iodine.any() else "no cluster"
                details.append(f"presumed iodine (orange) {bright}")
            xylem = " · Stele: " + "; ".join(details) + "."
        lo, hi = e.image.contrast_limits
        gray = np.clip((plane.astype(float)-lo)/max(hi-lo, 1e-12), 0, 1)*255
        alpha = overlay[..., 3:4]/255.
        rgb = (gray[..., None]*(1-alpha)+overlay[..., :3]*alpha).astype(np.uint8)
        if self.layer is None:
            self.layer = e.scene.add_image(rgb, rgb=True, name="Anatomie", translate=(0, plane.shape[1]+4),
                                           contrast_limits=(0, 255))
            for color in CONTOUR_COLORS:
                line = Line(parent=e.canvas.canvas.view.scene, color=color, width=1.5,
                            method="gl", connect="strip")
                line.order = 10000
                line.set_gl_state("translucent", depth_test=False)
                self.outlines.append(line)
            self.handles = Markers(parent=e.canvas.canvas.view.scene, scaling="fixed")
            self.handles.order = 10001
            self.handles.set_gl_state("translucent", depth_test=False)
            e.scene.reset_view()
        else:
            self.layer.data = rgb
        angles = np.linspace(0, 2*np.pi, 361)
        circles = np.reshape([*geometry, *geometry[3:5], inner_radius], (3,3))
        self.contours = circles[:,None,:2] + circles[:,None,2:] * np.column_stack((np.sin(angles),np.cos(angles)))
        for line, points in zip(self.outlines, self.contours):
            line.set_data(pos=(points[:,::-1]+[self.layer.translate[-1],0]).astype("float32"))
        if e.isVisible():
            e.show_section_frame()
        circles = circles[:2]  # The inner rim shares the root center.
        centers = circles[:,[1,0]] + [self.layer.translate[-1], 0]
        offsets = self.directions*circles[:,2:3]
        self.handle_xy = np.stack((centers-offsets, centers+offsets), axis=1).reshape(4,2)
        self.handles.set_data(pos=self.handle_xy.astype("float32"), size=8, symbol="square",
                              edge_width=1, edge_color="white",
                              face_color=["#f537c8"]*2+["#46f05a"]*2)
        self.handles.visible = not self.brush.currentIndex()
        annotations = {str(v): np.flatnonzero(self.labels == v).tolist() for v in (1, 2, 3)
                       if np.any(self.labels == v)}
        self.measurement = dict(method="threshold-v1", geometry=geometry, threshold=threshold, cortex_px=area,
                                inner_rim=dict(percent=self.inner_percent.value(), source=self.inner_source),
                                predicted_dark_px=predicted, dark_px=None if unreadable else dark,
                                annotations=annotations)
        previous = e.root.get("anatomy", {}).get(str(self.index))
        saved = self.measurement == previous
        status = "Validated" if saved else "To check"
        self.save.setText("Save as unreadable" if unreadable else "Anchor contours and save")
        if saved and not unreadable:
            status = "Reference slice"
            if self.automatic.conflict[self.index]:
                status += " · ancres incompatibles avec la pente cible"
        elif not previous and self.origin:
            status = self.origin + " · to check"
        if previous and "method" not in previous:
            status = f"Previous measurement (threshold {previous['threshold']:g}) · revalidate"
        if not self.detected and not self.edited:
            reason = reason or "Contours not detected: adjust the starting circles."
        if np.hypot(geometry[0]-geometry[3], geometry[1]-geometry[4])+geometry[2] >= inner_radius:
            reason = reason or "The central contour must be inside the inner sclerenchyma edge."
        if reason:
            result = reason
        elif unreadable:
            result = "Illisible : pas de ratio."
        elif self.blind.isChecked():
            result = "Annotation without displayed prediction."
        else:
            result = f"Aerenchyma / cortex: {dark}/{area} px² ({100*dark/area:.1f}%) · raw prediction: {100*predicted/area:.1f}%"
        self.summary.setText(f"{status} · Inner rim (yellow): {self.inner_source} · {result}{xylem}")
        self.save.setEnabled(not reason and not saved and e.owner.anatomy_threshold is not None)

    def record(self):
        e = self.editor
        records = e.root.get("anatomy", {})
        old_review = e.root.get("review")
        if old_review:
            e.root["review"] = dict(old_review, aerenchyma=False)
            previous = records.get(str(self.index), {})
            if self.measurement["geometry"][:3] != previous.get("geometry", [])[:3]:
                e.root["review"]["stele"] = False
            if self.measurement["geometry"][3:] != previous.get("geometry", [])[3:]:
                e.root["review"]["contour"] = False
        e.root["anatomy"] = {**records, str(self.index): self.measurement}
        try:
            e.owner.save_project()
        except (ValueError, OSError) as exc:
            e.root["anatomy"] = records
            if old_review:
                e.root["review"] = old_review
            self.summary.setText(f"Save failed: {exc}")
            return
        self.automatic.refit(e.root["anatomy"])
        self.dirty = False
        if old_review:
            e.owner.count_roots()
        self.review.setEnabled(self.automatic.worst(e.root["anatomy"]) is not None)
        self.draw()

    def suspend(self):
        self.contours = None
        self.scan_timer.stop()
        self.last_point = self.drag = None
        if self.layer is not None:
            self.handles.parent = None
            self.handles = None
            for line in self.outlines:
                line.parent = None
            self.outlines.clear()
            self.editor.scene.layers.remove(self.layer)
            self.layer = None
            self.editor.scene.reset_view()
