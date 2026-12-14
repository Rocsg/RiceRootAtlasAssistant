"""First-open plant wizard. Computation reads the raw volume; only Apply saves."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from time import monotonic
from uuid import uuid4

import numpy as np
from qtpy.QtCore import QEvent, Qt, QSignalBlocker, QTimer
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                            QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout,
                            QWidget)
from scipy.ndimage import binary_erosion

from . import diagnostics, stake
from .junction_views import JunctionViews
from .stake_detection import StakeDetectionUncertain
from .stake_ellipse_editor import EllipseHandles, StakePreview
from .stake_gap import trajectory_preview
from .stones import EDGE_CONTRAST, HALO_UM, StoneMask, detect as detect_stones
from .tiff_properties import isotropic_voxel_um
from .wizard_background import estimate_background
from .wizard_layout import size_editor
from .wizard_profile import phase, profile_run


REVIEW_SAVED_JUNCTION = True


def interpolated_preview(candidates):
    """Join candidate ellipses for display only, without extending past the anchors."""
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda model: model["nodes"][0][0])
    return dict(candidates[0], nodes=[model["nodes"][0] for model in candidates],
                ellipses=[model["ellipses"][0] for model in candidates])


def padded_mask(model, margin_voxels):
    def padded(ellipse):
        return dict(ellipse, radii=(np.asarray(ellipse["radii"]) + margin_voxels).tolist())
    return dict(padded(model), ellipses=[padded(e) for e in model["ellipses"]])


class PlantWizard(QDialog):
    def __init__(self, editor, *, only=None):
        super().__init__(editor)
        size_editor(self)
        self.setWindowTitle({
            None: "Plant wizard · background, stake, T0, shoot boundary, grain, stones and junction mask",
            "background": "Redefine background",
            "stake": "Redefine stake",
            "junction": "Redefine center",
            "manual_t0": "Place T0 manually",
            "shoot": "Redefine shoot boundary",
            "grain": "Redefine grain",
            "stones": "Review stones",
            "junction_mask": "Root, junction and grain segmentation",
        }[only])
        self.setModal(True)
        self.editor = editor
        self.only = only
        self.background = self.mask = self.future = None
        self.original_mask = None
        self.saved_stake_snapshot = None
        self.keep_shoot_absence = self.keep_grain_absence = False
        self.ellipse_corrections = {}
        saved_stake = editor.stakes[-1] if editor.stakes else {}
        self.stake_absent_z = saved_stake.get("absent_z", [])
        marks = saved_stake.get("absence_marks", {})
        self.stake_fixed_absence = marks.get("fixed", self.stake_absent_z)
        self.stake_missing = set(marks.get("missing", ()))
        self.stake_present = set(marks.get("present", ()))
        self.candidates = []
        self.candidate_index = 0
        self.candidate_review_z = None
        self.review_index = 0
        self.info = {}
        self.stake_zoom_level = 0.
        self.stake_pan = np.zeros(2)
        self.stake_pixel_pitch = np.ones(2)
        self.stake_pan_bounds = None
        self.run_id = uuid4().hex[:8]
        self.started_at = monotonic()
        self.stage = "background"
        self.junction_point = None
        self.voxel_um = editor.fit_fields[0].value()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plant-wizard")
        self.cancelled = Event()
        self.timer = QTimer(self)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self.poll)
        self.finished.connect(self.stop)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Wizard calculation progress")
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.preview = StakePreview()
        self.preview.setFocusPolicy(Qt.ClickFocus)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.zoomed.connect(self.zoom_stake)
        self.preview.control_scrolled.connect(self.scroll_preview_slice)
        self.preview.panned.connect(self.pan_stake)
        layout.addWidget(self.preview, 1)
        self.preview.resized.connect(self.render)
        self.position = QLabel()
        layout.addWidget(self.position)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, editor.volume.shape[0]-1)
        self.slider.valueChanged.connect(self.render)
        layout.addWidget(self.slider)
        self.junction_layout = QVBoxLayout()
        layout.addLayout(self.junction_layout)
        self.zoom = QCheckBox("Zoom on proposed stake")
        self.zoom.setToolTip("Keep the last known stake framing outside the proposed mask.")
        self.zoom.toggled.connect(self.render)
        layout.addWidget(self.zoom)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.inspect = QPushButton("Next sampled cube")
        self.inspect.clicked.connect(self.inspect_slice)
        self.cube_index = 0
        row.addWidget(self.inspect)
        self.material = QComboBox()
        self.material.setEditable(True)
        row.addWidget(self.material)
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0, 500)
        self.margin.setSuffix(" µm margin")
        self.margin.setValue(self.voxel_um)
        self.margin.valueChanged.connect(self.render)
        row.addWidget(self.margin)
        self.correct = QPushButton("Edit ellipse…")
        self.correct.clicked.connect(self.edit_ellipse)
        row.addWidget(self.correct)
        self.correct.hide()
        self.slice_ok = QPushButton("Slice OK")
        self.slice_ok.setStyleSheet("QPushButton:enabled { background: #186c87; color: white; "
                                    "font-weight: bold; padding: 6px 12px; }")
        self.slice_ok.setToolTip("Enter: use this contour as an anchor. Two anchors interpolate the slices between them.")
        self.slice_ok.clicked.connect(self.accept_stake_slice)
        self.slice_ok.hide()
        row.addWidget(self.slice_ok)
        self.stake_absence = QPushButton("No stake")
        self.stake_absence.setToolTip("Mark absence up to the nearest Slice OK in each direction.")
        self.stake_absence.clicked.connect(self.toggle_stake_absence)
        self.stake_absence.hide()
        row.addWidget(self.stake_absence)
        self.rerun_stake = QPushButton("Re-run stake detector")
        self.rerun_stake.clicked.connect(lambda: self.to_stake(redetect=True))
        self.rerun_stake.hide()
        row.addWidget(self.rerun_stake)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply = QPushButton("Confirm background" if only == "background" else "Confirm background and continue")
        self.apply.setEnabled(False)
        self.apply.setStyleSheet(
            "QPushButton:enabled { background-color: #247a38; color: white; "
            "font-weight: bold; padding: 8px; border-radius: 4px; }"
            "QPushButton:enabled:hover { background-color: #2f9647; }")
        self.apply.clicked.connect(self.commit)
        buttons.addWidget(self.apply)
        self.manual = QPushButton("Draw two ellipses instead")
        self.manual.clicked.connect(self.manual_stake)
        buttons.addWidget(self.manual)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.material.hide()
        self.margin.hide()
        self.zoom.hide()
        self.manual.hide()
        self.log_event(f"Opened project={editor.project.name}, source={editor.source.name}, "
                       f"volume ZYX={editor.volume.shape}; source image is read-only.")
        self.render()
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
                and self.stage in ("stake", "junction_mask")
                and isinstance(obj, QWidget) and obj.window() is self):
            # Editors get first use of Enter, but not the dialog's default Save button.
            if isinstance(self.focusWidget(), (QLineEdit, QComboBox, QAbstractSpinBox)):
                return obj is self
            views = getattr(self, "junction_mask_views", None)
            button = self.slice_ok if self.stage == "stake" else (views.apply_outline if views else None)
            if (not event.isAutoRepeat() and self.future is None and button is not None
                    and button.isVisible() and button.isEnabled()):
                button.click()
            return True
        return super().eventFilter(obj, event)

    def begin(self):
        if self.only == "stake":
            self.to_stake()
        elif self.only in ("junction", "manual_t0"):
            self.to_junction()
        elif self.only == "shoot":
            self.to_shoot()
        elif self.only == "grain":
            self.to_grain()
        elif self.only == "stones":
            self.to_stones()
        elif self.only == "junction_mask":
            self.to_junction_mask()
        else:
            noise = self.editor.loaded_state.get("background_noise")
            if noise is None:
                self.start(estimate_background, self.editor.volume)
            else:
                self.status.setText(f"Saved background: mean {noise[0]:.3g}, SD {noise[1]:.3g}.")
                self.apply.setText("Keep saved background")
                self.apply.setEnabled(True)
                self.inspect.setEnabled(False)
                self.review_action("Re-estimate background", self.rerun_background)

    def review_action(self, text, callback):
        button = QPushButton(text)
        button.clicked.connect(lambda: callback() if self.future is None else None)
        self.junction_layout.addWidget(button)
        return button

    def clear_review_controls(self):
        while self.junction_layout.count():
            widget = self.junction_layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()

    def rerun_background(self):
        self.clear_review_controls()
        self.apply.setText("Confirm new background estimate")
        self.start(estimate_background, self.editor.volume)

    def log_event(self, text):
        diagnostics.wizard_log.info("Wizard[%s] +%.1fs %s", self.run_id,
                                    monotonic()-self.started_at, text)

    def stop(self, result):
        QApplication.instance().removeEventFilter(self)
        if self.stage == "junction_mask" and hasattr(self, "junction_mask_views"):
            self.junction_mask_views.checkpoint()
        self.cancelled.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.timer.stop()
        self.log_event("Wizard finished." if result == QDialog.Accepted else
                       "Wizard closed; any running calculation was asked to stop.")

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise CancelledError()

    def start(self, fn, *args, **kwargs):
        def progress(text):
            self.check_cancelled()
            self.latest = text
            self.log_event(text)

        def advance(fraction):
            self.check_cancelled()
            self.completed_percent = max(self.completed_percent, min(99, int(100*fraction)))

        self.latest = "Analysing image…"
        self.completed_percent = 0
        self.log_event(f"Starting {self.stage} analysis.")
        self.status.setText(self.latest)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        for button in (self.apply, self.inspect, self.correct):
            button.setEnabled(False)
        if self.stage == "stake":
            self.stake_absence.setEnabled(False)
        self.future = self.pool.submit(profile_run, self.stage, self.log_event, fn, *args,
                                       progress=progress, advance=advance, **kwargs)
        self.timer.start()

    def poll(self):
        if not self.future.done():
            self.status.setText(self.latest)
            if self.completed_percent:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(self.completed_percent)
            return
        self.timer.stop()
        self.progress_bar.hide()
        future, self.future = self.future, None
        try:
            result = future.result()
        except StakeDetectionUncertain as exc:
            self.status.setText(str(exc))
            self.log_event(str(exc))
            self.candidates = exc.candidates
            self.candidate_review_z = exc.review_z
            if self.candidates:
                self.log_event("Preview anchors: " + ", ".join(
                    f"Z={int(model['nodes'][0][0])}" for model in self.candidates)
                    + "; cyan interpolation is not a mask.")
                self.inspect.setText("Review anchors / stopped slice")
                self.inspect.setEnabled(True)
                self.inspect_slice()
            self.show_stake_controls()
            return
        except (ValueError, OSError, RuntimeError) as exc:
            # Surface worker errors on the GUI thread; never apply partial results.
            self.status.setText(str(exc))
            self.log_event(f"Calculation failed: {exc}")
            if self.stage == "stake":
                self.show_stake_controls()
            elif self.stage == "junction":
                self.edit_junction_manually(self.junction_edit_start(), error=str(exc))
            elif self.stage == "shoot":
                self.status.setText(f"Automatic proposal unavailable: {exc} Set the boundary manually.")
                self.no_boundary.setEnabled(True)
                self.apply.setEnabled(True)
            elif self.stage == "grain":
                self.grain_busy(False)
                self.status.setText(f"Automatic proposal unavailable: {exc} Fit the grain manually.")
            elif self.stage == "stones":
                self.enable_stone_scan(True)
            elif self.stage == "junction_mask":
                self.junction_mask_views.setEnabled(True)
                self.junction_mask_views.refresh()
                self.status.setText(f"Learned scores unavailable: {exc} The draft is unchanged.")
            return
        if self.stage == "junction_mask":
            views = self.junction_mask_views
            views.setEnabled(True)
            joint = result.pop("_atlas_joint",None)
            if joint is not None:
                from . import brush_map
                if views.brush is not None:
                    views.brush.set_prediction(joint[0])
                try:
                    brush_map.save(self.editor,joint[0],[],joint=True,revision=joint[1])
                except (ValueError,OSError) as exc:
                    self.status.setText(f"Joint prediction available, Atlas map not saved: {exc}")
                    views.show_scores(result)
                    return
            message = views.show_scores(result)
            if "root_axes" in result:
                message += (" Axes are clipped inside the junction mask."
                            if views.has_junction_mask or "junction_tissue" in result
                            else " No junction mask is available to clip the root-axis scores.")
            self.status.setText(message)
            return
        if self.stage == "stones":
            self.show_stones(*result)
            return
        if self.stage == "shoot":
            self.no_boundary.setEnabled(True)
            self.shoot_views.show_proposal(result)
            self.status.setText("No stable crossing. Set the boundary manually." if result.z is None else
                                "Proposed crossing at 0.5. Review the score and adjust the plane before saving.")
            self.apply.setEnabled(True)
            return
        if self.stage == "grain":
            self.grain_busy(False)
            if result is None:
                self.status.setText("No grain proposal met the score and size criteria. Fit manually if visible.")
            else:
                record, peak = result
                self.grain_views.show_record(record, "Model surface (cyan). Adjust the orange ellipsoid "
                                             "and use Fit surface if the proposal needs correction.")
                self.status.setText(f"Proposed grain · peak score {peak:.2f} · "
                                    "review before saving. No annotation has changed.")
            return
        if self.stage == "junction":
            point = result.point
            action = (" Saving will update the existing T0." if self.editor.junction_slot is not None
                      else " Save to use this point as T0.")
            self.status.setText(f"Proposed root-shoot junction (native ZYX): {point}. "
                                "Use Ctrl+wheel or the sliders to browse; wheel to zoom. "
                                "Click a scan slice to move the junction." + action)
            self.log_event(f"Proposed junction ZYX={point}; no annotation saved.")
            self.show_junction_point(point, heatmap=result.heatmap)
            self.apply.setEnabled(True)
            return
        if self.stage == "background":
            self.background = result
            mu, sigma = result["noise"]
            self.status.setText(f"Background: mean {mu:.3g}, SD {sigma:.3g}. "
                                f"{len(result['centers'])}/{result['sampled']} cubes retained. "
                                "Inspect the marked locations before accepting.")
            self.log_event(f"Background estimate: mean={mu:.5g}, SD={sigma:.5g}; "
                           f"{len(result['centers'])}/{result['sampled']} native 5³ cubes retained. "
                           "Waiting for confirmation; not saved yet.")
            self.inspect_slice()
        else:
            self.mask, self.info = result
            self.original_mask = self.mask
            self.ellipse_corrections.clear()
            self.candidates = self.info.get("preview_anchors", [])
            radius = np.median([np.mean(e["radii"]) for e in self.mask["ellipses"]])
            self.margin.setValue(.05 * radius * self.voxel_um)
            name = self.mask.get("material", "unknown")
            self.show_stake_controls(name)
            first, last = (int(self.mask["nodes"][i][0]) for i in (0, -1))
            self.log_event(f"Proposed {name} mask: Z={first}–{last}; "
                           f"{len(self.mask['nodes'])} ellipse stations; "
                           f"review Z={self.info['review_z']}; default margin "
                           f"{self.margin.value():g} µm. Waiting for confirmation.")
            anchor_note = ""
            if self.info.get("anchor_fallback"):
                a, b = self.info["anchors"]
                anchor_note = f"Anchor search retried at other depths: Z={a} and Z={b}. "
            self.status.setText(f"{self.info['library']}. Proposed material: {name}. "
                                f"Mask: Z={first}–{last} of 0–{len(self.editor.volume)-1}. "
                                + anchor_note + "Check the outline, margin and material. "
                                + " ".join(self.info.get("notes", ()))
                                + (" Cyan contour: unverified interpolation, not included in the mask."
                                   if self.candidates else ""))
            review = self.info["review_z"]
            self.slider.setValue(review if first <= review <= last else min(max(review, first), last))
        self.apply.setEnabled(True)
        self.inspect.setEnabled(True)
        self.render()

    def inspect_slice(self):
        if self.stage == "background" and self.background:
            coords = self.background["centers"]
            self.slider.setValue(coords[self.cube_index % len(coords)][0])
            self.cube_index += max(1, len(coords)//7)
        elif self.mask:
            review = self.info["review_z"]
            first, last = self.mask["nodes"][0][0], self.mask["nodes"][-1][0]
            reliable = min(max(review, first), last)
            slices = list(dict.fromkeys((reliable, review, *self.info.get("gap_review_z", ()),
                                         *self.info.get("reconstructed_z", ()))))
            self.slider.setValue(slices[self.review_index % len(slices)])
            self.review_index += 1
        elif self.candidates:
            slices = [model["nodes"][0][0] for model in self.candidates]
            if self.candidate_review_z is not None and self.candidate_review_z not in slices:
                slices.append(self.candidate_review_z)
            z = slices[self.candidate_index % len(slices)]
            self.candidate_index += 1
            self.slider.setValue(z)
            self.render()

    def show_stake_controls(self, material="unknown"):
        self.material.clear()
        self.material.addItems(list(dict.fromkeys([material, "unknown", "carbon", "bamboo"])))
        for control in (self.material, self.zoom, self.margin, self.correct, self.slice_ok):
            control.show()
        self.zoom.setChecked(True)
        self.render()

    def current_mask(self):
        z = self.slider.value()
        if self.stage == "stake" and stake.absent_at(self.stake_absent_z, z):
            return None
        model = self.ellipse_model(z)
        return self.mask_to_apply() if model is not None and model is self.mask else model

    def ellipse_model(self, z):
        if self.mask and self.mask["nodes"][0][0] <= z <= self.mask["nodes"][-1][0]:
            return self.mask
        if self.stage != "stake" or self.future is not None:
            return None
        guess = self.tracking_preview(z)
        if guess:
            return guess
        preview = interpolated_preview(self.candidates)
        if preview and preview["nodes"][0][0] <= z <= preview["nodes"][-1][0]:
            return preview
        source = self.mask or preview
        if source:
            boundary = min(max(z, source["nodes"][0][0]), source["nodes"][-1][0])
            center, radii, axes = (a.tolist() for a in stake.geometry_at(source, boundary))
        else:
            center = [(n-1)/2 for n in self.editor.volume.shape[1:]]
            radius = max(.5, min(2000/self.voxel_um, min(self.editor.volume.shape[1:])/4))
            radii, axes = [radius]*2, [[1., 0.], [0., 1.]]
        return stake.correct_node(dict(nodes=[], ellipses=[]), z, center, radii, axes)

    def tracking_preview(self, z):
        for preview in self.info.get("tracking_previews", ()):
            start, end = preview["nodes"]
            if not start[0] <= z <= end[0]:
                continue
            if self.mask is None:
                return preview
            first, last = self.mask["nodes"][0][0], self.mask["nodes"][-1][0]
            if first <= z <= last:
                return None
            boundary, endpoint = (first, start) if z < first else (last, end)
            center, radii, axes = stake.geometry_at(self.mask, boundary)
            direction = (np.array(end[1:])-start[1:])/(end[0]-start[0])
            return trajectory_preview(boundary, center,
                                      (endpoint[0], center+direction*(endpoint[0]-boundary)),
                                      radii.tolist(), axes.tolist())
        return None

    def mask_to_apply(self):
        if self.mask is None:
            raise ValueError("No reliable automatic stake mask to confirm.")
        record = dict(padded_mask(self.mask, self.margin.value() / self.voxel_um),
                      margin_um=self.margin.value(), voxel_um=self.voxel_um)
        record.pop("absent_z", None)
        record.pop("absence_marks", None)
        if self.stake_absent_z:
            record["absent_z"] = self.stake_absent_z
        if self.stake_missing or self.stake_present:
            record["absence_marks"] = dict(missing=sorted(self.stake_missing),
                                          present=sorted(self.stake_present),
                                          fixed=self.stake_fixed_absence)
        return record

    def refresh_stake_absence(self):
        self.stake_absent_z = stake.absence_from_marks(
            self.editor.volume.shape[0], self.stake_missing, self.stake_present, self.stake_fixed_absence)

    def toggle_stake_absence(self):
        if self.stage != "stake" or self.future is not None:
            return
        z = self.slider.value()
        if z in self.stake_missing:
            self.stake_missing.remove(z)
            action = f"Removed absence mark at Z={z}."
        else:
            self.stake_missing.add(z)
            self.stake_present.discard(z)
            action = f"Stake marked absent at Z={z}."
        self.refresh_stake_absence()
        if z in self.stake_missing:
            lo, hi = next((lo, hi) for lo, hi in self.stake_absent_z if lo <= z <= hi)
            action += f" Excluded Z={lo}–{hi}."
        self.status.setText(f"{action} Confirm the stake mask to save.")
        self.log_event(action)
        self.render()

    def edit_ellipse(self):
        z = self.slider.value()
        geometry = self.ellipse_model(z)
        if self.stage != "stake" or self.future is not None or geometry is None:
            return
        center, radii, axes = stake.geometry_at(geometry, z)
        angle = np.degrees(np.arctan2(axes[1, 0], axes[0, 0]))
        dialog = QDialog(self)
        size_editor(dialog)
        dialog.setWindowTitle(f"Edit ellipse on raw slice Z={z} · before margin")
        form = QFormLayout(dialog)
        limit = 2*max(self.editor.volume.shape[1:])
        handles = EllipseHandles(self.editor.volume[z], center, radii,
                                 self.editor.image.contrast_limits, limit, dialog)
        if self.mask is None or (self.original_mask is None and len(self.mask["nodes"]) < 2):
            form.addRow(QLabel("Place ellipses on two different slices to define a mask."))
        elif geometry is not self.mask:
            form.addRow(QLabel("OK extends the proposed mask to this slice. "
                               "Check the interpolated contour before saving."))
        form.addRow(QLabel("Wheel to zoom. Middle drag or Space + left drag to pan.\n"
                           "Drag the orange handles to resize or the blue centre to move the ellipse."))
        form.addRow(handles)
        fields = []
        for label, initial, low, high in (
                ("Center Y (px)", center[0], -limit, limit),
                ("Center X (px)", center[1], -limit, limit),
                ("First radius (px)", radii[0], .5, limit),
                ("Second radius (px)", radii[1], .5, limit),
                ("First axis from Y (°)", angle, -180., 180.)):
            field = QDoubleSpinBox()
            field.setDecimals(4)
            field.setRange(low, high)
            field.setValue(initial)
            fields.append(field)
            form.addRow(label, field)
        def update_preview():
            handles.set_geometry(*(field.value() for field in fields))

        def apply_drag(y, x, r, s):
            for field, value in zip(fields, (y, x, r, s)):
                field.setValue(value)

        for field in fields:
            field.valueChanged.connect(update_preview)
        handles.moved.connect(apply_drag)
        update_preview()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec_():
            y, x, r, s, angle = [f.value() for f in fields]
            angle = np.radians(angle)
            c, t = float(np.cos(angle)), float(np.sin(angle))
            self.apply_ellipse_correction(z, [y, x], [r, s], [[c, -t], [t, c]])
        dialog.deleteLater()

    def accept_stake_slice(self):
        z = self.slider.value()
        if (self.stage != "stake" or self.future is not None or not self.mask
                or not self.mask["nodes"][0][0] <= z <= self.mask["nodes"][-1][0]
                or z in self.stake_present):
            return
        geometry = [a.tolist() for a in stake.geometry_at(self.mask, z)]
        self.apply_ellipse_correction(z, *geometry, accepted=True)

    def apply_ellipse_correction(self, z, center, radii, axes, *, accepted=False):
        self.stake_missing.discard(z)
        self.stake_present.add(z)
        self.refresh_stake_absence()
        previous = self.mask["nodes"] if self.mask else []
        original = self.original_mask["nodes"] if self.original_mask else []
        self.ellipse_corrections[z] = (center, radii, axes)
        interior = {k: v for k, v in self.ellipse_corrections.items()
                    if original and original[0][0] <= k <= original[-1][0]}
        self.mask = (stake.interpolate_corrections(self.original_mask, interior)
                     if original else dict(nodes=[], ellipses=[]))
        for k, correction in self.ellipse_corrections.items():
            if k not in interior:
                self.mask = stake.correct_node(self.mask, k, *correction)
        anchors = sorted(self.ellipse_corrections)
        action = "Slice marked OK" if accepted else "Ellipse corrected"
        self.log_event(f"{action} at Z={z}; correction anchors: {anchors}.")
        if len(self.mask["nodes"]) < 2:
            self.status.setText(f"Ellipse placed at Z={z}. Edit an ellipse on another slice to define the mask.")
            self.render()
            return
        self.apply.setEnabled(True)
        if previous and not previous[0][0] <= z <= previous[-1][0]:
            edge = previous[0][0] if z < previous[0][0] else previous[-1][0]
            detail = f"Proposed mask extended by interpolation over Z={min(z, edge)}–{max(z, edge)}. "
        elif len(interior) > 1:
            detail = f"Slices between anchors Z={min(interior)}–{max(interior)} are interpolated. "
        else:
            detail = ""
        self.status.setText(f"{action} at Z={z}. {detail}Confirm the stake mask to save.")
        self.render()

    def scroll_preview_slice(self, steps):
        delta = max(1, round(abs(steps)))
        self.slider.setValue(self.slider.value() + (delta if steps > 0 else -delta))

    def zoom_stake(self, steps):
        if self.stage in ("background", "stake", "stones"):
            self.stake_zoom_level = float(np.clip(self.stake_zoom_level+steps, -10, 10))
            self.render()

    def pan_stake(self, dy, dx):
        if self.stage in ("background", "stake", "stones") and self.stake_pan_bounds is not None:
            self.stake_pan -= np.array([dy, dx])*self.stake_pixel_pitch
            self.stake_pan = np.clip(self.stake_pan, *self.stake_pan_bounds)
            self.render()

    def render(self, *_):
        if self.stage == "junction_mask":
            return
        z = self.slider.value()
        plane = self.editor.volume[z]
        y0, x0 = 0, 0
        y1, x1 = plane.shape
        stone = self.selected_stone() if self.stage == "stones" else None
        model = self.current_mask()
        self.stake_pan_bounds = None
        if self.zoom.isChecked() or self.stake_zoom_level != 0:
            framing = self.mask or interpolated_preview(self.candidates) or model
            if framing:
                nodes = np.asarray((model or framing)["nodes"])
                center = np.array([np.interp(z, nodes[:, 0], v) for v in nodes[:, 1:].T])
                margin = self.margin.value() / self.voxel_um if self.mask else 0
                radius = max(max(e["radii"]) for e in framing["ellipses"]) + margin
                shape = np.array(plane.shape)
                base_size = 2*int(np.ceil(1.65*radius))+1 if self.zoom.isChecked() else shape
                size = np.clip(np.rint(base_size*1.25**(-self.stake_zoom_level)).astype(int), 1, shape)
                base = center-size//2
                self.stake_pan_bounds = (-base, shape-size-base)
                start = np.rint(base+np.clip(self.stake_pan, *self.stake_pan_bounds)).astype(int)
                y0, x0 = start
                y1, x1 = start+size
            elif self.stake_zoom_level > 0:
                shape = np.array(plane.shape)
                size = np.clip(np.rint(shape*1.25**(-self.stake_zoom_level)).astype(int), 1, shape)
                base = (shape-size)//2
                self.stake_pan_bounds = (-base, shape-size-base)
                y0, x0 = np.rint(base+np.clip(self.stake_pan, *self.stake_pan_bounds)).astype(int)
                y1, x1 = np.array([y0, x0])+size
        viewport = self.preview.contentsRect().size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return
        stride = max(1, int(max((y1-y0)/viewport.height(), (x1-x0)/viewport.width())))
        ys, xs = np.arange(y0, y1, stride), np.arange(x0, x1, stride)
        img = plane[y0:y1:stride, x0:x1:stride].astype(float)
        lo, hi = self.editor.image.contrast_limits
        grey = np.clip((img-lo)*(255/max(hi-lo, 1e-12)), 0, 255).astype(np.uint8)
        rgb = np.repeat(grey[..., None], 3, axis=2)
        if self.stage == "stones" and self.stone_preview_mask is not None:
            hit = self.stone_preview_mask.slice_coverage(z, grey.shape, stride, origin=(y0, x0))
            rgb[hit] = (rgb[hit].astype(np.uint16) + [255, 0, 0] + 1)//2
        if self.stage == "background" and self.background:
            for cz, cy, cx in self.background["centers"]:
                if abs(cz-z) <= 2:
                    y, x = round((cy-y0)/stride), round((cx-x0)/stride)
                    if not (0 <= y < len(ys) and 0 <= x < len(xs)):
                        continue
                    for d in (-4, 4):
                        rgb[max(0,y-4):y+5, np.clip(x+d, 0, len(xs)-1)] = [255,170,0]
                        rgb[np.clip(y+d, 0, len(ys)-1), max(0,x-4):x+5] = [255,170,0]
        confirmed = self.mask is not None and self.mask["nodes"][0][0] <= z <= self.mask["nodes"][-1][0]
        if self.stage == "stake":
            absent = stake.absent_at(self.stake_absent_z, z)
            anchored = z in self.stake_present
            self.slice_ok.setEnabled(bool(confirmed and self.future is None and not anchored))
            self.slice_ok.setText("Slice OK (anchored)" if anchored else "Slice OK")
            self.stake_absence.setEnabled(self.future is None)
            self.stake_absence.setText("Undo No stake" if z in self.stake_missing else "No stake")
        if model:
            self.correct.setEnabled(self.stage == "stake" and self.future is None)
            hit = stake.inside(model, z, ys[:, None], xs[None, :])
            rgb[hit ^ binary_erosion(hit, border_value=1)] = ([255, 170, 0] if confirmed else [0, 220, 255])
        else:
            self.correct.setEnabled(self.stage == "stake" and absent and self.future is None)
        image = QImage(rgb.data, len(xs), len(ys), rgb.strides[0], QImage.Format_RGB888)
        if self.stake_pan_bounds is not None:
            self.stake_pixel_pitch = stride * max(len(ys)/viewport.height(), len(xs)/viewport.width())
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(viewport, Qt.KeepAspectRatio))
        if self.stage == "stake" and absent:
            context = "stake marked absent; Slice OK or Edit ellipse can confirm presence"
        elif model and self.mask and self.mask["nodes"][0][0] <= z <= self.mask["nodes"][-1][0]:
            context = "orange contour = proposed mask"
        elif model:
            context = "cyan contour = unverified preview, not a mask"
        elif self.mask:
            context = "outside the proposed mask; image unchanged"
        else:
            context = "no proposed ellipse on this slice" if self.candidates else "raw image"
        if self.stage == "stones":
            context = "red at 50% = voxels to hide"
            if stone is not None:
                context += (f" · selected: {stone['diameter_um']:.0f} µm diameter, "
                            f"{stone['width_um']:.0f} µm core, {stone['fraction']:.0%} saturated")
        self.position.setText(f"Raw XY · Z = {z} · {context}")

    def commit(self):
        try:
            if self.stage == "background":
                if self.background is not None:
                    self.editor.accept_wizard_background(self.background)
                    self.log_event("Background confirmed and saved.")
                self.clear_review_controls()
                if self.only == "background":
                    self.accept()
                else:
                    self.to_stake()
            elif self.stage == "junction":
                if self.junction_point is None:
                    raise ValueError("Click a scan slice to place T0 before saving.")
                if self.review_saved_junction:
                    self.editor.accept_wizard_junction(self.junction_point, existing_slot=self.review_slot)
                else:
                    self.editor.accept_wizard_junction(self.junction_point)
                self.log_event("Root-shoot junction confirmed and saved as T0.")
                if self.only is None:
                    self.to_shoot()
                else:
                    self.accept()
            elif self.stage == "shoot":
                if not self.editing_legacy_z or self.keep_shoot_absence:
                    self.finish_shoot()
                else:
                    self.save_shoot(self.shoot_views.z)
            elif self.stage == "grain":
                if self.keep_grain_absence:
                    self.finish_grain()
                else:
                    self.save_grain()
            elif self.stage == "stones":
                runs = [run for item in self.stone_results if item["keep"] for run in item["runs"]]
                self.editor.accept_wizard_stones(dict(ceiling=self.scan_ceiling, runs=runs, hidden=bool(runs),
                                                     margin_um=self.stone_rim_width.value()))
                if self.only is None:
                    self.to_junction_mask()
                else:
                    self.accept()
            elif self.stage == "junction_mask":
                from . import shoot_brush
                from .junction_mask import validate_annotation

                views = self.junction_mask_views
                if views.drafts:
                    count = len(views.drafts)
                    if QMessageBox.question(
                            self, "Apply pending junction contours?",
                            f"Apply and save the pending contours on {count} slice(s)? "
                            "Intermediate slices will be interpolated between marked slices only. "
                            "Choose No to keep reviewing.",
                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                        return
                    views.apply_pending_contours()
                updates = {}
                if views.brush_dirty:
                    updates[shoot_brush.JOINT_FIELD] = list(views.brush.stamps)
                if views.mask_dirty or not updates:
                    record = views.annotation()
                    validate_annotation(record, self.editor.volume.shape)
                    updates["junction_mask"] = record
                self.editor.save_wizard_state(**updates)
                views.clear_recovery()
                self.log_event(f"Saved junction annotations: {', '.join(updates)}.")
                self.accept()
            else:
                if (self.saved_stake_snapshot is not None and
                        self.mask_to_apply() == self.saved_stake_snapshot and
                        self.material.currentText() == self.editor.stakes[-1].get("material", "unknown")):
                    if self.only == "stake":
                        self.accept()
                    else:
                        self.to_junction()
                    return
                if self.mask is not None and len(self.mask["nodes"]) < 2:
                    raise ValueError("Edit ellipses on two different slices before confirming the stake mask.")
                model = dict(self.mask_to_apply(), origin="wizard", validated=True,
                             material=self.material.currentText().strip() or "unknown")
                self.editor.accept_wizard_stake(model)
                self.log_event(f"Stake mask confirmed and saved: Z={model['nodes'][0][0]}–"
                               f"{model['nodes'][-1][0]}, material={model['material']}, "
                               f"margin={model['margin_um']:g} µm.")
                if self.only == "stake":
                    self.accept()
                else:
                    self.to_junction()
        except (ValueError, OSError) as exc:
            self.status.setText(f"Not saved: {exc}")
            self.log_event(f"Not saved: {exc}")

    def to_stake(self, *, redetect=False):
        project_voxel = self.editor.fit_fields[0].value()
        if self.editor.stakes and not redetect:
            saved = self.editor.stakes[-1]
            self.stage = "stake"
            self.stake_stage_controls()
            self.voxel_um = saved.get("voxel_um", project_voxel)
            margin = saved.get("margin_um", 0.)
            geometry = saved
            if "ellipses" not in geometry:
                geometry = dict(saved, ellipses=[dict(z=node[0], radii=saved["radii"], axes=saved["axes"])
                                                 for node in saved["nodes"]])
            self.original_mask = self.mask = padded_mask(geometry, -margin/self.voxel_um)
            self.ellipse_corrections = {
                z: tuple(a.tolist() for a in stake.geometry_at(self.mask, z))
                for z in self.stake_present if saved["nodes"][0][0] <= z <= saved["nodes"][-1][0]}
            self.info = {"review_z": int(saved["nodes"][len(saved["nodes"])//2][0])}
            self.margin.setValue(margin)
            self.show_stake_controls(saved.get("material", "unknown"))
            self.slider.setValue(self.info["review_z"])
            self.saved_stake_snapshot = self.mask_to_apply()
            self.apply.setEnabled(True)
            self.inspect.setEnabled(True)
            self.rerun_stake.show()
            self.status.setText("Showing the saved stake. Edit it or re-run the detector for a new proposal.")
            return
        if not redetect:
            self.stake_stage_controls()
        tiff_voxel = isotropic_voxel_um(self.editor.loaded_state.get("voxel_size_um", {}))
        if tiff_voxel is None:
            choice = QMessageBox.question(
                self, "Voxel size for stake detection",
                "The TIFF has missing or non-isotropic voxel metadata. Stake detection assumes "
                f"an isotropic image and would use the project setting of {project_voxel:g} µm/voxel.\n\n"
                "Continue with this value? Check the calibration and resample anisotropic data first.",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if choice != QMessageBox.Yes:
                self.log_event("Stake detection cancelled: TIFF voxel size is missing or non-isotropic.")
                self.status.setText("Stake detection cancelled. No stake mask changed.")
                return
            self.voxel_um = project_voxel
            self.log_event(f"TIFF voxel size is missing or non-isotropic; user confirmed project "
                           f"value {self.voxel_um:g} µm for stake detection.")
        elif not np.isclose(tiff_voxel, project_voxel, rtol=.001):
            choice = QMessageBox.question(
                self, "Voxel size for stake detection",
                f"The project uses {project_voxel:g} µm/voxel but the TIFF metadata indicates "
                f"{tiff_voxel:g} µm/voxel.\n\n"
                "Use the TIFF value for this stake detection? Yes = TIFF, No = project. "
                "The project calibration itself will not be changed.",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
            if choice == QMessageBox.Cancel:
                self.log_event("Stake detection cancelled: voxel-size choice deferred.")
                self.status.setText("Stake detection cancelled. No stake mask changed.")
                return
            self.voxel_um = tiff_voxel if choice == QMessageBox.Yes else project_voxel
            self.log_event(f"Voxel-size mismatch: TIFF={tiff_voxel:g}, project={project_voxel:g} µm; "
                           f"user selected {self.voxel_um:g} µm for stake detection.")
        else:
            self.voxel_um = project_voxel
        self.saved_stake_snapshot = None
        self.rerun_stake.hide()
        self.mask = self.original_mask = None
        self.info = {}
        self.candidates = []
        self.ellipse_corrections.clear()
        self.stake_stage_controls()
        self.margin.setValue(self.voxel_um)
        self.stage = "stake"
        self.render()
        from .stake_detection import detect
        from .stake_training import load_active_templates
        from .stake_references import starter_templates
        from .stake_segformer3d import checkpoint, predictor

        def run(volume, voxel_um, *, progress, advance):
            with phase("stake.model_load"):
                templates = load_active_templates(geometry_only=True) or starter_templates()
                context = predictor() if checkpoint().is_file() else None
            if context is not None:
                progress("SegFormer3D refines template anchors and proposes contours at tracking stations.")
            else:
                progress("No SegFormer3D checkpoint. Using geometry only; train the model in Shared models.")
            model, diagnostics = detect(volume, voxel_um, templates, context_predictor=context,
                                        stabilize_center=True, progress=progress, advance=advance)
            if context is not None:
                accepted = sum(row["outline_method"] == "segformer3d" for row in diagnostics["observations"])
                label = f"SegFormer3D ({accepted} contours retained)"
            else:
                label = "Geometry only (train SegFormer3D in Shared models)"
            return model, dict(diagnostics, library=label)
        self.start(run, self.editor.volume, self.voxel_um)

    def stake_stage_controls(self):
        self.manual.show()
        self.stake_absence.show()
        self.inspect.setText("Review boundary / uncertain slice")
        self.apply.setText("Confirm replacement stake" if self.editor.stakes else "Confirm stake mask")
        self.apply.setEnabled(False)
        self.inspect.setEnabled(False)

    def show_junction_point(self, point, *, heatmap=None):
        started = monotonic()
        self.junction_point = list(point)
        for control in (self.preview, self.slider, self.position):
            control.hide()
        views = JunctionViews(
            self.editor.volume, point, self.editor.image.contrast_limits,
            self.editor.stakes, self.editor.background_noise, self,
            editable=not self.review_saved_junction, heatmap=heatmap)
        views.point_changed.connect(self.move_junction_point)
        self.junction_layout.addWidget(views)
        self.log_event(f"PROFILE junction preview={monotonic()-started:.3f}s")

    def move_junction_point(self, point):
        self.junction_point = list(point)
        self.apply.setEnabled(True)
        self.status.setText(f"Root-shoot junction (native ZYX): {self.junction_point}. "
                            "Confirm to save as T0, or close to discard changes.")

    def junction_edit_start(self):
        slot = self.editor.junction_slot
        return (np.rint(self.editor.tillers[slot-1]).astype(int).tolist()
                if slot is not None else self.editor.focus)

    def edit_junction_manually(self, point, *, error=None):
        self.clear_review_controls()
        self.review_saved_junction = False
        self.show_junction_point(point)
        self.junction_point = None
        self.apply.setText("Save T0")
        self.apply.setEnabled(False)
        notice = f"Automatic T0 unavailable: {error}\n" if error else ""
        self.status.setText(notice + "Click a scan slice to place the green cross, then click Save T0. "
                            "Use Ctrl+wheel or the sliders to browse.")

    def to_junction(self, *, redetect=False):
        from .junction import detect
        self.stage = "junction"
        self.rerun_stake.hide()
        self.slice_ok.hide()
        self.stake_absence.hide()
        self.mask = None
        self.candidates = []
        for control in (self.manual, self.inspect, self.zoom, self.correct,
                        self.material, self.margin):
            control.hide()
        if self.only == "manual_t0":
            self.edit_junction_manually(self.junction_edit_start())
            return
        self.review_saved_junction = (not redetect and bool(self.editor.tillers) and
                                      (self.editor.junction_slot is not None or
                                       (self.only is None and REVIEW_SAVED_JUNCTION)))
        if self.review_saved_junction:
            self.review_slot = self.editor.junction_slot or max(1, self.editor.tiller.currentIndex()+1)
            index = self.review_slot-1
            point = np.rint(self.editor.tillers[index]).astype(int).tolist()
            self.show_junction_point(point)
            if self.editor.stakes:
                self.review_action("Re-run T0 detector", lambda: self.to_junction(redetect=True))
            elif self.editor.junction_slot is not None:
                self.review_action("Edit T0 manually", lambda: self.edit_junction_manually(point))
            self.apply.setText("Confirm existing root-shoot junction")
            self.apply.setEnabled(True)
            self.status.setText(f"Saved root-shoot junction (native ZYX): {point}. "
                                "Click or scroll to inspect; the saved point stays fixed. "
                                "Confirm to use it as T0.")
            self.log_event(f"Showing saved root-shoot junction {index+1} at ZYX={point}; "
                           "model inference skipped.")
            return
        if not self.editor.stakes:
            self.edit_junction_manually(self.editor.focus)
            return
        self.apply.setText("Save root-shoot junction as T0")
        self.render()
        if self.only == "junction":
            self.voxel_um = self.editor.stakes[-1].get("voxel_um") or self.voxel_um
        if redetect:
            self.clear_review_controls()
        self.start(detect, self.editor.volume, self.voxel_um,
                   list(self.editor.stakes), self.editor.background_noise, check=self.check_cancelled)

    def to_shoot(self):
        self.stage = "shoot"
        self.editing_legacy_z = False
        if self.only is None:
            self.setWindowTitle("Plant wizard · Step 4 of 7: Shoot boundary")
        for control in (self.preview, self.slider, self.position, self.manual, self.inspect,
                        self.zoom, self.correct, self.material, self.margin):
            control.hide()
        while self.junction_layout.count():
            self.junction_layout.takeAt(0).widget().deleteLater()
        editor = self.editor
        self.brush_button = QPushButton("Paint junction / tiller tissue…")
        self.brush_button.clicked.connect(self.paint_shoot_tissue)
        self.junction_layout.addWidget(self.brush_button)
        self.map_button = QPushButton("Generate and correct tissue map…")
        self.map_button.setEnabled(editor.junction_slot is not None)
        self.map_button.clicked.connect(lambda: self.paint_shoot_tissue(correction=True))
        self.junction_layout.addWidget(self.map_button)
        previous = QPushButton("Previous point / mesh tools…")
        previous.setCheckable(True)
        self.junction_layout.addWidget(previous)
        self.point_button = QPushButton()
        self.update_shoot_point_label()
        self.point_button.clicked.connect(self.edit_shoot_points)
        self.junction_layout.addWidget(self.point_button)
        self.generated_button = QPushButton("Generate and edit transition points")
        self.generated_button.setEnabled(editor.junction_slot is not None)
        self.generated_button.setToolTip("Requires confirmed T0. Save the corrected mesh and its tissue map together.")
        self.generated_button.clicked.connect(lambda: self.edit_shoot_points(generated=True))
        self.junction_layout.addWidget(self.generated_button)
        legacy_z = QPushButton("Edit legacy single-Z annotation…")
        legacy_z.setEnabled(editor.junction_slot is not None)
        legacy_z.clicked.connect(self.open_legacy_shoot_z)
        legacy_z.clicked.connect(lambda: legacy_z.setEnabled(False))
        self.junction_layout.addWidget(legacy_z)
        for widget in (self.point_button,self.generated_button,legacy_z):
            widget.hide()
            previous.toggled.connect(widget.setVisible)
        action = "Continue" if self.only is None else "Close"
        self.apply.setText(action)
        self.apply.setEnabled(True)
        self.status.setText("Save brush annotations or corrections in their editor. No single shoot Z is needed.")

    def open_legacy_shoot_z(self):
        from .shoot_model import inference_folder, load_predictor
        from .shoot_points import FIELD
        from .shoot_transition import ShootCrop, locate, saved_annotation
        from .shoot_views import ShootViews

        self.editing_legacy_z = True
        action = "Continue" if self.only is None else "Close"
        self.review_action(f"{action} without changing single shoot Z", self.finish_shoot)
        editor = self.editor
        slot = editor.junction_slot
        if slot is None:
            self.apply.setEnabled(False)
            self.status.setText("Per-tiller points can be annotated now. Confirm T0 to set a single shoot Z.")
            return
        self.shoot_t0 = list(editor.tillers[slot-1])
        self.shoot_voxel_um = editor.fit_fields[0].value()
        saved = saved_annotation(editor.loaded_state, self.shoot_t0, self.shoot_voxel_um)
        self.shoot_views = ShootViews(editor.volume, self.shoot_t0, self.shoot_voxel_um,
                                      editor.image.contrast_limits, editor.stakes,
                                      editor.background_noise, saved["z"] if saved else None)
        self.junction_layout.addWidget(self.shoot_views)
        no_boundary = QPushButton("No identifiable boundary in this window")
        no_boundary.clicked.connect(lambda: self.save_shoot(None))
        self.junction_layout.addWidget(no_boundary)
        self.apply.setText("Save shoot boundary Z")
        self.apply.setEnabled(True)
        folder = inference_folder()
        available = any((folder/name).is_file() for name in ("active.safetensors", "model.safetensors"))
        def run_model():
            self.keep_shoot_absence = False
            self.apply.setText("Save shoot boundary Z")
            no_boundary.setEnabled(False)
            self.no_boundary = no_boundary
            def propose(volume, t0, voxel_um, masks, noise, *, progress, advance):
                progress("Loading MiT-B1 shoot scorer…")
                predict, context = load_predictor(folder)
                progress("Scanning for a persistent shoot boundary…")
                crop = ShootCrop(volume, t0, voxel_um, masks, noise, check=self.check_cancelled)
                return locate(crop, predict, context=context, check=self.check_cancelled, advance=advance)

            self.start(propose, editor.volume, self.shoot_t0, self.shoot_voxel_um,
                       list(editor.stakes), editor.background_noise)

        if saved is not None:
            self.status.setText("Review the saved boundary." if saved["z"] is not None else
                                "Previously marked as having no identifiable boundary.")
            self.keep_shoot_absence = saved["z"] is None
            if self.keep_shoot_absence:
                self.apply.setText("Keep saved absence")
                self.review_action("Save displayed Z instead", lambda: self.save_shoot(self.shoot_views.z))
            else:
                self.review_action("Keep saved boundary", self.finish_shoot)
        if available and (editor.loaded_state.get("shoot_transition") is not None or FIELD in editor.loaded_state):
            if saved is None and editor.loaded_state.get("shoot_transition") is not None:
                self.status.setText("Saved boundary uses another T0 or calibration. Not applied; re-run or review manually.")
            elif saved is None:
                self.status.setText("Review the saved per-tiller points. No single shoot Z is set.")
            button = self.review_action("Re-run shoot boundary model", run_model)
            button.clicked.connect(button.hide)
        elif not available and saved is None:
            self.status.setText("No trained shoot model yet. Use Shared model… → Train shoot boundary "
                                "model, or move the plane to the first cut dominated by sheaths and leaves "
                                "and save it manually.")
        elif available:
            run_model()

    def update_shoot_point_label(self):
        from .shoot_points import FIELD

        groups = self.editor.loaded_state.get(FIELD, [])
        count = sum(len(g["points_zyx"]) for g in groups)
        self.point_button.setText(f"Start manual annotation of transition points (points: {count}, tillers: {len(groups)})")

    def paint_shoot_tissue(self, *, correction=False):
        from .shoot_brush_views import BrushDialog
        dialog = BrushDialog(self.editor,self,correction=correction)
        if dialog.exec_() == QDialog.Accepted:
            self.log_event("Manual junction / tiller tissue brush annotations saved.")
        dialog.deleteLater()

    def edit_shoot_points(self, *, generated=False):
        from .shoot_point_views import ShootPointDialog

        views = getattr(self, "shoot_views", None)
        cursor = views.cursor if views is not None else np.asarray(self.editor.volume.shape)//2
        dialog = ShootPointDialog(self.editor, cursor, self, generated=generated)
        if dialog.exec_() == QDialog.Accepted:
            self.update_shoot_point_label()
            self.log_event("Manual per-tiller points saved; single shoot Z and masks unchanged.")
        dialog.deleteLater()

    def save_shoot(self, z):
        from .shoot_transition import validate_annotation

        annotation = dict(t0_zyx=self.shoot_t0, voxel_um=self.shoot_voxel_um, z=z)
        try:
            validate_annotation(annotation, self.editor.volume.shape)
            self.editor.save_wizard_state(shoot_transition=annotation)
        except (ValueError, OSError) as exc:
            self.status.setText(f"Not saved: {exc}")
            self.log_event(f"Not saved: {exc}")
            return
        self.log_event(f"Shoot boundary confirmed and saved: Z={z}.")
        self.finish_shoot()

    def finish_shoot(self):
        if self.only is None:
            self.to_grain()
        else:
            self.accept()

    def save_grain(self):
        draft = self.grain_views.has_redraw_draft
        if draft and QMessageBox.question(
                self, "Save applied grain edits?",
                "A contour has not been applied. Save the current mesh with all applied edits "
                "and discard only the draft?\n\nChoose No to return to the editor with the draft intact.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        record = self.grain_views.annotation(ignore_redraw_draft=draft)
        self.editor.save_wizard_state(grain_surface=record)
        self.log_event(f"Grain surface saved: {len(record.get('redrawn_slices', []))} redrawn slice(s).")
        if draft:
            self.grain_views.discard_redraw_draft()
        if self.grain_capture.isChecked():
            self.export_grain_capture(record)
        self.finish_grain()

    def to_grain(self):
        from .grain_inference import detect, model_path
        from .grain_views import GrainViews

        self.stage = "grain"
        self.setWindowTitle("Plant wizard · Step 5 of 7: Grain")
        self.apply.setText("Save reviewed grain surface")
        self.apply.setEnabled(False)
        for control in (self.preview, self.slider, self.position, self.manual, self.inspect,
                        self.zoom, self.correct, self.material, self.margin):
            control.hide()
        while self.junction_layout.count():
            self.junction_layout.takeAt(0).widget().deleteLater()
        editor = self.editor
        if editor.junction_slot is None:
            self.status.setText("Confirm the root-shoot junction as T0 before annotating the grain.")
            return
        t0 = list(editor.tillers[editor.junction_slot-1])
        voxel_um = editor.fit_fields[0].value()
        saved = editor.loaded_state.get("grain_surface")
        if saved and (saved["t0_zyx"] != t0 or saved["voxel_um"] != voxel_um):
            saved = None
        self.grain_absent = QPushButton("No identifiable grain in this window")
        self.grain_absent.clicked.connect(lambda: self.save_no_grain(t0, voxel_um))
        self.junction_layout.addWidget(self.grain_absent)
        try:
            self.grain_views = GrainViews(editor, t0, voxel_um, saved)
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText(f"Grain preview unavailable: {exc}")
            self.log_event(str(exc))
            return
        self.junction_layout.insertWidget(0, self.grain_views)
        self.grain_capture = QCheckBox("Export diagnostic on save")
        self.grain_capture.setToolTip("Save the current 3D view, native CT and contour, and the network patch "
                                      "in ~/Data/Tests/Trash.")
        self.junction_layout.addWidget(self.grain_capture)
        self.apply.setEnabled(True)
        self.status.setText("Grain editor · 20 mm below and 10 mm above T0, within the scan · scroll the XY slices.")
        if saved is not None:
            self.keep_grain_absence = saved.get("status") == "not_identifiable"
            if self.keep_grain_absence:
                self.apply.setText("Keep saved absence")
                self.review_action("Save edited grain surface instead", self.save_grain)
            else:
                self.review_action("Keep saved grain annotation", self.finish_grain)
            self.status.setText("Review the saved grain surface." if saved.get("status") == "confirmed"
                                else "Previously marked as having no identifiable grain.")
        elif editor.loaded_state.get("grain_surface") is not None:
            self.status.setText("Saved grain uses another T0 or calibration. Not applied; re-run or review manually.")
        path = model_path()
        if path.is_file():
            def propose():
                if self.grain_views.contours is not None and QMessageBox.question(
                        self, "Replace the contour-only preview?",
                        "A model proposal will replace the current editing session. Saved contours remain on disk.",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
                self.grain_busy(True)
                self.keep_grain_absence = False
                self.apply.setText("Save reviewed grain surface")
                self.start(detect, editor.volume, t0, voxel_um, list(editor.stakes),
                           editor.background_noise, path=path, check=self.check_cancelled)

            self.grain_propose = QPushButton("Run grain model")
            self.grain_propose.clicked.connect(propose)
            self.junction_layout.addWidget(self.grain_propose)
            if editor.loaded_state.get("grain_surface") is None:
                propose()

    def export_grain_capture(self, record):
        from .grain_capture import export_capture

        editor = self.editor
        view = self.grain_views
        try:
            folder = export_capture(
                editor.volume, record, source=editor.source, masks=editor.stakes,
                noise=editor.background_noise, limits=editor.image.contrast_limits,
                screenshot=lambda path: view.canvas.screenshot(path, flash=False), log=self.log_event)
        except (OSError, ValueError, RuntimeError) as exc:
            self.log_event(f"Grain annotation saved; diagnostic export failed: {exc}")
            QMessageBox.warning(self, "Grain diagnostic", f"Annotation saved, but export failed:\n{exc}")
            return
        QMessageBox.information(self, "Grain diagnostic", f"Annotation and diagnostic saved:\n{folder}")

    def grain_busy(self, busy):
        for widget in (self.grain_views, self.grain_absent, self.grain_propose, self.apply):
            widget.setEnabled(not busy)

    def save_no_grain(self, t0, voxel_um):
        try:
            self.editor.save_wizard_state(grain_surface=dict(t0_zyx=t0, voxel_um=voxel_um,
                                                             status="not_identifiable"))
        except (ValueError, OSError) as exc:
            self.status.setText(f"Not saved: {exc}")
            return
        self.finish_grain()

    def finish_grain(self):
        if self.only is None:
            self.to_stones()
        else:
            self.accept()

    def to_stones(self):
        while self.junction_layout.count():
            widget = self.junction_layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.mask = None
        self.voxel_um = self.editor.fit_fields[0].value()
        self.stone_results = []
        self.stone_preview_mask = None
        self.stage = "stones"
        self.setWindowTitle("Plant wizard · Step 6 of 7: Stones")
        for control in (self.manual, self.inspect, self.zoom, self.correct, self.material, self.margin):
            control.hide()
        self.zoom.setChecked(False)
        self.stake_zoom_level = 0.
        for control in (self.preview, self.slider, self.position):
            control.show()
        self.preview.setToolTip("Wheel: zoom · Ctrl+wheel: slices · Middle drag or Space+left drag: pan")
        self.apply.setText("Save reviewed stone mask")
        self.apply.setEnabled(False)
        self.stone_ceiling = QLineEdit()
        saved = self.editor.loaded_state.get("stone_mask")
        if saved and saved["runs"]:
            self.stone_preview_mask = StoneMask(saved["runs"])
        dtype = self.editor.volume.dtype
        if saved is not None:
            self.stone_ceiling.setText(str(saved["ceiling"]))
        elif np.issubdtype(dtype, np.integer):
            self.stone_ceiling.setText(str(np.iinfo(dtype).max))
        self.stone_ceiling.setPlaceholderText("Raw clipping value")
        self.stone_ceiling.setToolTip("Use the acquisition clipping value, not Napari's display maximum.")
        form = QFormLayout()
        controls = QWidget()
        controls.setLayout(form)
        self.junction_layout.addWidget(controls)
        form.addRow("Raw clipping value", self.stone_ceiling)
        self.stone_edge = QDoubleSpinBox()
        self.stone_edge.setRange(1, 100)
        self.stone_edge.setDecimals(0)
        self.stone_edge.setSuffix(" %")
        self.stone_edge.setValue(100*EDGE_CONTRAST if self.editor.background_noise is not None else 100)
        self.stone_edge.setToolTip("Percentage of the contrast from background to clipping. "
                                   "Lower includes darker connected edges; 100% keeps only the clipped core.")
        form.addRow("Edge threshold", self.stone_edge)
        self.stone_rim_width = QDoubleSpinBox()
        self.stone_rim_width.setRange(0, HALO_UM)
        self.stone_rim_width.setDecimals(0)
        self.stone_rim_width.setSingleStep(10)
        self.stone_rim_width.setSuffix(" µm")
        self.stone_rim_width.setValue(saved.get("margin_um", HALO_UM) if saved else HALO_UM)
        self.stone_rim_width.setToolTip("Maximum distance from the saturated core.")
        self.stone_rim_width.setEnabled(False)
        self.stone_rim_width.valueChanged.connect(self.update_stone_margin)
        form.addRow("Rim margin", self.stone_rim_width)
        self.stone_exhaustive = QCheckBox("Exhaustive search (slower)")
        form.addRow(self.stone_exhaustive)
        self.stone_scan = QPushButton("Find stones")
        self.stone_scan.clicked.connect(self.scan_stones)
        form.addRow(self.stone_scan)
        self.stone_choice = QComboBox()
        self.stone_choice.currentIndexChanged.connect(self.review_stone)
        self.stone_keep = QCheckBox("Include this candidate in the mask")
        self.stone_keep.toggled.connect(self.keep_stone)
        form.addRow(self.stone_choice, self.stone_keep)
        self.stone_choice.setEnabled(False)
        self.stone_keep.setEnabled(False)
        self.stone_ceiling.textChanged.connect(lambda: self.apply.setEnabled(False))
        self.stone_edge.valueChanged.connect(lambda: self.apply.setEnabled(False))
        self.stone_exhaustive.toggled.connect(lambda: self.apply.setEnabled(False))
        self.status.setText("Check the raw clipping value, then find stones. Scroll to review the red mask; "
                            "uncheck false detections. Save to confirm.")
        if saved is not None:
            self.review_action("Keep saved stone mask", self.finish_stones)
            self.status.setText("Showing the saved stone mask. Keep it or use Find stones for a new proposal.")
        self.render()

    def finish_stones(self):
        if self.only is None:
            self.to_junction_mask()
        else:
            self.accept()

    def enable_stone_scan(self, enabled):
        for control in (self.stone_ceiling, self.stone_edge, self.stone_exhaustive, self.stone_scan):
            control.setEnabled(enabled)

    def scan_stones(self):
        try:
            self.scan_ceiling = float(self.stone_ceiling.text())
        except ValueError:
            self.status.setText("Enter the raw clipping value from the acquisition.")
            return
        editor = self.editor
        grain = editor.loaded_state.get("grain_surface")
        slot = editor.junction_slot
        if not (grain and grain["status"] == "confirmed" and slot is not None
                and grain["t0_zyx"] == list(editor.tillers[slot-1]) and grain["voxel_um"] == self.voxel_um):
            grain = None
        self.stone_results = []
        self.stone_preview_mask = None
        self.stone_choice.clear()
        for control in (self.stone_choice, self.stone_keep, self.stone_rim_width):
            control.setEnabled(False)
        self.enable_stone_scan(False)
        self.start(detect_stones, editor.volume, self.voxel_um, self.scan_ceiling, list(editor.stakes),
                   grain, editor.background_noise, check=self.check_cancelled, cancelled=self.cancelled,
                   exhaustive=self.stone_exhaustive.isChecked(), edge_contrast=self.stone_edge.value()/100,
                   adjustable=True)
        self.render()

    def show_stones(self, candidates, plateau):
        self.stone_results = [dict(item, keep=True) for item in candidates]
        self.update_stone_margin(self.stone_rim_width.value())
        self.enable_stone_scan(True)
        self.stone_choice.setEnabled(bool(candidates))
        self.stone_keep.setEnabled(bool(candidates))
        self.stone_rim_width.setEnabled(bool(candidates))
        self.stone_choice.addItems([f"Stone {i} · Z = {item['center'][0]}"
                                    for i, item in enumerate(candidates, 1)])
        self.status.setText(
            f"{len(candidates)} candidate(s). Red = will be hidden. Uncheck false detections, then save."
            if candidates else "No candidate met the size and core criteria. Check the clipping value or "
            "try Exhaustive search before saving." if plateau else
            "No sampled voxels at this clipping value. Check the value or try Exhaustive search before saving.")
        self.apply.setEnabled(True)
        self.review_stone(self.stone_choice.currentIndex())

    def selected_stone(self):
        if not self.stone_results:
            return None
        index = self.stone_choice.currentIndex()
        return self.stone_results[index] if 0 <= index < len(self.stone_results) else None

    def review_stone(self, _):
        stone = self.selected_stone()
        if stone is not None:
            with QSignalBlocker(self.stone_keep):
                self.stone_keep.setChecked(stone["keep"])
            self.slider.setValue(stone["center"][0])
        self.render()

    def keep_stone(self, keep):
        stone = self.selected_stone()
        if stone is not None:
            stone["keep"] = keep
            self.refresh_stone_preview()
            self.render()

    def refresh_stone_preview(self):
        runs = [run for item in self.stone_results if item["keep"] for run in item["runs"]]
        self.stone_preview_mask = StoneMask(runs) if runs else None

    def update_stone_margin(self, margin_um):
        for item in self.stone_results:
            item.update(item["rim"].measure(margin_um))
        self.refresh_stone_preview()
        self.render()

    def to_junction_mask(self):
        from . import junction_mask
        from .junction_detectors import KINDS, checkpoint as pilot_checkpoint, predict
        from .joint_segformer3d import checkpoint as joint_checkpoint
        from .junction_mask_views import JunctionMaskViews
        from .shoot_transition import saved_annotation as saved_shoot
        from .t0_segmentation import checkpoint as t0_checkpoint

        self.stage = "junction_mask"
        if self.only is None:
            self.setWindowTitle("Plant wizard · Step 7 of 7: Root, junction and grain segmentation")
        for control in (self.preview, self.slider, self.position, self.manual, self.inspect,
                        self.zoom, self.correct, self.material, self.margin):
            control.hide()
        while self.junction_layout.count():
            widget = self.junction_layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.apply.setText("Save reviewed junction mask")
        self.apply.setEnabled(False)
        editor = self.editor
        if editor.junction_slot is None:
            self.status.setText("Confirm the junction as T0 in Center before editing the junction mask.")
            return
        t0 = list(editor.tillers[editor.junction_slot-1])
        voxel_um = editor.fit_fields[0].value()
        shoot = saved_shoot(editor.loaded_state, t0, voxel_um)
        shoot_z = shoot["z"] if shoot is not None else None
        saved = junction_mask.saved_annotation(editor.loaded_state, t0, voxel_um, shoot_z)
        origin, step, size = (junction_mask.editing_grid(saved) if saved else
                              junction_mask.grid(editor.volume.shape, t0, voxel_um, shoot_z))
        limits = editor.image.contrast_limits
        detectors = tuple(kind for kind in KINDS if t0_checkpoint(kind=kind).is_file())
        if pilot_checkpoint("joint_tissue").is_file():
            detectors += ("joint_tissue",)
        if joint_checkpoint().is_file():
            detectors += ("joint_segformer3d",)
        views = self.junction_mask_views = JunctionMaskViews(
            editor.volume, limits, t0, voxel_um, shoot_z, origin, step, size, saved, detectors=detectors,
            editor=editor)
        self.junction_layout.addWidget(views, 1)

        def update_save():
            self.apply.setText("Save brush and contours" if views.brush_dirty and views.mask_dirty else
                               "Save brush annotations" if views.brush_dirty else "Save reviewed junction mask")
            self.apply.setEnabled(self.future is None and views.can_review_save)
            self.apply.setToolTip(
                "Apply pending contours and interpolate between marked slices before saving."
                if views.drafts else "")

        views.changed.connect(update_save)
        if detectors:
            def run_detectors(kinds):
                views.setEnabled(False)
                self.start(predict, editor.volume, t0, voxel_um, list(editor.stakes), editor.background_noise,
                           origin, step, size, kinds, check=self.check_cancelled,keep_joint_cube=True)

            views.run_detectors.clicked.connect(lambda: run_detectors(tuple(k for k in detectors if k in KINDS)))
            views.run_joint.clicked.connect(lambda: run_detectors(("joint_tissue",)))
            views.run_joint_net.clicked.connect(lambda: run_detectors(("joint_segformer3d",)))
        if views.enable_recovery(editor.project / "junction-mask-draft.npz"):
            self.status.setText("Recovered the junction draft. Review it before saving; the project mask is unchanged.")
        elif saved:
            if step < saved["step"]:
                self.status.setText("Junction contours shows the mask on a finer grid. Manual slices stay at the same Z. "
                                    "Redraw any contours that need more detail.")
            else:
                self.status.setText("Paint tissues or open Junction contours to review the saved mask.")
        elif editor.loaded_state.get("junction_mask") is not None:
            self.status.setText("Saved junction mask uses another T0, shoot boundary or calibration. "
                                "It has not been applied or changed; review before saving a replacement.")
        else:
            self.status.setText("Paint examples in the three views, or use Junction contours for a slice mask.")
        update_save()

    def manual_stake(self):
        self.log_event("Manual stake drawing selected; no automatic mask was saved.")
        self.reject()
        self.editor.begin_stake()
