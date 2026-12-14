from pathlib import Path
from collections import Counter
from tempfile import mkdtemp
import json
import os

import napari
import numpy as np
import tifffile
from qtpy.QtCore import QEvent, QPoint, QSignalBlocker, Qt, QTimer
from qtpy.QtGui import QValidator
from qtpy.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QProgressDialog, QInputDialog,
    QListWidget, QListWidgetItem, QMenu, QMessageBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QScrollArea, QGroupBox,
)

from .anatomy import calibration_midpoint, reference_patch
from .core import RecenteringCache, clean_root_name, recenter, splice, root_names, straighten, tiller_number, trace
from .core import tiller_guess, trace_from_interior, trace_steps
from .endpoints import endpoint_observation, resolve_endpoint
from .views import Companion, annotation_points, green_center_size, review_colors, camera_state, restore_camera
from .project import MANIFEST, read_project, write_project, apply_pending_refit
from .overview_cache import source_stamp
from .observations import append_observation
from .ray_pick import section_masks
from .stones import StoneMask
from . import stake
from .stake_ellipse_editor import NapariSlicePan
from . import diagnostics
from .spline import NoSpline, fit_preview
from .center_flow import CenterFlow, checkpoint, root_id
from .unrolled import Unrolled, shift_between_anchors, unrolled_weights
from .tiff_properties import DEFAULT_SETTINGS_UM, UNCALIBRATED_VOXEL_UM
from .window_layout import WindowCloseTracker, restore_window, window_geometry

DEBUG_PROJECT = Path.home() / "Data/Tests/Test"
REVIEW_FIELDS = (("path", "Path checked"), ("stele", "Stele checked"),
                 ("contour", "Outer contour checked"),
                 ("aerenchyma", "Aerenchyma checked"))
COMPANION_FLAGS = ("frame_toggle", "side_frames", "hide_guesses", "name_toggle", "extend", "fine")


class RenameField(QLineEdit):
    def keyPressEvent(self,event):
        if event.key()==Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def eventFilter(self,obj,event):
        if event.type()==QEvent.MouseButtonPress and obj is not self:
            self.close()
        return False

    def focusOutEvent(self,event):
        super().focusOutEvent(event)
        self.close()


class RootNameValidator(QValidator):
    def validate(self, text, pos):
        clean = clean_root_name(text)
        if clean != text:
            # Qt counts cursor positions in UTF-16 code units.
            prefix = text.encode("utf-16-le")[:2*pos].decode("utf-16-le", errors="ignore")
            pos = len(clean_root_name(prefix))
        return self.Acceptable, clean, pos


def _arc(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _display_anchor(raw, line, index):
    dist = np.linalg.norm(line-raw[index], axis=1)
    hits = np.flatnonzero(dist <= dist.min()+1e-5)
    sr, sl = _arc(raw), _arc(line)
    expected = sr[index]/max(sr[-1], 1e-9)*sl[-1]
    return int(hits[np.argmin(abs(sl[hits]-expected))])


def _local_shift(path, index, target, fixed, shape):
    """Compact cosine displacement; the confirmed prefix and far endpoint stay fixed."""
    s = _arc(path)
    left = min(8., s[index] - s[fixed])
    right = min(8., s[-1] - s[index])
    distance = np.where(np.arange(len(path)) <= index,
                        (s[index]-s) / max(left, 1e-9), (s-s[index]) / max(right, 1e-9))
    weight = .5 + .5*np.cos(np.pi*np.clip(distance, 0., 1.))
    weight[:fixed+1] = 0
    if index != len(path)-1:
        weight[-1] = 0
    return np.clip(path + weight[:, None]*(target-path[index]), 0., np.asarray(shape)-1)


class Assistant(QWidget):
    def __init__(self, napari_viewer: napari.Viewer):
        super().__init__()
        diagnostics.install()
        self.viewer = napari_viewer
        window = getattr(self.viewer, "window", None)
        self.slice_pan = NapariSlicePan(window._qt_viewer.canvas, self.viewer) if window is not None else None
        self.volume = self.source = self.marker = self.preview = None
        self.growth_marker = None
        self.parked_preview = None
        self.stakes = []
        self.stones = None
        self.stake_points = self.stake_outline = None
        self.proposal = self.seed = None
        self.draft_endpoint = None
        self.guess = None
        self.interior_click = None
        self.directional_inward_z = None
        self.anchors = []
        self.center_corrections = []
        self.manual_preview = self.drag_edit = None
        self.slice_edit = None
        self.cut_mode = False
        self.initial_tracking = False
        self.corrected_inward = False
        self.unrolled = None
        self.fit_info = None
        self.recenter_cache = RecenteringCache()
        self.tillers, self.roots = [], []
        self.project = None
        self.loaded_state = {}
        self.tiller_layers = []
        self.retired = False
        self.anatomy_threshold = None
        self.anatomy_references = None
        self.background_noise = None
        self.wizard_window = None
        self.pending_tiller = None
        self.root_layers = []
        self.viewer.dims.events.ndisplay.connect(self.resize_validated_centers)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        outer.addWidget(self.scroll)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        self.scroll.setWidget(panel)
        main_layout = layout

        def section(title):
            group = QGroupBox(title)
            main_layout.addWidget(group)
            content = QVBoxLayout(group)
            content.setContentsMargins(6, 6, 6, 6)
            content.setSpacing(3)
            return content

        def row(*widgets):
            line = QHBoxLayout()
            for widget in widgets:
                line.addWidget(widget, 1)
            layout.addLayout(line)

        self.status = QLabel("Open a 3D TIFF to get started.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout = section("Project and stake")
        self.open_button = self.button("Open a TIFF", self.open_image)
        self.debug_button = self.button("Test project", lambda: self.resume(DEBUG_PROJECT))
        self.resume_button = self.button("Resume a project", self.resume_dialog)
        row(self.open_button, self.resume_button)
        project_tools = QPushButton("Project")
        menu = QMenu(project_tools)
        self.show_views_action = menu.addAction("Show slices and 3D view", lambda: self.run_action(self.open_views))
        self.show_views_action.setEnabled(False)
        self.export_action = menu.addAction("Export validated roots…", lambda: self.run_action(self.export_dialog))
        self.export_action.setEnabled(False)
        project_tools.setMenu(menu)
        row(self.debug_button, project_tools)
        self.companion = None
        self.defer_companion = False
        self.window_tracker = None
        self.wizard_button = self.button("Plant wizard…", self.open_wizard)
        self.wizard_button.setStyleSheet(
            "QPushButton:enabled { background: #d4ae43; color: #242012; font-weight: bold; }"
            "QPushButton:enabled:hover { background: #e6c45f; }")
        layout.addWidget(self.wizard_button)
        wizard_steps = QHBoxLayout()
        self.wizard_step_buttons = []
        for label, stage in (("Background", "background"),
                             ("Stake", "stake"), ("Center", "junction"),
                             ("Shoot", "shoot"), ("Grain", "grain"), ("Stones", "stones"),
                             ("Junction", "junction_mask")):
            button = self.button(label, lambda step=stage: self.open_wizard(only=step))
            button.setStyleSheet(
                "QPushButton:enabled { background: #d5d1be; color: #242012; }"
                "QPushButton:enabled:hover { background: #e4dfc8; }")
            if stage != "junction_mask":
                wizard_steps.addWidget(button, 1)
            else:
                button.setText("Junction · root / junction / grain segmentation…")
                button.setStyleSheet("QPushButton:enabled { color: white; background: #186c87; "
                                     "font-weight: bold; padding: 5px; }")
                joint_wizard_button = button
            self.wizard_step_buttons.append(button)
            button.setProperty("stageLabel",button.text())
        layout.addLayout(wizard_steps)
        manual_t0 = self.button("Place T0 manually…", lambda: self.open_wizard(only="manual_t0"))
        manual_t0.setToolTip("Pick the root-shoot junction on a slice without running a detector.")
        self.wizard_step_buttons.append(manual_t0)
        layout.addWidget(manual_t0)
        layout.addWidget(joint_wizard_button)
        for button in (self.wizard_button, *self.wizard_step_buttons):
            button.setEnabled(False)
        self.stake_button = self.button("Cancel input", self.begin_stake)
        layout.addWidget(self.stake_button)
        self.stake_button.hide()
        self.stake_ok = self.button("Accept both ellipses", self.follow_stake)
        self.stake_ok.hide()
        layout.addWidget(self.stake_ok)
        self.mask_enabled = QCheckBox("Stake mask enabled")
        self.mask_enabled.hide()
        self.mask_enabled.toggled.connect(self.toggle_stake)
        layout.addWidget(self.mask_enabled)
        self.stones_hidden = QCheckBox("Hide stones")
        self.stones_hidden.hide()
        self.stones_hidden.toggled.connect(self.toggle_stones)
        layout.addWidget(self.stones_hidden)
        layout = section("Tiller and tracking")
        layout.addWidget(QLabel("Tiller for the next root:"))
        self.tiller = QComboBox()
        self.tiller.currentIndexChanged.connect(self.focus_tiller)
        self.tiller.activated.connect(self.focus_tiller)
        self.add_tiller_button = self.button("Add a tiller", self.add_tiller)
        row(self.add_tiller_button, self.tiller)
        self.tiller_calibration_hint = QLabel()
        self.tiller_calibration_hint.setWordWrap(True)
        self.tiller_calibration_hint.hide()
        layout.addWidget(self.tiller_calibration_hint)
        self.cancel_tiller_button = self.button("Cancel calibration", self.end_tiller_calibration)
        self.cancel_tiller_button.hide()
        layout.addWidget(self.cancel_tiller_button)
        self.up_button = self.button("Track upward", lambda: self.follow_z(1))
        self.start_button = self.button("Track downward", lambda: self.follow_z(-1))
        self.up_button.setToolTip("Z increases from the starting point")
        self.start_button.setToolTip("Z decreases from the starting point")
        self.center_button = self.button("Recenter path", self.refine)
        self.interrupt_button = self.button("Pause", lambda: self.center_flow.pause_growth())
        self.interrupt_button.setEnabled(False)
        row(self.up_button,self.start_button,self.interrupt_button)
        self.network_panel = QWidget(self)
        self.center_flow = CenterFlow(self, QVBoxLayout(self.network_panel))
        self.network_panel.hide()
        layout = section("Review and validation")
        self.inspect_path_button = self.button("Review path in slices…", self.open_unrolled)
        layout.addWidget(self.inspect_path_button)
        self.code = QLineEdit()
        self.code.setText("R")
        self.code.setValidator(RootNameValidator(self.code))
        self.code.setPlaceholderText("Root name · e.g. lat-A_02")
        self.code.setToolTip("Letters A–Z or a–z, numbers, hyphens (-), and underscores (_).")
        self.code.editingFinished.connect(self.save_draft_type)
        self.accept_button = self.button("Accept path", self.accept)
        self.accept_button.setToolTip("Accept the complete root and add it to the training examples.")
        layout.addWidget(self.code)
        self.discard_button = self.button("Discard path", self.discard)
        self.cut_button = self.button("Cut path at a point…", self.toggle_cut)
        row(self.accept_button, self.discard_button)
        layout.addWidget(self.cut_button)
        self.advanced_tracking = advanced = QCheckBox("Smoothing and recentering options")
        layout.addWidget(advanced)
        options = QWidget()
        form = QFormLayout(options)
        layout.addWidget(options)
        options.hide()
        advanced.toggled.connect(options.setVisible)
        self.fit_fields = []
        for label, default in zip(("Isotropic voxel", "Minimum radius", "Target spacing"), DEFAULT_SETTINGS_UM):
            field = QDoubleSpinBox()
            field.setDecimals(6 if label == "Isotropic voxel" else 2)
            field.setRange(.000001 if label == "Isotropic voxel" else .1, 10000)
            field.setValue(default)
            field.setSuffix(" µm")
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self.update_spline)
            form.addRow(label,field)
            self.fit_fields.append(field)
            if label == "Isotropic voxel":
                field.valueChanged.connect(self.sync_shoot_zone)
                field.valueChanged.connect(self.sync_grain_zone)
                field.valueChanged.connect(self.sync_stake_color)
                field.valueChanged.connect(self.sync_junction_zone)
        form.addRow(self.center_button)
        self.undo_button = self.button("Undo edit", self.undo)
        self.previous = None
        layout.addWidget(self.undo_button)
        layout = section("Saved roots")
        layout.addWidget(QLabel("Reconstructed roots · right-click to review or delete"))
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        self.root_name_width = self.fontMetrics().horizontalAdvance("R"*20)
        name_header = QLabel("Name")
        name_header.setFixedWidth(self.root_name_width)
        header.addWidget(name_header)
        for text, tip in (("T", "First saved trace"), ("V", "Path checked"),
                          ("S", "Stele checked"), ("C", "Outer contour checked"),
                          ("A", "Aerenchyma checked"), ("DL", "Used to train the active shared model")):
            label = QLabel(text)
            label.setFixedWidth(25)
            label.setAlignment(Qt.AlignCenter)
            label.setToolTip(tip)
            header.addWidget(label)
        header.addStretch()
        layout.addLayout(header)
        self.shared_population = None
        self.root_list = QListWidget()
        self.root_list.setMaximumHeight(5*self.root_list.fontMetrics().height()+18)
        self.root_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.root_list.customContextMenuRequested.connect(self.root_menu)
        self.root_list.itemClicked.connect(self.show_root_info)
        self.root_list.itemDoubleClicked.connect(self.edit_list_name)
        layout.addWidget(self.root_list)
        self.mosaic_button = self.button("Export verified paths to Fiji…", self.mosaic_dialog)
        self.mosaic_button.setEnabled(False)
        layout.addWidget(self.mosaic_button)
        self.summary = QCheckBox("Counts · 0 validated roots")
        layout.addWidget(self.summary)
        self.counts = QTableWidget(0, 3)
        self.counts.setHorizontalHeaderLabels(["Tiller", "Type", "Count"])
        self.counts.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.counts.verticalHeader().hide()
        self.counts.setMaximumHeight(110)
        layout.addWidget(self.counts)
        self.counts.hide()
        self.summary.toggled.connect(self.counts.setVisible)
        layout = section("Log")
        layout.addWidget(self.button("Add observation…", self.add_observation))
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(500)
        self.console.setMinimumHeight(75)
        layout.addWidget(self.console)
        from .neural_tracker import device_status
        self.journal("SegFormer3D compute: "+device_status())
        self.controls()

    def controls(self):
        line = self.proposal
        if line is None or self.manual_preview is not None:
            self.recenter_cache.clear()
        self.fit_info = None
        review = []
        warning = None
        if line is not None and self.manual_preview is not None:
            manual = self.manual_preview
            line = np.concatenate((manual["line"], self.proposal[manual["raw_count"]:]))
        if line is not None:
            try:
                edited = self.manual_preview is not None
                anchors = [_display_anchor(self.proposal,line,i) for i in self.anchors] if edited else self.anchors
                settings = [f.value() for f in self.fit_fields]
                saved_info = self.manual_preview.get("fit_info") if edited else None
                if (saved_info is not None and manual["raw_count"] == len(self.proposal)
                        and settings == [saved_info["voxel_um"],saved_info["radius_um"],saved_info["tolerance_um"]]):
                    self.fit_info = dict(saved_info)
                else:
                    line, self.fit_info = fit_preview(line, *settings,
                                    anchors=anchors, shape=self.volume.shape, volume=None if edited else self.volume,
                                    at_input=edited, recenter_cache=self.recenter_cache)
                info = self.fit_info
                review = info["review_indices"]
                text = (f"Smoothed path · continuous spline, tolerance {info['applied_tolerance_um']:g} µm. "
                        + (f"Review deviations > {info['tolerance_um']:g} µm in orange." if review
                           else "Review, then accept."))
                if info.get("local_edit"):
                    text = "Path locally corrected."
                    if info["relaxed"] or review:
                        warning = "Path locally corrected: review curvature and deviations in orange."
                elif info["relaxed"]:
                    text = "Continuous spline · constraints relaxed; review curvature and deviations in orange."
                    warning = text
                elif review:
                    warning = f"Review deviations > {info['tolerance_um']:g} µm in orange."
                self.journal(f"{text} Measured centers: {info['measured_centers']}.")
            except ValueError as exc:
                self.journal(str(exc))
                warning = f"Spline failed · validation blocked: {exc}"
                if isinstance(exc, NoSpline):
                    self.set_focus(exc.point)
            self.preview.data = line
            self.preview.face_color = review_colors(len(line), review, "cyan")
        if self.companion is not None:
            self.companion.sync_paths(line, self.roots, review,self.guess if line is not None else None,
                                      endpoint=self.resolved_draft_endpoint(), voxel_um=self.fit_fields[0].value(),
                                      junction_slot=self.junction_slot)
        active = self.proposal is not None
        self.discard_button.setEnabled(active)
        if not active and self.unrolled is not None and self.unrolled.root is None:
            self.unrolled.close()
            self.unrolled.deleteLater()
            self.unrolled = None
        self.center_flow.refresh()
        ready = bool(self.tillers) and self.pending_tiller is None
        wizard_ready = self.volume is not None and self.pending_tiller is None and self.stake_points is None
        for button in (self.wizard_button, *self.wizard_step_buttons):
            button.setEnabled(wizard_ready)
        if self.volume is not None:
            self.mask_enabled.setEnabled(ready or bool(self.stakes))
        self.tiller.setEnabled(ready and not active)
        self.advanced_tracking.setEnabled(ready)
        for field in self.fit_fields:
            field.setEnabled(ready)
        self.code.setEnabled(ready)
        self.start_button.setEnabled(ready and (not active or self.directional_inward_z is not None))
        self.up_button.setEnabled(self.start_button.isEnabled())
        for button in (self.center_button,self.accept_button):
            button.setEnabled(active)
        self.accept_button.setEnabled(active and self.fit_info is not None)
        self.accept_button.setText("Accept path · review required" if warning and self.fit_info is not None
                                   else "Accept path")
        self.accept_button.setToolTip(warning or "Save the first trace of the root.")
        if warning:
            self.status.setText(warning)
        self.inspect_path_button.setEnabled(active)
        self.cut_button.setEnabled(active)
        self.inspect_path_button.setToolTip(warning or "Review and correct the path in slices.")
        self.undo_button.setEnabled(active and self.previous is not None)
        if self.companion is not None and self.companion.root_actions is not None:
            self.companion.root_actions.refresh()

    def update_spline(self):
        if self.proposal is not None and self.manual_preview is not None:
            fixed = max(self.anchors)
            if fixed < len(self.proposal)-1:
                line = np.asarray(self.preview.data)
                j = _display_anchor(self.proposal, line, fixed)
                try:
                    suffix, info = fit_preview(self.proposal[fixed:], *(f.value() for f in self.fit_fields),
                                               shape=self.volume.shape, volume=self.volume)
                except ValueError as exc:
                    self.message(f"Suffix unchanged: {exc}")
                else:
                    review = [k for k in self.manual_preview["review"] if k <= j]
                    self.manual_preview = dict(line=np.vstack([line[:j+1], suffix[1:]]).tolist(),
                                               raw_count=len(self.proposal),
                                               review=review+[j+k for k in info["review_indices"] if k])
        self.controls()
        self.save_project()

    def message(self, text):
        self.status.setText(text)
        self.journal(text)

    def journal(self, text):
        diagnostics.log.info("%s", text)
        self.console.appendPlainText(text)

    def button(self, text, action):
        button = QPushButton(text)
        def run():
            diagnostics.log.info("Action: %s", button.text())
            self.run_action(action)
        button.clicked.connect(run)
        return button

    def run_action(self, action, *args):
        try:
            action(*args)
        except (ValueError, OSError) as exc:
            self.message(str(exc))

    def open_image(self):
        name, _ = QFileDialog.getOpenFileName(self, "Volume", "", "TIFF volume (*.tif *.tiff)")
        if name:
            self.new_project(Path(name))

    def new_project(self, source):
        folder = QFileDialog.getExistingDirectory(self, "Choose or create a project folder")
        if not folder:
            return
        if (Path(folder)/MANIFEST).exists():
            raise ValueError("This folder contains a project. Use “Resume project folder”.")
        if self.center_flow.population_mode:
            self.load(source, new_folder=Path(folder))
            return
        choice = QMessageBox.question(self, "Initial network",
            "Use a network pretrained on another project?\n"
            "Only the model will be copied, not the annotations.",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.No)
        if choice == QMessageBox.Cancel:
            return
        model = None
        if choice == QMessageBox.Yes:
            selected, _ = QFileDialog.getOpenFileName(self, "Choose source project or exported model",
                                                       "", f"Project or model ({MANIFEST} *.pt)")
            if not selected:
                return
            model = Path(selected)
            if model.name == MANIFEST:
                network = read_project(model.parent).get("reseau_centre", {})
                if not network.get("active"):
                    raise ValueError("This project has no active trained network.")
                model = checkpoint(model.parent, network["active"])
            if not model.is_file():
                raise ValueError(f"Model file not found: {model}")
        self.load(source, new_folder=Path(folder))
        if model is not None:
            self.center_flow.import_model(model)

    def resume_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose project folder to resume")
        if folder:
            self.resume(Path(folder))

    def resume(self, folder):
        state = read_project(folder)
        source = folder / state["source"]
        relocated = False
        if not source.is_file():
            name, _ = QFileDialog.getOpenFileName(self, f"Locate source TIFF: {source.name}",
                                                  "", "TIFF volume (*.tif *.tiff)")
            if not name:
                return
            source = Path(name)
            relocated = True
        from .tiff_properties import voxel_size_um, prepare_calibration, isotropic_voxel_um
        sizes = voxel_size_um(source)
        calibrated = prepare_calibration(state, sizes)
        calibration_changed = calibrated != state
        state = calibrated
        for f,val in zip(self.fit_fields,state["spline_settings_um"]):
            with QSignalBlocker(f):
                f.setValue(val)
        self.loaded_state = state
        self.load(source, expected_shape=state["shape"], defer_views=True)
        self.report_calibration(sizes, isotropic_voxel_um(sizes))
        repaired = apply_pending_refit(folder,state,self.volume)
        if repaired:
            self.journal("Splines recomputed: "+", ".join(repaired))
        self.tillers = state["talles"]
        for i, p in enumerate(self.tillers, 1):
            self.append_tiller_layer(p, self.tiller_label(i))
            self.tiller.addItem(self.tiller_label(i))
        self.roots = state["racines"]
        self.anatomy_threshold = state.get("anatomy_threshold")
        self.anatomy_references = state.get("anatomy_references")
        self.background_noise = state.get("background_noise")
        voxel_um,radius_um = (field.value() for field in self.fit_fields[:2])
        endpoints_updated = False
        for root in self.roots:
            if "tiller_guess" not in root:
                root["tiller_guess"] = tiller_guess(self.volume,root["seed"],self.tillers[root["talle"]-1],
                                                    voxel_um=voxel_um,radius_um=radius_um)
            if "raw_path" not in root:
                root["raw_path"] = root["path"]
            previous = root.get("distal_endpoint")
            endpoint = resolve_endpoint(previous, root["raw_path"], self.volume.shape, voxel_um)
            if endpoint != previous:
                root["distal_endpoint"] = endpoint
                endpoints_updated = True
        for r, name in zip(self.roots, self.root_labels()):
            layer = annotation_points(self.viewer, r["path"], ndim=3, size=green_center_size(self.viewer),
                                      face_color="lime", name=name)
            layer.editable = False
            self.root_layers.append(layer)
        draft = state["brouillon"]
        self.draft_endpoint = None if draft is None else draft.get("distal_endpoint")
        if draft is None and self.roots:
            self.code.setText(self.roots[-1]["type"])
        if draft is not None:
            self.center_flow.draft_versions = list(draft.get("tracking_versions", []))
            self.center_flow.inward_pending = draft.get("inward_pending",False)
            self.corrected_inward = draft.get("corrected_inward",False)
            self.seed = np.rint(draft["seed"]).astype(int)
            self.interior_click = draft.get("interior_click")
            self.directional_inward_z = draft.get("directional_inward_z")
            self.guess = draft.get("tiller_guess")
            if self.guess is None:
                self.guess = tiller_guess(self.volume,self.seed,self.tillers[draft["talle"]-1],
                                          voxel_um=voxel_um,radius_um=radius_um)
            self.proposal = np.array(draft["path"])
            endpoint = self.resolved_draft_endpoint()
            endpoints_updated |= endpoint != self.draft_endpoint
            self.draft_endpoint = endpoint
            self.anchors = draft.get("anchor_indices", [])
            self.center_corrections = draft.get("center_corrections", [])
            self.manual_preview = draft.get("manual_preview")
            self.preview = annotation_points(self.viewer, self.proposal, ndim=3, size=3, face_color="cyan",
                                                  name="Proposed path")
            self.preview.editable = False
            self.tiller.setCurrentIndex(draft["talle"]-1)
            self.tiller.setEnabled(False)
            self.code.setText(draft["type"])
            self.set_focus(self.proposal[-1])
        self.stakes = state.get("tuteurs", [])
        if self.stakes:
            self.mask_enabled.show()
            self.mask_enabled.setChecked(state.get("masquer_tuteurs", True))
        self.project = folder
        self.restore_stone_mask()
        self.center_flow.restore(state.get("reseau_centre", {}))
        self.arm()
        if draft is None and self.tillers:
            self.tiller.setCurrentIndex((self.junction_slot or state.get("talle_active", 1))-1)
        pending = state.get("points_en_attente", [])
        if pending:
            self.marker.data = np.array(pending[-1:])
        self.enable_input_autosave()
        self.controls()
        self.count_roots()
        self.open_views()
        if not self.defer_companion:
            self.track_window_layout(restore=True)
        self.center_flow.maybe_train()
        if relocated or calibration_changed or endpoints_updated:
            self.save_project()
        suffix = (" Previous two-click correction interrupted; the last anchor was kept."
                  if draft is not None and state.get("correction_en_cours",len(pending)==2) else "")
        self.message(f"Project resumed: {folder} · {len(self.roots)} validated root(s).{suffix}")
        self.offer_wizard()

    def show_root_info(self, item):
        if self.companion is None or not self.companion.isVisible():
            self.open_views()
        self.companion.show_path_info(self.companion.root_layers[self.root_list.row(item)])

    def edit_list_name(self,item):
        rect = self.root_list.visualItemRect(item)
        self.edit_root_name(self.roots[self.root_list.row(item)],self.root_list.viewport(),rect.topLeft())

    def edit_root_name(self,root,anchor,offset=QPoint(0,0)):
        parent = anchor.parentWidget() if isinstance(anchor,QLabel) else anchor
        field = RenameField(parent)
        field.setAttribute(Qt.WA_DeleteOnClose)
        field.setValidator(RootNameValidator(field))
        field.setText(root["type"])
        field.selectAll()
        field.resize(max(140,field.sizeHint().width()),field.sizeHint().height())
        pos = parent.mapFromGlobal(anchor.mapToGlobal(offset))
        field.move(max(0,min(pos.x(),parent.width()-field.width())),pos.y())
        def commit():
            name = field.text()
            field.close()
            if not name:
                self.message("Name cannot be empty; the previous name was kept.")
                return
            if name==root["type"] or not any(r is root for r in self.roots):
                return
            updated = dict(root,type=name,original_type=root.get("original_type",root["type"]))
            index = next(i for i,r in enumerate(self.roots) if r is root)
            self.roots[index] = updated
            try:
                self.save_project()
            except (ValueError,OSError) as exc:
                self.roots[index] = root
                self.message(f"Rename was not saved: {exc}")
                return
            self.count_roots()
            if self.companion is not None:
                c = self.companion
                names = self.root_labels()
                for layer,label in zip(c.root_layers,names):
                    layer.name = label
                c.name_roots = tuple(zip(names,self.roots))
                c.update_names()
                if c.selected_path is not None:
                    c.show_path_info(c.selected_path)
            self.root_list.setCurrentRow(index)
        field.returnPressed.connect(commit)
        QApplication.instance().installEventFilter(field)
        field.show()
        field.raise_()
        field.window().activateWindow()
        field.setFocus()

    def count_roots(self):
        self.export_action.setEnabled(bool(self.roots))
        self.mosaic_button.setEnabled(any(r.get("review", {}).get("path") for r in self.roots))
        names = self.root_labels()
        self.root_list.clear()
        statuses = [False]*len(self.roots)
        if self.shared_population is not None and self.project is not None:
            from .shared_model import library_folder, root_training_status
            try:
                statuses = root_training_status(library_folder(), self.shared_population, self.project, self.roots)
            except (ValueError, OSError, KeyError) as exc:
                self.journal(f"Shared training status unavailable: {exc}")
                statuses = [None]*len(self.roots)
        for index, root in enumerate(self.roots):
            marks = root.get("review", {})
            item = QListWidgetItem(names[index], self.root_list)
            widget = QWidget()
            widget.setAttribute(Qt.WA_TransparentForMouseEvents)
            row = QHBoxLayout(widget)
            row.setContentsMargins(2, 0, 2, 0)
            name = QLabel()
            name.setFixedWidth(self.root_name_width)
            short = names[index] if len(names[index]) <= 20 else names[index][:19] + "…"
            name.setText(name.fontMetrics().elidedText(short, Qt.ElideRight, self.root_name_width))
            name.setToolTip(names[index])
            row.addWidget(name)
            values = [True, *(bool(marks.get(key)) for key in ("path", "stele", "contour", "aerenchyma")),
                      statuses[index]]
            descriptions = ["First saved trace", *(label for _,label in REVIEW_FIELDS),
                            "Used to train the active shared model"]
            for value, description in zip(values, descriptions):
                label = QLabel("?" if value is None else "✓" if value else "–")
                label.setFixedWidth(25)
                label.setAlignment(Qt.AlignCenter)
                label.setToolTip(description + (": unknown" if value is None else ": yes" if value else ": no"))
                row.addWidget(label)
            row.addStretch()
            item.setSizeHint(widget.sizeHint())
            item.setToolTip(names[index] + " · " + ", ".join(
                f"{description} : {'inconnu' if value is None else 'oui' if value else 'non'}"
                for description, value in zip(descriptions, values)))
            self.root_list.setItemWidget(item, widget)
        for layer, name in zip(self.root_layers, names):
            layer.name = name
        self.root_list.scrollToBottom()
        counts = Counter((r["talle"], r["type"]) for r in self.roots)
        self.summary.setText(f"Counts · {len(self.roots)} validated root(s)")
        self.counts.setRowCount(len(counts))
        for row, ((tiller, code), n) in enumerate(sorted(counts.items())):
            for col, val in enumerate((self.tiller_label(tiller), code, str(n))):
                self.counts.setItem(row, col, QTableWidgetItem(val))
        self.counts.resizeColumnsToContents()

    def enable_input_autosave(self):
        self.marker.events.data.connect(self.save_input)
        self.tiller.currentIndexChanged.connect(self.save_input)

    def save_input(self, event=None):
        if self.pending_tiller is not None:
            return
        try:
            self.save_project()
        except (OSError, ValueError) as exc:
            self.message(f"Save failed: {exc}")

    def root_menu(self, pos):
        item = self.root_list.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        index = self.root_list.row(item)
        flags = self.roots[index].get("review", {})
        checks = {}
        for key, label in REVIEW_FIELDS:
            if key == "path" and flags.get("path"):
                unverify = menu.addAction("Mark as unchecked…")
                continue
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(bool(flags.get(key)))
            checks[action] = key
        menu.addSeparator()
        delete = menu.addAction(f"Delete {item.text()}…")
        selected = menu.exec(self.root_list.viewport().mapToGlobal(pos))
        if flags.get("path") and selected == unverify:
            self.run_action(self.unverify_root, index)
            return
        if selected in checks:
            self.run_action(self.set_root_review, index, checks[selected], selected.isChecked())
            return
        if selected != delete:
            return
        if QMessageBox.question(self, "Delete root?",
                                f"Remove {item.text()} from the project? Existing exports will remain unchanged.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            try:
                self.delete_root(self.root_list.row(item))
            except OSError as exc:
                self.message(f"Deletion was not saved: {exc}")

    def set_root_review(self, index, key, checked):
        root = self.roots[index]
        old = root.get("review")
        root["review"] = {**(old or {}), key: checked}
        try:
            self.save_project()
        except (ValueError, OSError):
            if old is None:
                root.pop("review")
            else:
                root["review"] = old
            raise
        self.count_roots()
        self.root_list.setCurrentRow(index)

    def unverify_root(self, index):
        root = self.roots[index]
        if not root.get("review", {}).get("path"):
            return
        if QMessageBox.question(self, "Mark as unchecked?",
                "Saved measurements and anatomical contours for this root will be deleted; "
                "anatomy checks will be reset. The path will remain saved. Continue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        old_review, old_anatomy = root.get("review"), root.get("anatomy")
        root["review"] = {**old_review, "path": False, "stele": False, "contour": False, "aerenchyma": False}
        root.pop("anatomy", None)
        try:
            self.save_project()
        except (ValueError, OSError):
            root["review"] = old_review
            if old_anatomy is not None:
                root["anatomy"] = old_anatomy
            raise
        if self.unrolled is not None and self.unrolled.root is root:
            self.unrolled.close()
            self.unrolled.deleteLater()
            self.unrolled = None
        self.count_roots()
        self.root_list.setCurrentRow(index)

    def delete_root(self, index):
        if not 0 <= index < len(self.roots):
            raise ValueError("Unknown root.")
        name = self.root_labels()[index]
        roots = self.roots[:index] + self.roots[index+1:]
        if self.project is not None:
            state = self.snapshot()
            state.update(racines=roots)
            if not self.center_flow.population_mode:
                state.update(reseau_centre=dict(initial=self.center_flow.base, active=self.center_flow.base, roots=[]))
            write_project(self.project, state)
        self.center_flow.invalidate()
        if self.unrolled is not None and self.unrolled.root is self.roots[index]:
            self.unrolled.close()
            self.unrolled.deleteLater()
            self.unrolled = None
        self.roots = roots
        layer = self.root_layers.pop(index)
        if layer in self.viewer.layers:
            self.viewer.layers.remove(layer)
        if self.companion is not None:
            self.companion.remove_root(index)
        self.count_roots()
        self.center_flow.maybe_train()
        self.message(f"{name} removed from the project. Existing exports are unchanged.")

    def save_draft_type(self):
        if self.project is not None and self.proposal is not None:
            try:
                self.save_project()
            except OSError as exc:
                self.message(f"Save failed: {exc}")

    def save_project(self):
        if self.project is not None and not self.retired:
            write_project(self.project, self.snapshot())

    def can_leave(self):
        if self.stake_points is not None:
            raise ValueError("Finish adjusting the stake before switching plants.")
        if self.center_flow.importing and self.center_flow.worker is not None:
            raise ValueError("Wait for the model import to finish before switching plants.")
        panel = self.unrolled.anatomy if self.unrolled is not None else None
        if panel is not None and panel.dirty:
            return QMessageBox.question(self, "Unsaved anatomical slice",
                "Leave without saving edits to this slice?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes
        return True

    def save_navigation(self):
        nav = dict(focus=self.focus.tolist(), contrast=list(self.image.contrast_limits),
                   camera=camera_state(self.viewer.camera))
        idx = self.root_list.currentRow()
        if idx >= 0:
            nav["selected_root"] = root_id(self.roots[idx])
        c = self.companion
        if c is not None:
            nav["companion"] = dict(visible=c.isVisible(), camera=getattr(c, "pending_camera", None)
                                    or camera_state(c.scene.camera), mode=c.mode.currentData(),
                                    **{k: getattr(c, k).value() for k in ("threshold","opacity","white")},
                                    **{k: getattr(c, k).isChecked() for k in COMPANION_FLAGS})
        u = self.unrolled
        if u is not None and u.isVisible():
            nav["unrolled"] = dict(root=None if u.root is None else root_id(u.root),
                                   section=u.slider.value(), inspect=u.inspect3d.isChecked(),
                                   anatomy=u.anatomy is not None and u.anatomy_toggle.isChecked())
        self.loaded_state["navigation"] = nav
        self.capture_window_layout()
        self.save_project()

    def capture_window_layout(self):
        if not hasattr(self.viewer, "window"):
            return
        layout = self.loaded_state.get("window_layout", {})
        if not isinstance(layout, dict):
            raise ValueError("Saved window layout is invalid.")
        layout = dict(layout)
        layout["main"] = window_geometry(self.viewer.window._qt_window)
        if self.companion is not None:
            layout["companion"] = window_geometry(self.companion)
        self.loaded_state["window_layout"] = layout

    def save_window_layout_on_close(self):
        if self.retired or self.project is None:
            return
        try:
            self.capture_window_layout()
            self.save_project()
        except (OSError, ValueError) as exc:
            diagnostics.log.error("Window layout was not saved: %s", exc)
            QMessageBox.warning(self, "Project save",
                                f"Window layout was not saved: {exc}")

    def track_window_layout(self, *, restore=False):
        if not hasattr(self.viewer, "window") or self.project is None:
            return
        if self.window_tracker is not None:
            self.window_tracker.detach()
            self.window_tracker.deleteLater()
        windows = [self.viewer.window._qt_window]
        if self.companion is not None:
            windows.append(self.companion)
        self.window_tracker = WindowCloseTracker(self,windows,self.save_window_layout_on_close)
        tracker = self.window_tracker
        layout = self.loaded_state.get("window_layout", {})
        if restore and not isinstance(layout, dict):
            self.message("Window layout was not restored: invalid data.")
        elif restore and layout:
            reported = set()
            def apply_layout():
                if self.retired or self.window_tracker is not tracker:
                    return
                for key,window in zip(("main","companion"),windows):
                    if key in layout:
                        try:
                            restore_window(window,layout[key])
                        except ValueError as exc:
                            if key not in reported:
                                reported.add(key)
                                self.message(f"Window {key} layout was not restored: {exc}")
            apply_layout()
            QTimer.singleShot(0,apply_layout)

    def restore_navigation(self, *, preserve_companion_visibility=False):
        nav = self.loaded_state.get("navigation")
        if not nav:
            return
        self.image.contrast_limits = nav["contrast"]
        self.set_focus(nav["focus"])
        restore_camera(self.viewer.camera, nav["camera"])
        roots = {root_id(root): i for i, root in enumerate(self.roots)}
        idx = roots.get(nav.get("selected_root"))
        if idx is not None:
            self.root_list.setCurrentRow(idx)
            if self.companion is not None:
                self.companion.show_path_info(self.companion.root_layers[idx])
        config, c = nav.get("companion"), self.companion
        if config and c is not None:
            for key in COMPANION_FLAGS:
                getattr(c, key).setChecked(config[key])
            for key in ("threshold","opacity","white"):
                getattr(c, key).setValue(config[key])
            c.mode.setCurrentIndex(c.mode.findData(config["mode"]))
            if c.landmark is None:
                c.pending_camera = config["camera"]
            else:
                restore_camera(c.scene.camera, config["camera"])
            if not preserve_companion_visibility:
                c.setVisible(config["visible"])
        state = nav.get("unrolled")
        if state and (state["root"] in roots or (state["root"] is None and self.proposal is not None)):
            self.open_unrolled(self.roots[roots[state["root"]]] if state["root"] is not None else None)
            self.unrolled.slider.setValue(state["section"])
            if self.unrolled.anatomy is not None:
                self.unrolled.anatomy_toggle.setChecked(state["anatomy"])
            self.unrolled.inspect3d.setChecked(state["inspect"])

    def retire(self, *, keep_companion=False):
        """Release only this editor's layers and connections to the shared viewer."""
        if self.window_tracker is not None:
            self.window_tracker.detach()
            self.window_tracker.deleteLater()
            self.window_tracker = None
        self.retired = True
        if self.wizard_window is not None:
            self.wizard_window.reject()
        self.center_flow.retired.set()
        self.center_flow.stop_growth()
        self.center_flow.epoch += 1
        self.viewer.dims.events.ndisplay.disconnect(self.resize_validated_centers)
        self.viewer.dims.events.current_step.disconnect(self.slice_focus)
        if self.unrolled is not None:
            self.unrolled.close()
        c = self.companion
        if c is not None:
            if c.root_actions is not None:
                c.root_actions.dispose()
                c.root_actions = None
            if hasattr(self.viewer, "window"):
                self.viewer.window._qt_viewer.canvas._scene_canvas.events.draw.disconnect(self.sync_xy_frame)
            if keep_companion:
                c.picked.disconnect(self.pick_companion_section)
                c.voxel_picked.disconnect(self.add_companion_marker)
                c.draft_picked.disconnect(self.pick_draft_center)
                c.rename_requested.disconnect(self.edit_root_name)
                c.unroll_requested.disconnect()
                c.tiller_picked.disconnect(self.select_tiller)
                self.companion = None
            else:
                c.dispose()
        layers = [getattr(self, name, None) for name in (
            "marker", "preview", "parked_preview", "growth_marker", "stake_points", "stake_outline", "cross", "image")]
        for layer in [*layers, *self.tiller_layers, *self.root_layers]:
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)

    def resolved_draft_endpoint(self):
        if self.proposal is not None:
            return resolve_endpoint(self.draft_endpoint, self.proposal, self.volume.shape, self.fit_fields[0].value())
        return None

    def snapshot(self):
        draft = None if self.proposal is None else dict(
            seed=self.seed.tolist(), path=self.proposal.tolist(), type=self.code.text(),tiller_guess=self.guess,
            talle=self.tiller.currentIndex()+1, anchor_indices=self.anchors,
            interior_click=self.interior_click,
            center_corrections=self.center_corrections, manual_preview=self.manual_preview)
        state = self.state(self.source, self.volume.shape, draft)
        if draft is not None:
            endpoint = self.resolved_draft_endpoint()
            if endpoint is not None:
                draft["distal_endpoint"] = endpoint
            draft["tracking_versions"] = list(self.center_flow.draft_versions)
            draft["inward_pending"] = self.center_flow.inward_pending
            draft["directional_inward_z"] = self.directional_inward_z
            draft["corrected_inward"] = self.corrected_inward and self.center_flow.inward_pending
        markers = np.asarray(self.marker.data)
        if len(markers) and (not np.isfinite(markers).all() or np.any(markers < 0)
                             or np.any(markers > np.array(self.volume.shape)-1)):
            raise ValueError("A pending point is outside the volume; move or remove it before saving.")
        state.update(points_en_attente=markers.tolist(),correction_en_cours=self.marker.correction,
                     talle_active=self.tiller.currentIndex()+1)
        return state

    def state(self, source, shape, draft):
        path = str(source.resolve())
        if self.project and not Path(self.loaded_state.get("source", path)).is_absolute():
            path = os.path.relpath(source.resolve(), self.project)
        return dict(self.loaded_state, version=self.loaded_state.get("version", 1), source=path, shape=list(shape), axes="ZYX",
                    anatomy_threshold=self.anatomy_threshold, anatomy_references=self.anatomy_references,
                    background_noise=self.background_noise,
                    talles=self.tillers, racines=self.roots, brouillon=draft, tuteurs=self.stakes,
                    reseau_centre={**self.loaded_state.get("reseau_centre", {}), **self.center_flow.state()},
                    masquer_tuteurs=self.mask_enabled.isChecked(), spline_settings_um=[f.value() for f in self.fit_fields])

    def load(self, source, *, new_folder=None, expected_shape=None, defer_views=False):
        self.volume_stamp = source_stamp(source)
        try:
            data = tifffile.memmap(source, mode="r")
        except ValueError:  # TIFF compressé ou non contigu
            data = tifffile.imread(source)
        if data.ndim != 3 or data.dtype.kind not in "uif" or min(data.shape) < 3:
            raise ValueError("Choose a grayscale TIFF stack (Z, Y, X).")
        if expected_shape is not None and list(data.shape) != expected_shape:
            raise ValueError("TIFF dimensions differ from the project; resume cancelled.")
        if new_folder is not None:
            from .population import POPULATION
            if (new_folder / POPULATION).exists():
                raise ValueError("This folder is a population. Open the dashboard to add a plant.")
            from .tiff_properties import voxel_size_um, prepare_calibration, isotropic_voxel_um
            sizes = voxel_size_um(source)
            initial = self.state(source, data.shape, None)
            initial["spline_settings_um"][0] = UNCALIBRATED_VOXEL_UM
            initial.update(version=2, source=os.path.relpath(source.resolve(), new_folder))
            initial = prepare_calibration(initial, sizes)
            for f,val in zip(self.fit_fields,initial["spline_settings_um"]):
                with QSignalBlocker(f):
                    f.setValue(val)
            write_project(new_folder, initial, create=True)
            self.loaded_state = initial
            self.project = new_folder
            self.report_calibration(sizes, isotropic_voxel_um(sizes))
        self.volume, self.source = data, source
        limits = (0, 255) if data.dtype == np.uint8 else None
        self.image = self.viewer.add_image(data, name=source.stem, rgb=False, contrast_limits=limits)
        self.focus = np.array(data.shape)//2
        self.focus[0] = self.viewer.dims.current_step[-3]
        self.cross = annotation_points(self.viewer, [self.focus], ndim=3, name="Position des coupes",
                                            size=9, symbol="cross", face_color="cyan")
        self.cross.editable = False
        self.marker = annotation_points(self.viewer, ndim=3, name="Cliquer ici", size=5,cursor=True)
        self.open_button.setEnabled(False)
        self.debug_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.show_views_action.setEnabled(True)
        self.controls()
        self.marker.events.data.connect(self.marker_focus)
        self.viewer.dims.events.current_step.connect(self.slice_focus)
        self.image.events.contrast_limits.connect(self.refresh_views)
        self.arm()
        self.message(f"{source.name} opened ({data.shape}). Click the center of a tiller, then add it.")
        if not defer_views:
            self.enable_input_autosave()
            self.open_views()
            if not self.defer_companion:
                self.track_window_layout(restore=True)
            self.offer_wizard()

    def showEvent(self, event):
        super().showEvent(event)
        self.offer_wizard()

    def offer_wizard(self):
        if (self.project is None or self.retired or not self.isVisible()
                or self.wizard_window is not None or self.loaded_state.get("wizard_offered")):
            return
        prompt = QMessageBox(QMessageBox.Question, "Plant wizard",
                             "Run the wizard to estimate the background, find the stake, "
                             "and annotate T0, the shoot boundary, the grain, stones and the junction mask?",
                             QMessageBox.Yes | QMessageBox.No, self)
        self.wizard_window = prompt
        prompt.setDefaultButton(QMessageBox.Yes)
        def finish(choice):
            self.wizard_window = None
            prompt.deleteLater()
            if self.retired:
                return
            try:
                self.mark_wizard_offered()
            except (OSError, ValueError) as exc:
                self.message(f"Wizard preference not saved: {exc}")
                return
            if choice == QMessageBox.Yes:
                self.run_action(self.open_wizard)
        prompt.finished.connect(finish)
        prompt.open()

    def mark_wizard_offered(self):
        if not self.loaded_state.get("wizard_offered"):
            self.save_wizard_state(wizard_offered=True)

    def save_wizard_state(self, **updates):
        write_project(self.project, dict(self.snapshot(), **updates))
        self.loaded_state.update(updates)
        if self.companion is not None and "joint_region_brush" in updates:
            self.companion.brush_key = None
        if self.companion is not None and {"joint_region_map", "joint_region_brush", "junction_tiller_map", "shoot_transition", "junction_slot", "talles"} & updates.keys():
            self.sync_shoot_zone()
        if self.companion is not None and {"grain_surface", "junction_slot", "talles"} & updates.keys():
            self.sync_grain_zone()
        if self.companion is not None and {"junction_mask", "shoot_transition", "junction_slot", "talles"} & updates.keys():
            self.sync_junction_zone()

    def sync_junction_zone(self, *args):
        if self.companion is None:
            return
        from .junction_mask import saved_annotation
        from .shoot_transition import saved_annotation as saved_shoot

        slot = self.loaded_state.get("junction_slot")
        tillers = self.loaded_state.get("talles", [])
        record = None
        if slot is not None and 1 <= slot <= len(tillers):
            t0, voxel_um = tillers[slot-1], self.fit_fields[0].value()
            shoot = saved_shoot(self.loaded_state, t0, voxel_um)
            record = saved_annotation(self.loaded_state, t0, voxel_um, shoot["z"] if shoot is not None else None)
        self.companion.set_junction_zone(record)

    def sync_grain_zone(self, *args):
        if self.companion is None:
            return
        slot = self.loaded_state.get("junction_slot")
        tillers = self.loaded_state.get("talles", [])
        grain = self.loaded_state.get("grain_surface")
        if not (grain and grain["status"] == "confirmed" and slot is not None and 1 <= slot <= len(tillers)
                and grain["t0_zyx"] == list(tillers[slot-1]) and grain["voxel_um"] == self.fit_fields[0].value()):
            grain = None
        self.companion.set_grain_zone(grain)

    def sync_shoot_zone(self, *args):
        from . import brush_map
        for field,label in ((brush_map.FIELD,"Shoot"),(brush_map.JOINT,"Junction")):
            record = self.loaded_state.get(field)
            for button in getattr(self,"wizard_step_buttons",()):
                original = button.property("stageLabel")
                if original and original.split(" ·")[0] == label:
                    outdated = record is not None and record.get("model_revision") != brush_map.version(field)
                    button.setText(original + (" · ↻ model updated" if outdated else ""))
        if self.companion is None:
            return
        from .shoot_transition import saved_annotation

        slot = self.loaded_state.get("junction_slot")
        tillers = self.loaded_state.get("talles", [])
        annotation = (saved_annotation(self.loaded_state, tillers[slot-1], self.fit_fields[0].value())
                      if slot is not None and 1 <= slot <= len(tillers) else None)
        self.companion.set_shoot_zone(annotation, self.stakes, self.background_noise,
                                      self.image.contrast_limits)
        keys = []
        for field in (brush_map.JOINT,brush_map.FIELD):
            record = self.loaded_state.get(field)
            if (record and slot is not None and 1 <= slot <= len(tillers)
                and np.array_equal(record["t0"],tillers[slot-1])
                and record["voxel"] == self.fit_fields[0].value()
                and tuple(record["shape"]) == self.volume.shape):
                keys.append((field,record["file"]))
        key = (self.project,tuple(keys)) if keys else None
        if key != self.companion.brush_key:
            try:
                grids = {field:brush_map.load(self,corrected=True,field=field) for field,_ in keys}
                grid = brush_map.fuse(grids.get(brush_map.JOINT),grids.get(brush_map.FIELD))
            except (OSError,ValueError,KeyError) as exc:
                self.companion.set_brush_region(None,None)
                self.message(f"Saved tissue map unavailable in 3D: {exc}")
            else:
                self.companion.set_brush_region(key,grid)
                if brush_map.FIELD in grids and brush_map.JOINT not in grids:
                    self.message("Atlas: Shoot alone cannot identify roots. Run Junction → Segment root / junction / grain.")

    @property
    def junction_slot(self):
        return self.loaded_state.get("junction_slot")

    def tiller_label(self, slot):
        return f"T{tiller_number(slot, self.junction_slot)}"

    def root_labels(self, roots=None):
        return root_names(self.roots if roots is None else roots, self.junction_slot)

    def append_tiller_layer(self, point, label):
        self.tiller_layers.append(annotation_points(
            self.viewer, [point], ndim=3, name=label, face_color="yellow", size=7))

    def accept_wizard_junction(self, point, *, existing_slot=None):
        if self.proposal is not None:
            raise ValueError("Accept or discard the current path before defining the root-shoot junction.")
        if existing_slot is not None:
            # Confirming a saved annotation must preserve its exact native coordinates.
            slot = existing_slot
            point = self.tillers[slot-1]
        else:
            slot = self.junction_slot or 1
        point = np.asarray(point)
        if (point.shape != (3,) or not np.isfinite(point).all()
                or np.any(point < 0) or np.any(point > np.asarray(self.volume.shape)-1)):
            raise ValueError("The root-shoot junction must be inside the volume.")
        point = point.tolist()
        tillers = list(self.tillers)
        roots = self.roots
        if tillers:
            if tillers[slot-1] != point:
                # The saved trace is independent of its estimated connection to the centre.
                roots = [{k: v for k, v in r.items() if k != "tiller_guess"}
                         if r["talle"] == slot else r for r in roots]
            tillers[slot-1] = point
        else:
            tillers.append(point)
        self.save_wizard_state(junction_slot=slot, talles=tillers, racines=roots, talle_active=slot)
        self.tillers, self.roots = tillers, roots
        with QSignalBlocker(self.tiller):
            if not self.tiller_layers:
                self.append_tiller_layer(point, self.tiller_label(slot))
                self.tiller.addItem(self.tiller_label(slot))
            for i, layer in enumerate(self.tiller_layers, 1):
                layer.name = self.tiller_label(i)
                self.tiller.setItemText(i-1, self.tiller_label(i))
            self.tiller_layers[slot-1].data = [point]
            self.tiller.setCurrentIndex(slot-1)
        self.focus_tiller(slot-1)
        self.set_focus(point)
        self.controls()
        self.count_roots()
        self.message("Root-shoot junction saved as T0.")

    def open_wizard(self, *, only=None):
        if self.proposal is not None or self.center_flow.growing is not None:
            QMessageBox.warning(self, "Wizard unavailable",
                                "Accept or discard the current path before starting the wizard.")
            return
        if self.wizard_window is not None:
            self.wizard_window.raise_()
            return
        if self.pending_tiller is not None or self.stake_points is not None:
            raise ValueError("Finish or cancel the current calibration before starting the wizard.")
        from .wizard_panel import PlantWizard
        self.mark_wizard_offered()
        dialog = self.wizard_window = PlantWizard(self, only=only)
        def finish(_):
            self.wizard_window = None
            dialog.deleteLater()
        dialog.finished.connect(finish)
        dialog.open()
        dialog.begin()

    def accept_wizard_background(self, result):
        noise = result["noise"]
        self.save_wizard_state(background_noise=noise, wizard_background=True)
        self.background_noise = noise
        if self.companion is not None:
            self.companion.background_noise = noise
            self.sync_shoot_zone()
        if self.mask_enabled.isChecked():
            self.refresh_stake_display(True)
        elif self.loaded_state.get("stone_mask", {}).get("hidden"):
            self.refresh_stake_display(False)
        self.message(f"Wizard background saved: mean {noise[0]:.3g}, SD {noise[1]:.3g}.")

    def restore_stone_mask(self):
        record = self.loaded_state.get("stone_mask")
        self.stones = StoneMask(record["runs"]) if record and record["runs"] else None
        with QSignalBlocker(self.stones_hidden):
            self.stones_hidden.setChecked(bool(self.stones is not None and record["hidden"]))
        self.stones_hidden.setVisible(self.stones is not None)
        if self.stones is not None:
            self.refresh_stone_display()

    def accept_wizard_stones(self, record):
        if record["runs"] and self.background_noise is None:
            raise ValueError("Confirm the background calibration before saving a non-empty stone mask.")
        self.save_wizard_state(stone_mask=record)
        self.restore_stone_mask()
        if self.stones is None:
            self.refresh_stone_display()
        self.message("Stone mask saved." if self.stones is not None else "No stones masked.")

    def toggle_stones(self, hidden):
        record = self.loaded_state.get("stone_mask")
        if not record or self.stones is None:
            return
        try:
            self.save_wizard_state(stone_mask=dict(record, hidden=hidden))
        except (OSError, ValueError) as exc:
            with QSignalBlocker(self.stones_hidden):
                self.stones_hidden.setChecked(record["hidden"])
            self.message(f"Stone visibility was not saved: {exc}")
            return
        self.refresh_stone_display()

    def refresh_stone_display(self):
        self.update_masked_xy(self.mask_enabled.isChecked())
        if self.companion is not None:
            self.companion.set_stone_mask(self.stones, self.stones_hidden.isChecked())

    def accept_wizard_stake(self, model):
        masks = [*self.stakes[:-1], model]
        self.save_wizard_state(tuteurs=masks, masquer_tuteurs=True)
        self.stakes = masks
        with QSignalBlocker(self.mask_enabled):
            self.mask_enabled.setChecked(True)
        self.mask_enabled.setEnabled(True)
        self.mask_enabled.show()
        self.refresh_stake_display(True)
        self.message(f"Stake mask saved ({model['material']}); source TIFF unchanged.")

    def report_calibration(self, sizes, isotropic):
        if isotropic is None:
            from napari.utils.notifications import show_warning
            voxel = self.fit_fields[0].value()
            message = (f"No usable isotropic TIFF calibration ({sizes or 'unknown'}). "
                       f"Continuing with the project setting: {voxel:g} µm/voxel. "
                       "Check this value before comparing measurements. If the voxels are anisotropic, "
                       "resample to an isotropic grid first.")
            self.journal(message)
            show_warning(message)
        else:
            self.journal(f"TIFF calibration: X, Y, Z ≈ {isotropic:g} µm. "
                         f"Voxel used: {self.fit_fields[0].value():g} µm.")

    def open_views(self):
        if self.defer_companion:
            return
        if self.companion is None:
            masks = self.stakes if self.mask_enabled.isChecked() else ()
            self.companion = Companion(self.window(), self.volume, self.image.contrast_limits, masks,
                                       project=self.project, stamp=self.volume_stamp, background_noise=self.background_noise)
            self.connect_companion()
            area = self.screen().availableGeometry()
            main = self.window().frameGeometry()
            size = self.window().size()
            self.companion.resize(size)
            x = main.right()+1
            y = max(area.top(), min(main.top(), area.bottom()-self.companion.height()+1))
            self.companion.move(x, y)
        if self.companion.isMinimized():
            self.companion.setWindowState(self.companion.windowState() & ~Qt.WindowMinimized)
        self.companion.show()
        # Let the native file dialogs finish restoring focus before requesting it.
        QTimer.singleShot(0, self.activate_views)
        self.refresh_views()

    def connect_companion(self):
        from .root_actions import RootActions
        self.companion.root_actions = RootActions(self)
        self.refresh_tracking_status()
        self.sync_stake_color()
        if self.stones is not None:
            self.companion.set_stone_mask(self.stones, self.stones_hidden.isChecked())
        self.sync_shoot_zone()
        self.sync_grain_zone()
        self.sync_junction_zone()
        if hasattr(self.viewer,"window"):
            canvas = self.viewer.window._qt_viewer.canvas
            canvas._scene_canvas.events.draw.connect(self.sync_xy_frame, position="last")
        self.companion.picked.connect(self.pick_companion_section)
        self.companion.section_browsed.connect(self.set_focus)
        self.companion.voxel_picked.connect(self.add_companion_marker)
        self.companion.draft_picked.connect(self.pick_draft_center)
        self.companion.manual_correction_active = lambda: self.marker.correction
        self.companion.draft_cut_active = lambda: self.cut_mode
        self.companion.rename_requested.connect(self.edit_root_name)
        self.companion.unroll_requested.connect(lambda root: self.run_action(self.open_unrolled, root))
        self.companion.tiller_picked.connect(self.select_tiller)
        self.focus_tiller(self.tiller.currentIndex())
        review = (self.manual_preview or {}).get("review", (self.fit_info or {}).get("review_indices", []))
        self.companion.sync_paths(None if self.proposal is None else self.preview.data, self.roots, review,
                                  self.guess if self.proposal is not None else None,
                                  endpoint=self.resolved_draft_endpoint(), voxel_um=self.fit_fields[0].value(),
                                  junction_slot=self.junction_slot)

    def activate_views(self):
        if not self.retired and self.companion.isVisible() and not self.companion.isMinimized():
            self.companion.raise_()
            self.companion.activateWindow()

    def sync_xy_frame(self, event=None):
        if self.companion.isVisible() and self.viewer.dims.ndisplay == 2:
            canvas = self.viewer.window._qt_viewer.canvas
            self.companion.set_xy_bounds(canvas._viewbox_corners_in_world)

    def begin_stake(self):
        if self.pending_tiller is not None:
            raise ValueError("Finish or cancel the first tiller calibration before editing the stake.")
        if self.stake_points is not None:
            self.end_stake()
            self.message("Stake input cancelled.")
            return
        self.image.data = self.volume
        self.stake_points = annotation_points(self.viewer, ndim=3, name="Stake boundary", size=5, face_color="orange")
        self.stake_points.mode = "add"
        self.stake_points.events.data.connect(self.stake_preview)
        for button in (self.wizard_button, *self.wizard_step_buttons):
            button.setEnabled(False)
        self.stake_button.show()
        self.stake_ok.show()
        self.stake_ok.setEnabled(False)
        self.message("Place six points around the stake on an XY slice, then six more on a distant slice.")

    def end_stake(self):
        for layer in (self.stake_outline, self.stake_points):
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.stake_outline = self.stake_points = None
        self.stake_ok.hide()
        self.stake_button.hide()
        for button in (self.wizard_button, *self.wizard_step_buttons):
            button.setEnabled(self.volume is not None and self.pending_tiller is None)
        self.update_masked_xy(self.mask_enabled.isChecked())
        self.viewer.layers.selection.active = self.marker
        self.marker.mode = "add"

    def stake_preview(self, event=None):
        pts = self.stake_points.data
        if self.stake_outline is not None:
            self.viewer.layers.remove(self.stake_outline)
            self.stake_outline = None
        self.stake_ok.setEnabled(False)
        if len(pts) > 12:
            self.status.setText("Maximum 12 points; remove the extra points.")
            return
        rings = []
        slices = np.unique(np.rint(pts[:, 0])) if len(pts) else []
        if len(slices) > 2:
            self.status.setText("Use only two XY slices; remove or move the extra points.")
            return
        for z in slices:
            group = pts[np.rint(pts[:, 0]) == z]
            if len(group) > 6:
                self.status.setText("Maximum six points per slice; change slices or remove points.")
                return
            if len(group) == 6:
                try:
                    ellipse = stake.fit(group, self.volume.shape)
                except ValueError as exc:
                    self.status.setText(str(exc))
                    return
                _,y,x = ellipse["nodes"][0]
                ring = stake.offsets(ellipse,np.linspace(0,2*np.pi,100))+[y,x]
                rings.append(np.c_[np.full(len(ring),z),ring])
        if rings:
            self.stake_outline = self.viewer.add_shapes(rings, shape_type="path", ndim=3,
                name="Proposed ellipses", edge_color="orange", edge_width=2)
            self.stake_outline.editable = False
            self.viewer.layers.selection.active = self.stake_points
        if len(pts) == 12:
            try:
                stake.fit_pair(pts, self.volume.shape)
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self.stake_ok.setEnabled(True)
            self.status.setText("Review both orange outlines, adjust the points, or accept.")
        else:
            self.status.setText(f"Stake: {len(pts)}/12 points. Six points per slice on two distant slices.")

    def follow_stake(self):
        model = stake.fit_pair(self.stake_points.data,self.volume.shape)
        self.end_stake()
        self.stake_ready((model, []))

    def stake_ready(self, result):
        model, notes = result
        self.stakes[-1:] = [model]
        self.mask_enabled.show()
        if self.mask_enabled.isChecked():
            self.toggle_stake(True)
        else:
            self.mask_enabled.setChecked(True)
        for text in notes:
            self.journal(text)
        if "ellipses" in model:
            text = (f"Stake masked throughout the volume; ellipses at Z={model['nodes'][0][0]} "
                    f"and Z={model['nodes'][-1][0]}, estimated extension.")
        else:
            text = f"Stake masked from Z={model['nodes'][0][0]} to Z={model['nodes'][-1][0]}."
        if len(model["nodes"]) == 1:
            text += " Tilt is undetermined: only one slice was tracked; 3D extension is straight."
        self.message(text)

    def toggle_stake(self, enabled):
        self.refresh_stake_display(enabled)
        try:
            self.save_project()
        except (OSError, ValueError) as exc:
            self.message(f"Mask was not saved: {exc}")

    def sync_stake_color(self, *_):
        if self.companion is not None:
            self.companion.set_stake_color(() if self.mask_enabled.isChecked() else self.stakes,
                                           self.fit_fields[0].value())

    def refresh_stake_display(self, enabled):
        masks = list(self.stakes) if enabled else []
        self.update_masked_xy(enabled)
        if self.companion is not None:
            self.companion.set_stake_masks(masks)
            self.companion.set_stake_color(() if enabled else self.stakes,self.fit_fields[0].value())
            self.sync_shoot_zone()

    def update_masked_xy(self, stake_enabled):
        masks = section_masks(self.stakes, self.volume.shape[0]) if stake_enabled else ()
        stones = self.stones if self.stones_hidden.isChecked() else None
        self.image.data = (stake.lazy_display(self.volume, masks, noise=self.background_noise, stones=stones)
                           if masks or stones is not None else self.volume)

    def add_observation(self):
        if self.project is None or self.volume is None:
            raise ValueError("Open a plant project before adding an observation.")
        project = Path(self.project)
        z, y, x = map(int, self.focus)
        camera = (self.companion.scene.camera if self.companion is not None
                  else self.viewer.camera if self.viewer.dims.ndisplay == 3 else None)
        state = camera_state(camera) if camera is not None else None
        text, ok = QInputDialog.getMultiLineText(
            self, "Add observation", f"Keyword or observation at X {x}, Y {y}, Z {z}:")
        if ok:
            append_observation(project, text, dict(x=x, y=y, z=z), state)
            self.message("Observation saved in the plant journal.")

    def focus_tiller(self, index):
        if self.companion is not None:
            self.companion.set_tiller(self.tillers, index)

    def select_tiller(self, index):
        if self.tiller.isEnabled() or index == self.tiller.currentIndex():
            if index != self.tiller.currentIndex():
                self.tiller.setCurrentIndex(index)
            else:
                self.focus_tiller(index)
        else:
            self.message("Accept or discard the current path before switching tillers.")

    def set_focus(self, point):
        self.focus = np.clip(np.rint(point).astype(int), 0, np.array(self.volume.shape)-1)
        self.cross.data = [self.focus]
        self.viewer.dims.set_current_step(-3, int(self.focus[0]))
        if self.slice_edit is not None:
            hit = self.slice_edit_hit(int(self.focus[0]))
            self.growth_marker.visible = hit is not None
            if hit is not None:
                self.growth_marker.data = [np.rint(self.preview.data[hit])]
        self.refresh_views()

    def refresh_tracking_status(self):
        if self.companion is None:
            return
        if self.companion.root_actions is not None:
            self.companion.root_actions.refresh()
        label = self.companion.tracking_status
        text = ("Calculating…" if self.initial_tracking or self.center_flow.cancel is not None
                else "Tracking paused · choose center in XY" if self.slice_edit is not None else "")
        label.setText(text)
        label.setVisible(bool(text))
        if self.initial_tracking:
            label.repaint()

    def follow_growth(self, point):
        self.set_focus(point)
        if self.growth_marker is None or self.growth_marker not in self.viewer.layers:
            active = self.viewer.layers.selection.active
            self.growth_marker = annotation_points(
                self.viewer, [self.focus], ndim=3, name="Tracking position",
                size=18, canvas_size_limits=(12, 32), face_color="transparent",
                border_color="#ff21ed", border_width=0.15)
            self.growth_marker.editable = False
            self.viewer.layers.selection.active = active
        else:
            self.growth_marker.data = [self.focus]
            self.growth_marker.visible = True
        self.viewer.camera.center = tuple(self.focus)
        if self.companion is not None:
            self.companion.scene.camera.center = tuple(self.focus)

    def hide_growth_marker(self):
        if self.growth_marker is not None:
            self.growth_marker.visible = False

    def add_companion_marker(self, point):
        if self.pending_tiller is not None:
            self.update_tiller_calibration("Pick intensities in a slice, not in the 3D view.")
            return
        if self.slice_edit is not None:
            self.message("Click the true center in the XY slice, or select another pink center.")
            return
        self.marker.add(point)  # marker_focus synchronizes XY, XZ and YZ.
        self.viewer.camera.center = tuple(self.focus)
        if self.companion is not None:
            self.companion.scene.camera.center = tuple(self.focus)

    def pick_companion_section(self, point):
        if self.pending_tiller is not None:
            self.pick_tiller_reference(point)
        else:
            self.set_focus(point)

    def marker_focus(self, event):
        if len(self.marker.data):
            self.set_focus(self.marker.data[-1])

    def slice_focus(self, event):
        if self.retired:
            return
        z = self.viewer.dims.current_step[-3]
        if z != self.focus[0]:
            point = self.focus.copy()
            point[0] = z
            self.set_focus(point)

    def refresh_views(self, event=None):
        if self.companion is not None and self.companion.isVisible():
            self.companion.sync(self.focus, self.image.contrast_limits)

    def arm(self):
        if self.cut_mode:
            self.cut_mode = False
            self.cut_button.setText("Cut path at a point…")
        if self.slice_edit is not None:
            self.slice_edit = None
            self.hide_growth_marker()
            self.refresh_tracking_status()
        self.marker.recenter_click = None
        self.marker.correction = False
        if len(self.marker.data):
            self.marker.data = np.empty((0, 3))
        self.viewer.layers.selection.active = self.marker
        self.marker.mode = "add"

    def point(self):
        if self.marker is None or not len(self.marker.data):
            raise ValueError("Place a point on the image.")
        return np.rint(self.marker.data[-1]).astype(int)

    def add_tiller(self):
        if self.pending_tiller is not None:
            raise ValueError("Finish or cancel the first tiller calibration.")
        if self.stake_points is not None and not self.tillers:
            raise ValueError("Finish or cancel stake input before calibrating the first tiller.")
        if self.proposal is not None:
            raise ValueError("Accept or discard the current path.")
        point = self.point()
        if np.any(point < 0) or np.any(point >= self.volume.shape):
            raise ValueError("Click inside the volume.")
        if (not self.tillers or self.junction_slot is not None) and self.anatomy_references is None:
            self.pending_tiller = point
            self.tiller_samples = {"water": {}, "background": {}}
            self.marker.calibration_click = self.pick_main_reference
            self.viewer.layers.selection.active = self.marker
            self.marker.mode = "add"
            self.add_tiller_button.setEnabled(False)
            self.cancel_tiller_button.show()
            self.tiller_calibration_hint.show()
            self.controls()
            self.update_tiller_calibration()
            return
        self.store_tiller(point)

    def update_tiller_calibration(self, error=""):
        samples = self.tiller_samples
        key = "water" if len(samples["water"]) < 3 else "background"
        target = "watery tissue, away from xylem" if key == "water" else "the background, outside the tissue"
        text = f"T1 calibration · {len(samples[key])}/3: click {target} in a slice."
        self.tiller_calibration_hint.setText(f"{error}\n{text}" if error else text)

    def end_tiller_calibration(self):
        self.pending_tiller = None
        self.marker.calibration_click = None
        self.tiller_samples = None
        self.add_tiller_button.setEnabled(True)
        self.cancel_tiller_button.hide()
        self.tiller_calibration_hint.hide()
        self.controls()

    def pick_main_reference(self, point):
        if self.viewer.dims.ndisplay != 2:
            self.update_tiller_calibration("Pick intensities in a slice, not in the 3D view.")
            return
        self.pick_tiller_reference(point)

    def pick_tiller_reference(self, point):
        samples = self.tiller_samples
        key = "water" if len(samples["water"]) < 3 else "background"
        try:
            patch = reference_patch(self.volume, point)
            level = float(np.median(patch))
            voxel = tuple(np.rint(point).astype(int))
            if voxel in samples["water"] or voxel in samples["background"]:
                raise ValueError("Choose a point different from the previous picks.")
            samples[key][voxel] = level
            self.set_focus(point)
            if key == "background" and len(samples[key]) == 3:
                references = {name: float(np.median(list(values.values()))) for name, values in samples.items()}
                threshold = calibration_midpoint(references)
                background = np.concatenate([reference_patch(self.volume, p).ravel()
                                             for p in samples["background"]])
                noise = [float(np.mean(background, dtype=np.float64)),
                         float(np.std(background, dtype=np.float64))]
                self.store_tiller(self.pending_tiller, references, threshold, noise=noise)
                self.end_tiller_calibration()
                self.message(f"T1 saved · water {references['water']:g} · background {references['background']:g} "
                             f"· anatomical threshold {self.anatomy_threshold:g}.")
                return
        except (OSError, ValueError) as exc:
            if len(samples["background"]) == 3:
                samples["background"].clear()
            self.update_tiller_calibration(str(exc))
            return
        self.update_tiller_calibration()

    def store_tiller(self, point, references=None, threshold=None, *, noise=None):
        previous = self.anatomy_references, self.anatomy_threshold, self.background_noise
        if references is not None:
            self.anatomy_references = references
            if not self.loaded_state.get("wizard_background"):
                self.background_noise = noise
            if self.anatomy_threshold is None:
                self.anatomy_threshold = threshold
        index, markers = self.tiller.currentIndex(), self.marker.data.copy()
        self.tillers.append(point.tolist())
        label = self.tiller_label(len(self.tillers))
        with QSignalBlocker(self.tiller), self.marker.events.data.blocker(callback=self.save_input):
            self.tiller.addItem(label)
            self.tiller.setCurrentIndex(len(self.tillers)-1)
            self.arm()
            try:
                self.save_project()
            except (OSError, ValueError):
                self.tillers.pop()
                self.tiller.removeItem(self.tiller.count()-1)
                self.tiller.setCurrentIndex(index)
                self.marker.data = markers
                self.anatomy_references, self.anatomy_threshold, self.background_noise = previous
                raise
        if self.companion is not None:
            self.companion.background_noise = self.background_noise
        self.append_tiller_layer(point, label)
        self.focus_tiller(self.tiller.currentIndex())
        self.viewer.layers.selection.active = self.marker
        self.marker.mode = "add"
        self.controls()
        if references is None:
            self.message(f"{label} saved. Click another tiller or a root.")

    def propose(self, *, interior=False):
        self.initial_tracking = True
        self.refresh_tracking_status()
        try:
            self._propose(interior=interior)
        finally:
            self.initial_tracking = False
            self.refresh_tracking_status()

    def follow_z(self, sign):
        if self.proposal is None:
            self._propose(interior=False,z_sign=sign)
            return
        if self.directional_inward_z is None:
            raise ValueError("These buttons can only resume a path started upward or downward.")
        self.center_flow.stop_growth()
        self.arm()
        inward = sign == self.directional_inward_z
        self.corrected_inward = inward
        self.center_flow.resume_corrected(inward)

    def directional_guess(self,start):
        start = np.asarray(start).tolist()
        tiller = self.tillers[self.tiller.currentIndex()]
        return dict(path=[start,tiller] if start!=tiller else [start],last_tracked=0,
                    reason="estimated connection toward the tiller",kind="estimated",width_ratio=.5)

    def directional_start(self,point,sign,inward,heading=None):
        voxel_um,radius_um = (field.value() for field in self.fit_fields[:2])
        path = np.asarray(list(trace_steps(self.volume,point,self.tillers[self.tiller.currentIndex()],
                    heading=[sign,0,0] if heading is None else heading,
                    initial_z=sign if heading is None else None,inward=inward,roots=self.roots,
                    max_points=5,report=self.journal,voxel_um=voxel_um,radius_um=radius_um)))
        if len(path)<2:
            raise ValueError("Cannot start in this direction from the initial point; check the slice and TIFF boundary.")
        return path

    def _propose(self, *, interior,z_sign=None,target=None):
        if self.center_flow.worker is not None and self.center_flow.importing:
            raise ValueError("Wait for the network import to finish before starting tracking.")
        self.center_flow.refresh_shared_model()
        if not self.tillers:
            raise ValueError("Save the center of a tiller first.")
        point = self.point() if target is None else target.center
        use_network = bool(self.center_flow.tracking_version and self.center_flow.enabled.isChecked())
        tiller = self.tillers[self.tiller.currentIndex()]
        voxel_um,radius_um = (field.value() for field in self.fit_fields[:2])
        stops = []
        if z_sign is not None:
            inward_z = 1 if tiller[0]>=point[0] else -1
            inward = z_sign==inward_z
            heading = target.heading(z_sign) if target is not None else None
            path = self.directional_start(point,z_sign,inward,heading)
            if inward:
                path = path[::-1].copy()
            index = len(path)-1 if inward else 0
            guess = self.directional_guess(path[0])
        elif interior:
            path,index,guess = trace_from_interior(self.volume,point,tiller,roots=self.roots,
                                         max_outward=16 if use_network else None,
                                         max_inward=3 if use_network else None,report=self.journal,
                                         report_stop=stops.append,
                                         voxel_um=voxel_um,radius_um=radius_um)
        else:
            path = trace(self.volume, point, tiller,report=self.journal,
                         report_stop=stops.append,
                         max_points=16 if use_network else None,roots=self.roots,
                         voxel_um=voxel_um,radius_um=radius_um)
            guess = tiller_guess(self.volume,point,tiller,voxel_um=voxel_um,radius_um=radius_um)
        if self.preview is None:
            self.preview,self.parked_preview = self.parked_preview,None
        if self.preview is None or self.preview not in self.viewer.layers:
            self.preview = annotation_points(self.viewer, path, ndim=3, size=3, face_color="cyan",
                                                  name="Proposed path")
        else:
            self.preview.data = path
            self.preview.visible = True
        self.preview.editable = False
        self.seed, self.proposal = np.rint(path[0]).astype(int), path
        self.draft_endpoint = endpoint_observation(stops[-1], path, self.volume.shape, voxel_um) if stops else None
        self.guess = guess
        self.directional_inward_z = inward_z if z_sign is not None else None
        self.interior_click = point.tolist() if interior or z_sign is not None else None
        self.corrected_inward = False
        self.center_flow.draft_versions = []
        self.center_flow.inward_pending = bool(interior and use_network)
        self.anchors = [index] if self.interior_click is not None else []
        self.center_corrections = []
        self.manual_preview = None
        self.tiller.setEnabled(False)
        self.arm()
        self.previous = None
        self.controls()
        self.save_project()
        self.message(f"{self.tiller.currentText()}: review the path, enter its type, and accept it. "
                     "Continue or correct only if needed.")
        if z_sign is not None:
            self.corrected_inward = inward
            self.center_flow.resume_corrected(inward)
        elif use_network:
            self.center_flow.toggle_growth(from_seed=not interior)

    def revise(self, correction, *, target=None, inward_override=None, bridge_only=False):
        self.center_flow.stop_growth()
        points = np.asarray(self.marker.data if target is None else [target])
        if self.proposal is None or len(points) != (2 if correction else 1):
            raise ValueError("Correction: place exactly two points (last good point, then a center farther ahead)."
                             if correction else "Continuation: place exactly one point farther ahead.")
        d0, d1 = np.linalg.norm(self.proposal[[0,-1]]-points[0],axis=1)
        inward = d0 < d1 if inward_override is None else inward_override
        path = self.proposal[::-1] if inward else self.proposal
        anchors = [len(path)-1-i for i in self.anchors] if inward else self.anchors
        end = int(np.linalg.norm(path-points[0],axis=1).argmin()) if correction else len(path)-1
        if end < max(anchors, default=0):
            raise ValueError("The connection would remove a confirmed anchor. Click closer to the endpoint.")
        tiller = self.tillers[self.tiller.currentIndex()]
        voxel_um,radius_um = (field.value() for field in self.fit_fields[:2])
        options = dict(last_good=points[0] if correction else None, report=self.journal,
                       tiller=tiller, roots=self.roots, inward=inward,
                       voxel_um=voxel_um, radius_um=radius_um)
        if bridge_only:
            options["follow"] = False
        stops = []
        if not inward and not bridge_only:
            options["report_stop"] = stops.append
        new = splice(self.volume, path, points[-1], **options)
        target = end + int(np.ceil(np.linalg.norm(np.rint(points[-1])-path[end])))
        anchors = set(anchors) | {end,target}
        if inward:
            new = new[::-1].copy()
            anchors = {len(new)-1-i for i in anchors}
            shift = len(new)-len(path)
            corrections = [dict(r,index=r["index"]+shift) for r in self.center_corrections]
            manual = None
            if self.manual_preview is not None:
                join = len(new)-1-end
                j = _display_anchor(self.proposal, self.preview.data, len(path)-1-end)
                line = np.vstack((new[:join], self.preview.data[j:]))
                review = [k-j+join for k in self.manual_preview["review"] if k>=j]
                manual = dict(line=line.tolist(), raw_count=len(new), review=review)
            seed = np.rint(new[0]).astype(int)
            start = new[0].tolist()
            guess = dict(path=[start,tiller] if start!=tiller else [start], last_tracked=0,
                         reason="manual connection toward the tiller", kind="estimated", width_ratio=.5)
            self.replace(new, sorted(anchors), corrections=corrections, manual=manual, origin=(seed,guess))
        else:
            endpoint = endpoint_observation(stops[-1] if stops else None, new, self.volume.shape, voxel_um)
            self.replace(new, sorted(anchors), endpoint=endpoint)
        side = "toward the tiller" if inward else "toward the tip"
        self.message(f"Path updated {side}. Review the cyan connection before accepting.")

    def open_unrolled(self, root=None):
        if root is None and self.proposal is None:
            raise ValueError("Propose a path before unrolling it.")
        if self.unrolled is not None and self.unrolled.root is not root:
            self.unrolled.close()
            self.unrolled.deleteLater()
            self.unrolled = None
        creating = self.unrolled is None
        if creating:
            self.unrolled = Unrolled(self, root)
        elif root is None and self.unrolled.raw is not self.proposal:
            self.unrolled.refresh()
        self.unrolled.show()
        if creating and root is not None and hasattr(self.viewer, "window"):
            self.unrolled.resize(self.viewer.window._qt_window.size())
        self.unrolled.raise_()

    def verified_display_indices(self,line):
        return self.display_anchor_indices(line,(r["index"] for r in self.center_corrections))

    def display_anchor_indices(self,line,indices):
        return [_display_anchor(self.proposal,line,i) for i in indices]

    def local_unrolled_preview(self, base, line, raw_count, anchors, sections, *, previous_info):
        weights = unrolled_weights(base, sections)
        fitted, info = fit_preview(line, *(f.value() for f in self.fit_fields),
                                   anchors=anchors, shape=self.volume.shape, at_input=True)
        active = weights > 0
        shown = np.array(base, dtype=float)
        shown[active] = line[active] + weights[active,None]*(fitted[active]-line[active])
        review = sorted({i for i in (previous_info or {}).get("review_indices", []) if not active[i]}
                        | {i for i in info["review_indices"] if active[i]})
        info.update(local_edit=True, review_indices=review,
                    relaxed=info["relaxed"] or bool((previous_info or {}).get("relaxed")))
        return dict(line=shown.tolist(), raw_count=raw_count, review=review, fit_info=info)

    def apply_unrolled_center(self, j, target):
        raw = self.proposal
        line = np.asarray(self.preview.data,dtype=float)
        if not np.all(np.isfinite(target)) or np.any(target<0) or np.any(target>np.asarray(self.volume.shape)-1):
            raise ValueError("Center is outside the TIFF; choose a point within the root.")
        if j == 0 and np.linalg.norm(target-line[0])>.01:
            raise ValueError("The root starting point is fixed.")
        fixed = sorted({0,*self.anchors,len(raw)-1})
        display = [_display_anchor(raw,line,i) for i in fixed]
        if j in display:
            i = fixed[display.index(j)]
        else:
            b = next(k for k in range(1,len(display)) if display[k-1]<j<display[k])
            lo,hi = fixed[b-1:b+1]
            if hi-lo<=1:
                raise ValueError("Anchors are too close; correct another section.")
            sr,sl = _arc(raw),_arc(line)
            a,z = display[b-1:b+1]
            fraction = (sl[j]-sl[a])/(sl[z]-sl[a])
            i = lo+1+int(np.argmin(abs(sr[lo+1:hi]-sr[lo]-fraction*(sr[hi]-sr[lo]))))
        new = shift_between_anchors(raw,i,target,fixed,self.volume.shape)
        shown = shift_between_anchors(line,j,target,display,self.volume.shape)
        before = next((r["before"] for r in self.center_corrections if r["index"]==i),line[j].tolist())
        record = dict(before=before,after=target.tolist(),index=i,source="deroule")
        records = [r for r in self.center_corrections if r["index"]!=i]+[record]
        manual = self.local_unrolled_preview(line, shown, len(raw), sorted({j,*display}), [j],
                                             previous_info=self.fit_info)
        self.replace(new,sorted({i,*self.anchors}),corrections=records,manual=manual)
        self.set_focus(target)
        self.journal(f"Center checked in unrolled view: section {j+1}, ZYX {target.round(2).tolist()}.")
        return i

    def begin_center_drag(self, display_index):
        if self.slice_edit is not None:
            self.arm()
        self.center_flow.stop_growth()
        if self.proposal is None:
            return False
        line = np.array(self.preview.data, dtype=float)
        raw = self.proposal
        fixed = max([0, *self.anchors])
        # Anchors are included exactly in fit_preview's resampled spline.
        # At a self-intersection resolve coincident anchors by distance along the path.
        sr, sl = _arc(raw), _arc(line)
        boundary = _display_anchor(raw, line, fixed)
        if display_index <= boundary or fixed == len(raw)-1:
            self.message("Segment already confirmed; choose a center after the last anchor.")
            return False
        fraction = (sl[display_index]-sl[boundary])/max(sl[-1]-sl[boundary], 1e-9)
        if display_index == len(line)-1:
            index = len(raw)-1
        elif fixed+1 == len(raw)-1:
            self.message("The endpoint is the only remaining raw center to correct.")
            return False
        else:
            index = fixed+1+int(np.argmin(abs(sr[fixed+1:-1]-(sr[fixed]+fraction*(sr[-1]-sr[fixed])))))
        self.drag_edit = (raw, line, index, display_index, fixed, boundary)
        self.drag_target = None
        return True

    def pick_draft_center(self, j):
        if self.proposal is None:
            return
        if self.cut_mode:
            self.run_action(self.cut_draft, j)
            return
        self.center_flow.stop_growth()
        self.arm()
        raw, line = self.proposal, np.asarray(self.preview.data)
        i = self.draft_raw_index(j)
        origin = 0 if self.interior_click is None else int(np.linalg.norm(raw-self.interior_click,axis=1).argmin())
        self.viewer.dims.ndisplay = 2
        self.follow_growth(line[j])
        if i == origin:
            self.hide_growth_marker()
            self.message("The starting point is fixed; choose a center on either side.")
            return
        self.slice_edit = raw,j,i<origin,_display_anchor(raw,line,origin)
        self.marker.recenter_click = lambda point: self.run_action(self.recenter_draft,point)
        self.refresh_tracking_status()
        self.message("Tracking paused. Click the branch in XY to recenter; click beyond its endpoint to connect and continue.")

    def toggle_cut(self):
        if self.cut_mode:
            self.arm()
            self.message("Cut cancelled.")
            return
        if self.proposal is None:
            raise ValueError("Propose a path before cutting it.")
        self.center_flow.stop_growth()
        self.arm()
        self.viewer.dims.ndisplay = 2
        self.cut_mode = True
        self.cut_button.setText("Cancel cut")
        self.marker.recenter_click = lambda point: self.run_action(self.cut_at_xy, point)
        self.message("Click the draft path in the XY slice or 3D view.")

    def cut_at_xy(self, point):
        dims = self.viewer.dims
        if (dims.ndisplay != 2 or tuple(dims.displayed) != (1,2)
                or round(point[0]) != dims.current_step[0]):
            raise ValueError("Click a point on the path in the displayed XY slice.")
        line = np.asarray(self.preview.data)
        indices = np.flatnonzero(np.rint(line[:,0]) == dims.current_step[0])
        distances = np.linalg.norm(line[indices,1:]-point[1:], axis=1)
        if not len(indices) or distances.min() > 3:
            raise ValueError("There is no path point at this location in the XY slice.")
        self.cut_draft(int(indices[distances.argmin()]))

    def cut_draft(self, j):
        raw, line = self.proposal, np.asarray(self.preview.data)
        i = self.draft_raw_index(j)
        start = 0 if self.interior_click is None else int(np.linalg.norm(raw-self.interior_click,axis=1).argmin())
        if i == start:
            raise ValueError("The starting point is fixed; choose a point on the branch to cut.")
        inward = i < start
        lo, hi = (i,len(raw)-1) if inward else (0,i)
        if hi-lo+1 == len(raw):
            raise ValueError("This point is already at the end of the path.")
        first, last = (_display_anchor(raw,line,i),len(line)-1) if inward else (0,_display_anchor(raw,line,i))
        anchors = sorted({i-lo, *(a-lo for a in self.anchors if lo<=a<=hi)})
        corrections = [dict(r,index=r["index"]-lo) for r in self.center_corrections if lo<=r["index"]<=hi]
        manual = None
        if self.fit_info is not None:
            review = [k-first for k in self.fit_info["review_indices"] if first<=k<=last]
            info = dict(self.fit_info, review_indices=review,
                        rejected=[k-first for k in self.fit_info["rejected"] if first<=k<=last])
            manual = dict(line=line[first:last+1].tolist(), raw_count=hi-lo+1, review=review, fit_info=info)
        origin = (np.rint(raw[i]).astype(int), self.directional_guess(raw[i])) if inward else None
        self.replace(raw[lo:hi+1].copy(), anchors, corrections=corrections,
                     manual=manual, origin=origin, keep_manual=False)
        self.corrected_inward = inward
        self.set_focus(line[first if inward else last])
        self.message("Path cut. To resume here, Shift-click the new endpoint in 3D, then click in XY. "
                     "“Undo edit” restores the previous path.")

    def slice_edit_hit(self, z):
        _,j,inward,origin = self.slice_edit
        line = np.asarray(self.preview.data)
        indices = np.flatnonzero(np.rint(line[:,0]) == z)
        indices = indices[indices < origin] if inward else indices[indices > origin]
        return int(indices[np.argmin(abs(indices-j))]) if len(indices) else None

    def draft_raw_index(self,j):
        raw, line = self.proposal, np.asarray(self.preview.data)
        # Map within confirmed anchors, not by nearest XYZ on a returning branch.
        fixed = sorted({0,*self.anchors,len(raw)-1})
        display = [_display_anchor(raw,line,i) for i in fixed]
        if j in display:
            i = fixed[display.index(j)]
        else:
            k = next(k for k in range(1,len(display)) if display[k-1] < j < display[k])
            lo,hi = fixed[k-1:k+1]
            fraction = _arc(line[display[k-1]:j+1])[-1]/max(_arc(line[display[k-1]:display[k]+1])[-1],1e-9)
            arc = _arc(raw[lo:hi+1])
            i = lo+int(np.argmin(abs(arc-fraction*arc[-1])))
        return i

    def recenter_draft(self, target):
        raw,_,inward,origin_index = self.slice_edit
        target = np.rint(target).astype(int)
        if raw is not self.proposal:
            self.arm()
            raise ValueError("The draft has changed; select a pink center again.")
        if (self.viewer.dims.ndisplay != 2 or tuple(self.viewer.dims.displayed) != (1,2)
                or target[0] != self.viewer.dims.current_step[0] or np.any(target < 0)
                or np.any(target >= self.volume.shape)):
            raise ValueError("Click inside the TIFF in the XY view.")
        j = self.slice_edit_hit(target[0])
        if j is None:
            line = np.asarray(self.preview.data)
            branch = line[:origin_index+1] if inward else line[origin_index:]
            oriented = branch[::-1] if inward else branch
            tip = oriented[-1,0]
            behind = oriented[:-1,0]
            different = behind[np.abs(behind-tip) >= .5]
            if not len(different):
                raise ValueError("Branch Z direction is undetermined; select another pink center.")
            direction = np.sign(tip-different[-1])
            if direction * (target[0]-tip) <= 0 or (
                    direction > 0 and target[0] <= np.max(branch[:,0])) or (
                    direction < 0 and target[0] >= np.min(branch[:,0])):
                raise ValueError("This slice is not beyond the selected branch endpoint.")
            self.center_flow.refresh_shared_model()
            self.revise(False, target=target, inward_override=inward, bridge_only=True)
            self.corrected_inward = inward
            self.center_flow.resume_corrected(inward)
            return
        i = self.draft_raw_index(j)
        if np.array_equal(raw[i],self.interior_click if self.interior_click is not None else raw[0]):
            raise ValueError("The starting point is fixed; choose a center on either side.")
        display = self.preview.data[j]
        path = raw[::-1] if inward else raw
        end = len(raw)-1-i if inward else i
        oriented = [len(raw)-1-a if inward else a for a in self.anchors]
        fixed = max([0,*[a for a in oriented if a < end]])
        path = _local_shift(path[:end+1],end,target,fixed,self.volume.shape)
        new = path[::-1].copy() if inward else path
        anchors = sorted({(a-i if inward else a) for a in [*self.anchors,i]
                          if (a>=i if inward else a<=i)})
        records = [dict(r,index=r["index"]-i if inward else r["index"]) for r in self.center_corrections
                   if (r["index"]>i if inward else r["index"]<i)]
        records.append(dict(index=0 if inward else i,before=display.tolist(),after=target.tolist()))
        origin = None
        if inward:
            tiller = self.tillers[self.tiller.currentIndex()]
            start = target.tolist()
            origin = target,dict(path=[start,tiller] if start!=tiller else [start],last_tracked=0,
                                 reason="XY recentering toward the tiller",kind="estimated",width_ratio=.5)
        self.replace(new,anchors,corrections=records,origin=origin)
        self.corrected_inward = inward
        self.center_flow.resume_corrected(inward)

    def move_center_drag(self, target, pixels):
        if self.drag_edit is None:
            return
        raw, line, _, j, _, boundary = self.drag_edit
        if self.proposal is not raw:
            return
        # Stop at the volume face *along* the displacement (axis clipping changes depth).
        start = line[j]
        delta = target-start
        moving = abs(delta) > 1e-9
        bounds = np.where(delta > 0, np.asarray(self.volume.shape)-1, 0)
        scale = min([1., *((bounds-start)[moving]/delta[moving])])
        self.drag_target = start + max(0., scale)*delta if pixels >= 2 and scale > 0 else None
        self.companion.proposed_layer.data = (line if self.drag_target is None else
                _local_shift(line, j, self.drag_target, boundary, self.volume.shape))

    def end_center_drag(self, commit):
        if self.drag_edit is None:
            return
        raw, line, i, j, fixed, _ = self.drag_edit
        self.drag_edit = None
        if self.proposal is not raw:
            return
        if not commit or self.drag_target is None:
            self.companion.proposed_layer.data = line
            return
        after = self.drag_target
        path = _local_shift(raw, i, after, fixed, self.volume.shape)
        record = dict(before=raw[i].tolist(), after=path[i].tolist(), index=i)
        review = (self.manual_preview or {}).get("review", (self.fit_info or {}).get("review_indices", []))
        manual = dict(line=self.companion.proposed_layer.data.tolist(), raw_count=len(raw),
                      review=[k for k in review if k != j])
        self.replace(path, sorted({*self.anchors, i}), corrections=[*self.center_corrections, record],
                     manual=manual)
        self.message("Center corrected. Review the rest of the path before continuing.")

    def trim_to_anchor(self):
        self.center_flow.stop_growth()
        if self.proposal is None or not self.anchors:
            return
        i = max(self.anchors)
        if i < len(self.proposal)-1:
            self.replace(self.proposal[:i+1].copy())
            self.message("The anchor is now the endpoint: continue with the network or indicate a point farther ahead.")

    def replace(self, path, anchors=None, *, corrections=None, manual=None, origin=None, keep_manual=True,
                endpoint=None):
        self.previous_origin = self.seed, self.guess, self.center_flow.inward_pending, self.corrected_inward
        if origin is not None:
            self.seed, self.guess = origin
        self.center_flow.inward_pending = False
        self.previous_edit = self.center_corrections, self.manual_preview
        self.previous_endpoint = self.draft_endpoint
        self.previous_anchors = self.anchors
        if keep_manual and manual is None and self.manual_preview is not None:
            fixed = max(self.anchors)
            n = self.manual_preview["raw_count"]
            if np.array_equal(path[:n], self.proposal[:n]):
                manual = self.manual_preview
            elif np.array_equal(path[:fixed+1], self.proposal[:fixed+1]):
                line = np.asarray(self.preview.data)
                j = _display_anchor(self.proposal, line, fixed)
                review = (self.fit_info or {}).get("review_indices",self.manual_preview["review"])
                manual = dict(raw_count=fixed+1, line=line[:j+1].tolist(),
                              review=[k for k in review if k <= j])
                if self.fit_info is not None:
                    manual["fit_info"] = dict(self.fit_info,review_indices=manual["review"],
                                              rejected=[k for k in self.fit_info["rejected"] if k <= fixed])
        if anchors is not None:
            self.anchors = anchors
        self.center_corrections = ([r for r in self.center_corrections if r["index"] in self.anchors]
                                   if corrections is None else corrections)
        self.manual_preview = manual
        if endpoint is not None or not np.array_equal(path[-1], self.proposal[-1]):
            self.draft_endpoint = endpoint
        self.previous, self.proposal = self.proposal, path
        self.arm()
        self.controls()
        self.save_project()

    def undo(self):
        self.center_flow.stop_growth()
        if self.previous is not None:
            self.proposal, self.previous = self.previous, None
            self.anchors = self.previous_anchors
            self.seed, self.guess, self.center_flow.inward_pending, self.corrected_inward = self.previous_origin
            self.center_corrections, self.manual_preview = self.previous_edit
            self.draft_endpoint = self.previous_endpoint
            self.arm()
            self.controls()
            self.save_project()
            self.message("Previous path restored.")

    def refine(self):
        self.center_flow.stop_growth()
        path, n = recenter(self.volume, self.proposal)
        fixed = max(self.anchors, default=0)
        path[:fixed+1] = self.proposal[:fixed+1]
        self.replace(path)
        self.message(f"Recentering: {n}/{len(path)-2} internal contours retained. "
                     "Endpoints and uncertain sections unchanged.")

    def draw_transition(self,action):
        tag = diagnostics.draw_transition(action, [
            ("Napari",getattr(getattr(self.viewer,"window",None),"_qt_viewer",None)),
            ("compagnon 3D",self.companion.canvas if self.companion is not None else None)])
        diagnostics.log.info("%s : racines=%d points proposés=%d coupe Z=%d",
                             tag,len(self.roots),len(self.proposal) if self.proposal is not None else 0,
                             self.viewer.dims.current_step[0])
        return tag

    def discard(self):
        self.center_flow.stop_growth()
        if self.marker is None:
            raise ValueError("Open a volume.")
        tag = self.draw_transition("abandon")
        if self.preview is not None:
            self.preview.visible = False
            self.parked_preview = self.preview
            diagnostics.log.info("%s : couche provisoire Napari masquée.",tag)
        self.proposal = self.preview = self.seed = None
        self.draft_endpoint = None
        self.tiller.setEnabled(True)
        self.arm()
        diagnostics.log.info("%s : couche de clic réarmée, synchronisation des vues",tag)
        self.previous = None
        self.controls()
        self.save_project()
        diagnostics.log.info("%s : vues synchronisées, sauvegarde terminée",tag)
        self.message("Click the root to track.")

    def resize_validated_centers(self, event=None):
        for layer in self.root_layers:
            layer.size = green_center_size(self.viewer)

    def accept(self):
        self.center_flow.stop_growth()
        if self.proposal is None:
            raise ValueError("Propose and review a path before accepting it.")
        if self.fit_info is None:
            raise ValueError("No spline to accept. Correct the path.")
        root = dict(talle=self.tiller.currentIndex()+1, type=self.code.text(),
                    seed=self.seed.tolist(), raw_path=self.proposal.tolist(),tiller_guess=self.guess,
                    path=np.asarray(self.preview.data,dtype=float).tolist(), spline=self.fit_info,
                    anchor_indices=self.anchors, center_corrections=self.center_corrections)
        root["tracking_versions"] = list(self.center_flow.draft_versions)
        root["distal_endpoint"] = self.resolved_draft_endpoint() or endpoint_observation(
            None, self.proposal, self.volume.shape, self.fit_fields[0].value())
        if self.interior_click is not None:
            root["interior_click"] = self.interior_click
        names = self.root_labels(self.roots + [root])
        tag = self.draw_transition("validation")
        diagnostics.log.info("Validation GL : début %s (racine %d, points bruts=%d affichés=%d, "
                             "couches Napari=%d)", names[-1],len(self.roots)+1,len(self.proposal),
                             len(self.preview.data),len(self.viewer.layers))
        self.roots.append(root)
        self.preview.name = f"Validated root {len(self.roots)}"
        self.preview.face_color = "lime"
        self.preview.size = green_center_size(self.viewer)
        self.root_layers.append(self.preview)
        diagnostics.log.info("Validation GL : Napari couche confirmée %s",self.preview.name)
        self.preview = self.proposal = self.seed = None
        self.draft_endpoint = None
        self.tiller.setEnabled(True)
        self.arm()
        self.previous = None
        self.controls()
        self.count_roots()
        self.save_project()
        diagnostics.log.info("%s : vues synchronisées et projet sauvegardé (%s)",tag,names[-1])
        self.message(f"{names[-1]} accepted and saved." if self.project else f"{names[-1]} accepted.")
        self.center_flow.maybe_train()

    def mosaic_dialog(self):
        from .mosaic import export_mosaic
        from .population import plant_protocol
        from .tiff_properties import voxel_size_um
        parent = QFileDialog.getExistingDirectory(self, "Save Fiji mosaics in a new subfolder of…",
                                                  str(self.project or ""))
        if not parent:
            return
        threshold = self.anatomy_threshold
        if threshold is None:
            lo, hi = self.image.contrast_limits
            threshold, ok = QInputDialog.getDouble(self, "Anatomy for export",
                "No locked anatomy threshold. Dark threshold for this export only:",
                getattr(self, "calibration_preview", (lo+hi)/2), -1e30, 1e30, 4)
            if not ok:
                return
        protocols = plant_protocol(self.project)
        tip_first = isinstance(protocols, str) and "HOLLOW STATIC" in {
            part.strip().upper() for part in protocols.split("+")}
        dialog = QProgressDialog("Preparing Fiji mosaics…", "Cancel", 0, 0, self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.show()

        def progress(name):
            dialog.setLabelText(f"Exporting {name}…")
            QApplication.processEvents()
            if dialog.wasCanceled():
                raise ValueError("Export cancelled.")

        try:
            folder = export_mosaic(parent, self.volume, zip(self.root_labels(), self.roots),
                                   voxel_size_um(self.source), threshold, self.anatomy_references,
                                   tip_first=tip_first, progress=progress)
        finally:
            dialog.close()
        self.message(f"Fiji mosaics saved: {folder}")

    def export_dialog(self):
        if not self.roots:
            raise ValueError("Accept at least one root before exporting.")
        parent = QFileDialog.getExistingDirectory(self, "Where to save the roots?", str(self.project or ""))
        if parent:
            self.export(parent)

    def export(self, parent):
        out = Path(mkdtemp(prefix=f"{self.source.stem}_racines_", dir=parent))
        records = []
        used = set()
        for i,(root,name) in enumerate(zip(self.roots, self.root_labels()),1):
            filename = f"{name}.tif"
            if len(filename)>255 or filename.lower() in used:
                filename = f"racine-{i}.tif"
            used.add(filename.lower())
            stack = straighten(self.volume, root["path"], sampled=True)
            tifffile.imwrite(out/filename, stack, photometric="minisblack",
                             metadata={"axes": "ZYX"})
            records.append(dict(root, nom=name, fichier=filename))
        annotations = dict(source=str(self.source), axes="ZYX", centres_talles=self.tillers, racines=records)
        if self.junction_slot is not None:
            annotations.update(junction_slot=self.junction_slot,
                               root_shoot_junction_zyx=self.tillers[self.junction_slot-1])
        (out/"annotations.json").write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
        self.message(f"{len(records)} root(s) exported: {out}")
        return out
