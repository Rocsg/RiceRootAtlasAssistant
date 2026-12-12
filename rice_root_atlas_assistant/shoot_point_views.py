"""Manual per-tiller transition points; only the dialog's Save writes a project."""
from qtpy.QtCore import QSignalBlocker, Qt
from qtpy.QtGui import QColor, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget,
                            QPushButton, QVBoxLayout)
import numpy as np

from .junction_views import JunctionSlice
from .ray_pick import section_masks
from .shoot_points import FIELD
from . import tiller_capture, tiller_surface
from . import transition_mesh, transition_mesh_store
from .transition_mesh_views import BoundaryDialog
from .stake_ellipse_editor import SLICE_NAVIGATION
from .wizard_layout import maximizable


class TransitionSlice(JunctionSlice):
    def marked_pixmap(self, image, size, cursor, point):
        pixmap = QPixmap.fromImage(image).scaled(size, Qt.KeepAspectRatio)
        painter = QPainter(pixmap)
        preview = self.previews.get(self.active)
        if preview is not None:
            locations, step = preview
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(125, 255, 75, 145))
            sy, sx = pixmap.height()/image.height(), pixmap.width()/image.width()
            for _, y, x in locations[abs(locations[:,0]-cursor[0]) <= step/2]:
                painter.drawRect(round((x-self.start[2]+.5-step/2)*sx),
                                 round((y-self.start[1]+.5-step/2)*sy),
                                 max(1, round(step*sx)), max(1, round(step*sy)))
        for number, points in self.groups.items():
            color = QColor("#00ebff" if number == self.active else "#ffb94b")
            for z, y, x in points:
                if z != cursor[0]:
                    continue
                cx = int((x-self.start[2]+.5)*pixmap.width()/image.width())
                cy = int((y-self.start[1]+.5)*pixmap.height()/image.height())
                for pen, width in ((Qt.black, 4), (color, 2)):
                    painter.setPen(QPen(pen, width))
                    painter.drawEllipse(cx-4, cy-4, 8, 8)
                painter.drawText(cx+6, cy-4, str(number))
        painter.end()
        return pixmap


class ShootPointDialog(QDialog):
    def __init__(self, editor, initial_cursor, parent=None, *, generated=False):
        super().__init__(parent)
        maximizable(self)
        self.editor = editor
        self.initial_cursor = tuple(map(int, np.rint(initial_cursor)))
        self.generated = generated
        self.setWindowTitle("Generate and edit transition points" if generated else "Manual annotation of transition points")
        self.resize(820, 570)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select a tiller. Open its saved boundary or click near its transition to generate one."
                                if generated else "Select a tiller, then click its transition on one or more XY slices."))
        layout.addWidget(QLabel(SLICE_NAVIGATION))
        row = QHBoxLayout()
        layout.addLayout(row)
        self.group = QComboBox()
        self.group.setAccessibleName("Active transition tiller")
        self.group.setToolTip("These groups label transition points only; they do not change root landmarks.")
        row.addWidget(self.group)
        self.new = QPushButton("New tiller")
        row.addWidget(self.new)
        if generated:
            self.open_saved = QPushButton("Open saved boundary")
            row.addWidget(self.open_saved)
            self.open_saved.clicked.connect(lambda: self.edit_generated(None))
        row.addStretch()
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        volume = editor.volume
        self.plane = TransitionSlice(volume, 0, "XY", editor.image.contrast_limits,
                                     section_masks(editor.stakes, volume.shape[0]), editor.background_noise,
                                     bounds=(np.zeros(3, dtype=int), np.asarray(volume.shape)))
        body.addWidget(self.plane, 3)
        side = QVBoxLayout()
        body.addLayout(side, 1)
        side.addWidget(QLabel("Tiller points (X, Y, Z)"))
        self.points = QListWidget()
        side.addWidget(self.points)
        self.remove = QPushButton("Remove selected point")
        self.undo = QPushButton("Undo last point edit")
        side.addWidget(self.remove)
        side.addWidget(self.undo)
        self.status = QLabel()
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.reload = QPushButton("Reload saved points")
        self.reload.setToolTip("Discard all edits since the last save.")
        self.save = QPushButton("Save transition points")
        self.cancel = QPushButton("Cancel")
        for button in (self.reload, self.save, self.cancel):
            actions.addWidget(button)
        if generated:
            for i in range(side.count()):
                side.itemAt(i).widget().hide()
            body.setStretch(1,0)
            for button in (self.reload,self.save):
                button.hide()
            self.cancel.setText("Back")
        self.group.currentIndexChanged.connect(self.change_group)
        self.new.clicked.connect(self.new_group)
        self.plane.slider.valueChanged.connect(self.browse)
        self.plane.picked.connect(self.edit_generated if generated else self.add_point)
        self.points.currentRowChanged.connect(self.go_to_point)
        self.remove.clicked.connect(self.remove_point)
        self.undo.clicked.connect(self.undo_point)
        self.reload.clicked.connect(self.load_groups)
        self.save.clicked.connect(self.save_groups)
        self.cancel.clicked.connect(self.reject)
        self.load_groups()

    def load_groups(self):
        self.groups = {g["tiller_id"]: [tuple(p) for p in g["points_zyx"]]
                       for g in self.editor.loaded_state.get(FIELD, [])}
        self.saved_mesh_ids = set(transition_mesh_store.saved_ids(self.editor))
        for n in sorted(self.saved_mesh_ids):
            self.groups.setdefault(n, [])
        if not self.groups:
            self.groups[1] = []
        self.history = []
        self.plane.previews = {}
        self.plane.groups = self.groups
        self.cursor = self.initial_cursor
        self.plane.zoom_level = 0.
        self.plane.pan_offset[:] = 0
        with QSignalBlocker(self.group):
            self.group.clear()
            for number in self.groups:
                self.group.addItem(f"Tiller {number}", number)
        self.change_group()
        if not self.generated:
            self.status.setText("Only Save writes these points. The single shoot Z and masks are unchanged.")

    def new_group(self):
        number = max(self.groups)+1
        self.groups[number] = []
        self.group.addItem(f"Tiller {number}", number)
        self.group.setCurrentIndex(self.group.count()-1)

    def change_group(self):
        self.plane.active = self.group.currentData()
        if self.generated:
            saved = self.plane.active in self.saved_mesh_ids
            self.open_saved.setVisible(saved)
            self.status.setText("Open the saved mesh to continue editing." if saved else
                                "Click near this tiller's transition in XY to generate its editable mesh."
                                if tiller_surface.checkpoint().is_file() else
                                "Use 'Legacy: train from transition points' in Shared models before generating a mesh.")
        self.refresh_points(0)

    def refresh_points(self, row):
        points = self.groups[self.plane.active]
        with QSignalBlocker(self.points):
            self.points.clear()
            for z, y, x in points:
                self.points.addItem(f"{x}, {y}, {z}")
            self.points.setCurrentRow(min(row, len(points)-1))
        self.go_to_point(self.points.currentRow())
        self.undo.setEnabled(bool(self.history))

    def go_to_point(self, row):
        self.remove.setEnabled(row >= 0)
        if row >= 0:
            self.cursor = self.groups[self.plane.active][row]
            self.plane.pan_offset[:] = 0
        self.browse(self.cursor[0])

    def browse(self, z):
        self.cursor = (z, *self.cursor[1:])
        self.plane.render(self.cursor, self.cursor)
        self.plane.label.setText(f"XY · native Z={z} · cyan: selected tiller · amber: others")

    def generate_mesh(self, number, point):
        slot = self.editor.junction_slot
        diagnostic = ""
        def capture(image, coords, scores):
            nonlocal diagnostic
            try:
                folder = tiller_capture.export_patch(
                    image, coords, scores, points=self.groups[number], voxel=self.editor.fit_fields[0].value(),
                    pitch=tiller_surface.PITCH, source=self.editor.source, tiller=number, anchor=point,
                    t0=self.editor.tillers[slot-1], checkpoint=tiller_surface.checkpoint())
                diagnostic = f" Diagnostic: {folder}"
            except OSError as exc:
                diagnostic = f" Diagnostic export failed: {exc}"
        try:
            preview = tiller_surface.surface(self.editor.volume, point, self.editor.fit_fields[0].value(),
                                             self.editor.stakes, self.editor.background_noise,
                                             t0=self.editor.tillers[slot-1], return_grid=True, capture=capture)
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText(f"Cannot generate a boundary: {exc}.{diagnostic}")
            return
        vertices, faces = transition_mesh.make_mesh(preview[0],preview[2],self.editor.tillers[slot-1])
        self.status.setText(f"Generated draft.{diagnostic}")
        return vertices, faces, point

    def add_point(self, point):
        number = self.plane.active
        points = self.groups[number]
        if point in points:
            self.status.setText("This voxel is already marked for the selected tiller.")
            return
        self.history.append(("add", number, len(points), point))
        points.append(point)
        # Preserve the zoomed/panned viewport while placing several clicks.
        z, y, x = point
        with QSignalBlocker(self.points):
            self.points.addItem(f"{x}, {y}, {z}")
            self.points.setCurrentRow(len(points)-1)
        self.remove.setEnabled(True)
        self.undo.setEnabled(True)
        self.status.setText(f"Unsaved · Tiller {number}: X={x}, Y={y}, Z={z}")
        self.plane.display_raw()

    def edit_generated(self, point):
        number = self.plane.active
        if not self.editor.junction_slot:
            self.status.setText("Confirm the junction as T0 before editing a boundary.")
            return
        try:
            saved = transition_mesh_store.load_mesh(self.editor,number)
            if saved is not None:
                vertices, faces, anchor = saved
            else:
                if point is None:
                    self.status.setText("No saved boundary. Click near the transition to generate one.")
                    return
                mesh = self.generate_mesh(number, point)
                if mesh is None:
                    return
                vertices, faces, anchor = mesh
            dialog = BoundaryDialog(self.editor,number,vertices,faces,anchor,saved=saved is not None,parent=self)
            try:
                dialog.exec_()
                if dialog.validated_vertices is not None:
                    self.saved_mesh_ids.add(number)
                    self.plane.previews[number] = (dialog.validated_vertices,
                                                    tiller_surface.PITCH/self.editor.fit_fields[0].value())
                    self.plane.display_raw()
                    self.open_saved.show()
                    self.status.setText("Saved annotation and tissue map available. Open saved boundary to review.")
                else:
                    self.status.setText("Draft discarded. Click near the transition to generate a new mesh.")
            finally:
                dialog.deleteLater()
        except (ValueError,OSError) as exc:
            self.status.setText(f"Cannot edit the generated boundary: {exc}")

    def remove_point(self):
        row, number = self.points.currentRow(), self.plane.active
        if row >= 0:
            self.history.append(("remove", number, row, self.groups[number].pop(row)))
            self.refresh_points(row)
            self.status.setText("Point removed from draft. Save to keep the change.")

    def undo_point(self):
        action, number, row, point = self.history.pop()
        if action == "add":
            self.groups[number].pop(row)
        else:
            self.groups[number].insert(row, point)
        with QSignalBlocker(self.group):
            self.group.setCurrentIndex(self.group.findData(number))
        self.plane.active = number
        self.refresh_points(row)
        self.status.setText("Last point edit undone.")

    def save_groups(self):
        groups = [dict(tiller_id=n, points_zyx=[list(p) for p in points])
                  for n, points in self.groups.items() if points]
        try:
            self.editor.save_wizard_state(**{FIELD: groups})
        except (ValueError, OSError) as exc:
            self.status.setText(f"Not saved: {exc}")
            return
        self.accept()
