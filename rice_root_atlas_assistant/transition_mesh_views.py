"""Orthogonal review and radial editing of one tiller's predicted boundary."""
import numpy as np
from qtpy.QtCore import QPointF, Qt
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from . import transition_mesh as geometry, transition_mesh_store as store
from .junction_views import JunctionSlice
from .ray_pick import section_masks
from .wizard_layout import maximizable


class MeshSlice(JunctionSlice):
    def marked_pixmap(self, image, size, cursor, point):
        frame = image.convertToFormat(QImage.Format_RGB32)
        if self.owner.labels is not None and self.owner.show_labels.isChecked():
            labels, origin, step = self.owner.labels
            dims = list(self.plane_axes)
            level = int(np.rint((cursor[self.axis]-origin[self.axis])/step))
            if 0 <= level < labels.shape[self.axis]:
                a = np.take(labels, level, axis=self.axis)
                iy, ix = [np.rint((self.start[k]+np.arange(n)-origin[k])/step).astype(int)
                          for k,n in zip(dims,self.plane_shape)]
                within = ((iy >= 0) & (iy < a.shape[0]))[:,None] & ((ix >= 0) & (ix < a.shape[1]))
                region = a[np.ix_(iy.clip(0,a.shape[0]-1),ix.clip(0,a.shape[1]-1))]
                rgba = np.array([[0,0,0,0],[255,224,0,85],[68,220,64,85]],np.uint8)[region*within]
                overlay = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format_RGBA8888)
                paint = QPainter(frame)
                paint.drawImage(0,0,overlay)
                paint.end()
        pixmap = QPixmap.fromImage(frame).scaled(size, Qt.KeepAspectRatio)
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor("#adff50"), 2))
        y, x = self.plane_axes
        scale = np.array([pixmap.width()/image.width(), pixmap.height()/image.height()])
        for segment in geometry.slice_segments(self.owner.vertices,self.owner.faces,self.axis,cursor[self.axis]):
            xy = (segment[:,[x,y]]-self.start[[x,y]]+.5)*scale
            painter.drawLine(QPointF(*xy[0]),QPointF(*xy[1]))
        painter.end()
        return pixmap


class BoundaryDialog(QDialog):
    def __init__(self, editor, number, vertices, faces, anchor, *, saved=False, parent=None):
        super().__init__(parent)
        maximizable(self)
        self.setWindowTitle(f"Edit generated boundary · Tiller {number}")
        self.resize(1140, 550)
        self.editor, self.number = editor, number
        self.t0 = np.asarray(editor.tillers[editor.junction_slot-1])
        self.vertices, self.faces, self.anchor = vertices.copy(), faces, anchor
        self.cursor = np.clip(np.rint(np.median(vertices,axis=0)).astype(int),0,np.array(editor.volume.shape)-1)
        self.history = []
        self.labels = store.load_labels(editor,number) if saved else None
        self.validated_vertices = vertices.copy() if saved else None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Click where the green boundary should pass. Save writes this tiller's mesh annotation and leaf/non-leaf tissue map together."))
        row = QHBoxLayout()
        layout.addLayout(row,1)
        self.planes = []
        masks = section_masks(editor.stakes,editor.volume.shape[0])
        for axis, name in enumerate(("XY","XZ","YZ")):
            plane = MeshSlice(editor.volume,axis,name,editor.image.contrast_limits,masks,editor.background_noise)
            plane.owner = self
            plane.slider.valueChanged.connect(lambda value, a=axis: self.browse(a,value))
            plane.picked.connect(self.correct)
            row.addWidget(plane,1)
            self.planes.append(plane)
        self.status = QLabel("Green: mesh intersection. Wheel: zoom. Ctrl+wheel: browse slices.")
        layout.addWidget(self.status)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.undo = QPushButton("Undo last correction")
        self.show_labels = QCheckBox("Validated tissue · yellow: junction / green: leaf")
        self.show_labels.setChecked(True)
        self.validate = QPushButton("Save annotation and tissue map")
        close = QPushButton("Back / discard unsaved edits")
        close.setToolTip("Close without saving any unvalidated edits.")
        for widget in (self.undo,self.show_labels,self.validate,close):
            bar.addWidget(widget)
        self.undo.clicked.connect(self.undo_edit)
        self.validate.clicked.connect(self.commit)
        self.show_labels.clicked.connect(self.render)
        close.clicked.connect(self.reject)
        self.render()

    def render(self):
        for p in self.planes:
            p.render(self.cursor,self.cursor)
            p.label.setText(f"{p.name} · {'ZYX'[p.axis]}={self.cursor[p.axis]}")
        self.undo.setEnabled(bool(self.history))
        self.show_labels.setEnabled(self.labels is not None)

    def browse(self, axis, value):
        self.cursor[axis] = value
        self.render()

    def correct(self, point):
        try:
            changed = geometry.edit_vertex_patch(self.vertices,self.faces,self.t0,point)
            if ((changed < 0) | (changed > np.asarray(self.editor.volume.shape)-1)).any():
                raise ValueError("This correction would leave the acquisition.")
        except ValueError as exc:
            self.status.setText(f"No correction: {exc}")
            return
        self.history.append(self.vertices)
        self.vertices = changed
        self.cursor[:] = point
        self.labels = None
        self.status.setText("Draft correction · Save to recompute the tissue labels, or Undo.")
        self.render()

    def undo_edit(self):
        if self.history:
            self.vertices = self.history.pop()
            self.status.setText("Last correction undone. Save to recalculate tissue labels.")
            self.render()

    def commit(self):
        try:
            result = store.save_mesh(self.editor,self.number,self.vertices,self.faces,self.anchor)
            self.validated_vertices = self.vertices.copy()
            self.labels = store.load_labels(self.editor,self.number)
        except (ValueError,OSError) as exc:
            self.status.setText(f"Validation error: {exc}")
            return
        self.history.clear()
        self.status.setText(str(result))
        self.render()
