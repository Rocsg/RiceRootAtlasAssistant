"""Manual examples of junction and tiller tissue, independent of the radial model."""
import numpy as np
from qtpy.QtCore import QEvent, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton,
                            QSpinBox, QVBoxLayout, QWidget)

from . import shoot_brush as brush, brush_map, brush_segmentation
from .junction_views import JunctionSlice
from .ray_pick import section_masks
from .wizard_layout import maximizable


class BrushSlice(JunctionSlice):
    def marked_pixmap(self, image, size, cursor, point):
        dims = list(self.plane_axes)
        args = self.axis, cursor[self.axis], self.start[dims], self.plane_shape
        if self.owner.joint:
            state = self.owner.editor.loaded_state
            edits = brush.plane_labels(self.owner.stamps, *args, edits=True)
            labels = brush.merge_labels(brush.plane_labels(state.get(brush.JOINT_FIELD, []), *args),
                                        brush.plane_labels(state.get(brush.FIELD, []), *args), edits)
            if self.owner.reviewed is not None:
                reviewed = brush_map.plane(self.owner.reviewed, self.axis, cursor[self.axis], self.start, self.plane_shape)
                np.copyto(labels, reviewed, where=(labels == 0) & (edits < 0), casting="unsafe")
        else:
            labels = brush.plane_labels(self.owner.stamps, *args)
        rgba = self.owner.brush_colors[labels]
        if self.owner.grid is not None and (not self.owner.joint or self.owner.show_prediction.isChecked()):
            base = brush_map.plane(self.owner.grid,self.axis,cursor[self.axis],self.start,self.plane_shape)
            if self.owner.joint:
                base[base == 4] = 5
            inferred = (base>0)&(labels==0)
            rgba[inferred] = self.owner.brush_colors[base[inferred]]
            rgba[inferred,3] = 62
            if not self.owner.joint:
                rgba[base==0] = 0
        frame = image.convertToFormat(QImage.Format_RGB32)
        overlay = QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],QImage.Format_RGBA8888)
        painter = QPainter(frame)
        painter.drawImage(0,0,overlay)
        painter.end()
        pix = QPixmap.fromImage(frame).scaled(size,Qt.KeepAspectRatio)
        hover = self.owner.hover
        if hover is not None and (hover[0] == self.axis or (self.owner.ball and self.owner.clicked_preview)):
            center = np.array(hover[1])
            r = self.owner.radius.value()
            delta = center[self.axis]-cursor[self.axis]
            if abs(delta) <= r:
                ry = np.sqrt(r*r-delta*delta)+.5
                y,x = center[dims]-self.start[dims]+.5
                sy,sx = pix.height()/frame.height(),pix.width()/frame.width()
                painter = QPainter(pix)
                label = self.owner.classes.currentData()
                color = QColor(*map(int, self.owner.brush_colors[label, :3])) if label else QColor("white")
                painter.setPen(QPen(color, 2))
                painter.drawEllipse(QRectF((x-ry)*sx,(y-ry)*sy,2*ry*sx,2*ry*sy))
                painter.end()
        return pix

    def eventFilter(self, watched, event):
        if watched is self.image and self.owner.joint:
            if (event.type() == QEvent.MouseButtonPress and event.button() in (Qt.LeftButton, Qt.RightButton)
                    and not self.image.space_held and not event.modifiers() & Qt.ShiftModifier):
                point = self.native_point(event.pos())
                if point is not None:
                    self.wheel_position = None
                    self.owner.start_stroke(self, point, event.button() == Qt.RightButton)
                return True
            if self.owner.stroke_plane is self:
                if event.type() == QEvent.MouseMove:
                    point = self.native_point(event.pos())
                    if point is not None:
                        self.owner.extend_stroke(point)
                    return True
                if event.type() in (QEvent.MouseButtonRelease, QEvent.UngrabMouse, QEvent.Hide):
                    if event.type() == QEvent.MouseButtonRelease:
                        point = self.native_point(event.pos())
                        if point is not None:
                            self.owner.extend_stroke(point)
                    self.owner.stroke_plane = None
                elif event.type() == QEvent.Wheel:
                    return True
        if watched is self.image and event.type()==QEvent.Wheel:
            self.wheel_position = event.pos()
        if watched is self.image and event.type()==QEvent.MouseButtonPress:
            self.wheel_position = None
            if event.button()==Qt.RightButton:
                point = self.native_point(event.pos())
                if point is not None:
                    self.owner.at(self,point,True,erase=True)
                return True
        if watched is self.image and event.type()==QEvent.MouseMove and not event.buttons():
            if event.modifiers() & Qt.ControlModifier:
                return False
            if self.wheel_position is not None:
                if (event.pos()-self.wheel_position).manhattanLength()<QApplication.startDragDistance():
                    return False
                self.wheel_position = None
            point = self.native_point(event.pos())
            if point is not None:
                self.owner.at(self,point,False)
            else:
                self.owner.clear_hover()
        elif watched is self.image and event.type()==QEvent.Leave:
            self.wheel_position = None
            self.owner.clear_hover()
        return super().eventFilter(watched,event)


class BrushControls:
    joint = False
    brush_colors = np.array([[0,0,0,0],[255,224,0,110],[68,220,64,110]],np.uint8)

    def setup(self, editor, correction=False):
        self.editor = editor
        self.correction = correction
        self.grid = None
        self.stamps = list(editor.loaded_state.get(brush.SEGMENTATION if self.joint else brush.FIELD, []))
        self.baseline = len(self.stamps)
        self.hover = None
        self.clicked_preview = False
        slot = editor.junction_slot
        self.cursor = np.clip(np.rint(editor.tillers[slot-1]).astype(int) if slot else
                              np.array(editor.volume.shape)//2,0,np.array(editor.volume.shape)-1)
        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.classes = QComboBox()
        names = (["Root (magenta)", "Junction (yellow)", "Grain (green)", "Background (blue)",
              "Tillers and leaves (orange)"]
                 if self.joint else ["Junction (yellow)", "Tiller (green)"])
        for label, name in enumerate(names, 1):
            swatch = QPixmap(14, 14)
            swatch.fill(QColor(*map(int, self.brush_colors[label, :3])))
            self.classes.addItem(QIcon(swatch), name, label)
        self.classes.addItem("Eraser", 0)
        self.mode = QComboBox()
        self.mode.addItems(["Disk (active slice only)","Ball (3D)"])
        self.mode.setCurrentIndex(1)
        self.radius = QSpinBox()
        self.radius.setRange(1,256)
        self.radius.setValue(20)
        self.radius.setSuffix(" vox")
        for w in (self.classes,self.mode,QLabel("Radius:"),self.radius):
            tools.addWidget(w)
        if self.joint:
            self.show_prediction = QCheckBox("Show prediction")
            self.show_prediction.setEnabled(False)
            tools.addWidget(self.show_prediction)
        tools.addStretch()
        row = QHBoxLayout()
        layout.addLayout(row,1)
        self.planes = []
        masks = section_masks(editor.stakes,editor.volume.shape[0])
        for axis,name in enumerate(("XY","XZ","YZ")):
            p = BrushSlice(editor.volume,axis,name,editor.image.contrast_limits,masks,editor.background_noise)
            p.owner, p.wheel_position = self, None
            p.image.setMouseTracking(True)
            p.picked.connect(lambda point, plane=p: self.at(plane,point,True))
            p.slider.valueChanged.connect(lambda value, a=axis:self.browse(a,value))
            row.addWidget(p,1)
            self.planes.append(p)
        layout.addWidget(QLabel("Wheel: zoom · Ctrl+wheel: browse this slice only · Left: paint · Right: erase"))
        self.status = QLabel("Hover previews this slice only. Click to stamp; a ball click also aligns the other slices.")
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.undo = QPushButton("Undo last stamp")
        if self.joint:
            self.undo.setText("Undo stroke (Ctrl+Z)")
            self.undo.setShortcut("Ctrl+Z")
            self.status.setText("Paint examples or correct a prediction. Unpainted voxels are not background.")
        elif correction:
            self.generate = QPushButton("Generate full map")
            actions.addWidget(self.generate)
            self.generate.clicked.connect(self.generate_map)
        actions.addWidget(self.undo)
        self.undo.clicked.connect(self.revert)
        if not self.joint:
            self.save = QPushButton("Save corrected map and examples" if correction else "Save brush annotations")
            cancel = QPushButton("Cancel")
            actions.addWidget(self.save)
            actions.addWidget(cancel)
            self.save.clicked.connect(self.commit)
            cancel.clicked.connect(self.reject)
        for s in (self.radius.valueChanged,self.mode.currentIndexChanged,self.classes.currentIndexChanged):
            s.connect(self.clear_hover)
        self.undo.setEnabled(False)
        if correction:
            self.map_revision = editor.loaded_state.get(brush_map.FIELD,{}).get("model_revision")
            try:
                self.grid = brush_map.load(editor)
            except (OSError,ValueError) as exc:
                self.status.setText(str(exc))
            else:
                self.status.setText("Review the saved map." if self.grid is not None else
                                    "Generate the T0 cube map before correcting it.")
            self.save.setEnabled(self.grid is not None)
            if self.grid is not None:
                self.generate.setText("Regenerate full map")
                if self.map_revision != brush_map.version(brush_map.FIELD):
                    self.status.setText("Saved map uses an older or unknown model. Regenerate to update.")
        for p in self.planes:
            self.render_plane(p)
            p.image.installEventFilter(p)

    def generate_map(self):
        try:
            self.grid = brush_segmentation.predict(self.editor)
            self.map_revision = brush_map.version(brush_map.FIELD)
        except (ValueError,RuntimeError,OSError) as exc:
            self.status.setText(f"Could not generate map: {exc}")
            return
        self.save.setEnabled(True)
        self.generate.setText("Regenerate full map")
        self.status.setText("Generated cube: pale colors = prediction; bright = manual examples. Erase restores prediction.")
        for p in self.planes:
            p.display_raw()

    @property
    def ball(self):
        return self.mode.currentIndex()==1

    def clear_hover(self):
        if self.hover is not None:
            self.hover = None
            for p in self.planes:
                p.display_raw()

    def render_plane(self,p):
        p.render(tuple(self.cursor),tuple(self.cursor))
        p.label.setText(f"{p.name} · {'ZYX'[p.axis]}={self.cursor[p.axis]}")

    def browse(self,axis,value):
        self.hover = None
        self.cursor[axis] = value
        plane = self.planes[axis]
        # The shared brush center is not necessarily this viewport's center.
        center = list(plane.cursor)
        center[axis] = value
        plane.render(tuple(center),tuple(center))
        plane.label.setText(f"{plane.name} · {'ZYX'[axis]}={value}")

    def at(self,plane,point,paint,*,erase=False):
        if self.correction and self.grid is None:
            return
        self.hover = (plane.axis,tuple(point))
        was_synced = self.clicked_preview
        self.clicked_preview = paint
        if not paint:
            if was_synced:
                for other in self.planes:
                    if other is not plane:
                        other.display_raw()
            plane.display_raw()
            return
        if paint:
            if self.joint:
                self.start_stroke(plane, point, erase)
                self.stroke_plane = None
                return
            self.stamps.append(dict(center=list(map(int,point)),radius=self.radius.value(),
                                    axis=-1 if self.ball else plane.axis,
                                    label=0 if erase else self.classes.currentData()))
            self.undo.setEnabled(True)
            self.status.setText("Unsaved brush annotations.")
        if self.ball:
            self.cursor[:] = point
        for p in self.planes:
            if self.ball and p is not plane and p.cursor[p.axis] != point[p.axis]:
                self.render_plane(p)
            else:
                p.display_raw()

    def revert(self):
        if len(self.stamps)>self.baseline:
            self.stamps.pop()
            self.undo.setEnabled(len(self.stamps)>self.baseline)
            for p in self.planes:
                p.display_raw()


class BrushDialog(QDialog, BrushControls):
    def __init__(self, editor, parent=None, *, correction=False):
        super().__init__(parent)
        maximizable(self)
        self.setWindowTitle("Generate and correct tissue map" if correction else "Paint junction / tiller tissue")
        self.resize(1150,600)
        self.setup(editor, correction)

    def commit(self):
        try:
            if self.correction:
                if self.grid is None:
                    return
                brush_map.save(self.editor,self.grid,self.stamps,revision=self.map_revision)
            else:
                self.editor.save_wizard_state(**{brush.FIELD:self.stamps})
        except (OSError,ValueError) as exc:
            self.status.setText(f"Not saved: {exc}")
            return
        self.accept()


class JointBrush(QWidget, BrushControls):
    changed = Signal()
    joint = True
    brush_colors = np.array([[0, 0, 0, 0], [255, 65, 200, 175], [255, 220, 40, 175],
                             [40, 255, 80, 175], [65, 140, 255, 175], [255, 120, 20, 175]], np.uint8)

    def __init__(self, editor, saved=None):
        from .joint_tissue import reviewed_grid

        super().__init__()
        self.reviewed = reviewed_grid(editor, saved)
        self.stroke_plane = None
        self.undo_offsets = []
        self.setup(editor)
        self.show_prediction.toggled.connect(self.redraw)
        try:
            self.set_prediction(brush_map.load(editor, field=brush_map.JOINT))
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(f"Saved prediction unavailable: {exc}")

    def set_prediction(self, grid):
        self.grid = grid
        self.show_prediction.setEnabled(grid is not None)
        if grid is not None:
            self.show_prediction.setChecked(True)
            self.status.setText("Pale colors: prediction. Bright colors: your examples. Erasing reveals the prediction.")
            self.redraw()

    def redraw(self):
        for plane in self.planes:
            plane.display_raw()

    def start_stroke(self, plane, point, erase):
        self.stroke_plane = plane
        self.undo_offsets.append(len(self.stamps))
        self.stroke_label = 0 if erase else self.classes.currentData()
        self.last_point = None
        self.extend_stroke(point)

    def extend_stroke(self, point):
        end = np.asarray(point, dtype=int)
        radius = self.radius.value()
        if self.last_point is None:
            centers = [end]
        else:
            distance = np.linalg.norm(end-self.last_point)
            if distance == 0:
                return
            count = int(np.ceil(distance/max(1., radius*.5)))
            centers = np.rint(np.linspace(self.last_point, end, count+1)[1:]).astype(int)
        axis = self.stroke_plane.axis
        self.stamps.extend(dict(center=c.tolist(), radius=radius, axis=-1 if self.ball else axis,
                                label=self.stroke_label) for c in centers)
        self.last_point = end
        self.hover = (axis, tuple(point))
        self.clicked_preview = True
        self.cursor[:] = end
        for plane in self.planes:
            if plane.axis != axis and plane.cursor[plane.axis] != end[plane.axis]:
                self.render_plane(plane)
            else:
                plane.display_raw()
        self.undo.setEnabled(True)
        self.status.setText("Unsaved brush annotations. Use Save to keep them.")
        self.changed.emit()

    def revert(self):
        if self.undo_offsets:
            del self.stamps[self.undo_offsets.pop():]
            self.stroke_plane = None
            self.undo.setEnabled(bool(self.undo_offsets))
            self.status.setText("Stroke undone." if not self.undo_offsets else "Stroke undone. Unsaved annotations remain.")
            self.redraw()
            self.changed.emit()
