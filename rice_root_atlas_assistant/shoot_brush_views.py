"""Manual examples of junction and tiller tissue, independent of the radial model."""
import numpy as np
from qtpy.QtCore import QEvent, QRectF, Qt
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton,
                            QSpinBox, QVBoxLayout)

from . import shoot_brush as brush, brush_map, brush_segmentation
from .junction_views import JunctionSlice
from .ray_pick import section_masks
from .wizard_layout import maximizable


class BrushSlice(JunctionSlice):
    def marked_pixmap(self, image, size, cursor, point):
        dims = list(self.plane_axes)
        labels = brush.plane_labels(self.owner.stamps,self.axis,cursor[self.axis],
                                    self.start[dims],self.plane_shape)
        rgba = self.owner.palette[labels]
        if self.owner.grid is not None:
            base = brush_map.plane(self.owner.grid,self.axis,cursor[self.axis],self.start,self.plane_shape)
            inferred = (base!=0)&(labels==0)
            rgba[inferred] = self.owner.palette[base[inferred]]
            rgba[inferred,3] = 62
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
                painter.setPen(QPen(QColor(("#ffe000","#44dc40","#ffffff")[self.owner.classes.currentIndex()]),2))
                painter.drawEllipse(QRectF((x-ry)*sx,(y-ry)*sy,2*ry*sx,2*ry*sy))
                painter.end()
        return pix

    def eventFilter(self, watched, event):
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


class BrushDialog(QDialog):
    palette = np.array([[0,0,0,0],[255,224,0,110],[68,220,64,110]],np.uint8)

    def __init__(self, editor, parent=None, *, correction=False):
        super().__init__(parent)
        maximizable(self)
        self.setWindowTitle("Generate and correct tissue map" if correction else "Paint junction / tiller tissue")
        self.resize(1150,600)
        self.editor = editor
        self.correction = correction
        self.grid = None
        self.stamps = list(editor.loaded_state.get(brush.FIELD,[]))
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
        self.classes.addItems(["Junction (yellow)","Tiller (green)","Erase to unknown"])
        self.mode = QComboBox()
        self.mode.addItems(["Disk (active slice only)","Ball (3D)"])
        self.mode.setCurrentIndex(1)
        self.radius = QSpinBox()
        self.radius.setRange(1,256)
        self.radius.setValue(20)
        self.radius.setSuffix(" vox")
        for w in (self.classes,self.mode,QLabel("Radius:"),self.radius):
            tools.addWidget(w)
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
        layout.addWidget(QLabel("Wheel: zoom · Ctrl+wheel: browse this slice only · Left click: paint · Right click: erase"))
        self.status = QLabel("Hover previews this slice only. Click to stamp; a ball click also aligns the other slices.")
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.undo = QPushButton("Undo last stamp")
        self.save = QPushButton("Save brush annotations")
        if correction:
            self.generate = QPushButton("Generate full map")
            actions.addWidget(self.generate)
            self.generate.clicked.connect(self.generate_map)
            self.save.setText("Save corrected map and examples")
        cancel = QPushButton("Cancel")
        for w in (self.undo,self.save,cancel):
            actions.addWidget(w)
        self.undo.clicked.connect(self.revert)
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
            self.stamps.append(dict(center=list(map(int,point)),radius=self.radius.value(),
                                    axis=-1 if self.ball else plane.axis,
                                    label=0 if erase else (1,2,0)[self.classes.currentIndex()]))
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
