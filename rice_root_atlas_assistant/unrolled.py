"""Fixed-frame inspection and editing of a proposed centreline."""
import numpy as np
from napari.components import ViewerModel
from napari.qt import QtViewer
from qtpy.QtCore import QEvent, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter
from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from .core import root_names, sample_frames, straight_frames
from .anatomy_panel import AnatomyPanel
from .stake_ellipse_editor import NapariSlicePan, wheel_steps
from .views import annotation_points, green_center_size


def shift_between_anchors(line, index, target, anchors, shape):
    """Compact cubic Hermite displacement, zero derivative at the control and boundaries."""
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    displacement = target-line[index]
    out = np.array(line,dtype=float)
    for side in (-1,1):
        stop = (max([0,*[a for a in anchors if a<index]]) if side==-1
                else min([len(line)-1,*[a for a in anchors if a>index]]))
        radius = min(abs(arc[stop]-arc[index]),16.)
        if radius>0:
            ids = np.arange(index+side,stop,side)
            t = np.minimum(abs(arc[ids]-arc[index])/radius,1.)
            out[ids] += (1-3*t*t+2*t**3)[:,None]*displacement
    out[index] = target
    return np.clip(out,0,np.asarray(shape)-1)


REFINE_RADIUS = 100.


def _falloff(distance, radius):
    t = np.clip(distance/radius, 0., 1.)
    return (1-t)**2*(1+2*t)


def unrolled_weights(base, picks):
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(base, axis=0),axis=1))]
    remaining = np.ones(len(base))
    for i in picks:
        remaining *= 1-_falloff(abs(arc-arc[i]), REFINE_RADIUS)
    return 1-remaining


def refine_interval(base, edited, anchors, picks, shape):
    """Interpolate control displacements with compact support along the original path."""
    picks = set(picks)
    if len(picks)<2:
        raise ValueError("Indiquer au moins deux centres sur des sections distinctes.")
    knots = sorted({0,len(base)-1,*anchors,*picks})
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(base, axis=0),axis=1))]
    result = np.array(base, dtype=float)
    result[list(picks)] = edited[list(picks)]
    delta = {i: edited[i]-base[i] for i in picks}
    for a,b in zip(knots,knots[1:]):
        if a not in picks and b not in picks:
            continue
        if arc[b] <= arc[a]:
            raise ValueError("Two centers coincide on the path to refine.")
        positions = arc[a+1:b]
        radius = min(REFINE_RADIUS,arc[b]-arc[a])
        for i in (a,b):
            if i in picks:
                result[a+1:b] += _falloff(abs(positions-arc[i]),radius)[:,None]*delta[i]
        result[a+1:b] = np.clip(result[a+1:b],0,np.asarray(shape)-1)
    return result


class Longitudinal(QWidget):
    picked = Signal(int)

    def __init__(self, axis=1):
        super().__init__()
        self.axis = axis
        self.setMinimumHeight(75)
        self.image = QImage()
        self.index = 0

    def set_stack(self, stack, limits):
        plane = (stack[:,stack.shape[1]//2,:] if self.axis == 1
                 else stack[:,:,stack.shape[2]//2]).T
        lo,hi = limits
        gray = np.ascontiguousarray(np.clip((plane.astype(float)-lo)*255/max(hi-lo,1e-9),0,255),np.uint8)
        h,w = gray.shape
        self.image = QImage(gray.data,w,h,gray.strides[0],QImage.Format_Grayscale8).copy()
        self.update()

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.drawImage(self.rect(),self.image)
        painter.setPen(QColor("cyan"))
        x = int((self.index+.5)*self.width()/max(1,self.image.width()))
        painter.drawLine(x,0,x,self.height())

    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton:
            self.picked.emit(int(event.position().x()*self.image.width()/max(1,self.width())))


class Unrolled(QWidget):
    def __init__(self, owner, root=None):
        super().__init__(owner, Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.owner = owner
        self.root = root
        from .anatomy import SECTION_HALF
        self.half = SECTION_HALF
        self.setWindowTitle("Unrolled root · control centers")
        if root is not None:
            name = next(n for n, r in zip(root_names(owner.roots, owner.junction_slot), owner.roots) if r is root)
            self.setWindowTitle(f"Validated root · {name} · anatomy")
        self.resize(700,630)
        layout = QVBoxLayout(self)
        strips = QWidget()
        strip_layout = QVBoxLayout(strips)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(strips)
        strip_layout.addWidget(QLabel("Longitudinal view · click to select a section"))
        self.strip = Longitudinal()
        strip_layout.addWidget(self.strip)
        strip_layout.addWidget(QLabel("Perpendicular longitudinal view · click to select a section"))
        self.strip_other = Longitudinal(axis=2)
        strip_layout.addWidget(self.strip_other)
        self.scene = ViewerModel()
        self.canvas = QtViewer(self.scene)
        layout.addWidget(self.canvas,1)
        self.slider = QSlider(Qt.Horizontal)
        navigation = QHBoxLayout()
        layout.addLayout(navigation)
        navigation.addWidget(self.slider, 1)
        if root is not None:
            self.show_strips = QCheckBox("Longitudinal views")
            self.show_strips.setChecked(owner.screen().availableGeometry().height() > 900)
            strips.setVisible(self.show_strips.isChecked())
            self.show_strips.toggled.connect(strips.setVisible)
            navigation.addWidget(self.show_strips)
            self.zoom_out = QPushButton("−")
            self.zoom_in = QPushButton("+")
            for button, factor, label in ((self.zoom_out, .8, "Zoom out"), (self.zoom_in, 1.25, "Zoom in")):
                button.setToolTip(label)
                button.setAccessibleName(label)
                button.clicked.connect(lambda _, f=factor: self.zoom_by(f))
                navigation.addWidget(button)
            fit = QPushButton("Fit")
            fit.clicked.connect(lambda: self.scene.reset_view())
            navigation.addWidget(fit)
        self.strip.picked.connect(self.slider.setValue)
        self.strip_other.picked.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.select)
        self.canvas.canvas.native.installEventFilter(self)
        self.slice_pan = NapariSlicePan(self.canvas.canvas, self.scene)
        if root is None:
            self.scene.mouse_drag_callbacks.append(self.pick)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.inspect3d = QCheckBox("Show unrolled volume in 3D (inspection)")
        self.inspect3d.toggled.connect(self.change_mode)
        layout.addWidget(self.inspect3d)
        self.anatomy = None
        if root is not None:
            self.anatomy_toggle = QCheckBox("Anatomy · raw slice on the left, measurement on the right")
            self.anatomy_toggle.setChecked(True)
            layout.addWidget(self.anatomy_toggle)
            self.anatomy = AnatomyPanel(self)
            layout.addWidget(self.anatomy)
            self.anatomy_toggle.toggled.connect(lambda: self.select(self.slider.value()))
        if root is None:
            confirm = QPushButton("Confirm displayed center")
            confirm.clicked.connect(self.confirm)
            layout.addWidget(confirm)
            self.refine_button = QPushButton("Compute unrolled-path refinement")
            self.refine_button.setToolTip("Mark two centers on different sections.")
            self.refine_button.clicked.connect(self.refine)
            layout.addWidget(self.refine_button)
            self.undo_picks_button = QPushButton("Undo")
            self.undo_picks_button.setToolTip("Undo centers confirmed since the last refinement.")
            self.undo_picks_button.clicked.connect(self.undo_picks)
            layout.addWidget(self.undo_picks_button)
        self.image = None
        self.refresh()
        self.scene.dims.events.current_step.connect(self.sync_section)

    def refresh(self):
        if self.root is None:
            self.owner.center_flow.stop_growth()
            self.base_raw = self.owner.proposal.copy()
            self.base_anchors = self.owner.anchors.copy()
            self.base_corrections = self.owner.center_corrections.copy()
            self.base_manual = self.owner.manual_preview
            self.base_fit_info = self.owner.fit_info
            self.clear_picks()
        line = np.array(self.owner.preview.data if self.root is None else self.root["path"],dtype=float)
        self.frames = straight_frames(line,sampled=True)
        self.distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        stack = sample_frames(self.owner.volume,self.frames,self.half)
        limits = self.owner.image.contrast_limits
        if self.image is None:
            self.image = self.scene.add_image(stack,contrast_limits=limits,rgb=False,name="Unrolled")
            self.marker = annotation_points(self.scene,ndim=3,size=2,face_color="cyan",name="Proposed center")
            self.marker.editable = False
            self.verified = annotation_points(self.scene,ndim=3,size=green_center_size(self.scene),
                                              face_color="lime",name="Checked centers")
            self.verified.editable = False
        else:
            self.image.data = stack
        self.raw = self.owner.proposal
        self.strip.set_stack(stack,limits)
        self.strip_other.set_stack(stack,limits)
        self.slider.setRange(0,len(stack)-1)
        self.update_line(line)
        self.select(self.slider.value())

    def update_line(self,line):
        centers,rows,cols = self.frames
        delta = line-centers
        self.local = np.column_stack((np.arange(len(line)), self.half+(delta*rows).sum(axis=1),
                                      self.half+(delta*cols).sum(axis=1)))
        self.marker.data = self.local
        self.line = np.array(line,copy=True)
        indices = self.owner.verified_display_indices(line) if self.root is None else []
        self.verified.data = self.local[indices]
        self.raw = self.owner.proposal

    def sync_section(self,event):
        if self.scene.dims.ndim==3 and not self.inspect3d.isChecked():
            self.slider.setValue(self.scene.dims.current_step[0])

    def select(self,index):
        self.strip.index = index
        self.strip.update()
        self.strip_other.index = index
        self.strip_other.update()
        self.scene.dims.set_current_step(0,index)
        hint = "click: place center" if self.root is None else "read-only"
        self.status.setText(f"Section {index+1}/{len(self.frames[0])} · {self.distance[index]:.1f} px "
                            f"({100*self.distance[index]/self.distance[-1]:.0f}%) · Ctrl+wheel to browse; {hint}.")
        if self.anatomy is not None:
            active = self.anatomy_toggle.isChecked() and not self.inspect3d.isChecked()
            self.anatomy_toggle.setEnabled(not self.inspect3d.isChecked())
            self.anatomy.setVisible(active)
            if active:
                self.status.setText(self.status.text()+" Wheel: zoom at pointer.")
                self.anatomy.select(index)
            else:
                self.anatomy.suspend()
        if self.isVisible():
            self.show_section_frame()

    def show_section_frame(self):
        if self.owner.companion is not None:
            i = self.slider.value()
            centers, rows, cols = self.frames
            contours = (self.anatomy.contours if self.anatomy is not None and self.anatomy.isVisible()
                        and self.anatomy.index == i else None)
            self.owner.companion.show_unrolled_section(centers[i], rows[i], cols[i], self.half, contours)

    def showEvent(self, event):
        super().showEvent(event)
        self.show_section_frame()

    def hideEvent(self, event):
        if self.owner.companion is not None:
            self.owner.companion.hide_unrolled_section()
        super().hideEvent(event)

    def change_mode(self, enabled):
        self.scene.dims.ndisplay = 3 if enabled else 2
        self.verified.size = self.verified.current_size = green_center_size(self.scene)
        self.scene.reset_view()
        self.select(self.slider.value())

    def zoom_by(self, factor, target=None):
        camera = self.scene.camera
        old = camera.zoom
        zoom = np.clip(old * factor, .05, 2048.)
        if target is not None:
            center = np.array(camera.center)
            center[-2:] = target+(center[-2:]-target)*(old/zoom)
            camera.center = tuple(center)
        camera.zoom = zoom

    def eventFilter(self,obj,event):
        if event.type() == QEvent.Wheel and event.modifiers() & Qt.ControlModifier:
            steps = wheel_steps(event)
            if steps and not self.inspect3d.isChecked():
                self.slider.setValue(self.slider.value() + int(np.sign(steps))*max(1, round(abs(steps))))
                return True
        if (event.type()==QEvent.Wheel and event.modifiers()==Qt.NoModifier
                and not self.inspect3d.isChecked()
                and self.anatomy is not None and self.anatomy.layer is not None and wheel_steps(event)):
            canvas = self.canvas.canvas
            p = event.position()
            target = np.array(canvas._map_canvas2world((p.x(),p.y()), canvas.view)[-2:])
            self.zoom_by(1.25**wheel_steps(event), target)
            return True
        if (event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseMove)
                and self.anatomy is not None and self.anatomy.paint_event(event)):
            return True
        return super().eventFilter(obj,event)

    def pick(self, viewer,event):
        if event.button!=1 or self.inspect3d.isChecked():
            return
        start = np.array(event.pos)
        yield
        while event.type=="mouse_move":
            if np.linalg.norm(event.pos-start)>4:
                return
            yield
        self.place(*event.position[-2:])

    def confirm(self):
        self.commit(self.line[self.slider.value()])

    def clear_picks(self):
        self.picks = {}
        self.refine_button.setEnabled(False)
        self.undo_picks_button.setEnabled(False)

    def undo_picks(self):
        if self.root is not None or not self.picks or not self.current_draft():
            return
        try:
            self.owner.replace(self.base_raw.copy(), self.base_anchors.copy(),
                               corrections=self.base_corrections.copy(), manual=self.base_manual,
                               keep_manual=False)
        except (ValueError,OSError) as exc:
            self.status.setText(f"Undo was not saved: {exc}")
            return
        self.update_line(self.owner.preview.data)
        self.clear_picks()
        self.status.setText("Centers confirmed since the last refinement were undone.")

    def refine(self):
        if self.root is not None or len(self.picks)<2:
            return
        if not self.current_draft():
            return
        owner = self.owner
        try:
            new = refine_interval(self.base_raw,owner.proposal,owner.anchors,self.picks,owner.volume.shape)
            fixed = owner.display_anchor_indices(self.line,owner.anchors)
            line = refine_interval(self.frames[0],self.line,fixed,self.picks.values(),owner.volume.shape)
            manual = owner.local_unrolled_preview(self.frames[0],line,len(new),fixed,self.picks.values(),
                                                  previous_info=self.base_fit_info)
            owner.replace(new,manual=manual)
            self.refresh()
        except (ValueError,OSError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("Refinement computed within 100 voxels of the centers; slices resampled.")

    def current_draft(self):
        if (self.raw is self.owner.proposal and self.owner.preview is not None
                and np.array_equal(self.line,self.owner.preview.data)):
            return True
        self.refresh()
        self.status.setText("Path changed elsewhere: unrolled view refreshed; review the slice before editing.")
        return False

    def place(self,row,col):
        if not (0<=row<2*self.half and 0<=col<2*self.half):
            self.status.setText("Click inside the slice.")
            return
        j = self.slider.value()
        centers,rows,cols = self.frames
        target = centers[j]+(row-self.half)*rows[j]+(col-self.half)*cols[j]
        self.commit(target)

    def commit(self,target):
        if self.root is not None:
            return
        if not self.current_draft():
            return
        j = self.slider.value()
        try:
            index = self.owner.apply_unrolled_center(j,target)
        except (ValueError,OSError) as exc:
            self.status.setText(str(exc))
            return
        self.update_line(self.owner.preview.data)
        self.picks[index] = j
        self.refine_button.setEnabled(len(self.picks)>=2)
        self.undo_picks_button.setEnabled(True)
        self.status.setText(f"Section {j+1}: center saved · unrolled view unchanged.")
