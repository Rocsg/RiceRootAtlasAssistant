"""Linked local sections and a read-only downsampled overview."""
from time import monotonic
from vispy.scene.visuals import Line, Markers
from vispy.gloo import Texture3D
from threading import Event
import numpy as np
from napari.components import ViewerModel
from napari.layers import Points
from napari.qt import QtViewer
from napari.qt.threading import create_worker
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QEvent, QObject, QRect, QSignalBlocker, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage, QPainter
from qtpy.QtWidgets import QApplication, QCheckBox, QComboBox, QGridLayout, QLabel, QPushButton, QSlider, QWidget
from .stake import background_values, color_mask as stake_color_mask, display_block, inside, mask_grid
from .stake_ellipse_editor import PanDrag, SLICE_NAVIGATION, wheel_steps
from .ray_pick import brightest_voxel, overview_masks, section_masks
from .diagnostics import log
from .overview_cache import cached_overview
from .lighting import install_lighting, install_marker_lighting
from .grain_mask import GRAIN_COLOR_MARGIN_UM, display_mask as grain_display_mask
from .shoot_zone import estimate as estimate_shoot_zone, outline as shoot_zone_outline
from .core import arc_samples, root_names
from .endpoints import cut_outline, endpoint_mesh
from .tiff_properties import UNCALIBRATED_VOXEL_UM


AMBER = Colormap([[0,0,0,0], [.09,.03,.13,0], [.26,.08,.27,.009],
                  [.44,.17,.13,.025], [.68,.40,.19,.055],
                  [.86,.63,.32,.12], [1,.87,.58,.24]],
                 controls=[0,.10,.22,.38,.55,.76,1], name="ambre_violet")
FLESH = Colormap([[0,0,0,1], [.46,.34,.31,1], [.75,.60,.55,1],
                  [.91,.79,.72,1], [1,.94,.89,1]], name="chair")
# Atlas RGB palette; opacity knots retain the original VTK transfer function.
ATLAS = Colormap([[0,0,0,0], [0,0,0,0], [.19,.09,.43,0], [.36,.19,.53,.075],
                  [.54,.28,.59,.15], [.70,.39,.56,.225], [.78,.51,.37,.3],
                  [.86,.64,.34,.55], [.91,.78,.48,.8], [.91,.86,.72,.9], [1,1,1,1], [1,1,1,1]],
                 controls=np.array([0,10,30,35,40,45,50,55,60,70,80,255])/255,
                 name="atlas_vtk")
SHOOT_BLEND_WIDTH_UM = 2_500
DEFAULT_SURFACE_THRESHOLD = 22
DEFAULT_VOLUME_OPACITY = 80
DEFAULT_ATLAS_WHITE = 140
VOLUME_DISPLAY = dict(blending="translucent_no_depth", interpolation3d="linear")


def volume_render_settings(volume, limits, mode="atlas", opacity=DEFAULT_VOLUME_OPACITY, palette=None):
    volumetric = mode in ("atlas", "translucent")
    atlas = mode in ("atlas", "atlas_iso")
    if palette is None and atlas:
        palette = atlas_palette(DEFAULT_ATLAS_WHITE)
    return dict(rendering="translucent" if volumetric else "iso" if atlas else mode,
                colormap=palette if atlas else AMBER if volumetric else FLESH,
                opacity=opacity/100 if volumetric or atlas else 1,
                contrast_limits=(0, 255) if atlas and volume.dtype == np.uint8 else limits)


def volume_surface_threshold(limits, percent=DEFAULT_SURFACE_THRESHOLD):
    lo, hi = limits
    return lo + (hi-lo)*percent/100


class CutMarker:
    def __init__(self, parent, color):
        self.outline = Line(parent=parent, connect="strip", method="gl", color=color, width=2)
        self.center = Markers(parent=parent, scaling="fixed", spherical=True)
        self.outline.order = 9998
        self.center.order = 9999
        for visual in (self.outline, self.center):
            visual.set_gl_state("translucent", depth_test=False)
        self.color = color

    def set_data(self, outline, center):
        self.outline.set_data(pos=np.ascontiguousarray(outline[:, ::-1], dtype=np.float32))
        self.center.set_data(pos=np.array([center[::-1]], dtype=np.float32), size=7, edge_width=0,
                             face_color=self.color)

    @property
    def visible(self):
        return self.outline.visible

    @visible.setter
    def visible(self, value):
        self.outline.visible = self.center.visible = value

    def remove(self):
        self.outline.parent = self.center.parent = None


def review_colors(n, review, base):
    flagged = set(review)
    return ["orange" if i in flagged else base for i in range(n)]


def label_segment(root, tiller, length):
    base = np.asarray(root["path"][0],float)
    direction = base[1:]-np.asarray(tiller)[1:]
    if np.linalg.norm(direction)<1e-6:
        for point in root["path"][1:]:
            direction = np.asarray(point)[1:]-base[1:]
            if np.linalg.norm(direction)>=1e-6:
                break
        else:
            direction = np.array([0.,1.])
    end = base.copy()
    end[1:] += length*direction/np.linalg.norm(direction)
    return np.array([base,end])[:,::-1]


def depth_opacities(paths, direction, pivot):
    # Fixed scale in original voxels: an unrelated long root cannot flatten the gradient.
    return [.5 - .4*np.tanh(((np.asarray(path)-pivot) @ direction)/50.) for path in paths]


class _OutsidePathClick(QObject):
    def eventFilter(self, obj, event):
        companion = self.parent()
        if (event.type() == QEvent.MouseButtonPress and
                obj is not companion.canvas.canvas.native):
            companion.clear_path_info()
        return False


class ClickMarker(Points):
    correction = False
    recenter_click = None
    calibration_click = None

    def add(self, coords):
        latest = np.atleast_2d(coords)[-1:]
        if self.calibration_click is not None:
            self.calibration_click(latest[0])
            return
        if self.recenter_click is not None:
            self.recenter_click(latest[0])
            return
        if not len(self.data) or (self.correction and len(self.data)==1):
            super().add(latest)
        else:
            self.data = np.vstack((self.data[:1],latest)) if self.correction else latest


def green_center_size(viewer):
    return 4 if viewer.dims.ndisplay == 2 else 3


def annotation_points(viewer, *args, qt_viewer=None, cursor=False, **kwargs):
    companion_3d = qt_viewer is not None and viewer.dims.ndisplay == 3
    if companion_3d:
        kwargs["shading"] = "spherical"
    kwargs["text"] = {"visible": False}
    layer = (viewer.add_layer(ClickMarker(*args, **kwargs)) if cursor
             else viewer.add_points(*args, **kwargs))
    if qt_viewer is None:
        qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
    if qt_viewer is not None:
        # Napari 0.7 still draws a dummy TextVisual for invisible point labels.
        # Do not upload that empty glyph atlas in either of our OpenGL contexts.
        node = qt_viewer.canvas.layer_to_visual[layer].node
        log.info("Couche points : vue=%s couche=%s n=%d marqueur=%#x",
                 "compagnon 3D" if companion_3d else "Napari",layer.name,len(layer.data),
                 id(node.points_markers))
        node.text.visible = False
        if companion_3d:
            install_marker_lighting(node.points_markers)
    return layer


def atlas_palette(white):
    # Keep the transparent foot at 30; stretch only the visible intensities.
    levels = ATLAS.controls.astype(float)*255
    levels[3:-1] = 30+(levels[3:-1]-30)*(white-30)/50
    return Colormap(ATLAS.colors, controls=levels/255, name=f"atlas_vtk_{white}")


def overview(volume, masks=(), extend=False, *, fast=False, cancelled=None, full_resolution=False, noise=None):
    masks = overview_masks(masks, volume.shape[0], extend)
    if full_resolution:
        return display_block(volume, masks, (0, 0, 0), volume.shape, noise=noise) if masks else volume
    nz, ny, nx = volume.shape
    if fast:
        return display_block(volume,masks,(0,0,0),volume.shape,6,noise=noise)
    out = np.empty(tuple((n+2)//3 for n in volume.shape), dtype=volume.dtype)
    ys, xs = np.arange(0,ny,3), np.arange(0,nx,3)
    for i in range(0,len(out),6):
        if cancelled is not None and cancelled.is_set():
            return None
        slab = out[i:i+6]
        zs = 3*np.arange(i,i+len(slab))
        a,b = int(zs[0])-1,int(zs[-1])+2
        start,stop = (max(0,a),0,0),(min(nz,b),min(ny,ys[-1]+2),min(nx,xs[-1]+2))
        raw = (display_block(volume,masks,start,stop,noise=noise) if masks else volume[start[0]:stop[0],:stop[1],:stop[2]])
        # Each box is centred on (3z,3y,3x); replicate at image boundaries.
        raw = np.pad(raw, ((start[0]-a,b-stop[0]),(1,ys[-1]+2-stop[1]),(1,xs[-1]+2-stop[2])), mode="edge")
        avg = raw.reshape(len(slab),3,raw.shape[1],raw.shape[2]).mean(axis=1)
        avg = avg.reshape(len(slab),len(ys),3,len(xs),3).mean(axis=(2,4))
        slab[:] = np.rint(avg) if np.issubdtype(out.dtype,np.integer) else avg
        if noise is None:
            mask_grid(slab,masks,zs,ys,xs)
    return out


def section_window(shape, point, column_axis, width=161):
    axes = [0,column_axis]
    dims = np.asarray(shape)[axes]
    size = np.minimum(dims,width)
    origin = np.clip(np.asarray(point)[axes]-size//2,0,dims-size)
    return origin,size


def section(volume, point, column_axis, width=161):
    z, y, x = point
    plane = volume[:, y, :] if column_axis == 2 else volume[:, :, x]
    origin,size = section_window(volume.shape,point,column_axis,width)
    row, col = origin
    return plane[row:row+size[0], col:col+size[1]], origin


def frame_segments(point, axes, low, high):
    a,b = low
    c,d = high
    if c <= a or d <= b:
        return np.empty((0,3))
    corners = [(a,b),(a,d),(c,d),(c,b)]
    pairs = [v for i in range(4) for v in (corners[i],corners[(i+1)%4])]
    u,v = np.asarray(point)[list(axes)]
    if a <= u <= c:
        pairs.extend([(u,b),(u,d)])
    if b <= v <= d:
        pairs.extend([(a,v),(c,v)])
    xyz = np.tile(np.asarray(point,dtype=float),(len(pairs),1))
    xyz[:,axes] = pairs
    return xyz[:,::-1]


class SectionView(PanDrag, QWidget):
    picked = Signal(object)
    browsed = Signal(object)

    def __init__(self, axis):
        super().__init__()
        self.init_pan()
        self.axis = axis
        self.image = None
        self.zoom_level = 0.
        self.pan_offset = np.zeros(2)
        self.wheel_delta = 0.
        self.setToolTip(SLICE_NAVIGATION)
        self.setMinimumSize(130, 130)

    def update_section(self, volume, point, limits, masks=(), *, noise=None, stones=None):
        self.point = point.copy()
        self.plane_count = volume.shape[3-self.axis]
        plane, self.origin = section(volume, point, self.axis)
        if masks:
            plane = plane.copy()
            z = self.origin[0]+np.arange(len(plane))[:,None]
            col = self.origin[1]+np.arange(plane.shape[1])
            y,x = (point[1],col) if self.axis == 2 else (col,point[2])
            for mask in masks:
                hit = inside(mask,z,y,x)
                if noise is None:
                    plane[hit] = 0
                else:
                    row, col_ids = np.nonzero(hit)
                    zz = z[row, 0]
                    cc = col[col_ids]
                    yy, xx = (point[1], cc) if self.axis == 2 else (cc, point[2])
                    plane[hit] = background_values(plane.dtype, noise, zz, yy, xx)
        if stones is not None:
            if not masks:
                plane = plane.copy()
            z = self.origin[0]+np.arange(len(plane))
            col = self.origin[1]+np.arange(plane.shape[1])
            if self.axis == 2:
                stones.apply(plane[:, None, :], (z, point[1:2], col), noise)
            else:
                stones.apply(plane[:, :, None], (z, col, point[2:3]), noise)
        lo, hi = limits
        gray = np.ascontiguousarray(np.clip((plane.astype(float)-lo) *
                                             (255/max(hi-lo, 1e-10)), 0, 255), dtype=np.uint8)
        h, w = gray.shape
        self.image = QImage(gray.data, w, h, gray.strides[0], QImage.Format_Grayscale8).copy()
        self.update()

    def target(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        factor = 1.25**self.zoom_level
        rect = QRect(0, 0, max(1, round(size.width()*factor)), max(1, round(size.height()*factor)))
        row, col = self.point[[0, self.axis]] - self.origin
        rect.moveTo(self.width()//2 + round(self.pan_offset[1]) - int((col+.5)*rect.width()/self.image.width()),
                    self.height()//2 + round(self.pan_offset[0]) - int((row+.5)*rect.height()/self.image.height()))
        return rect

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self.image is None:
            return
        rect = self.target()
        painter.drawImage(rect, self.image)
        row, col = self.point[[0, self.axis]] - self.origin
        x = rect.left() + int((col+.5)*rect.width()/self.image.width())
        y = rect.top() + int((row+.5)*rect.height()/self.image.height())
        painter.setPen(QColor("cyan"))
        painter.drawLine(x, rect.top(), x, rect.bottom())
        painter.drawLine(rect.left(), y, rect.right(), y)

    def mousePressEvent(self, event):
        if self.start_pan(event) or self.image is None or event.button() != Qt.LeftButton:
            return
        rect = self.target()
        pos = event.pos()
        if rect.contains(pos):
            point = self.point.copy()
            point[0] = self.origin[0] + (pos.y()-rect.top())*self.image.height()//rect.height()
            point[self.axis] = self.origin[1] + (pos.x()-rect.left())*self.image.width()//rect.width()
            self.picked.emit(point)

    def mouseMoveEvent(self, event):
        if not self.move_pan(event):
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if not self.finish_pan(event):
            super().mouseReleaseEvent(event)

    def pan_by(self, dy, dx):
        self.pan_offset += (dy, dx)
        self.update()

    def wheelEvent(self, event):
        if self.image is None:
            return super().wheelEvent(event)
        steps = wheel_steps(event)
        if event.modifiers() & Qt.ControlModifier:
            if steps*self.wheel_delta < 0:
                self.wheel_delta = 0.
            self.wheel_delta += steps
            count = int(self.wheel_delta)
            self.wheel_delta -= count
            axis = 3-self.axis
            index = int(np.clip(self.point[axis]+count, 0, self.plane_count-1))
            if index != self.point[axis]:
                point = self.point.copy()
                point[axis] = index
                self.browsed.emit(point)
        else:
            self.zoom_level = float(np.clip(self.zoom_level+steps, -6, 10))
            self.update()
        event.accept()


def camera_state(camera):
    return dict(center=list(camera.center), angles=list(camera.angles), zoom=float(camera.zoom))


def restore_camera(camera, state):
    camera.center, camera.angles, camera.zoom = state["center"], state["angles"], state["zoom"]


class Companion(QWidget):
    root_actions = None
    rename_requested = Signal(object,object)
    draft_picked = Signal(int)
    picked = Signal(object)
    section_browsed = Signal(object)
    voxel_picked = Signal(object)
    tiller_picked = Signal(int)
    unroll_requested = Signal(object)

    def __init__(self, parent, volume, limits, masks=(), *, project=None, stamp=None,
                 full_resolution=False, background_noise=None):
        super().__init__(parent, Qt.Window | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.setWindowTitle("Synchronized slices and 3D view")
        self.resize(820, 520)
        self.volume, self.limits = volume, limits
        self.full_resolution = full_resolution
        self.background_noise = background_noise
        self.stones = self.raw_overview = self.stone_overview = None
        self.hide_stones = False
        self.project, self.volume_stamp = project, stamp
        self.zone = None
        self.zone_worker = None
        self.zone_revision = 0
        self.zone_cancel = Event()
        self.zone_request = None
        self.grain_request = self.grain_worker = self.grain_region = None
        self.junction_record = self.junction_region = None
        self.brush_key = self.brush_region = None
        self.brush_fade = None
        self.transition_region = None
        self.grain_cancel = Event()
        self.volume_methods = None
        self.lighting_key = None
        self.stake_region = None
        self.point = np.array(volume.shape)//2
        grid = QGridLayout(self)
        self.sections = []
        for col, (title, axis) in enumerate([("XZ · fixed Y", 2), ("YZ · fixed X", 1)]):
            grid.addWidget(QLabel(title), 0, col)
            plane = SectionView(axis)
            grid.addWidget(plane, 1, col)
            plane.picked.connect(self.picked.emit)
            plane.browsed.connect(self.section_browsed.emit)
            self.sections.append(plane)
        self.caption = QLabel("Preparing 3D view (÷3)…")
        grid.addWidget(self.caption, 2, 0, 1, 2)
        self.scene = ViewerModel(ndisplay=3)
        self.canvas = QtViewer(self.scene)
        self.pan_pos = None
        self.center_drag = None
        self.manual_correction_active = lambda: False
        self.draft_cut_active = lambda: False
        self.canvas.canvas.native.setToolTip("Shift-click the pink path to recenter it in XY. "
                                            "Alt-click and drag to move a center at constant depth.")
        self.canvas.canvas.native.installEventFilter(self)
        self.organ_info = QLabel(self.canvas.canvas.native)
        self.organ_info.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.organ_info.setStyleSheet("background: #252525; color: white; border: 1px solid #aaa; padding: 5px;")
        self.organ_info.move(8,8)
        self.organ_info.hide()
        self.selected_path = None
        self.selected_rgb = None
        self.outside_click = _OutsidePathClick(self)
        grid.addWidget(self.canvas, 3, 0, 1, 2)
        self.tracking_status = QLabel()
        self.tracking_status.setStyleSheet("background: #40233e; color: white; padding: 5px;")
        self.tracking_status.hide()
        grid.addWidget(self.tracking_status, 12, 0, 1, 2)
        self.zone_toggle = QCheckBox("Color shoot zone green (Atlas)")
        self.zone_toggle.setChecked(True)
        self.zone_toggle.toggled.connect(self.update_rendering)
        self.zone_outline_toggle = QCheckBox("Show shoot axis and boundary")
        self.zone_outline_toggle.toggled.connect(self.update_zone_outline)
        self.zone_status = QLabel()
        self.zone_status.setWordWrap(True)
        for control in (self.zone_toggle, self.zone_outline_toggle, self.zone_status):
            control.hide()
        grid.addWidget(self.zone_toggle, 13, 0)
        grid.addWidget(self.zone_outline_toggle, 13, 1)
        grid.addWidget(self.zone_status, 14, 0, 1, 2)
        self.grain_status = QLabel()
        self.grain_status.setWordWrap(True)
        self.grain_status.hide()
        grid.addWidget(self.grain_status, 15, 0, 1, 2)
        grid.setRowStretch(3, 2)
        self.xy_bounds = np.array([[-.5,-.5],np.array(volume.shape[1:])-.5])
        self.frame_lines = Line(parent=self.canvas.canvas.view.scene, connect="segments", method="gl")
        self.frame_lines.set_gl_state("translucent",depth_test=False)
        self.frame_lines.order = 10000
        self.zone_boundary = Line(parent=self.canvas.canvas.view.scene, connect="strip",
                                  color="#8fe96b", width=2, method="gl")
        self.zone_axis = Line(parent=self.canvas.canvas.view.scene, connect="strip",
                              color="#8fe96b", width=2, method="gl")
        for line in (self.zone_boundary, self.zone_axis):
            line.set_gl_state("translucent", depth_test=False)
            line.order = 10001
            line.visible = False
        self.unrolled_frame = Line(parent=self.canvas.canvas.view.scene, connect="strip",
                                   color="white", width=2, method="gl")
        self.unrolled_frame.set_gl_state("translucent", depth_test=False)
        self.unrolled_frame.order = 10002
        self.unrolled_frame.visible = False
        self.anatomy_rings = []
        from .anatomy import CONTOUR_COLORS
        for color in CONTOUR_COLORS:
            ring = Line(parent=self.canvas.canvas.view.scene, connect="strip", color=color, width=2, method="gl")
            ring.set_gl_state("translucent", depth_test=False)
            ring.order = self.unrolled_frame.order+1
            ring.visible = False
            self.anatomy_rings.append(ring)
        self.frame_toggle = QCheckBox("XY frame · cyan")
        self.side_frames = QCheckBox("XZ and YZ frames · purple and yellow")
        self.frame_toggle.setChecked(True)
        self.frame_toggle.toggled.connect(self.update_frames)
        self.side_frames.toggled.connect(self.update_frames)
        grid.addWidget(self.frame_toggle,10,0)
        grid.addWidget(self.side_frames,10,1)
        self.name_toggle = QCheckBox("Show root names")
        grid.addWidget(self.name_toggle,11,0)
        self.hide_guesses = QCheckBox("Hide connections to the tiller")
        grid.addWidget(self.hide_guesses,11,1)
        self.hide_guesses.toggled.connect(self.update_guess_visibility)
        self.name_lines = Line(parent=self.canvas.canvas.view.scene, connect="segments", method="gl")
        self.name_lines.set_gl_state("translucent",depth_test=False)
        self.name_lines.order = 10001
        self.name_lines.visible = False
        self.name_labels = []
        self.name_roots = ()
        self.name_tillers = ()
        self.name_segments = None
        self.name_toggle.toggled.connect(self.update_names)
        self.canvas.canvas.events.draw.connect(self.position_names,position="last")
        self.update_frames()
        self.landmark = None
        self.masks = list(masks)
        self.pivot = self.tiller_layer = self.proposed_layer = None
        self.parked_proposal = None
        self.guess_layer = None
        self.guess_key = ()
        self.valid_count = 0
        self.root_layers = []
        self.root_endpoints = []
        self.proposed_endpoint = None
        self.depth_timer = QTimer(self)
        self.depth_timer.setSingleShot(True)
        self.depth_timer.setInterval(33)
        self.depth_timer.timeout.connect(self.shade_paths)
        self.scene.camera.events.angles.connect(self.schedule_shading)
        self.recenter_button = QPushButton("Center on tiller")
        self.recenter_button.setEnabled(False)
        self.recenter_button.clicked.connect(self.center_tiller)
        grid.addWidget(self.recenter_button, 4, 0, 1, 2)
        self.scene.mouse_drag_callbacks.append(self.pick_tiller)
        self.mode = QComboBox()
        for label, mode in (("Atlas · VTK palette", "atlas"), ("Atlas · surface and highlights", "atlas_iso"),
                            ("Volume · amber and purple", "translucent"),
                            ("Lit surface · flesh", "iso"), ("Maximum intensity projection", "mip")):
            self.mode.addItem(label, mode)
        grid.addWidget(self.mode, 5, 0)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(1, 99)
        self.threshold.setValue(DEFAULT_SURFACE_THRESHOLD)
        self.threshold.setToolTip("Surface threshold: lower it to see lower-contrast roots")
        self.threshold.valueChanged.connect(self.update_rendering)
        grid.addWidget(self.threshold, 5, 1)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(10,100)
        self.opacity.setValue(DEFAULT_VOLUME_OPACITY)
        self.opacity.setToolTip("Plant opacity only · move left for greater transparency")
        self.opacity.valueChanged.connect(self.update_rendering)
        self.opacity_label = QLabel("Plant opacity")
        grid.addWidget(self.opacity_label, 8, 0)
        grid.addWidget(self.opacity, 8, 1)
        self.white_label = QLabel(f"Atlas · white level: {DEFAULT_ATLAS_WHITE}/255")
        self.white = QSlider(Qt.Horizontal)
        self.white.setRange(60,250)
        self.white.setValue(DEFAULT_ATLAS_WHITE)
        self.atlas_cmap = atlas_palette(self.white.value())
        self.white.valueChanged.connect(self.update_white)
        grid.addWidget(self.white_label, 7, 0)
        grid.addWidget(self.white, 7, 1)
        self.mode.currentIndexChanged.connect(self.update_rendering)
        self.update_rendering()
        self.extend = QCheckBox("Extend mask along its slope (3D only)")
        self.extend.setToolTip("Estimated extension: check that it does not hide a root.")
        self.extend.setChecked(True)
        self.extend.setEnabled(bool(self.masks))
        grid.addWidget(self.extend, 6, 0, 1, 2)
        self.fine = QCheckBox("Refine automatically in the background")
        self.fine.setChecked(True)
        grid.addWidget(self.fine, 9, 0, 1, 2)
        self.worker = None
        self.disposed = False
        self.revision = 0
        self.extend.toggled.connect(self.request_overview)
        self.fine.toggled.connect(self.request_overview)
        self.request_overview()

    def request_overview(self):
        self.revision += 1
        if self.worker is None:
            self.build_overview()
        else:
            self.cancel_overview.set()

    def dispose(self):
        self.disposed = True
        self.zone_cancel.set()
        self.grain_cancel.set()
        if self.worker is not None:
            self.cancel_overview.set()
        self.depth_timer.stop()
        self.close()

    def set_plant(self, volume, limits, masks, *, project=None, stamp=None):
        self.set_brush_region(None,None)
        self.set_shoot_zone(None, (), None, limits)
        self.set_grain_zone(None)
        self.set_junction_zone(None)
        self.clear_path_info()
        self.depth_timer.stop()
        if self.worker is not None:
            self.cancel_overview.set()
        self.revision += 1
        for marker in [*self.root_endpoints, self.proposed_endpoint]:
            if isinstance(marker, CutMarker):
                marker.remove()
        self.scene.layers.clear()
        self.volume_methods = self.lighting_key = None
        self.stake_region = None
        self.volume, self.limits = volume, limits
        self.stones = self.raw_overview = self.stone_overview = None
        self.hide_stones = False
        self.project, self.volume_stamp = project, stamp
        self.point = np.array(volume.shape)//2
        self.xy_bounds = np.array([[-.5, -.5], np.array(volume.shape[1:])-.5])
        self.landmark = self.pivot = self.tiller_layer = self.proposed_layer = None
        self.parked_proposal = self.guess_layer = None
        self.guess_key = ()
        self.valid_count = 0
        self.root_layers = []
        self.root_endpoints = []
        self.proposed_endpoint = None
        self.name_roots = self.name_tillers = ()
        self.name_segments = None
        self.pending_camera = None
        self.recenter_button.setEnabled(False)
        self.hide_unrolled_section()
        controls = (self.frame_toggle, self.side_frames, self.hide_guesses, self.name_toggle,
                    self.extend, self.fine, self.mode, self.threshold, self.opacity, self.white)
        blockers = [QSignalBlocker(control) for control in controls]
        self.frame_toggle.setChecked(True)
        self.side_frames.setChecked(False)
        self.hide_guesses.setChecked(False)
        self.name_toggle.setChecked(False)
        self.extend.setChecked(True)
        self.fine.setChecked(True)
        self.mode.setCurrentIndex(0)
        self.threshold.setValue(22)
        self.opacity.setValue(80)
        self.white.setValue(140)
        blockers.clear()
        self.update_names()
        self.masks = list(masks)
        self.extend.setEnabled(bool(self.masks))
        self.update_white(self.white.value())
        self.update_frames()
        self.request_overview()

    def build_overview(self, fine=False):
        self.building_revision = self.revision
        self.build_started = monotonic()
        self.building_fine = fine
        self.overview_ok = False
        self.cancel_overview = Event()
        log.info("Préparation 3D %s : %s, %d masque(s).", "fine" if fine else "rapide",
                 self.volume.shape, len(self.masks))
        self.caption.setText("Quick preview shown · refining in the background…" if fine else "Loading quick preview (÷6)…")
        args = self.volume, tuple(self.masks), self.extend.isChecked()
        if self.full_resolution:
            self.caption.setText("Preparing full-resolution 3D view…")
            self.worker = create_worker(overview, *args, full_resolution=True, noise=self.background_noise)
        elif fine and self.project is not None and self.volume_stamp is not None:
            self.worker = create_worker(cached_overview, *args, cancelled=self.cancel_overview,
                                        project=self.project, stamp=self.volume_stamp, compute=overview,
                                        noise=self.background_noise)
        else:
            self.worker = create_worker(overview, *args, fast=not fine, cancelled=self.cancel_overview,
                                        noise=self.background_noise)
        self.worker.returned.connect(self.set_overview)
        self.worker.errored.connect(self.failed)
        self.worker.finished.connect(self.overview_finished)
        self.worker.start()

    def overview_finished(self):
        self.worker = None
        if self.disposed:
            return
        if self.building_revision != self.revision:
            self.build_overview()
        elif self.overview_ok and not self.full_resolution and not self.building_fine and self.fine.isChecked():
            self.build_overview(fine=True)

    def surface_threshold(self):
        return volume_surface_threshold(self.limits, self.threshold.value())

    def update_rendering(self):
        mode = self.mode.currentData()
        self.grain_status.setVisible(mode == "atlas" and self.grain_request is not None)
        self.white.setVisible(mode in ("atlas","atlas_iso"))
        self.white_label.setVisible(mode in ("atlas","atlas_iso"))
        self.threshold.setVisible(mode in ("iso","atlas_iso"))
        self.opacity.setVisible(mode in ("atlas","translucent","atlas_iso"))
        self.opacity_label.setVisible(mode in ("atlas","translucent","atlas_iso"))
        if self.landmark is not None:
            for key, value in self.render_settings().items():
                if key == "colormap" and self.image.colormap.name == value.name:
                    continue
                setattr(self.image,key,value)
            self.image.iso_threshold = self.surface_threshold()
            self.update_volume_lighting()

    def update_volume_lighting(self):
        if self.landmark is None or self.volume_methods is None:
            return
        zone = None
        atlas = self.mode.currentData() == "atlas"
        if self.zone is not None and atlas and self.zone_toggle.isChecked():
            voxel_um = self.zone_request[1]["voxel_um"]
            zone = (*self.zone, SHOOT_BLEND_WIDTH_UM / voxel_um)
        grain = self.grain_region if atlas else None
        junction = self.junction_region if atlas else None
        brush = self.brush_region if atlas else None
        stake = self.stake_region if atlas else None
        scale = tuple(self.image.scale)
        key = (None if zone is None else (*zone[0], *zone[1], zone[2]),
               None if grain is None else grain[0], None if junction is None else junction[0],
               None if stake is None else stake[0], None if brush is None else brush[0], scale)
        if key == self.lighting_key:
            return
        node = self.canvas.canvas.layer_to_visual[self.image].node
        install_lighting(node, methods=self.volume_methods, zone=zone, grain=grain, junction=junction,
                         stake=stake, brush=brush, brush_fade=self.brush_fade if brush else None,
                         transition=self.transition_region if brush else None, scale=scale)
        self.lighting_key = key

    def set_stake_color(self, models, voxel_um):
        region = stake_color_mask(models, self.volume.shape, voxel_um) if models else None
        self.stake_region = None
        if region is not None:
            mask, origin, step = region
            texture = Texture3D(mask, format="red", internalformat="r8", interpolation="nearest")
            self.stake_region = texture, origin, step
        self.update_volume_lighting()

    def set_junction_zone(self, record):
        if self.junction_record is record:
            return
        region = None
        if record is not None:
            from .junction_mask import color_fade

            fade, origin = color_fade(record)
            texture = Texture3D(fade, format="red", internalformat="r32f", interpolation="linear")
            region = texture, origin, record["step"]
        self.junction_record, self.junction_region = record, region
        self.update_volume_lighting()

    def set_brush_region(self,key,grid):
        region = None
        self.brush_fade = None
        self.transition_region = None
        if grid is not None:
            from .brush_map import root_edge_weight, transition_weight
            labels,origin,step = grid
            texture = Texture3D(labels, format="red", internalformat="r8", interpolation="nearest")
            region = texture,origin,step
            fade = root_edge_weight(labels)
            if fade is not None:
                self.brush_fade = (Texture3D(fade, format="red", internalformat="r8", interpolation="linear"),
                                   origin,step)
            mix = transition_weight(labels)
            if mix is not None:
                weights, offset = mix
                self.transition_region = (Texture3D(weights, format="red", internalformat="r8",
                                                     interpolation="linear"),np.asarray(origin)+offset*step,step)
        self.brush_key,self.brush_region = key,region
        self.update_volume_lighting()

    def set_grain_zone(self, record):
        if self.grain_request is record:
            return
        self.grain_cancel.set()
        self.grain_request = record
        self.grain_region = None
        self.grain_status.setText("Preparing grain coloring…" if record is not None else "")
        self.grain_status.setVisible(record is not None and self.mode.currentData() == "atlas")
        self.update_volume_lighting()
        if record is not None and self.grain_worker is None:
            self.start_grain_zone()

    def start_grain_zone(self):
        self.grain_cancel = Event()
        self.grain_worker = create_worker(grain_display_mask, self.grain_request, self.volume.shape,
                                          cancelled=self.grain_cancel)
        self.grain_worker.returned.connect(self.grain_zone_ready)
        self.grain_worker.errored.connect(self.grain_zone_failed)
        self.grain_worker.finished.connect(self.grain_zone_finished)
        self.grain_worker.start()

    def grain_zone_ready(self, result):
        if self.disposed or self.grain_cancel.is_set() or result is None:
            return
        mask, origin, step = result
        texture = Texture3D(mask, format="red", internalformat="r8", interpolation="nearest")
        self.grain_region = texture, origin, step
        self.update_volume_lighting()
        self.grain_status.setText(f"Grain coloring ready · brown to muted yellow within {GRAIN_COLOR_MARGIN_UM / 1000:g} mm")

    def grain_zone_failed(self, error):
        if not self.disposed and not self.grain_cancel.is_set():
            log.error("Grain coloring unavailable: %s", error)
            self.grain_status.setText(f"Grain coloring unavailable: {error}")

    def grain_zone_finished(self):
        self.grain_worker = None
        if not self.disposed and self.grain_cancel.is_set() and self.grain_request is not None:
            self.start_grain_zone()

    def set_shoot_zone(self, annotation, masks, noise, limits):
        self.zone_revision += 1
        self.zone_cancel.set()
        self.zone = None
        self.zone_request = None if annotation is None or annotation["z"] is None else (
            self.volume, annotation, tuple(masks), tuple(limits), noise)
        available = self.zone_request is not None
        self.zone_toggle.setVisible(available)
        self.zone_toggle.setEnabled(False)
        self.zone_outline_toggle.setVisible(available)
        self.zone_outline_toggle.setEnabled(False)
        self.zone_status.setVisible(available)
        self.zone_status.setText("Estimating shoot axis…" if available else "")
        self.update_zone_outline()
        self.update_rendering()
        if available and self.zone_worker is None:
            self.start_shoot_zone()

    def start_shoot_zone(self):
        self.zone_building_revision = self.zone_revision
        self.zone_cancel = Event()
        self.zone_worker = create_worker(estimate_shoot_zone, *self.zone_request, cancelled=self.zone_cancel)
        self.zone_worker.returned.connect(self.shoot_zone_ready)
        self.zone_worker.errored.connect(self.shoot_zone_failed)
        self.zone_worker.finished.connect(self.shoot_zone_finished)
        self.zone_worker.start()

    def shoot_zone_ready(self, zone):
        if self.disposed or self.zone_building_revision != self.zone_revision or zone is None:
            return
        self.zone = zone
        self.zone_toggle.setEnabled(True)
        self.zone_outline_toggle.setEnabled(True)
        self.zone_status.setText("Shoot axis estimated · inspect the axis and boundary before use.")
        self.update_zone_outline()
        self.update_rendering()

    def shoot_zone_failed(self, error):
        if self.disposed or self.zone_building_revision != self.zone_revision:
            return
        log.error("Shoot axis estimation failed: %s", error)
        self.zone_status.setText(f"Shoot coloring unavailable; keeping the original rendering: {error}")

    def shoot_zone_finished(self):
        self.zone_worker = None
        if not self.disposed and self.zone_building_revision != self.zone_revision and self.zone_request is not None:
            self.start_shoot_zone()

    def update_zone_outline(self):
        visible = self.zone is not None and self.zone_outline_toggle.isChecked()
        boundary, axis = shoot_zone_outline(*self.zone, self.volume.shape) if visible else (None, None)
        for visual, points in ((self.zone_boundary, boundary), (self.zone_axis, axis)):
            visual.visible = points is not None
            if points is not None:
                visual.set_data(pos=np.ascontiguousarray(points[:, ::-1], dtype=np.float32))

    def render_settings(self):
        return volume_render_settings(self.volume, self.limits, self.mode.currentData(),
                                      self.opacity.value(), self.atlas_cmap)

    def update_white(self, value):
        self.white_label.setText(f"Atlas · white level: {value}/255")
        self.atlas_cmap = atlas_palette(value)
        self.update_rendering()

    def failed(self, error):
        if self.disposed:
            return
        log.error("Préparation 3D impossible : %s", error)
        self.caption.setText(f"Refinement failed; keeping quick preview: {error}" if self.building_fine
                             else f"3D preview unavailable: {error}")

    def set_overview(self, reduced):
        if self.disposed or self.building_revision != self.revision or reduced is None:
            return
        self.overview_ok = True
        log.info("Aperçu 3D prêt en %.1f s (hors affichage OpenGL).", monotonic()-self.build_started)
        self.caption.setText("Left-click + drag: rotate · Scroll: zoom · Hold wheel + drag: pan")
        scale = (1,1,1) if self.full_resolution else (3,3,3) if self.building_fine else (6,6,6)
        self.raw_overview = reduced
        self.raw_overview_scale = scale[0]
        self.raw_overview_masks = overview_masks(self.masks, self.volume.shape[0], self.extend.isChecked())
        self.raw_overview_noise = self.background_noise
        self.stone_overview = None
        reduced = self.stone_display_overview()
        if self.landmark is not None:
            self.image.scale = scale
            self.image.data = reduced
            self.update_rendering()
            return
        self.image = self.scene.add_image(reduced, scale=scale, rgb=False,
                                          iso_threshold=self.surface_threshold(),
                                          **VOLUME_DISPLAY, **self.render_settings())
        self.scene.layers.move(self.scene.layers.index(self.image), 0)
        node = self.canvas.canvas.layer_to_visual[self.image].node
        self.volume_methods = node._rendering_methods.copy()
        install_lighting(node, methods=self.volume_methods)
        # Resend after the first texture upload: VisPy now knows its normalized range.
        self.image.events.iso_threshold()
        self.landmark = annotation_points(self.scene, [self.point], qt_viewer=self.canvas, ndim=3, size=9,
                                              face_color="cyan", blending="translucent_no_depth")
        self.landmark.editable = False
        self.update_volume_lighting()
        self.scene.reset_view()
        if self.pivot is not None:
            self.center_tiller()
        if getattr(self, "pending_camera", None) is not None:
            restore_camera(self.scene.camera, self.pending_camera)
            self.pending_camera = None

    def set_stake_masks(self, masks):
        self.masks = masks
        self.extend.setEnabled(bool(masks))
        self.request_overview()
        self.sync(self.point,self.limits)

    def stone_display_overview(self):
        if not self.hide_stones or self.stones is None:
            return self.raw_overview
        if self.stone_overview is None:
            self.stone_overview = self.stones.overview(
                self.raw_overview, self.volume, self.raw_overview_scale, self.raw_overview_noise,
                self.raw_overview_masks, averaged=self.raw_overview_scale == 3)
        return self.stone_overview

    def set_stone_mask(self, stones, hidden):
        if stones is not self.stones:
            self.stone_overview = None
        self.stones, self.hide_stones = stones, hidden
        if self.raw_overview is not None:
            data = self.stone_display_overview()
            if data is not self.image.data:
                self.image.data = data
                self.update_rendering()
        self.sync(self.point, self.limits)

    def eventFilter(self, obj, event):
        if obj is self.canvas.canvas.native:
            kind = event.type()
            if kind == QEvent.MouseButtonPress and event.button() == Qt.RightButton:
                for label in reversed(self.name_labels):
                    if label.isVisible() and label.geometry().contains(event.pos()):
                        self.rename_requested.emit(label.root_record,label)
                        return True
            if kind == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton and not self.draft_cut_active():
                layer = self.path_at((event.position().x(),event.position().y()))
                if layer is not None:
                    root = None if layer is self.proposed_layer else self.name_roots[self.root_layers.index(layer)][1]
                    self.unroll_requested.emit(root)
                    return True
            if (kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton
                    and event.modifiers() & Qt.AltModifier and not self.draft_cut_active()):
                layer = self.proposed_layer
                if layer is not None and layer.visible:
                    pos = np.array([event.position().x(), event.position().y()])
                    transform = self.canvas.canvas.layer_to_visual[layer].node.get_transform("visual", "canvas")
                    projected = transform.map(layer.data[:, ::-1])
                    distance = np.linalg.norm(projected[:, :2] / projected[:, 3, None] - pos, axis=1)
                    hits = np.flatnonzero(distance <= 7)
                    if len(hits):
                        # Nearest projected centre; at an overlap prefer the front centre.
                        depth = layer.data[hits] @ self.scene.camera.view_direction
                        i = hits[np.lexsort((depth, distance[hits]))[0]]
                        if self.parentWidget().begin_center_drag(int(i)):
                            self.center_drag = (transform, projected[i].copy(), pos)
                return True
            if self.center_drag is not None:
                release = kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
                if kind == QEvent.MouseMove or release:
                    transform, start, press = self.center_drag
                    end = start.copy()
                    pos = np.array([event.position().x(), event.position().y()])
                    end[:2] += (pos - press) * end[3]
                    xyz = transform.imap(end)
                    self.parentWidget().move_center_drag((xyz[:3] / xyz[3])[::-1], np.linalg.norm(pos-press))
                    if release:
                        self.center_drag = None
                        self.parentWidget().end_center_drag(commit=True)
                    return True
                if kind in (QEvent.UngrabMouse, QEvent.Hide, QEvent.WindowDeactivate) or (
                        kind == QEvent.KeyPress and event.key() == Qt.Key_Escape):
                    self.center_drag = None
                    self.parentWidget().end_center_drag(commit=False)
                    return True
            if kind == QEvent.MouseButtonPress and event.button() == Qt.MiddleButton and self.landmark is not None:
                self.pan_pos = event.position()
                return True
            if kind == QEvent.MouseMove and self.pan_pos is not None:
                pos = event.position()
                delta = pos - self.pan_pos
                self.pan_pos = pos
                camera = self.scene.camera
                # Unproject at the camera centre's depth, independent of zoom and rotation.
                node = self.canvas.canvas.layer_to_visual[self.landmark].node
                transform = node.get_transform("visual","canvas")
                center = transform.map(np.asarray(camera.center)[::-1])
                center[:2] -= np.array([delta.x(),delta.y()])*center[3]
                xyz = transform.imap(center)
                camera.center = tuple((xyz[:3]/xyz[3])[::-1])
                return True
            if kind == QEvent.MouseButtonRelease and event.button() == Qt.MiddleButton and self.pan_pos is not None:
                self.pan_pos = None
                return True
            if kind in (QEvent.UngrabMouse, QEvent.Hide):
                self.pan_pos = None
        return super().eventFilter(obj,event)

    def pick_tiller(self, viewer, event):
        if event.button != 1:
            return
        pick_voxel = tuple(event.modifiers) == ("Shift",)
        pressed = monotonic()
        start = np.array(event.pos)
        yield
        while event.type == "mouse_move":
            if np.linalg.norm(np.array(event.pos)-start) > 4:
                return  # A drag rotates the camera, never selects a tiller.
            yield
        cutting = self.draft_cut_active()
        if pick_voxel or cutting:
            if event.type == "mouse_release" and np.linalg.norm(event.pos-start) <= 4:
                hit = self.draft_at(start) if cutting or not self.manual_correction_active() else None
                if hit is not None:
                    self.draft_picked.emit(hit)
                elif not cutting:
                    self.pick_volume(start)
            return
        if self.tiller_layer is not None:
            hit = self.tiller_layer.get_value(event.position, view_direction=event.view_direction,
                                              dims_displayed=event.dims_displayed, world=True)
            if hit is not None:
                self.clear_path_info()
                self.tiller_picked.emit(int(hit))
                return
        self.pick_path(event.pos)
        if (event.type == "mouse_release" and not event.modifiers
                and np.linalg.norm(np.asarray(event.pos)-start) <= 4 and monotonic()-pressed <= .35
                and self.root_actions is not None and self.selected_path is None):
            self.root_actions.offer(start)

    def draft_at(self, pos):
        layer = self.proposed_layer
        if layer is None or not layer.visible or not len(layer.data):
            return None
        node = self.canvas.canvas.layer_to_visual[layer].node
        projected = node.get_transform("visual","canvas").map(layer.data[:,::-1])
        with np.errstate(divide="ignore", invalid="ignore"):
            distances = np.linalg.norm(projected[:,:2]/projected[:,3,None]-pos[:2],axis=1)
        hits = np.flatnonzero(distances <= 7)
        if len(hits):
            depth = layer.data[hits] @ self.scene.camera.view_direction
            return int(hits[np.lexsort((depth,distances[hits]))[0]])
        return None

    def pick_volume(self, pos):
        point = self.voxel_at(pos)
        if point is not None:
            self.voxel_picked.emit(point)

    def voxel_at(self, pos):
        if self.landmark is None:
            return None
        # The landmark's identity transform uses original voxel coordinates;
        # the image visual instead uses the current reduced texture's grid.
        node = self.canvas.canvas.layer_to_visual[self.landmark].node
        transform = node.get_transform("visual", "canvas")
        # Two depths at this pixel give the correct off-axis perspective ray.
        homogeneous = transform.imap([[*pos, -1, 1], [*pos, 0, 1]])
        if not np.isfinite(homogeneous).all() or not homogeneous[:, 3].all():
            return None
        origin, through = (homogeneous[:, :3] / homogeneous[:, 3:4])[:, ::-1]
        masks = overview_masks(self.masks, self.volume.shape[0], self.extend.isChecked())
        return brightest_voxel(self.volume, origin, through-origin, masks)

    def pick_path(self, pos):
        layer = self.path_at(pos)
        if layer is None:
            self.clear_path_info()
        else:
            self.show_path_info(layer)

    def path_at(self, pos):
        layers = self.root_layers + ([self.proposed_layer] if self.proposed_layer is not None else [])
        hits = []
        for i, layer in enumerate(layers):
            if not layer.visible or not len(layer.data):
                continue
            node = self.canvas.canvas.layer_to_visual[layer].node
            points = node.get_transform("visual","canvas").map(layer.data[:,::-1])
            xy = points[:,:2]/points[:,3,None]
            distances = np.linalg.norm(xy-np.asarray(pos)[:2],axis=1)
            ids = np.flatnonzero(distances <= max(5, layer.canvas_size_limits[0]/2))
            if ids.size:
                depth = layer.data[ids] @ self.scene.camera.view_direction
                hits.append((float(depth.min()),float(distances[ids].min()),i))
        return layers[min(hits)[2]] if hits else None

    def show_path_info(self, layer):
        if self.selected_path is not layer:
            self.clear_path_info()
            colors = layer.face_color.copy()
            self.selected_rgb = colors[:,:3].copy()
            colors[:,:3] = 1
            layer.face_color = colors
            self.selected_path = layer
            QApplication.instance().installEventFilter(self.outside_click)
        length = np.linalg.norm(np.diff(layer.data.astype(float),axis=0),axis=1).sum()
        self.organ_info.setText(f"{layer.name}  ·  {length:.1f} px")
        self.organ_info.adjustSize()
        self.organ_info.show()
        self.organ_info.raise_()

    def clear_path_info(self):
        self.organ_info.hide()
        if self.selected_path is not None:
            QApplication.instance().removeEventFilter(self.outside_click)
            colors = self.selected_path.face_color.copy()
            colors[:,:3] = self.selected_rgb
            self.selected_path.face_color = colors
            self.selected_path = self.selected_rgb = None

    def set_tiller(self, points, index):
        self.name_tillers = points
        self.update_names()
        if not 0 <= index < len(points):
            return
        self.pivot = tuple(points[index])
        colors = ["orange"] * len(points)
        colors[index] = "yellow"
        if self.tiller_layer is None:
            self.tiller_layer = annotation_points(self.scene, points, qt_viewer=self.canvas, ndim=3, name="Talles", size=14,
                canvas_size_limits=(6, 24), blending="translucent", face_color=colors)
            self.tiller_layer.editable = False
            # Draw the opaque sphere before the translucent paths even if it was created later.
            self.scene.layers.move(self.scene.layers.index(self.tiller_layer), 1 if self.landmark is not None else 0)
        else:
            self.tiller_layer.data = points
            self.tiller_layer.face_color = colors
        self.recenter_button.setEnabled(True)
        self.shade_paths()
        self.center_tiller()

    def center_tiller(self):
        if self.pivot is not None:
            self.scene.camera.center = self.pivot
            # A whole-plant fit may show a 14,000-slice scan only a few pixels wide.
            self.scene.camera.zoom = max(self.scene.camera.zoom, min(self.canvas.width(), self.canvas.height()) / 700)

    def sync_paths(self, proposal, roots, review=(), guess=None, *, endpoint=None,
                   voxel_um=UNCALIBRATED_VOXEL_UM, junction_slot=None):
        if self.selected_path is not None and self.selected_path is self.proposed_layer:
            self.clear_path_info()
        names = root_names(roots, junction_slot)
        for layer, name in zip(self.root_layers, names):
            if layer.name != name:
                layer.name = name
        self.name_roots = tuple(zip(names,roots))
        self.update_names()
        for i in range(self.valid_count, len(roots)):
            layer = self.proposed_layer
            if (proposal is None and i==len(roots)-1 and layer is not None and
                    np.array_equal(layer.data,roots[i]["path"])):
                marker = self.canvas.canvas.layer_to_visual[layer].node.points_markers
                log.info("Validation GL : 3D réutilisation couche=%s → %s n=%d marqueur=%#x",
                         layer.name,names[i],len(layer.data),id(marker))
                self.proposed_layer = None
                layer.name = names[i]
                layer.canvas_size_limits = (3,24)
                layer.face_color = "lime"
            else:
                log.info("Synchronisation 3D : création couche validée %s",names[i])
                layer = self.path_layer(roots[i]["path"], names[i], "lime", 3)
            self.root_layers.append(layer)
            root = roots[i]
            marker = self.endpoint_layer(root["path"], root.get("distal_endpoint"),
                                         (root.get("spline") or {}).get("voxel_um", voxel_um), "lime")
            self.root_endpoints.append(marker)
            if marker is not None:
                layer.events.visible.connect(lambda event, marker=marker: setattr(marker, "visible", event.source.visible))
        for layer,name in zip(self.root_layers,names):
            layer.name = name
        for marker,name in zip(self.root_endpoints,names):
            if marker is not None and not isinstance(marker, CutMarker):
                marker.name = f"Extrémité · {name}"
        self.valid_count = len(roots)
        if proposal is None:
            if self.proposed_layer is not None:
                log.info("Synchronisation 3D : couche provisoire masquée %s",self.proposed_layer.name)
                self.proposed_layer.visible = False
                self.parked_proposal = self.proposed_layer
                self.proposed_layer = None
        elif self.proposed_layer is None:
            self.proposed_layer,self.parked_proposal = self.parked_proposal,None
            if self.proposed_layer is None or self.proposed_layer not in self.scene.layers:
                self.proposed_layer = self.path_layer(proposal, "Trajet en cours", "#ff21ed", 5)
            else:
                self.proposed_layer.data = proposal
                self.proposed_layer.visible = True
        else:
            self.proposed_layer.data = proposal
        if proposal is not None:
            self.proposed_layer.face_color = review_colors(len(proposal), review, "#ff21ed")
        self.proposed_endpoint = self.endpoint_layer(proposal, endpoint, voxel_um, "#ff21ed",
                                                     existing=self.proposed_endpoint)
        estimates = [r.get("tiller_guess") for r in roots]+[guess]
        estimates = [g for g in estimates if g and len(g["path"])>1]
        key = tuple(id(g) for g in estimates)
        if key!=self.guess_key:
            self.guess_key = key
            if estimates:
                data = np.vstack([arc_samples(g["path"],.5) for g in estimates])
                if self.guess_layer is None:
                    self.guess_layer = annotation_points(self.scene,data,qt_viewer=self.canvas,
                        name="Raccords estimés aux talles",size=2,canvas_size_limits=(1.5,12),
                        border_width=0,face_color="turquoise",blending="translucent")
                    self.guess_layer.editable = False
                else:
                    self.guess_layer.data = data
            self.update_guess_visibility()
        self.shade_paths()

    def endpoint_layer(self, path, observation, voxel_um, color, *, existing=None):
        if path is not None and observation is not None and observation["kind"] == "cut":
            if not isinstance(existing, CutMarker):
                self.remove_endpoint(existing)
                existing = CutMarker(self.canvas.canvas.view.scene, color)
            existing.set_data(*cut_outline(path, observation, self.volume.shape, voxel_um))
            existing.visible = True
            return existing
        mesh = endpoint_mesh(path, observation, voxel_um) if (
            path is not None and observation is not None) else None
        if mesh is None:
            if existing is not None:
                existing.visible = False
            return existing
        if isinstance(existing, CutMarker):
            existing.remove()
            existing = None
        if existing is None:
            return self.scene.add_surface(mesh, name="Extrémité du trajet", colormap=Colormap([color, color]),
                                          shading="none")
        existing.data = mesh
        existing.visible = True
        return existing

    def remove_endpoint(self, marker):
        if isinstance(marker, CutMarker):
            marker.remove()
        elif marker is not None:
            self.scene.layers.remove(marker)

    def update_guess_visibility(self):
        if self.guess_layer is not None:
            self.guess_layer.visible = bool(self.guess_key) and not self.hide_guesses.isChecked()
            if self.guess_layer.visible:
                self.schedule_shading()

    def schedule_shading(self, event=None):
        if not self.depth_timer.isActive():
            self.depth_timer.start()

    def shade_paths(self):
        layers = self.root_layers.copy()
        if self.guess_layer is not None and self.guess_layer.visible:
            layers.append(self.guess_layer)
        if self.proposed_layer is not None:
            layers.append(self.proposed_layer)
        if layers:
            pivot = self.pivot if self.pivot is not None else self.scene.camera.center
            alphas = depth_opacities([layer.data for layer in layers], self.scene.camera.view_direction, pivot)
            for layer, alpha in zip(layers, alphas):
                colors = layer.face_color.copy()
                colors[:,3] = .9 if layer is self.proposed_layer else alpha
                layer.face_color = colors

    def path_layer(self, points, name, color, width):
        layer = annotation_points(self.scene, points, qt_viewer=self.canvas, ndim=3, name=name, size=4, face_color=color,
                                      border_width=0, canvas_size_limits=(width, 24), shading="spherical",
                                      blending="translucent")
        layer.editable = False
        return layer

    def remove_root(self, index):
        self.clear_path_info()
        self.scene.layers.remove(self.root_layers.pop(index))
        self.remove_endpoint(self.root_endpoints.pop(index))
        self.valid_count = len(self.root_layers)
        self.shade_paths()

    def set_xy_bounds(self, corners):
        limits = np.sort(np.asarray(corners)[:,-2:],axis=0)
        limits[0] = np.maximum(limits[0],-.5)
        limits[1] = np.minimum(limits[1],np.asarray(self.volume.shape[1:])-.5)
        if not np.array_equal(limits,self.xy_bounds):
            self.xy_bounds = limits
            self.update_frames()

    def update_names(self):
        entries = [(name,r) for name,r in self.name_roots if 1<=r["talle"]<=len(self.name_tillers)]
        visible = self.name_toggle.isChecked() and bool(entries)
        self.name_lines.visible = visible
        if not visible:
            for label in self.name_labels:
                label.hide()
            return
        length = np.clip(.08*min(self.volume.shape[1:]),8,64)
        segments = np.array([label_segment(r,self.name_tillers[r["talle"]-1],length)
                             for _,r in entries],dtype="float32")
        if not np.array_equal(segments,self.name_segments):
            self.name_segments = segments
            self.name_lines.set_data(pos=segments.reshape(-1,3),color=(.85,.95,1,.85))
        while len(self.name_labels)>len(entries):
            label = self.name_labels.pop()
            label.hide()
            label.deleteLater()
        for i,(name,root) in enumerate(entries):
            if i==len(self.name_labels):
                label = QLabel(self.canvas.canvas.native)
                label.setAttribute(Qt.WA_TransparentForMouseEvents)
                label.setStyleSheet("background: #20252c; color: white; border: 1px solid #afc4cf; padding: 2px;")
                self.name_labels.append(label)
            label = self.name_labels[i]
            label.root_record = root
            if label.text()!=name:
                label.setText(name)
                label.adjustSize()
        self.position_names()

    def position_names(self,event=None):
        if not self.name_lines.visible or not self.name_labels:
            return
        pts = self.name_lines.get_transform("visual","canvas").map(self.name_segments.reshape(-1,3))
        canvas = self.canvas.canvas.native
        for label,(base,end) in zip(self.name_labels,pts.reshape(-1,2,4)):
            if end[3]<=0 or base[3]<=0:
                label.hide()
                continue
            x,y = end[:2]/end[3]
            if not (0<=x<canvas.width() and 0<=y<canvas.height()):
                label.hide()
                continue
            left = x if x>=base[0]/base[3] else x-label.width()
            label.move(round(left),round(y-label.height()/2))
            label.show()

    def show_unrolled_section(self, center, row, col, half, contours=None):
        # Pixel centres span [-half, half-1]; draw the outer pixel edges.
        low, high = -half-.5, half-.5
        corners = np.array([(low,low), (low,high), (high,high), (high,low), (low,low)])
        points = center + corners @ np.array([row, col])
        self.unrolled_frame.set_data(pos=points[:, ::-1].astype("float32"))
        self.unrolled_frame.visible = True
        for i,ring in enumerate(self.anatomy_rings):
            visible = contours is not None and i < len(contours)
            if visible:
                points = center + (contours[i]-half) @ np.array([row,col])
                ring.set_data(pos=points[:, ::-1].astype("float32"))
            ring.visible = visible

    def hide_unrolled_section(self):
        self.unrolled_frame.visible = False
        for ring in self.anatomy_rings:
            ring.visible = False

    def update_frames(self):
        frames = []
        if self.frame_toggle.isChecked():
            frames.append((frame_segments(self.point,(1,2),*self.xy_bounds),(0,.95,1,.7)))
        if self.side_frames.isChecked():
            for axis,color in ((2,(.8,.45,1,.7)),(1,(1,.9,.25,.7))):
                low,size = section_window(self.volume.shape,self.point,axis)
                frames.append((frame_segments(self.point,(0,axis),low-.5,low+size-.5),color))
        self.frame_lines.visible = any(len(part) for part,_ in frames)
        if not self.frame_lines.visible:
            return
        parts = [part for part,_ in frames]
        colors = [np.tile(color,(len(part),1)) for part,color in frames]
        self.frame_lines.set_data(pos=np.vstack(parts).astype("float32"),color=np.vstack(colors).astype("float32"))

    def sync(self, point, limits):
        self.point = np.clip(np.rint(point).astype(int), 0, np.array(self.volume.shape)-1)
        self.update_frames()
        if self.landmark is not None:
            self.landmark.data = [self.point]
            if tuple(limits) != tuple(self.limits):
                self.limits = limits
                self.update_rendering()
        self.limits = limits
        masks = section_masks(self.masks, self.volume.shape[0])
        for plane in self.sections:
            plane.update_section(self.volume, self.point, limits, masks, noise=self.background_noise,
                                 stones=self.stones if self.hide_stones else None)
