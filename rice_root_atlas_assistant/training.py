"""An isolated navigation lesson using the same Napari canvases as the atlas."""
import numpy as np
from napari._qt.qt_viewer import QtViewer
from napari.components import ViewerModel
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from . import stake
from .training_plant import (
    COLLAR, EXAM_Z, HOOK, LANDING_Z, NEARBY_ROOTS_Z, STAKE_SLICES, VOXEL_UM, make_training_plant, stake_center,
)
from .views import Companion, annotation_points, camera_state, restore_camera
from .stake_ellipse_editor import NapariSlicePan
from .wizard_layout import maximizable


FRONT_ANGLES = (180, 0, -90)
STAKE_STEP = 7
EXAM_STEP = 8


LESSONS = (
    ("3D · Bring the blue point into view",
     "Move the pointer into the 3D view on the right. Press and hold the mouse wheel without scrolling, "
     "then drag. Bring the blue point on the shoot into the middle of the view.",
     "The blue point marks the root–shoot junction. You moved the view without rotating the plant.",
     "Start near the top of the right-hand view and drag downward with the wheel held down."),
    ("3D · Put the plant in front of the stake",
     "In the 3D view on the right, left-click and drag to rotate. Keep turning until the plant is in front "
     "of the stake, the thick straight support next to the shoot.",
     "The plant is now in front of the stake. Rotating does not change the XY slice.",
     "Drag sideways. Release and start a new drag if you run out of room."),
    ("3D · Zoom in on the zigzag root",
     "In the 3D view, roll the mouse wheel to zoom in. Find the root that makes several tight zigzag turns "
     "and keep its bends in the frame.",
     "The tight turns are easier to aim at. The XY slice on the left has not changed.",
     "If the zigzag leaves the frame, hold the wheel down and drag it back into view."),
    ("3D → XY · Aim at the zigzag root",
     "In the 3D view, move the pointer over the middle of the zigzag without clicking. When the red "
     "Marker appears, hold Shift and left-click. Look at the XY view on the left.",
     "The left view now shows the slice through your point. The blue frame in 3D shows the part of "
     "that XY slice visible on the left.",
     "Sweep the pointer along the zigzag. If another root is in the way, rotate slightly."),
    ("XY · Zoom without changing slices",
     "Move the pointer into the XY view on the left. Roll the mouse wheel without Ctrl to zoom in "
     "on the root cross-sections.",
     "Same slice, larger image. The blue frame in 3D got smaller without moving up or down.",
     "Keep the pointer in the left-hand view. Roll the wheel without holding it down or pressing Ctrl."),
    ("XY · Change slices without zooming",
     f"In the XY view on the left, hold Ctrl and roll the mouse wheel to reach slice {NEARBY_ROOTS_Z}, "
     "where the two root profiles are close but separate.",
     "Watch what happens in 3D: the blue rectangle that moves up or down represents the XY orthogonal "
     "view on the left. Its size stays the same because you did not zoom.",
     f"Read the slice number above XY. Reverse the scroll direction if it moves away from {NEARBY_ROOTS_Z}."),
    ("XY · Mark one root center",
     f"In the XY view at slice {NEARBY_ROOTS_Z}, find the two root profiles that almost touch. "
     "Left-click only the center of the oval profile, without Shift or Ctrl. Leave the round profile untouched.",
     "You marked the center of the oval root, not its neighbor.",
     "Of the two neighboring profiles, pick the one that is taller than it is wide."),
    ("XY → 3D · Remove the stake",
     f"In the XY view, use six points to define the outline of the stake on slice {STAKE_SLICES[0]}. "
     f"Go to slice {STAKE_SLICES[1]} with Ctrl + scroll or the Z slider and place six points there too. "
     "Check both orange outlines, then click Accept both ellipses.",
     "The mask removes the stake from the slice views and from 3D without erasing the plant. "
     "The two ellipses define the shape and tilt of the mask. The source volume is unchanged.",
     "In XY, look for the largest oval. Space your six clicks around the entire outline, just outside the edge."),
    ("Final test · Two roots that almost touch",
     "Find the two roots that almost touch in the 3D view. Identify the oval root passing behind the other, "
     f"then mark its center in XY near slice {EXAM_Z}.",
     "License earned! You found the right root in 3D and marked its center in the correct XY slice.",
     "Rotate to separate the two roots, then Shift + left-click the rear root. In XY, use Ctrl + scroll "
     "to find the slice, scroll to zoom, then click the center."),
)

PRACTICE = (
    "You've learned to pan. Take a few seconds to move the plant around with the wheel held down.",
    "You've learned to rotate. Take a few seconds to turn the plant back and forth with left-click and drag.",
    "You've learned to zoom in 3D. Take a few seconds to zoom in and out with the mouse wheel.",
    "You've learned to go from 3D to XY. Try Shift + left-click again on the middle bend.",
    "You've learned to zoom in XY. Try zooming in and out without changing slices.",
    "You've learned to change slices. Take a few seconds to scroll both ways with Ctrl held down.",
)


class DrivingLicense(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        maximizable(self)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle("3D driving license · Training plant")
        self.resize(1120, 710)
        self.plant = make_training_plant()
        self.step = -1
        self.passed = False
        self.practice_start = None
        self.generation = 0
        self.drag = None
        self.exam_pick = False
        self.stake_outline = None
        self.stake_candidate = None

        layout = QVBoxLayout(self)
        self.title = QLabel("Preparing the training plant…")
        self.title.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(46)
        layout.addWidget(self.message)
        controls = QHBoxLayout()
        self.hint_button = QPushButton("Hint")
        self.hint_button.clicked.connect(self.show_hint)
        self.reset_button = QPushButton("Restart step")
        self.reset_button.clicked.connect(self.reset_step)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.advance)
        self.stake_undo = QPushButton("Undo last point")
        self.stake_undo.clicked.connect(self.undo_stake_point)
        self.stake_apply = QPushButton("Accept both ellipses")
        self.stake_apply.clicked.connect(self.apply_stake)
        for button in (self.stake_undo, self.stake_apply):
            button.hide()
        quit_button = QPushButton("Quit")
        quit_button.clicked.connect(self.close)
        for button in (self.hint_button, self.reset_button, self.stake_undo, self.stake_apply,
                       self.next_button, quit_button):
            button.setAutoDefault(False)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        # Keep the canvases the same size when the practice prompt appears.
        self.feedback.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        self.feedback.setFixedHeight(5 * self.feedback.fontMetrics().lineSpacing())
        layout.addWidget(self.feedback)

        panels = QHBoxLayout()
        layout.addLayout(panels, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.xy_title = QLabel()
        left_layout.addWidget(self.xy_title)
        xy_controls = QLabel("Scroll: zoom · Ctrl + scroll: change slice · Left-click: place a point")
        xy_controls.setWordWrap(True)
        left_layout.addWidget(xy_controls)
        self.xy = ViewerModel(ndisplay=2)
        self.xy_view = QtViewer(self.xy)
        self.slice_pan = NapariSlicePan(self.xy_view.canvas, self.xy)
        left_layout.addWidget(self.xy_view, 1)
        panels.addWidget(left, 1)

        self.companion = Companion(self, self.plant.volume, (0, 255), full_resolution=True,
                                   background_noise=self.plant.background_noise)
        self.companion.setWindowFlags(Qt.Widget)
        panels.addWidget(self.companion, 1)
        for widget in (self.companion.sections + [
                self.companion.layout().itemAtPosition(0, col).widget() for col in range(2)] + [
                self.companion.frame_toggle, self.companion.side_frames, self.companion.name_toggle,
                self.companion.hide_guesses, self.companion.recenter_button, self.companion.mode,
                self.companion.threshold, self.companion.opacity, self.companion.opacity_label,
                self.companion.white, self.companion.white_label, self.companion.extend, self.companion.fine]):
            widget.hide()
        self.companion.layout().addWidget(QLabel("Right · 3D view"), 0, 0, 1, 2)
        sizes = dict.fromkeys("xyz", VOXEL_UM)
        self.image = self.xy.add_image(self.plant.volume, name="Training plant", rgb=False,
                                       contrast_limits=(0, 185), metadata={"voxel_size_um": sizes})
        self.marker = annotation_points(self.xy, ndim=3, qt_viewer=self.xy_view, size=6, face_color="cyan")
        self.marker.editable = False
        self.stake_points = annotation_points(self.xy, ndim=3, qt_viewer=self.xy_view, size=6, face_color="orange")
        self.stake_points.editable = False
        self.stake_points.visible = False
        self.xy.layers.selection.active = self.image
        self.xy.mouse_drag_callbacks.append(self.click_xy)
        self.xy.dims.events.current_step.connect(self.sync_slice)
        self.companion.voxel_picked.connect(self.pick_voxel)
        self.xy_view.canvas._scene_canvas.events.draw.connect(self.sync_frame, position="last")
        self.xy_native = self.xy_view.canvas.native
        self.scene_native = self.companion.canvas.canvas.native
        self.scene_native.setToolTip("")
        for native in (self.xy_native, self.scene_native):
            native.installEventFilter(self)
        self.scene_native.setMouseTracking(True)
        self.hover_label = QLabel("Marker · Shift + left-click", self.scene_native)
        self.hover_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hover_label.setStyleSheet("background: #181818; color: #ff6262; font-size: 19px; "
                                       "font-weight: bold; padding: 8px;")
        self.hover_label.move(8, 8)
        self.hover_label.adjustSize()
        self.hover_label.hide()
        self.sync_slice()
        for button in (self.hint_button, self.reset_button, self.next_button):
            button.setEnabled(False)
        self.ready_timer = QTimer(self)
        self.ready_timer.timeout.connect(self.prepare)
        self.ready_timer.start(40)
        self.stake_timer = QTimer(self)
        self.stake_timer.timeout.connect(self.finish_stake)

    @property
    def camera(self):
        return self.companion.scene.camera

    @property
    def z(self):
        return self.xy.dims.current_step[0]

    def prepare(self):
        if self.companion.landmark is None:
            if self.companion.worker is None:
                self.ready_timer.stop()
                self.title.setText("Could not prepare the 3D view.")
                self.feedback.setText(self.companion.caption.text())
            return
        self.ready_timer.stop()
        self.camera.angles = FRONT_ANGLES
        self.camera.center = (180, 72, 72)
        self.camera.zoom = self.scene_native.height() / 184
        self.xy.dims.set_current_step(0, 200)
        self.xy.reset_view()
        self.junction = annotation_points(self.companion.scene, [COLLAR], qt_viewer=self.companion.canvas,
                                          ndim=3, name="Root–shoot junction", size=12,
                                          face_color="#348bff", blending="translucent_no_depth")
        self.junction.editable = False
        self.companion.landmark.visible = False
        self.advance()

    def sync_slice(self, event=None):
        point = self.companion.point.copy()
        point[0] = self.z
        self.companion.sync(point, (0, 255))
        self.xy_title.setText(f"Left · XY slice · Z = {self.z} · {VOXEL_UM} µm/voxel")

    def sync_frame(self, event=None):
        self.companion.set_xy_bounds(self.xy_view.canvas._viewbox_corners_in_world)

    def project(self, point):
        node = self.companion.canvas.canvas.layer_to_visual[self.companion.landmark].node
        pos = node.get_transform("visual", "canvas").map(np.asarray(point)[::-1])
        return pos[:2] / pos[3]

    def in_scene(self, pos, margin=12):
        x, y = pos
        return (margin <= x <= self.scene_native.width()-margin
                and margin <= y <= self.scene_native.height()-margin)

    @staticmethod
    def on_hook(point):
        return (point is not None and abs(point[0]-LANDING_Z) <= 5
                and np.linalg.norm(np.asarray(point)[1:] - HOOK[1:]) <= 8)

    def eventFilter(self, obj, event):
        if self.step == 3 and obj is self.scene_native:
            if event.type() == QEvent.MouseMove and not event.buttons():
                pos = (event.position().x(), event.position().y())
                near_hook = np.linalg.norm(self.project(HOOK) - pos) <= 23
                self.hover_label.setVisible(bool(near_hook and self.on_hook(self.companion.voxel_at(pos))))
            elif event.type() == QEvent.Leave:
                self.hover_label.hide()
        if self.step >= 0 and not self.passed and obj in (self.xy_native, self.scene_native):
            kind = event.type()
            if obj is self.scene_native:
                if kind == QEvent.MouseButtonPress:
                    self.drag = event.button(), event.position(), tuple(self.camera.angles)
                elif kind == QEvent.MouseButtonRelease and self.drag:
                    button, start, angles = self.drag
                    self.drag = None
                    if button == event.button() and (event.position()-start).manhattanLength() >= 5:
                        self.check_later(self.check_drag, button, angles)
            if kind == QEvent.Wheel and event.angleDelta().y():
                ctrl = bool(event.modifiers() & Qt.ControlModifier)
                if obj is self.scene_native and self.step == 2 and not ctrl:
                    self.check_later(self.check_zoom_3d)
                elif obj is self.xy_native and self.step in (4, 5):
                    self.check_later(self.check_wheel_xy, ctrl, self.z, self.xy.camera.zoom)
        return super().eventFilter(obj, event)

    def check_later(self, check, *args):
        generation = self.generation

        def verify():
            if generation == self.generation and not self.passed:
                check(*args)

        QTimer.singleShot(0, verify)

    def check_drag(self, button, angles):
        if self.step == 0 and button == Qt.MiddleButton:
            x, y = self.project(COLLAR)
            w, h = self.scene_native.width(), self.scene_native.height()
            if abs(x-w/2) < .22*w and abs(y-h/2) < .19*h:
                self.succeed()
        elif self.step == 1 and button == Qt.LeftButton:
            delta = (np.asarray(self.camera.angles) - angles + 180) % 360 - 180
            relative = np.array(COLLAR) - [COLLAR[0], *stake_center(COLLAR[0])]
            in_front = relative @ self.camera.view_direction < -5
            if np.linalg.norm(delta) > 2 and in_front and self.in_scene(self.project(COLLAR)):
                self.succeed()

    def check_zoom_3d(self):
        if self.camera.zoom >= self.checkpoint[0]["zoom"] * 1.25 and self.in_scene(self.project(HOOK)):
            self.succeed()

    def check_wheel_xy(self, ctrl, z_before, zoom_before):
        same_zoom = np.isclose(self.xy.camera.zoom, zoom_before)
        if self.step == 4:
            if not ctrl and self.z == z_before and self.xy.camera.zoom >= self.checkpoint[1]["zoom"] * 1.2:
                self.succeed()
            elif ctrl and self.z != z_before:
                self.xy.dims.set_current_step(0, self.checkpoint[2])
                self.feedback.setText("Ctrl + scroll changes the slice. Release Ctrl to zoom in.")
        elif self.step == 5:
            if ctrl and same_zoom and self.z != z_before and self.z == NEARBY_ROOTS_Z:
                self.succeed()
            elif not ctrl and not same_zoom:
                restore_camera(self.xy.camera, self.checkpoint[1])
                self.feedback.setText("That changed the zoom. Hold Ctrl to change the slice.")

    def pick_voxel(self, point):
        if self.step not in (3, EXAM_STEP) or (self.passed and self.step != 3):
            return
        if self.step == 3 and not self.on_hook(point):
            if not self.passed:
                self.feedback.setText("That point is not on the middle bend. Rotate slightly to expose it.")
            return
        if self.step == EXAM_STEP and not self.plant.on_exam_root(point):
            self.feedback.setText("That point is not on the rear root near the crossing. "
                                  "Rotate to separate the two roots.")
            return
        self.marker.data = [point]
        self.companion.point = np.array(point)
        self.xy.dims.set_current_step(0, int(point[0]))
        self.xy.camera.center = (0, 79, 76)
        self.xy.camera.zoom = min(self.xy_native.height(), self.xy_native.width()) / 118
        self.camera.center = tuple(point)
        self.sync_slice()
        if self.step == 3:
            if not self.passed:
                self.succeed()
        else:
            self.exam_pick = True
            self.feedback.setText("Root found. Mark its center in the XY slice.")

    def click_xy(self, viewer, event):
        if self.passed or self.step not in (6, STAKE_STEP, EXAM_STEP) or event.button != 1 or event.modifiers:
            return
        start = np.array(event.pos)
        yield
        while event.type == "mouse_move":
            if np.linalg.norm(np.array(event.pos)-start) > 4:
                return
            yield
        if event.type != "mouse_release" or np.linalg.norm(np.array(event.pos)-start) > 4:
            return
        if self.passed or self.step not in (6, STAKE_STEP, EXAM_STEP):
            return
        point = (self.z, *event.position[-2:])
        if self.step == STAKE_STEP:
            self.add_stake_point(point)
            return
        if self.step == EXAM_STEP and not self.exam_pick:
            self.feedback.setText("Find the rear root in the 3D view first.")
            return
        if self.step == 6 and self.z != NEARBY_ROOTS_Z:
            self.feedback.setText(f"Return to slice {NEARBY_ROOTS_Z} with Ctrl + scroll before placing the point.")
            return
        if not self.plant.at_oval_center(point, NEARBY_ROOTS_Z if self.step == 6 else EXAM_Z):
            self.feedback.setText("Click the center of the oval profile in the requested slice.")
            return
        self.marker.data = [point]
        self.companion.sync(point, (0, 255))
        self.succeed()

    def add_stake_point(self, point):
        if self.stake_timer.isActive() or self.companion.masks:
            return
        if self.z not in STAKE_SLICES:
            self.feedback.setText(f"Place points on slice Z = {STAKE_SLICES[0]} or {STAKE_SLICES[1]}.")
            return
        pts = self.stake_points.data
        if np.count_nonzero(pts[:, 0] == self.z) >= 6:
            self.feedback.setText("This slice already has six points. Switch slices or undo a point.")
            return
        self.stake_points.data = np.vstack((pts, point))
        self.preview_stake()

    def undo_stake_point(self):
        self.stake_points.data = self.stake_points.data[:-1]
        self.preview_stake()

    def preview_stake(self):
        if self.stake_outline is not None:
            self.xy.layers.remove(self.stake_outline)
            self.stake_outline = None
        self.stake_candidate = None
        self.stake_apply.setEnabled(False)
        pts = self.stake_points.data
        self.stake_undo.setEnabled(bool(len(pts)))
        rings, errors, counts = [], [], []
        for z in STAKE_SLICES:
            group = pts[pts[:, 0] == z]
            counts.append(f"Z = {z} : {len(group)}/6")
            if len(group) == 6:
                try:
                    ellipse = stake.fit(group, self.plant.volume.shape)
                except ValueError:
                    errors.append(f"Z = {z}: spread the points around the entire edge.")
                    continue
                ring = stake.offsets(ellipse, np.linspace(0, 2*np.pi, 65)) + ellipse["nodes"][0][1:]
                rings.append(np.c_[np.full(len(ring), z), ring])
        if rings:
            self.stake_outline = self.xy.add_shapes(rings, shape_type="path", ndim=3,
                                                     edge_color="orange", edge_width=.45)
            self.stake_outline.editable = False
            self.xy.layers.selection.active = self.image
        if len(rings) == len(STAKE_SLICES):
            self.stake_candidate = stake.fit_pair(pts, self.plant.volume.shape)
            self.stake_apply.setEnabled(True)
        self.feedback.setText(" · ".join(counts + errors))

    def apply_stake(self):
        if self.stake_candidate is None or self.stake_timer.isActive():
            return
        try:
            display = self.plant.mask_stake(self.stake_candidate)
        except ValueError as exc:
            self.feedback.setText(str(exc))
            return
        self.stake_apply.setEnabled(False)
        self.stake_undo.setEnabled(False)
        self.stake_outline.visible = self.stake_points.visible = False
        self.image.data = display
        self.companion.set_stake_masks([self.stake_candidate])
        self.feedback.setText("Mask applied in XY. Updating the 3D view…")
        self.stake_timer.start(40)

    def finish_stake(self):
        if self.companion.worker is not None:
            return
        self.stake_timer.stop()
        if self.companion.overview_ok or self.companion.building_fine:
            self.succeed()
        else:
            self.feedback.setText("Could not update the 3D view. Restart the step and try again.")

    def view_state(self):
        return (camera_state(self.camera), camera_state(self.xy.camera), self.z,
                self.marker.data.copy(), self.companion.point.copy())

    def restore_views(self, state):
        cam3d, cam_xy, z, marker, point = state
        restore_camera(self.camera, cam3d)
        restore_camera(self.xy.camera, cam_xy)
        self.xy.dims.set_current_step(0, z)
        self.marker.data = marker.copy()
        self.companion.sync(point, (0, 255))

    def succeed(self):
        self.passed = True
        self.hover_label.hide()
        feedback = f"✓ Well done! {LESSONS[self.step][2]}"
        if self.step < len(PRACTICE):
            self.practice_start = self.view_state()
            feedback += f" {PRACTICE[self.step]} Click Next when you're ready."
        self.feedback.setText(feedback)
        self.feedback.setStyleSheet("color: #42cfab; font-weight: bold;")
        self.next_button.setEnabled(True)
        self.hint_button.setEnabled(False)
        if 3 <= self.step <= 5:
            self.xy_title.setStyleSheet("border: 2px solid #00eaff; padding: 2px;")
            self.companion.frame_lines.set_data(width=2)

    def advance(self):
        if self.step == len(LESSONS)-1:
            self.close()
            return
        if self.practice_start is not None:
            self.restore_views(self.practice_start)
        self.step += 1
        self.junction.visible = self.step <= 1
        if self.step == 2:
            self.camera.center = (83, 78, 61)
        if self.step == STAKE_STEP:
            self.camera.center = (100, 65, 87)
            self.camera.angles = FRONT_ANGLES
            self.camera.zoom = self.scene_native.height() / 175
            self.xy.dims.set_current_step(0, STAKE_SLICES[0])
            self.xy.reset_view()
            self.marker.data = np.empty((0, 3))
        if self.step == EXAM_STEP:
            self.camera.center = (60, 75, 79)
            self.camera.angles = FRONT_ANGLES
            self.xy.dims.set_current_step(0, 70)
            self.marker.data = np.empty((0, 3))
        self.checkpoint = self.view_state()
        self.reset_step()

    def reset_step(self):
        self.generation += 1
        self.drag = None
        self.passed = self.exam_pick = False
        self.practice_start = None
        self.hover_label.hide()
        self.restore_views(self.checkpoint)
        title, message, _, _ = LESSONS[self.step]
        self.title.setText(f"{self.step+1}/{len(LESSONS)} · {title}")
        self.message.setText(message)
        self.feedback.clear()
        self.feedback.setStyleSheet("")
        self.xy_title.setStyleSheet("padding: 4px;")
        self.companion.frame_lines.set_data(width=1)
        self.hint_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        self.next_button.setEnabled(False)
        self.next_button.setText("Finish" if self.step == len(LESSONS)-1 else "Next")
        entering_stake = self.step == STAKE_STEP
        for button in (self.stake_undo, self.stake_apply):
            button.setVisible(entering_stake)
        if entering_stake:
            self.stake_timer.stop()
            if self.companion.masks:
                self.image.data = self.plant.volume
                self.companion.set_stake_masks([])
            self.stake_points.data = np.empty((0, 3))
            self.stake_points.visible = True
            self.preview_stake()

    def show_hint(self):
        self.feedback.setText(LESSONS[self.step][3])

    def done(self, result):
        self.generation += 1
        self.ready_timer.stop()
        self.stake_timer.stop()
        self.xy_view.canvas._scene_canvas.events.draw.disconnect(self.sync_frame)
        self.xy_native.removeEventFilter(self)
        self.scene_native.removeEventFilter(self)
        self.companion.dispose()
        super().done(result)
