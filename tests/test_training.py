import unittest
from time import monotonic

import numpy as np
from napari.components import ViewerModel
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QMouseEvent, QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QPushButton
from scipy.ndimage import binary_fill_holes, label

from rice_root_atlas_assistant import stake
from rice_root_atlas_assistant.training import EXAM_STEP, PRACTICE, STAKE_STEP
from rice_root_atlas_assistant.training_plant import (
    COLLAR, EXAM_Z, HOOK, LANDING_Z, NEARBY_ROOTS_Z, STAKE_SLICES, VOXEL_UM,
    _section_radius_um, make_training_plant,
)
from rice_root_atlas_assistant.workspace import Workspace


def stake_edges(z, scale=1.09):
    a = np.arange(6)*np.pi/3
    return np.c_[48+.025*z + scale*15*np.cos(a), 116+.04*z + scale*10*np.sin(a)]


class TrainingTests(unittest.TestCase):
    def test_phantom_and_ground_truth(self):
        plant = make_training_plant()
        other_seed = make_training_plant(seed=3)
        self.assertEqual(plant.volume.shape, (384, 144, 144))
        self.assertEqual(plant.volume.dtype, np.uint8)
        np.testing.assert_array_equal(plant.volume, make_training_plant().volume)
        np.testing.assert_array_equal(plant.twin, other_seed.twin)
        self.assertFalse(np.array_equal(plant.volume, other_seed.volume))
        self.assertGreater(plant.volume[HOOK], 100)
        distance = np.linalg.norm(plant.other - plant.twin, axis=1)
        self.assertLess(distance[LANDING_Z], distance[NEARBY_ROOTS_Z])
        self.assertTrue(plant.at_oval_center((EXAM_Z, *plant.twin[EXAM_Z]), EXAM_Z))
        self.assertFalse(plant.at_oval_center((EXAM_Z, *plant.other[EXAM_Z]), EXAM_Z))
        self.assertFalse(plant.at_oval_center((EXAM_Z, *plant.twin[EXAM_Z]), NEARBY_ROOTS_Z))

    def test_nearby_root_profiles_are_close_but_distinct(self):
        plant = make_training_plant()
        z = NEARBY_ROOTS_Z
        components, _ = label(plant.volume[z] >= 30)
        centers = np.rint([plant.twin[z], plant.other[z]]).astype(int)
        oval, round_root = components[tuple(centers.T)]
        self.assertGreater(min(oval, round_root), 0)
        self.assertNotEqual(oval, round_root)
        oval_pixels = np.argwhere(components == oval)
        round_pixels = np.argwhere(components == round_root)
        distance = np.linalg.norm(oval_pixels[:, None] - round_pixels[None, :], axis=2)
        self.assertLessEqual(distance.min(), 2)

    def test_cortex_has_enclosed_cavities_of_different_sizes_or_is_solid(self):
        plant = make_training_plant()

        def cavity_areas(z, y, x):
            y, x = np.rint([y, x]).astype(int)
            section = plant.volume[z, y-8:y+9, x-8:x+9]
            self.assertGreater(section[8, 8], 100)
            tissue = section >= 30
            cavities, count = label(binary_fill_holes(tissue) & (section < 16))
            return np.bincount(cavities.ravel(), minlength=count+1)[1:]

        z, y, x = HOOK
        hook = cavity_areas(z, y, x)
        self.assertGreaterEqual(len(hook), 5)
        self.assertGreater(np.ptp(hook), 1)
        for adjacent_z in (z - 1, z + 1):
            self.assertGreaterEqual(len(cavity_areas(adjacent_z, y, x)), 4)
        z = 48
        oval = cavity_areas(z, *plant.twin[z])
        self.assertGreaterEqual(len(oval), 2)
        self.assertLess(oval.max(), hook.max())
        self.assertEqual(len(cavity_areas(z, *plant.other[z])), 0)

    def test_root_cross_sections_use_physical_radii(self):
        z = np.arange(16, 112)
        sizes = []
        for nominal, aspect in ((300, 1.), (360, 1.), (320, 1.42), (490, 1.05)):
            minor = _section_radius_um(nominal, aspect, np.arange(len(z)), z)
            sizes.extend((minor, minor*aspect))
        self.assertAlmostEqual(np.min(sizes), 300)
        self.assertAlmostEqual(np.max(sizes), 500)
        plant = make_training_plant()
        z = 48
        y, x = np.rint(plant.other[z]).astype(int)
        diameter = np.count_nonzero(plant.volume[z, y, x-7:x+8] >= 30)*VOXEL_UM
        self.assertLessEqual(abs(diameter/2 - 360), VOXEL_UM/2)

    def test_stake_mask_removes_the_support_without_changing_the_plant(self):
        plant = make_training_plant()

        def display(scale, shift_x=0):
            points = np.vstack([np.c_[np.full(6, z), stake_edges(z, scale) + [0, shift_x]]
                                for z in STAKE_SLICES])
            return plant.mask_stake(stake.fit_pair(points, plant.volume.shape))

        masked = display(1.09)
        self.assertTrue(np.all(plant.volume[plant.stake_voxels] > 100))
        fill = masked[plant.stake_voxels]
        self.assertLess(fill.max(), 30)
        self.assertAlmostEqual(fill.mean(), plant.background_noise[0], delta=.5)
        self.assertAlmostEqual(fill.std(), plant.background_noise[1], delta=.5)
        np.testing.assert_array_equal(masked, display(1.09))
        tissue = ~plant.stake_voxels & (plant.volume >= 30)
        np.testing.assert_array_equal(masked[tissue], plant.volume[tissue])
        with self.assertRaisesRegex(ValueError, "still visible"):
            display(.75)
        with self.assertRaisesRegex(ValueError, "cuts into the plant"):
            display(3, shift_x=-17)

    def test_home_and_full_navigation(self):
        app = QApplication.instance() or QApplication([])
        viewer = ViewerModel()
        host = Workspace(viewer)
        self.addCleanup(host.close)
        button = next(b for b in host.home.findChildren(QPushButton) if b.text() == "3D driving license")
        button.click()
        d = host.driving_license
        self.addCleanup(lambda: d.close() if host.driving_license is d else None)
        deadline = monotonic() + 8
        while d.step < 0 and monotonic() < deadline:
            QTest.qWait(40)
        self.assertEqual(d.step, 0)
        self.assertTrue(d.junction.visible)
        self.assertTrue(d.in_scene(d.project(COLLAR)))
        np.testing.assert_equal(d.companion.image.scale, (1, 1, 1))
        self.assertIs(d.companion.image.data, d.plant.volume)
        self.assertEqual(len(viewer.layers), 0)
        self.assertEqual(d.image.metadata["voxel_size_um"], dict.fromkeys("xyz", 75))
        s, xy = d.scene_native, d.xy_native

        def mouse(widget, kind, pos, button=Qt.NoButton, buttons=Qt.NoButton, mods=Qt.NoModifier):
            p = QPointF(*map(float, pos))
            QApplication.sendEvent(widget, QMouseEvent(
                kind, p, QPointF(widget.mapToGlobal(p.toPoint())), button, buttons, mods))
            QTest.qWait(15)

        def drag(a, b, button):
            mouse(s, QEvent.MouseButtonPress, a, button, button)
            for p in np.linspace(a, b, 7)[1:]:
                mouse(s, QEvent.MouseMove, p, buttons=button)
            mouse(s, QEvent.MouseButtonRelease, b, button)

        def click(widget, pos, mods=Qt.NoModifier):
            mouse(widget, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton, mods)
            mouse(widget, QEvent.MouseButtonRelease, pos, Qt.LeftButton, mods=mods)

        def wheel(widget, delta=120, mods=Qt.NoModifier):
            p = QPointF(widget.width()/2, widget.height()/2)
            QApplication.sendEvent(widget, QWheelEvent(
                p, QPointF(widget.mapToGlobal(p.toPoint())), QPoint(), QPoint(0, delta),
                Qt.NoButton, mods, Qt.NoScrollPhase, False))
            QTest.qWait(30)

        def next_step(number):
            self.assertTrue(d.next_button.isEnabled(), (d.title.text(), d.feedback.text(),
                d.camera.zoom, d.checkpoint[0]["zoom"], d.project(HOOK), s.width(), s.height()))
            if d.step < len(PRACTICE):
                self.assertIn(PRACTICE[d.step], d.feedback.text())
            else:
                self.assertNotIn("Click Next when you're ready.", d.feedback.text())
            d.next_button.click()
            self.assertEqual(d.step, number)

        mid = np.array([s.width()/2, s.height()/2])
        start = mid + [0, s.height()*.35]
        drag(start, start + mid - d.project(COLLAR), Qt.MiddleButton)
        next_step(1)
        for _ in range(5):
            drag(mid, mid + [s.width()*.21, 5], Qt.LeftButton)
            if d.passed:
                break
        next_step(2)
        for _ in range(5):
            if d.passed:
                break
            wheel(s)
        next_step(3)
        target = d.project(HOOK)
        mouse(s, QEvent.MouseMove, target)
        self.assertTrue(d.hover_label.isVisible())
        click(s, target, Qt.ShiftModifier)
        self.assertIn("blue frame", d.feedback.text())
        next_step(4)
        landing = d.z
        zoom = d.xy.camera.zoom
        initial_frame = d.companion.xy_bounds.copy()
        for _ in range(4):
            if d.passed:
                break
            wheel(xy)
        self.assertEqual(d.z, landing)
        self.assertGreater(d.xy.camera.zoom, zoom)
        self.assertLess(np.prod(np.diff(d.companion.xy_bounds, axis=0)),
                        np.prod(np.diff(initial_frame, axis=0)))
        next_step(5)
        QTest.qWait(40)  # The linked frame updates on the next XY draw.
        zoom = d.xy.camera.zoom
        zoomed_frame = d.companion.xy_bounds.copy()
        for _ in range(22):
            if d.passed:
                break
            wheel(xy, -120 if d.z < NEARBY_ROOTS_Z else 120, Qt.ControlModifier)
        self.assertAlmostEqual(d.xy.camera.zoom, zoom)
        self.assertNotEqual(d.z, landing)
        self.assertEqual(d.companion.point[0], d.z)
        np.testing.assert_allclose(d.companion.xy_bounds, zoomed_frame)
        d.reset_button.click()
        self.assertEqual(d.z, landing)
        for _ in range(22):
            if d.passed:
                break
            wheel(xy, -120 if d.z < NEARBY_ROOTS_Z else 120, Qt.ControlModifier)
        wheel(xy, -120, Qt.ControlModifier)
        self.assertEqual(d.z, NEARBY_ROOTS_Z + 1)
        next_step(6)
        self.assertEqual(d.z, NEARBY_ROOTS_Z)

        def xy_position(point):
            node = d.xy_view.canvas.layer_to_visual[d.image].node
            pos = node.get_transform("visual", "canvas").map((*point[::-1], 0))
            return pos[:2] / pos[3]

        wheel(xy, -120, Qt.ControlModifier)
        click(xy, xy_position(d.plant.twin[d.z]))
        self.assertFalse(d.next_button.isEnabled())
        wheel(xy, 120, Qt.ControlModifier)
        click(xy, xy_position(d.plant.other[d.z]))
        self.assertFalse(d.next_button.isEnabled())
        click(xy, xy_position(d.plant.twin[d.z]))
        next_step(STAKE_STEP)
        self.assertEqual(d.z, STAKE_SLICES[0])
        self.assertLess(d.project((100, 50, 120))[0], d.project(COLLAR)[0])
        for z in STAKE_SLICES:
            d.xy.dims.set_current_step(0, z)
            for yx in stake_edges(z):
                click(xy, xy_position(yx))
        self.assertTrue(d.stake_apply.isEnabled(), d.feedback.text())
        d.stake_undo.click()
        self.assertFalse(d.stake_apply.isEnabled())
        click(xy, xy_position(stake_edges(STAKE_SLICES[1])[-1]))
        d.stake_apply.click()
        deadline = monotonic() + 8
        while not d.passed and monotonic() < deadline:
            QTest.qWait(40)
        self.assertTrue(d.passed, d.feedback.text())
        self.assertLess(d.image.data[d.plant.stake_voxels].max(), 30)
        self.assertTrue(d.companion.masks)
        d.reset_button.click()
        self.assertIs(d.image.data, d.plant.volume)
        self.assertFalse(d.companion.masks)
        self.assertFalse(d.stake_apply.isEnabled())
        for z in STAKE_SLICES:
            d.xy.dims.set_current_step(0, z)
            for yx in stake_edges(z):
                click(xy, xy_position(yx))
        d.stake_apply.click()
        deadline = monotonic() + 8
        while not d.passed and monotonic() < deadline:
            QTest.qWait(40)
        next_step(EXAM_STEP)
        target = (EXAM_Z, *d.plant.twin[EXAM_Z])
        self.assertFalse(d.plant.on_exam_root(d.companion.voxel_at(d.project(target))))
        drag(mid, mid + [s.width()*.21, 5], Qt.LeftButton)
        click(s, d.project(target), Qt.ShiftModifier)
        self.assertTrue(d.exam_pick, d.feedback.text())
        for _ in range(25):
            if abs(d.z - EXAM_Z) <= 2:
                break
            wheel(xy, 120 if d.z > EXAM_Z else -120, Qt.ControlModifier)
        click(xy, xy_position(d.plant.twin[d.z]))
        self.assertIn("License earned", d.feedback.text())
        d.next_button.click()
        self.assertIsNone(host.driving_license)
        self.assertEqual(len(viewer.layers), 0)
