import os
import unittest
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant.shoot_zone import estimate, outline


class ShootZoneTests(unittest.TestCase):
    def test_tilt_intersection_and_first_500_native_slices(self):
        volume = np.zeros((650, 140, 140), dtype=np.uint8)
        yy, xx = np.ogrid[:140, :140]
        for z in range(101, 650):
            y, x = (35 + .10 * (z - 100), 45 + .06 * (z - 100)) if z <= 600 else (110, 110)
            volume[z][(yy-y)**2 + (xx-x)**2 < 7**2] = 180
            volume[z][(yy-115)**2 + (xx-20)**2 < 9**2] = 220
        mask = dict(nodes=[[0, 115, 20], [649, 115, 20]], axes=np.eye(2), radii=[10, 10])
        annotation = dict(t0_zyx=[50, 30, 40], z=100, voxel_um=100.)
        point, direction = estimate(volume, annotation, [mask], (0, 255), None, cancelled=Event())
        np.testing.assert_allclose(direction / direction[0], [1, .10, .06], atol=.004)
        np.testing.assert_allclose(point, [100, 35, 43], atol=.2)
        self.assertGreater(np.dot(np.array([101, 35, 43]) - point, direction), 0)
        self.assertLess(np.dot(np.array([99, 35, 43]) - point, direction), 0)

    def test_short_scan_is_used_if_sufficient_and_empty_data_is_rejected(self):
        volume = np.zeros((50, 40, 40), dtype=np.uint8)
        volume[11:, 15:25, 16:26] = 180
        annotation = dict(t0_zyx=[5, 20, 20], z=10, voxel_um=100.)
        point, direction = estimate(volume, annotation, [], (0, 255), None, cancelled=Event())
        np.testing.assert_allclose(point, [10, 20, 20])
        np.testing.assert_allclose(direction, [1, 0, 0], atol=1e-10)
        with self.assertRaisesRegex(ValueError, "Too few slices"):
            estimate(np.zeros_like(volume), annotation, [], (0, 255), None, cancelled=Event())
        with self.assertRaisesRegex(ValueError, "Fewer than 8"):
            estimate(volume, dict(annotation, z=45), [], (0, 255), None, cancelled=Event())

    def test_cancel_and_plane_outline(self):
        cancel = Event()
        cancel.set()
        annotation = dict(t0_zyx=[0, 10, 10], z=10, voxel_um=100.)
        self.assertIsNone(estimate(np.zeros((40, 30, 30)), annotation, [], (0, 255), None, cancelled=cancel))
        normal = np.array([1., .2, -.1])
        normal /= np.linalg.norm(normal)
        point = np.array([12., 10., 10.])
        boundary, axis = outline(point, normal, (40, 30, 30))
        np.testing.assert_allclose((boundary - point) @ normal, 0, atol=1e-7)
        np.testing.assert_allclose(np.cross(axis - point, normal), 0, atol=1e-7)
        self.assertTrue(np.all(boundary >= 0))
        self.assertTrue(np.all(boundary <= [39, 29, 29]))

    def test_only_current_confirmed_wizard_annotation_is_used(self):
        from rice_root_atlas_assistant.widget import Assistant

        annotation = dict(t0_zyx=[5, 20, 20], z=10, voxel_um=100.)
        companion = Mock()
        editor = SimpleNamespace(
            companion=companion, loaded_state=dict(junction_slot=1, talles=[[5, 20, 20]]),
            fit_fields=[Mock()], stakes=["stake"], background_noise=[0, 1],
            image=SimpleNamespace(contrast_limits=(0, 255)))
        editor.fit_fields[0].value.return_value = 100.
        Assistant.sync_shoot_zone(editor)
        self.assertIsNone(companion.set_shoot_zone.call_args.args[0])
        editor.loaded_state["shoot_transition"] = annotation
        Assistant.sync_shoot_zone(editor)
        self.assertEqual(companion.set_shoot_zone.call_args.args[0], annotation)
        editor.loaded_state["talles"] = [[6, 20, 20]]
        Assistant.sync_shoot_zone(editor)
        self.assertIsNone(companion.set_shoot_zone.call_args.args[0])
        editor.loaded_state["talles"] = [[5, 20, 20]]
        editor.fit_fields[0].value.return_value = 101.
        Assistant.sync_shoot_zone(editor)
        self.assertIsNone(companion.set_shoot_zone.call_args.args[0])

    @unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"), "Requires OpenGL")
    def test_real_render_changes_only_when_zone_is_enabled_in_atlas_mode(self):
        from qtpy.QtGui import QImage
        from qtpy.QtWidgets import QApplication
        from rice_root_atlas_assistant.views import Companion

        app = QApplication.instance() or QApplication([])
        volume = np.zeros((48, 48, 48), np.uint8)
        volume[4:44, 13:35, 13:35] = 100
        with patch.object(Companion, "request_overview"), patch.object(Companion, "start_shoot_zone"):
            c = Companion(None, volume, (0, 255), full_resolution=True)
            c.set_shoot_zone(dict(t0_zyx=[20, 24, 24], z=24, voxel_um=400.), [], None, (0, 255))
        self.addCleanup(c.dispose)
        c.show()
        c.building_revision, c.building_fine, c.build_started = c.revision, True, monotonic()
        c.set_overview(volume)
        c.scene.camera.angles = (0, 0, 90)
        c.scene.camera.center = (24, 24, 24)
        app.processEvents()

        def frame():
            image = c.canvas.canvas.native.grabFramebuffer().convertToFormat(QImage.Format_RGBA8888)
            bits = image.bits()
            if hasattr(bits, "setsize"):
                bits.setsize(image.sizeInBytes())
            return np.frombuffer(bits, np.uint8).reshape(image.height(), image.width(), 4).copy()

        original = frame()
        c.zone = (np.array([24., 24., 24.]), np.array([1., 0., 0.]))
        c.update_rendering()
        app.processEvents()
        colored = frame()
        self.assertGreater(np.abs(colored.astype(int) - original.astype(int)).sum(), 1000)
        c.zone_toggle.setChecked(False)
        app.processEvents()
        np.testing.assert_array_equal(frame(), original)
        c.zone_toggle.setChecked(True)
        c.mode.setCurrentIndex(c.mode.findData("translucent"))
        app.processEvents()
        other_mode = frame()
        c.zone_toggle.setChecked(False)
        app.processEvents()
        np.testing.assert_array_equal(frame(), other_mode)

        c.mode.setCurrentIndex(c.mode.findData("atlas"))
        for low, high, should_change in ((4, 13, False), (30, 44, True)):
            block = np.zeros_like(volume)
            block[low:high, 13:35, 13:35] = 100
            c.image.data = block
            c.zone_toggle.setChecked(False)
            app.processEvents()
            without = frame()
            c.zone_toggle.setChecked(True)
            app.processEvents()
            with_zone = frame()
            difference = np.abs(with_zone.astype(int) - without.astype(int)).sum()
            if should_change:
                self.assertGreater(difference, 1000)
                self.assertGreater(with_zone[:, :, 1].sum(), with_zone[:, :, 0].sum())
            else:
                self.assertEqual(difference, 0)

        block = np.zeros_like(volume)
        block[20:29, 13:35, 13:35] = 100
        c.image.data = block
        green = []
        for plane_z in (40, 33, 28, 18):
            c.zone = (np.array([plane_z, 24., 24.]), np.array([1., 0., 0.]))
            c.update_rendering()
            app.processEvents()
            rgb = frame()[:, :, :3].sum(axis=(0, 1), dtype=float)
            green.append(rgb[1] - rgb[0])
        self.assertGreater(green[3] - green[0], 100, green)
        self.assertGreater(green[1], green[0], green)
        blend = (green[2] - green[0]) / (green[3] - green[0])
        self.assertTrue(.05 < blend < .95, green)

        c.zone = (np.array([14., 24., 24.]), np.array([1., 0., 0.]))
        c.update_rendering()
        tones = []
        for intensity in (50, 90, 150):
            block = np.zeros_like(volume)
            block[30:44, 13:35, 13:35] = intensity
            c.image.data = block
            app.processEvents()
            rgb = frame()[:, :, :3].sum(axis=(0, 1), dtype=float)
            tones.append(rgb / rgb.sum())
        self.assertGreater(tones[0][0] - tones[1][0], .03, tones)
        self.assertGreater(tones[1][1] - tones[0][1], .02, tones)
        self.assertGreater(tones[2][2] - tones[1][2], .03, tones)

        c.zone = (np.array([24., 24., 24.]), np.array([1., 0., 0.]))
        c.image.scale = (6, 6, 6)
        for low, high, should_change in ((1, 2, False), (5, 7, True)):
            block = np.zeros((8, 8, 8), np.uint8)
            block[low:high, 2:6, 2:6] = 100
            c.image.data = block
            c.zone_toggle.setChecked(False)
            app.processEvents()
            without = frame()
            c.zone_toggle.setChecked(True)
            app.processEvents()
            difference = np.abs(frame().astype(int) - without.astype(int)).sum()
            if should_change:
                self.assertGreater(difference, 1000)
            else:
                self.assertEqual(difference, 0)

    def test_no_boundary_or_stale_result_never_enables_coloring(self):
        from qtpy.QtWidgets import QApplication
        from rice_root_atlas_assistant.views import Companion

        app = QApplication.instance() or QApplication([])
        with patch.object(Companion, "request_overview"), patch.object(Companion, "start_shoot_zone") as start:
            c = Companion(None, np.zeros((50, 30, 30), np.uint8), (0, 255))
            self.addCleanup(c.dispose)
            c.set_shoot_zone(None, [], None, (0, 255))
            start.assert_not_called()
            annotation = dict(t0_zyx=[5, 15, 15], z=None, voxel_um=100.)
            c.set_shoot_zone(annotation, [], None, (0, 255))
            start.assert_not_called()
            annotation["z"] = 10
            c.set_shoot_zone(annotation, [], None, (0, 255))
            start.assert_called_once()
            c.zone_building_revision = c.zone_revision
            c.set_shoot_zone(None, [], None, (0, 255))
            c.shoot_zone_ready((np.array([10., 15., 15.]), np.array([1., 0., 0.])))
            self.assertIsNone(c.zone)
            self.assertFalse(c.zone_toggle.isEnabled())

    def test_worker_updates_to_the_latest_annotation(self):
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QApplication
        from rice_root_atlas_assistant.views import Companion

        app = QApplication.instance() or QApplication([])
        volume = np.zeros((80, 40, 40), np.uint8)
        volume[:, 14:26, 14:26] = 180
        with patch.object(Companion, "request_overview"):
            c = Companion(None, volume, (0, 255))
        self.addCleanup(c.dispose)
        annotation = dict(t0_zyx=[5, 20, 20], z=10, voxel_um=100.)
        c.set_shoot_zone(annotation, [], None, (0, 255))
        c.set_shoot_zone(dict(annotation, z=20), [], None, (0, 255))
        deadline = monotonic() + 10
        while c.zone_worker is not None and monotonic() < deadline:
            QTest.qWait(20)
        self.assertIsNone(c.zone_worker, "Shoot axis worker did not finish")
        self.assertIsNotNone(c.zone, c.zone_status.text())
        np.testing.assert_allclose(c.zone[0], [20, 20, 20], atol=1e-8)
        c.set_shoot_zone(None, [], None, (0, 255))
        self.assertIsNone(c.zone)


if __name__ == "__main__":
    unittest.main()
