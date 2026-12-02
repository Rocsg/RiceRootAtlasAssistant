import os
from pathlib import Path
from time import monotonic
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import tifffile

from rice_root_atlas_assistant.ray_pick import brightest_voxel, overview_masks


class RayTests(unittest.TestCase):
    def test_only_reads_crossed_cells_including_short_corner_crossing(self):
        class CheckedVolume:
            shape = (10000, 10000, 10000)

            def __getitem__(self, key):
                z, y, x = key
                np.testing.assert_array_equal(z, [9998, 9998, 9999, 9999])
                np.testing.assert_array_equal(y, [0, 1, 1, 2])
                np.testing.assert_array_equal(x, [8]*4)
                return np.array([1, 9, 3, 4])

        hit = brightest_voxel(CheckedVolume(), [9998, .01, 8], [1, 1, 0])
        np.testing.assert_array_equal(hit, [9998, 1, 8])

    def test_mask_extension_and_nearest_tie(self):
        v = np.zeros((13, 5, 5))
        v[:, 2, 2] = [8, 0, 0, 9, 0, 0, 0, 0, 0, 9, 0, 0, 8]
        mask = dict(nodes=[[2, 2, 2], [10, 2, 2]], axes=np.eye(2), radii=[1, 1])
        def pick(masks):
            return brightest_voxel(v, [20, 2, 2], [-1, 0, 0], masks)
        np.testing.assert_array_equal(pick([]), [9, 2, 2])
        np.testing.assert_array_equal(pick([mask]), [12, 2, 2])
        self.assertIsNone(pick(overview_masks([mask], 13, True)))
        self.assertEqual(len(mask["nodes"]), 2)

    def test_tilted_extension_used_for_ray_picking(self):
        v = np.zeros((21, 40, 40), np.uint8)
        v[0, 10, 20] = 100
        v[20, 20, 16] = 100
        mask = dict(nodes=[[5, 12.5, 19], [15, 17.5, 17]],
                    axes=np.eye(2), radii=[1, 1])
        extended = overview_masks([mask], len(v), True)
        np.testing.assert_allclose(extended[0]["nodes"], [[0, 10, 20], *mask["nodes"], [20, 20, 16]])
        for z, y, x in ([0, 10, 20], [20, 20, 16]):
            self.assertIsNotNone(brightest_voxel(v, [z, y, x], [0, 1, 0], [mask]))
            self.assertIsNone(brightest_voxel(v, [z, y, x], [0, 1, 0], extended))
        self.assertEqual(len(mask["nodes"]), 2)
        self.assertIs(overview_masks([mask], len(v), False)[0], mask)

    def test_extension_estimates_each_end_and_handles_one_node(self):
        nodes = [[z, 10 + z/2, 20] for z in range(5, 61, 5)]
        nodes[-1] = [60, 42, 20]
        mask = dict(nodes=nodes, axes=np.eye(2), radii=[1, 1])
        extended = overview_masks([mask], 71, True)[0]["nodes"]
        self.assertAlmostEqual(extended[0][1], 10)
        self.assertGreater(extended[-1][1], 47)
        self.assertLess(extended[-1][1], 49)
        one = dict(mask, nodes=[[5, 12, 20]])
        self.assertEqual(overview_masks([one], 11, True)[0]["nodes"],
                         [[0, 12, 20], [5, 12, 20], [10, 12, 20]])

    def test_background_and_invalid_rays(self):
        v = np.array([0., -1., np.inf, np.nan]).reshape(4, 1, 1)
        self.assertIsNone(brightest_voxel(v, [-5, 0, 0], [1, 0, 0]))
        v[:] = 42
        for origin, direction in (([5, 0, 0], [1, 0, 0]), ([0, 1, 0], [1, 0, 0]),
                                  ([0, 0, 0], [0, 0, 0]), ([np.nan, 0, 0], [1, 0, 0])):
            self.assertIsNone(brightest_voxel(v, origin, direction))


@unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),
                     "Requires a Qt/OpenGL display")
class CanvasPickTests(unittest.TestCase):
    def test_shift_click_projected_tiff_voxel(self):
        from napari.components import ViewerModel
        from qtpy.QtCore import QPoint, Qt
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QApplication
        from rice_root_atlas_assistant.views import Companion
        from rice_root_atlas_assistant.widget import Assistant

        app = QApplication.instance() or QApplication([])
        source = Path.cwd()/f".ray-test-{uuid4().hex}.tif"
        self.addCleanup(source.unlink, missing_ok=True)
        target = np.array([17, 14, 29])
        volume = np.zeros((40, 42, 54), dtype=np.uint16)
        volume[tuple(target)] = 43000
        tifffile.imwrite(source, volume)
        assistant = Assistant(ViewerModel())
        self.addCleanup(assistant.close)
        with patch.object(Companion, "request_overview"):
            assistant.load(source)
        c = assistant.companion
        self.addCleanup(c.close)
        c.resize(820,820)
        app.processEvents()
        c.building_revision, c.building_fine, c.build_started = c.revision, False, monotonic()
        c.set_overview(volume[::6, ::6, ::6])  # target absent from rendered image
        assistant.marker.add([2, 3, 4])
        camera = c.scene.camera
        camera.angles, camera.zoom, camera.center = (27, 17, -32), 6, (20, 22, 22)
        for perspective in (0, 35):
            camera.perspective = perspective
            app.processEvents()
            native = c.canvas.canvas.native
            native.grabFramebuffer()
            # Project through the *scaled image* visual, independent of picking.
            transform = c.canvas.canvas.layer_to_visual[c.image].node.get_transform("visual", "canvas")
            p = transform.map(target[::-1] / 6)
            xy = QPoint(*np.rint(p[:2]/p[3]).astype(int))
            self.assertTrue(native.rect().contains(xy))
            QTest.mouseClick(native, Qt.LeftButton, Qt.ShiftModifier, xy)
            self.assertEqual(len(assistant.marker.data), 1)
            np.testing.assert_array_equal(assistant.marker.data[-1], target)
            self.assertEqual(assistant.viewer.dims.current_step[0], target[0])
            np.testing.assert_array_equal(assistant.viewer.camera.center, target)
            np.testing.assert_array_equal(camera.center, target)
            for section in c.sections:
                np.testing.assert_array_equal(section.point, target)
                rect = section.target()
                row, col = target[[0, section.axis]] - section.origin
                screen = (rect.x()+(col+.5)*rect.width()/section.image.width(),
                          rect.y()+(row+.5)*rect.height()/section.image.height())
                np.testing.assert_allclose(screen,(section.width()/2,section.height()/2),atol=1)
            self.assertIsNone(assistant.proposal)

        # The target is now under the cyan landmark. Neither that overlay nor
        # the previously built overview may override the current stake mask.
        c.masks = [dict(nodes=[[19, 14, 29], [21, 14, 29]], axes=np.eye(2), radii=[2, 2])]
        before = assistant.marker.data.copy()
        QTest.mouseClick(native, Qt.LeftButton, Qt.ShiftModifier, xy)
        QTest.mouseClick(native, Qt.LeftButton, Qt.NoModifier, xy)
        QTest.mouseClick(native, Qt.LeftButton, Qt.ShiftModifier, QPoint(1, 1))
        np.testing.assert_array_equal(assistant.marker.data, before)
        c.masks = []
        QTest.mousePress(native, Qt.LeftButton, Qt.ShiftModifier, xy)
        end = xy + QPoint(20, 12)
        QTest.mouseMove(native, end)
        QTest.mouseRelease(native, Qt.LeftButton, Qt.ShiftModifier, end)
        np.testing.assert_array_equal(assistant.marker.data, before)
