import os
import unittest
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import ConvexHull

from rice_root_atlas_assistant.grain_mask import display_mask


class GrainMaskTests(unittest.TestCase):
    def test_only_confirmed_current_grain_enables_color(self):
        from rice_root_atlas_assistant.widget import Assistant

        grain = dict(status="confirmed", t0_zyx=[8, 9, 10], voxel_um=100.)
        state = dict(junction_slot=1, talles=[[8, 9, 10]], grain_surface=grain)
        companion = Mock()
        editor = SimpleNamespace(loaded_state=state, companion=companion,
                                 fit_fields=[Mock(**{"value.return_value": 100.})])
        Assistant.sync_grain_zone(editor)
        companion.set_grain_zone.assert_called_with(grain)
        for invalid in (None, dict(grain, status="not_identifiable"),
                        dict(grain, t0_zyx=[7, 9, 10]), dict(grain, voxel_um=101.)):
            state["grain_surface"] = invalid
            Assistant.sync_grain_zone(editor)
            companion.set_grain_zone.assert_called_with(None)

    def test_mask_covers_grain_and_strict_euclidean_neighborhood(self):
        vertices = np.array(list(np.ndindex(2, 2, 2))) * [6, 8, 10] + [4, 6, 8]
        record = dict(vertices_zyx=vertices, faces=ConvexHull(vertices).simplices, voxel_um=125.)
        shape = (19, 24, 29)
        mask, origin, step = display_mask(record, shape, cancelled=Event())
        self.assertEqual(step, 1)
        a = origin.astype(int)
        b = a + mask.shape
        coords = np.ogrid[tuple(slice(lo, hi) for lo, hi in zip(a, b))]
        squared = sum(np.maximum(np.maximum(lo-axis, axis-hi), 0)**2
                      for axis, lo, hi in zip(coords, vertices.min(0), vertices.max(0)))
        np.testing.assert_array_equal(mask, np.where(squared * 125**2 < 500**2, 255, 0))

    @unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"), "Requires OpenGL")
    def test_region_palettes_are_local_and_can_be_removed(self):
        from qtpy.QtGui import QImage
        from qtpy.QtWidgets import QApplication

        from rice_root_atlas_assistant.views import Companion

        app = QApplication.instance() or QApplication([])
        volume = np.zeros((48, 48, 48), np.uint8)
        with patch.object(Companion, "request_overview"):
            companion = Companion(None, volume, (0, 255), full_resolution=True)
        self.addCleanup(companion.dispose)
        companion.show()
        companion.building_revision = companion.revision
        companion.building_fine, companion.build_started = True, monotonic()
        companion.set_overview(volume)
        companion.scene.camera.angles = (0, 0, 90)
        companion.scene.camera.center = (24, 24, 24)
        companion.landmark.visible = False

        def frame():
            app.processEvents()
            image = companion.canvas.canvas.native.grabFramebuffer().convertToFormat(QImage.Format_RGBA8888)
            bits = image.bits()
            if hasattr(bits, "setsize"):
                bits.setsize(image.sizeInBytes())
            return np.frombuffer(bits, np.uint8).reshape(image.height(), image.width(), 4).copy()

        mask = np.full((17, 26, 28), 255, dtype=np.uint8)
        for z, changed in ((4, False), (23, True)):
            block = volume.copy()
            block[z:z+9, 14:36, 12:36] = 90
            companion.image.data = block
            original = frame()
            companion.grain_zone_ready((mask, np.array([19, 12, 10]), 1))
            recolored = frame()
            if changed:
                self.assertGreater(np.abs(recolored.astype(int) - original.astype(int)).sum(), 100)
                companion.mode.setCurrentIndex(companion.mode.findData("translucent"))
                frame()
                companion.mode.setCurrentIndex(companion.mode.findData("atlas"))
                np.testing.assert_array_equal(frame(), recolored)
            else:
                np.testing.assert_array_equal(recolored, original)
            companion.grain_region = None
            companion.update_volume_lighting()
            np.testing.assert_array_equal(frame(), original)

        from rice_root_atlas_assistant.junction_mask import annotation

        junction = annotation(np.ones((8, 13, 14), dtype=bool), [19, 12, 10], 2,
                              [23, 24, 24], 100, None, set())
        for z, changed in ((0, False), (23, True)):
            block = volume.copy()
            block[z:z+9, 14:36, 12:36] = 90
            companion.image.data = block
            original = frame()
            companion.set_junction_zone(junction)
            recolored = frame()
            if changed:
                # The junction adds blue to the base ochre to make it closer to white.
                self.assertGreater(int(recolored[:, :, 2].sum()) - int(original[:, :, 2].sum()), 100)
                np.testing.assert_array_equal(recolored[:, :, 3], original[:, :, 3])
                companion.grain_zone_ready((mask, np.array([19, 12, 10]), 1))
                grain_first = frame()
                companion.set_junction_zone(None)
                np.testing.assert_array_equal(frame(), grain_first)
                companion.grain_region = None
                companion.update_volume_lighting()
            else:
                np.testing.assert_array_equal(recolored, original)
            companion.set_junction_zone(None)
            np.testing.assert_array_equal(frame(), original)

        companion.zone_request = (volume, {"voxel_um": 500.}, (), (0, 255), None)
        companion.zone = (np.array([10., 24., 24.]), np.array([1., 0., 0.]))
        companion.update_volume_lighting()
        green = frame()
        companion.set_junction_zone(junction)
        np.testing.assert_array_equal(frame(), green)

        # With 0.5 mm voxels, the blend occupies five voxels below the plane.
        companion.zone = (np.array([32., 24., 24.]), np.array([1., 0., 0.]))
        companion.update_volume_lighting()
        blended = frame()
        np.testing.assert_array_equal(blended[:, :, 3], green[:, :, 3])
        companion.zone = (np.array([37., 24., 24.]), np.array([1., 0., 0.]))
        companion.update_volume_lighting()
        white = frame()
        self.assertLess(int(green[:, :, 0].sum()) + 100, int(blended[:, :, 0].sum()))
        self.assertLess(int(blended[:, :, 0].sum()) + 100, int(white[:, :, 0].sum()))
        companion.zone_toggle.setChecked(False)
        np.testing.assert_array_equal(frame(), white)

        model = dict(nodes=[[19, 24, 24], [35, 24, 24]], radii=[22, 22],
                     axes=[[1, 0], [0, 1]])
        companion.set_stake_color([model],500.)
        gray = frame()
        self.assertGreater(np.abs(gray.astype(int) - white.astype(int)).sum(), 100)
        np.testing.assert_array_equal(gray[:, :, 3], white[:, :, 3])
        companion.zone_toggle.setChecked(True)
        companion.zone = (np.array([10., 24., 24.]), np.array([1., 0., 0.]))
        companion.update_volume_lighting()
        np.testing.assert_array_equal(frame(), gray)
        overlap = np.ones(volume.shape,np.uint8)
        overlap[:,:,:24] = 2
        overlap[:,:,:10] = 5
        companion.set_brush_region("overlap", (overlap,np.zeros(3),1))
        companion.grain_zone_ready((mask,np.array([19,12,10]),1))
        np.testing.assert_array_equal(frame(),gray)
        companion.set_brush_region(None,None)
        companion.grain_region = None
        companion.set_stake_color([],500.)
        np.testing.assert_array_equal(frame(), green)
        tissue = np.ones(volume.shape, np.uint8)
        companion.set_brush_region("junction", (tissue.copy(), np.zeros(3), 1))
        brush_junction = frame()
        tissue.fill(2)
        companion.set_brush_region("tiller", (tissue, np.zeros(3), 1))
        np.testing.assert_array_equal(frame(), green)
        self.assertGreater(int(brush_junction[:,:,0].sum()),int(green[:,:,0].sum())+100)
        np.testing.assert_array_equal(brush_junction[:,:,3],green[:,:,3])
        companion.set_brush_region("native root", (np.full(volume.shape,5,np.uint8),np.zeros(3),1))
        np.testing.assert_array_equal(frame(),original)
        mixed = np.full(volume.shape,2,np.uint8)
        mixed[:,:,:24] = 5
        companion.set_brush_region("root edge", (mixed,np.zeros(3),1))
        blended = frame()
        self.assertFalse(np.array_equal(blended,green))
        np.testing.assert_array_equal(blended[:,:,3],green[:,:,3])
        mixed[:,:,:24] = 1
        companion.set_brush_region("junction/tiller transition", (mixed,np.zeros(3),1))
        blended = frame()
        self.assertFalse(np.array_equal(blended,green))
        self.assertFalse(np.array_equal(blended,brush_junction))
        np.testing.assert_array_equal(blended[:,:,3],green[:,:,3])
        companion.set_brush_region(None,None)
        np.testing.assert_array_equal(frame(),green)
