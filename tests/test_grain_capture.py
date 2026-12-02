import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import tifffile

from rice_root_atlas_assistant.grain import ellipsoid, sphere
from rice_root_atlas_assistant.grain_capture import export_capture
from rice_root_atlas_assistant.grain_training import PATCH
from rice_root_atlas_assistant.wizard_panel import PlantWizard


class GrainCaptureTests(unittest.TestCase):
    def test_capture_preserves_native_pixels_and_draws_the_saved_mesh(self):
        z, y, x = np.ogrid[:48, :48, :48]
        volume = np.broadcast_to(np.where((y-24)**2+(x-24)**2+(z-24)**2 < 64, 900, 0),
                                 (48,)*3).astype(np.uint16)
        vertices, _ = ellipsoid([24, 24, 24], [8, 8, 8], [0, 0, 0])
        record = dict(vertices_zyx=vertices.tolist(), faces=sphere()[1].tolist(),
                      supported=[True]*300, t0_zyx=[46, 24, 24], voxel_um=160)
        with TemporaryDirectory() as temp:
            log = Mock()
            screenshot = Mock()
            folder = export_capture(volume, record, source=Path("scan.tif"), masks=[], noise=None,
                                    limits=(0, 900), screenshot=screenshot, log=log, root=Path(temp))
            meta = json.loads((folder/"annotation.json").read_text())
            self.assertEqual(meta["annotation"], record)
            screenshot.assert_called_once_with(folder/"vue_3D.png")
            lo, hi = meta["native_origin_zyx"], meta["native_stop_zyx"]
            np.testing.assert_array_equal(tifffile.imread(folder/"CT_natif.tif"),
                                          volume[tuple(slice(a, b) for a, b in zip(lo, hi))])
            review = tifffile.imread(folder/"contour_natif_XY.tif")
            width = hi[2]-lo[2]
            cyan = np.all(review[24-lo[0], :, width:] == [0, 255, 255], axis=-1)
            yy, xx = np.where(cyan)
            radii = np.hypot(yy+lo[1]-24, xx+lo[2]-24)
            self.assertGreater(len(radii), 35)
            np.testing.assert_allclose(radii, 8, atol=1)
            with tifffile.TiffFile(folder/"patch_reseau.tif") as tif:
                self.assertEqual(tif.series[0].axes, "ZCYX")
                self.assertEqual(tif.series[0].shape, (PATCH, 3, PATCH, PATCH))
                self.assertEqual(tif.series[0].dtype, np.dtype("float32"))
                _, zz, yy, xx = np.where(np.moveaxis(tif.asarray()[:, 1:2] >= .5, 1, 0))
                step = meta["network_pitch_um"]/record["voxel_um"]
                native = np.array([zz, yy, xx]).T*step + meta["network_origin_native_zyx"]
                np.testing.assert_allclose(native.mean(axis=0), [24, 24, 24], atol=.2)
                self.assertLessEqual(np.linalg.norm(native-24, axis=1).max(), 8)
            self.assertTrue((folder/"contour_reseau_XY.tif").is_file())
            self.assertIn(str(folder), log.call_args.args[0])

    def test_export_is_opt_in_and_happens_after_confirmation(self):
        wizard = Mock(stage="grain")
        wizard.grain_capture.isChecked.return_value = True
        record = wizard.grain_views.annotation.return_value
        PlantWizard.commit(wizard)
        self.assertEqual(wizard.mock_calls, [
            call.grain_views.annotation(), call.editor.save_wizard_state(grain_surface=record),
            call.grain_capture.isChecked(), call.export_grain_capture(record), call.accept(),
        ])
        wizard.reset_mock()
        wizard.grain_capture.isChecked.return_value = False
        PlantWizard.commit(wizard)
        wizard.export_grain_capture.assert_not_called()
        with patch.object(wizard.editor, "save_wizard_state", side_effect=OSError("disk full")):
            wizard.grain_capture.isChecked.return_value = True
            PlantWizard.commit(wizard)
            wizard.export_grain_capture.assert_not_called()
