from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from rice_root_atlas_assistant.mosaic import export_mosaic
from rice_root_atlas_assistant.tiff_properties import voxel_size_um


class MosaicTests(unittest.TestCase):
    def test_registered_tiles_calibration_and_review_overrides(self):
        y, x = np.indices((96, 96))-48
        r = np.hypot(y, x)
        volume = np.array([z+np.select([r <= 6, r < 16, r <= 20], [170, 15, 110])
                           for z in range(12)], dtype=np.uint16)
        path = [[z, 48, 48] for z in range(2, 10)]
        editable = dict(geometry=[36, 36, 6, 36, 36, 20], dark_px=5, threshold=5,
                        inner_rim={"percent": 80}, annotations={"1": [36*72+45],
                                                              "3": [36*72+46]})
        roots = [("auto", dict(path=path, review={"path": True})),
                 ("excluded", dict(path=path, review={"stele": True})),
                 ("short", dict(path=path[:3], review={"path": True}, anatomy={"2": editable}))]
        sizes = dict(z=4., y=3., x=3.)
        with TemporaryDirectory() as tmp:
            for reverse in (False, True):
                folder = export_mosaic(tmp, volume, roots, sizes, 50, tip_first=reverse)
                files = sorted(folder.iterdir())
                self.assertEqual(len(files), 2)
                for file in files:
                    self.assertEqual(voxel_size_um(file), sizes)
                    with tifffile.TiffFile(file) as tif:
                        self.assertEqual(tif.series[0].axes, "ZYX")
                        self.assertEqual(len(tif.pages), 8)
                        self.assertEqual(tif.pages[0].compression, 1)
                        self.assertNotIn("excluded", tif.imagej_metadata["Info"])
                with tifffile.TiffFile(files[0]) as tif:
                    self.assertEqual(tif.imagej_metadata["Ranges"], (0., 5.))
                    self.assertEqual(tif.imagej_metadata["max"], 5.)
                    labels = tif.asarray()
                raw = tifffile.imread(files[1])
                self.assertEqual(raw.shape, (8, 72, 144))
                self.assertEqual(raw.shape, labels.shape)
                self.assertFalse(raw[3:, :, 72:].any())
                self.assertFalse(labels[3:, :, 72:].any())
                self.assertEqual(raw[0, 36, 36], 179 if reverse else 172)
                self.assertEqual(raw[0, 36, 108], 174 if reverse else 172)
                np.testing.assert_array_equal(labels[0, 36, [36, 46, 54, 60]], [2, 1, 4, 0])
                z = 0 if reverse else 2
                np.testing.assert_array_equal(labels[z, 36, 116:120], [5, 1, 0, 5])

    def test_anisotropic_path_and_cancel_cleanup(self):
        volume = np.broadcast_to(np.arange(90, dtype=np.uint8), (80, 80, 90))
        roots = [("x", dict(path=[[40, 40, x] for x in range(40, 49)], review={"path": True}))]
        with TemporaryDirectory() as tmp:
            def cancel(_):
                raise ValueError("cancelled")
            with self.assertRaisesRegex(ValueError, "cancelled"):
                export_mosaic(tmp, volume, roots, {}, 10, progress=cancel)
            self.assertFalse(list(Path(tmp).iterdir()))
            folder = export_mosaic(tmp, volume, roots, dict(x=1., y=1., z=2.), 10, tip_first=True)
            raw = tifffile.imread(folder/"unrolled.tif")
            np.testing.assert_array_equal(raw[:, 36, 36], [48, 46, 44, 42, 40])
            self.assertFalse(tifffile.imread(folder/"anatomy.tif").any())
