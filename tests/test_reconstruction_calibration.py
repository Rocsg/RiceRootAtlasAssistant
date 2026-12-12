from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from rice_root_atlas_assistant.imagej_export import export_imagej
from rice_root_atlas_assistant.tiff_properties import voxel_size_um


XML = """<unireconstruction><conebeam>
<volume_acquisition><voxelSize X="1" Y="1" Z="1"/></volume_acquisition>
<volume><size X="7" Y="6" Z="5"/><voxelSize X="0.011" Y="0.012" Z="0.013"/></volume>
</conebeam></unireconstruction>"""


class ReconstructionCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "plant" / "scan.tif"
        self.image.parent.mkdir()
        self.data = np.arange(210, dtype=np.uint16).reshape(5, 6, 7)
        tifffile.imwrite(self.image, self.data, photometric="minisblack", compression="deflate")
        self.named = self.root / "Z_Metadata" / "scan_unireconstruction.xml"
        self.named.parent.mkdir()
        self.named.write_text(XML)

    def test_roundtrip_imagej_without_sidecar_and_without_modifying_input(self):
        before = self.image.read_bytes()
        self.assertEqual(voxel_size_um(self.image), dict(x=11, y=12, z=13))
        dest = self.root / "calibrated.tif"
        export_imagej(self.image, dest)
        self.named.unlink()
        with tifffile.TiffFile(dest) as tif:
            self.assertTrue(tif.is_imagej)
            self.assertEqual(tif.imagej_metadata["unit"], "um")
            self.assertEqual(tif.imagej_metadata["spacing"], 13)
            np.testing.assert_array_equal(tif.asarray(), self.data)
        for axis, value in voxel_size_um(dest).items():
            self.assertAlmostEqual(value, dict(x=11, y=12, z=13)[axis])
        with self.assertRaises(FileExistsError):
            export_imagej(self.image, self.image)
        self.assertEqual(self.image.read_bytes(), before)

    def test_partial_header_priority_and_conflict(self):
        tifffile.imwrite(self.image, self.data, imagej=True, metadata=dict(axes="ZYX", unit="um"),
                         resolution=(1/11, 1/12))
        self.assertAlmostEqual(voxel_size_um(self.image)["z"], 13)
        self.named.write_text(XML.replace("0.011", "0.010"))
        with self.assertLogs("rice_root_atlas_assistant.tiff_properties", "WARNING"):
            self.assertNotIn("z", voxel_size_um(self.image))

    def test_generic_and_ambiguous_or_damaged_sidecars(self):
        generic = self.named.rename(self.image.with_name("unireconstruction.xml"))
        self.assertEqual(voxel_size_um(self.image), dict(x=11, y=12, z=13))
        for contents in ("<bad", XML.replace('X="7"', 'X="8"'), XML.replace("0.012", "-1")):
            generic.write_text(contents)
            with self.assertLogs("rice_root_atlas_assistant.tiff_properties", "WARNING"):
                self.assertEqual(voxel_size_um(self.image), {})
        generic.write_text(XML)
        self.image.with_name("other.tiff").touch()
        with self.assertLogs("rice_root_atlas_assistant.tiff_properties", "WARNING"):
            self.assertEqual(voxel_size_um(self.image), {})
