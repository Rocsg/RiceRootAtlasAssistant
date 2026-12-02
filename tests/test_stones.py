from threading import Event
import unittest

import numpy as np

from rice_root_atlas_assistant.stake import lazy_display
from rice_root_atlas_assistant.stones import StoneMask, detect, validate_annotation


class StonesTests(unittest.TestCase):
    def scan(self, volume, *, pitch=10, ceiling=4095, stakes=(), **options):
        return detect(volume, pitch, ceiling, stakes, None, (500, 0), progress=lambda _: None,
                      advance=lambda _: None, check=lambda: None, cancelled=Event(), **options)

    def test_native_plateau_width_preserves_xylem(self):
        raw = np.full((73, 60, 53), 500, np.uint16)
        raw[6:68, 6:11, 6:11] = 4095  # Saturated, but only 50 µm thick.
        raw[29, 21, 21] = 4095
        raw[37:50, 36:49, 35:48] = 3900
        raw[38:49, 37:48, 36:47] = 4095
        raw[6:20, 34:48, 32:46] = 4094
        candidates, plateau = self.scan(raw)
        self.assertTrue(plateau)
        self.assertEqual(len(candidates), 1)
        stone = candidates[0]
        self.assertEqual(stone["center"], [43, 42, 41])
        self.assertEqual(stone["width_um"], 110)
        self.assertAlmostEqual(stone["fraction"], (11/13)**3)
        mask = StoneMask(stone["runs"])
        shown = lazy_display(raw, (), noise=(500, 0), stones=mask).compute()
        expected = raw.copy()
        expected[37:50, 36:49, 35:48] = 500
        np.testing.assert_array_equal(shown, expected)
        self.assertTrue((raw[38:49, 37:48, 36:47] == 4095).all())

    def test_no_plateau_can_produce_empty_mask(self):
        raw = np.full((17, 15, 13), 500, np.uint16)
        self.assertEqual(self.scan(raw), ([], False))

    def test_preview_downsampling_does_not_skip_off_grid_clipping(self):
        raw = np.full((20, 20, 20), 500, np.uint16)
        raw[2:5, 2:5, 2:5] = 4095
        candidates, _ = self.scan(raw, pitch=30)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["width_um"], 90)

    def test_sampled_search_recovers_full_native_core_and_darker_connected_rim(self):
        raw = np.full((48, 48, 48), 500, np.uint16)
        raw[6:25, 7:26, 8:27] = 2600
        raw[12:19, 13:20, 14:21] = 4095
        raw[30:35, 7:26, 8:27] = 2600  # Bright but disconnected and not clipped.
        fast, _ = self.scan(raw)
        exact, _ = self.scan(raw, exhaustive=True)
        self.assertEqual(fast, exact)
        self.assertEqual(len(fast), 1)
        self.assertAlmostEqual(fast[0]["fraction"], (7/19)**3)
        expected = raw.copy()
        expected[6:25, 7:26, 8:27] = 500
        masked = lazy_display(raw, (), noise=(500, 0), stones=StoneMask(fast[0]["runs"])).compute()
        np.testing.assert_array_equal(masked, expected)
        core_only, _ = self.scan(raw, edge_contrast=1)
        self.assertEqual(core_only, [])  # The core alone is under the minimum stone diameter.

    def test_global_overlay_keeps_off_grid_runs_and_ignores_other_slices(self):
        mask = StoneMask([[2, 1, 1, 2], [2, 5, 5, 8], [3, 0, 3, 5]])
        expected = np.array([[True, False, False], [False, True, True]])
        np.testing.assert_array_equal(mask.slice_coverage(2, (2, 3), stride=3), expected)
        self.assertFalse(mask.slice_coverage(1, (2, 3), stride=3).any())

    def test_adjustable_margin_is_measured_from_core_and_stops_at_detected_edge(self):
        raw = np.full((32, 32, 32), 500, np.uint16)
        raw[6:23, 6:23, 6:23] = 2600
        raw[9:20, 9:20, 9:20] = 4095
        candidates, _ = self.scan(raw, adjustable=True)
        (stone,) = candidates
        rim = stone["rim"]
        z = 14
        core = StoneMask(rim.measure(0)["runs"]).slice_coverage(z, raw.shape[1:], 1)
        np.testing.assert_array_equal(core, raw[z] == 4095)
        middle = StoneMask(rim.measure(10)["runs"]).slice_coverage(z, raw.shape[1:], 1)
        self.assertTrue(middle[8, 9])
        self.assertFalse(middle[8, 8])  # Diagonal lies beyond 10 µm.
        self.assertEqual(stone["runs"], rim.measure(250)["runs"])

    def test_fine_toggle_matches_full_mask_then_downsample_including_edges(self):
        raw = np.arange(11*12*13, dtype=np.uint16).reshape(11, 12, 13)
        runs = [[0, 0, 0, 2], [4, 4, 4, 10], [10, 11, 10, 13]]
        mask = StoneMask(runs)
        noise = (500, 3)

        def average_boxes(volume):
            padded = np.pad(volume, 1, mode="edge")
            return np.rint([padded[z:z+3, y:y+3, x:x+3].mean()
                            for z in range(0, volume.shape[0], 3)
                            for y in range(0, volume.shape[1], 3)
                            for x in range(0, volume.shape[2], 3)]).astype(volume.dtype).reshape(
                                tuple((n+2)//3 for n in volume.shape))

        base = average_boxes(raw)
        masked = lazy_display(raw, (), noise=noise, stones=mask).compute()
        np.testing.assert_array_equal(mask.overview(base, raw, 3, noise, (), averaged=True),
                                      average_boxes(masked))
        quick = raw[::6, ::6, ::6]
        np.testing.assert_array_equal(mask.overview(quick, raw, 6, noise, (), averaged=False),
                                      masked[::6, ::6, ::6])
        np.testing.assert_array_equal(base, average_boxes(raw))

    def test_annotation_runs_are_bounded(self):
        record = dict(ceiling=4095., runs=[[0, 1, 1, 3]], hidden=True)
        validate_annotation(record, (3, 3, 3))
        with self.assertRaises(ValueError):
            validate_annotation(dict(record, runs=[[0, 1, 1, 4]]), (3, 3, 3))
