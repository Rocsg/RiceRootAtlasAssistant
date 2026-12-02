import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant.grain_inference import scan, scan_heatmap, surface_proposal, tile_starts
from rice_root_atlas_assistant.grain import EDITOR_ABOVE_T0_MM, bounds, validate_annotation
from rice_root_atlas_assistant.grain_training import PITCH_UM


class GrainInferenceTests(unittest.TestCase):
    def test_surface_proposal_returns_native_coordinates_and_abstains(self):
        shape = (70, 50, 70)
        t0 = [64, 22, 35]
        lo, hi = bounds(shape, t0, PITCH_UM)
        center = np.array([35, 19, 38])
        z, y, x = np.ogrid[tuple(slice(a, b+1) for a, b in zip(lo, hi))]
        sq = ((z-center[0])/13)**2+((y-center[1])/7)**2+((x-center[2])/9)**2
        heat = (1/(1+np.exp(np.clip(8*(sq-1), -32, 32)))).astype(np.float32)
        record, peak = surface_proposal(heat, lo, hi, shape, t0, PITCH_UM)
        np.testing.assert_allclose(record["center_zyx"], center, atol=.1)
        self.assertGreater(peak, .9)
        self.assertEqual(len(record["vertices_zyx"]), 300)
        self.assertGreater(sum(record["supported"]), 290)
        self.assertIsNone(surface_proposal(.51*(heat >= .5), lo, hi, shape, t0, PITCH_UM))

    def test_overlapping_tiles_cover_short_and_long_axes(self):
        shape = (35, 18, 30)
        t0 = [34, 8, 15]
        volume = np.indices(shape)[0].astype(np.float32)
        visited = []
        with patch("rice_root_atlas_assistant.grain_inference.PATCH", 24), \
                patch("rice_root_atlas_assistant.grain_inference.surface_proposal") as proposal:
            self.assertEqual(tile_starts(35), [0, 11])
            self.assertEqual(tile_starts(18), [0])
            scan(volume, t0, PITCH_UM, [], None, lambda x: np.full(x.shape, .25, np.float32),
                 check=lambda: None, advance=visited.append, progress=lambda _: None)
            heat = proposal.call_args.args[0]
            self.assertEqual(heat.shape, shape)
            np.testing.assert_allclose(heat, .25, atol=1e-6)
            self.assertEqual(visited[-1], 1)
            raw, lo, hi = scan_heatmap(
                volume, t0, PITCH_UM, [], None, lambda x: np.full(x.shape, .25, np.float32),
                check=lambda: None, advance=lambda _: None, progress=lambda _: None)
            np.testing.assert_array_equal(raw, heat)
            np.testing.assert_array_equal(lo, [0, 0, 0])
            np.testing.assert_array_equal(hi, np.asarray(shape)-1)

    def test_candidate_ranking_prefers_the_plausible_depth(self):
        shape = (63, 40, 40)
        t0 = [62, 20, 20]
        lo, hi = bounds(shape, t0, PITCH_UM)
        z, y, x = np.ogrid[tuple(slice(a, b+1) for a, b in zip(lo, hi))]
        near = ((z-46)/7)**2+((y-21)/4)**2+((x-19)/5)**2 < 1
        far = ((z-18)/7)**2+((y-21)/4)**2+((x-19)/5)**2 < 1
        record, peak = surface_proposal(np.where(near, .8, np.where(far, .98, 0)),
                                        lo, hi, shape, t0, PITCH_UM)
        np.testing.assert_allclose(record["center_zyx"], [46, 21, 19], atol=.1)
        self.assertAlmostEqual(peak, .8)
        self.assertIsNone(surface_proposal(np.where(far, .98, 0), lo, hi, shape, t0, PITCH_UM))

    def test_scan_covers_upper_margin_and_prefers_lower_candidate_when_present(self):
        shape = (100, 40, 40)
        t0 = [60, 20, 20]
        volume = np.indices(shape)[0].astype(np.float32)
        heat, lo, hi = scan_heatmap(
            volume, t0, PITCH_UM, [], None, lambda x: np.full(x.shape, .25, np.float32),
            check=lambda: None, advance=lambda _: None, progress=lambda _: None)
        np.testing.assert_array_equal(lo, [0, 0, 0])
        np.testing.assert_array_equal(hi, [91, 39, 39])
        self.assertEqual(heat.shape, (92, 40, 40))
        np.testing.assert_allclose(heat, .25, atol=1e-6)

        z, y, x = np.ogrid[:92, :40, :40]
        high = ((z-83)/6)**2+((y-20)/4)**2+((x-20)/5)**2 < 1
        low = ((z-45)/6)**2+((y-20)/4)**2+((x-20)/5)**2 < 1
        record, _ = surface_proposal(np.where(high, .98, np.where(low, .8, 0)), lo, hi, shape, t0, PITCH_UM)
        np.testing.assert_allclose(record["center_zyx"], [45, 20, 20], atol=.1)
        record, _ = surface_proposal(np.where(high, .98, 0), lo, hi, shape, t0, PITCH_UM)
        np.testing.assert_allclose(record["center_zyx"], [83, 20, 20], atol=.1)
        self.assertEqual(record["crop_above_t0_mm"], EDITOR_ABOVE_T0_MM)
        validate_annotation(record, shape)
        self.assertIsNone(surface_proposal(np.where(high, .64, 0), lo, hi, shape, t0, PITCH_UM))
