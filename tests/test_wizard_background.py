import unittest

import numpy as np

from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.ray_pick import overview_masks, section_masks
from rice_root_atlas_assistant.stake import correct_node, display_block, geometry_at, inside
from rice_root_atlas_assistant.stake_detection import detect
from rice_root_atlas_assistant.stake_references import starter_templates
from rice_root_atlas_assistant.wizard_background import estimate_background
from tempfile import TemporaryDirectory


class WizardTests(unittest.TestCase):
    def test_bundled_references_work_without_a_shared_model(self):
        refs = starter_templates()
        for ref in refs:
            patch = ref["patch"]
            n = len(patch)
            plane = np.zeros((2*n, 2*n), dtype=patch.dtype)
            plane[8:8+n, 20:20+n] = patch
            volume = np.broadcast_to(plane, (59, *plane.shape))
            model, diagnostics = detect(volume, ref["radius_um"]*3/n, refs)
            self.assertEqual(model["material"], ref["material"])
            self.assertLessEqual(diagnostics["review_z"], 58)
            self.assertTrue(inside(model, 29, 8+n//2, 20+n//2))

    def test_native_noise_not_downsampled_noise(self):
        rng = np.random.default_rng(741)
        volume = rng.normal(100, 8, (51, 79, 83))
        volume[:, :24, :53] += 150
        volume.flags.writeable = False
        result = estimate_background(volume)
        mu, sigma = result["noise"]
        self.assertAlmostEqual(mu, 100, delta=.6)
        self.assertAlmostEqual(sigma, 8, delta=.4)
        self.assertEqual(result["sampled"], 100)
        self.assertEqual(len(result["centers"]), len(set(map(tuple, result["centers"]))))
        self.assertGreater(np.ptp(np.array(result["centers"])[:, 0]), 35)

    def test_reject_incompatible_levels_and_allow_constant_background(self):
        a = np.zeros((40, 40, 40), np.uint16)
        self.assertEqual(estimate_background(a)["noise"], [0, 0])
        a[:, :, :20] = 900
        with self.assertRaisesRegex(ValueError, "manual calibration"):
            estimate_background(a)

    def test_confirmed_mask_persists_without_extrapolation(self):
        axes = [[1., 0.], [0., 1.]]
        nodes = [[3, 5, 5], [6, 6, 5], [9, 6, 6]]
        ellipses = [dict(z=z, axes=axes, radii=[2., 2.]) for z, _, _ in nodes]
        mask = dict(origin="wizard", validated=True, nodes=nodes, axes=axes, radii=[2., 2.],
                    ellipses=ellipses, material="bamboo")
        shape = (12, 14, 14)
        state = dict(version=2, source="plant.tif", shape=list(shape), talles=[], racines=[],
                     brouillon=None, tuteurs=[mask], background_noise=[12., 1.], wizard_offered=True)
        with TemporaryDirectory() as folder:
            write_project(folder, state)
            saved = read_project(folder)
        self.assertTrue(saved["wizard_offered"])
        for masks in (section_masks(saved["tuteurs"], 12), overview_masks(saved["tuteurs"], 12, True)):
            self.assertEqual(masks, [mask])
            volume = np.full(shape, 220, np.uint8)
            masked = display_block(volume, masks, (0, 0, 0), shape, noise=saved["background_noise"])
            self.assertTrue((masked[:3] == 220).all())
            self.assertLess(masked[6, 6, 5], 20)
            self.assertTrue((volume == 220).all())

        center, radii, axes = geometry_at(mask, 4)
        corrected = correct_node(mask, 4, (center + [4., 0.]).tolist(), radii.tolist(), axes.tolist())
        self.assertEqual(len(corrected["nodes"]), 4)
        self.assertEqual(len(mask["nodes"]), 3)
        self.assertFalse(inside(corrected, 4, *center))
        self.assertTrue(inside(corrected, 4, *(center + [4., 0.])))
