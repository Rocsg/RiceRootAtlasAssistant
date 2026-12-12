from types import SimpleNamespace
import unittest

import numpy as np

from rice_root_atlas_assistant import stake_center, stake_detection, stake_examples, stake_segformer3d


class StakeSegFormer3DTests(unittest.TestCase):
    def test_context_center_matches_annotated_plane(self):
        volume = np.indices((9, 60, 60), dtype=np.float32)
        volume = 100*volume[0]+2*volume[1]+volume[2]
        center = np.array([4.5, 23.])
        spacing = np.array([2., 3.])
        patch, _, radius, _ = stake_examples.sample(
            volume[4], center, np.diag([4., 7.])**2, spacing, include_valid=True)
        step = 3*radius/stake_examples.SIZE
        block = stake_examples.context_patch(volume.__getitem__, volume.shape, 4,
                                             center, step/spacing, z_step=1.)
        self.assertEqual(block.shape, (65, 49, 49))
        np.testing.assert_allclose(block[32], patch)
        np.testing.assert_allclose(block[33]-block[32], 100., atol=1e-4)
        np.testing.assert_array_equal(block[0], block[28])

    def test_context_sampling_keeps_measured_endpoints(self):
        entries = [(z, None, None, z % 2 == 0) for z in range(120)]
        selected = stake_examples.context_sections(entries)
        self.assertEqual(sum(r[-1] for r in selected), 60)
        self.assertEqual(len(selected), 84)
        self.assertIn(entries[0], selected)
        self.assertIn(entries[118], selected)

    def test_stake_observation_uses_context_predictor(self):
        y, x = np.indices((81, 81), dtype=np.float32)
        volume = np.broadcast_to(x+y, (5, 81, 81))
        grid = stake_examples.GRID
        mask = grid[:, None]**2+grid[None, :]**2 <= 1

        def predict(data, z, center, radius, valid):
            self.assertIs(data, volume)
            self.assertEqual(z, 2)
            self.assertEqual(radius, 12)
            np.testing.assert_array_equal(center, [40, 40])
            self.assertTrue(valid.all())
            return mask.astype(np.float32)

        hit = stake_detection._neural_observe(volume, 2, np.array([40., 40.]),
                                              [12., 12.], predict, context=True)
        self.assertEqual(hit["outline_method"], "segformer3d")
        np.testing.assert_allclose(hit["center"], [40., 40.])
        np.testing.assert_allclose(hit["radii"], [12., 12.], rtol=.03)

    def test_normalization_excludes_reflected_xy_context(self):
        block = np.array([[[1., 1e6]], [[2., -1e6]], [[3., 1e6]]], dtype=np.float32)
        result = stake_segformer3d.normalized(block, np.array([[True, False]]))
        np.testing.assert_allclose(result[:, 0, 0], [0., .5, 1.])

    def test_spatial_augmentation_keeps_target_aligned_with_ct(self):
        y, x = np.indices((49, 49))
        target = (y-21)**2/70+(x-28)**2/40 < 1
        example = SimpleNamespace(context=np.broadcast_to(target, (65, 49, 49)).astype(np.float32),
                                  mask=target, valid=np.ones_like(target))
        rng = np.random.default_rng(42)
        for _ in range(5):
            block, label, valid = stake_segformer3d.prepare(example, rng)
            self.assertEqual(block.shape, (65, 49, 49))
            prediction = block[32] >= .5
            iou = np.count_nonzero(prediction & label & valid)/np.count_nonzero((prediction | label) & valid)
            self.assertGreater(iou, .9)
            self.assertFalse(valid.all())

    def test_center_fit_reduces_jitter_with_a_physical_curvature_limit(self):
        z = np.array([0, 50, 100, 150, 200, 201, 250, 300, 350, 400, 450])
        pitch = 20.
        center = np.column_stack((30 + .03*z, 40 - .015*z))
        np.testing.assert_allclose(stake_center.stabilize(z, center, pitch), center, atol=1e-10)
        center[:, 0] += .00004*(z-225)**2
        jitter = np.random.default_rng(42).normal(0, .8, size=center.shape)
        fit = stake_center.stabilize(z, center+jitter, pitch)
        dz = np.diff(z)
        slope = np.diff(fit, axis=0)/dz[:, None]
        acceleration = np.diff(slope, axis=0)/((dz[1:]+dz[:-1])/2)[:, None]
        self.assertLessEqual(np.linalg.norm(acceleration, axis=1).max(),
                             pitch/stake_center.MIN_RADIUS_UM+1e-12)
        self.assertLess(np.linalg.norm(fit-center), np.linalg.norm(jitter))
        self.assertGreater((fit[0, 0]+fit[-1, 0])/2-fit[4, 0] + .03*(z[4]-z.mean()), .5)
