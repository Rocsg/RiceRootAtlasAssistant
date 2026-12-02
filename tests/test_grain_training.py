from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from rice_root_atlas_assistant import grain_training as g
from rice_root_atlas_assistant.grain import ellipsoid, sphere


class GrainTrainingTests(unittest.TestCase):
    def test_reserved_rotation_aligns_validation_and_is_excluded_from_training(self):
        image = np.zeros((16,)*3, np.float32)
        image[5, 6, 8] = 1
        point = np.array([[5., 6., 8.]])
        rotated, target, valid, vertices = g.rotated_validation(image, image, image > 0, point)
        self.assertEqual(rotated[5, 7, 6], 1)
        np.testing.assert_array_equal(target, rotated)
        np.testing.assert_array_equal(valid, rotated > 0)
        np.testing.assert_array_equal(vertices, [[5., 7., 6.]])

        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(42)
        angles = []
        for _ in range(120):
            inverse, _ = g.augmentation_matrix(point, image.shape, rng, reserve_rotation=True)
            forward = np.linalg.inv(inverse)
            z = Rotation.from_matrix(forward/np.linalg.norm(forward[:, 0])).as_euler("XYZ", degrees=True)[0]
            angles.append(z)
        self.assertTrue(all(abs(z-g.VALIDATION_ROTATION_DEG) >= g.VALIDATION_ROTATION_MARGIN_DEG for z in angles))
        self.assertTrue(any(z > 105 for z in angles))
        self.assertTrue(any(z < 75 for z in angles))

    def test_outer_band_covers_first_five_millimeters(self):
        torch = g.net._torch()
        distances_um = np.array([4900., 5000., 5100.])
        target = torch.tensor(.5*np.exp(-distances_um*(2*np.log(10)/g.RAMP_UM)), dtype=torch.float32)
        _, near, far = g.loss_regions(target, torch.ones_like(target, dtype=torch.bool))
        self.assertEqual(near.tolist(), [True, True, False])
        self.assertEqual(far.tolist(), [False, False, True])

    def test_loss_prioritizes_near_background_without_counting_ignored_voxels(self):
        torch = g.net._torch()
        target = torch.tensor([.9, .1, 0., 0., .9])
        keep = torch.tensor([True, True, True, True, False])
        regions = g.loss_regions(target, keep)
        self.assertEqual([r.tolist() for r in regions],
                         [[True, False, False, False, False],
                          [False, True, False, False, False],
                          [False, False, True, True, False]])
        near = target + torch.tensor([0., .5, 0., 0., 10.])
        far = target + torch.tensor([0., 0., .5, .5, 10.])
        torch.testing.assert_close(g.region_loss(near, target, regions), torch.tensor(.10))
        torch.testing.assert_close(g.region_loss(far, target, regions), torch.tensor(.05))
        negative = torch.zeros(3)
        torch.testing.assert_close(
            g.region_loss(torch.ones(3), negative, g.loss_regions(negative, torch.ones(3, dtype=torch.bool))),
            torch.tensor(1.))

    def test_patch_has_room_for_entire_grain_even_with_jitter(self):
        vertices = np.array([[0, 0, 0], [10000, 3000, 3000]])
        rng = np.random.default_rng(42)
        for _ in range(10):
            origin = g.patch_origin(vertices, g.PITCH_UM, g.PATCH, rng)
            self.assertTrue(np.all(vertices > origin))
            self.assertTrue(np.all(vertices < origin+(g.PATCH-1)*g.PITCH_UM))

    def test_grain_loss_penalizes_false_positives_more_without_labeling_ignored_voxels(self):
        torch = g.net._torch()
        target = torch.tensor([1., 1., 0., 0.])
        keep = torch.tensor([True, True, True, False])
        regions = g.loss_regions(target, keep)
        fp = torch.tensor([1., 1., 1., 1.])
        fn = torch.tensor([1., 0., 0., 0.])
        fp_overlap = (g.grain_loss(fp, target, regions) - .75*g.region_loss(fp, target, regions))/.25
        fn_overlap = (g.grain_loss(fn, target, regions) - .75*g.region_loss(fn, target, regions))/.25
        torch.testing.assert_close(fp_overlap, torch.tensor(.7/2.7))
        torch.testing.assert_close(fn_overlap, torch.tensor(.3/1.3))
        self.assertGreater(fp_overlap, fn_overlap)
        torch.testing.assert_close(g.grain_loss(target, target, regions), torch.tensor(0.))
        torch.testing.assert_close(g.grain_loss(fp, target, regions),
                                   g.grain_loss(torch.tensor([1., 1., 1., 0.]), target, regions))
        background = torch.zeros_like(target)
        regions = g.loss_regions(background, keep)
        torch.testing.assert_close(g.grain_loss(fn, background, regions),
                                   g.region_loss(fn, background, regions))

    def test_surface_target_and_ignored_region(self):
        shape = (64,)*3
        center = np.array([32, 32, 32])
        vertices, _ = ellipsoid(center, [13, 9, 8], [0, 0, 0])
        supported = vertices[:, 2] >= 27
        target, valid = g.surface_target(vertices, sphere()[1], supported, np.ones(shape, bool), 64)
        self.assertGreater(target[32, 32, 32], .95)
        self.assertLess(target[32, 32, 60], .05)
        self.assertFalse(valid[32, 32, 24])
        self.assertTrue(valid[32, 32, 40])

    def test_triangle_exclusion_does_not_remove_bounding_box_corners(self):
        valid = np.ones((24,)*3, bool)
        valid[10, 4, 4] = False  # Already outside the annotation's valid region.
        triangle = np.array([[10, 5, 5], [10, 17, 5], [10, 5, 17]])
        g.exclude_near_triangle(valid, triangle, 3)
        self.assertFalse(valid[13, 8, 8])  # Normal distance to the face.
        self.assertFalse(valid[10, 4, 7])  # Closest point on an edge.
        self.assertFalse(valid[10, 3, 3])  # Closest point is a vertex.
        self.assertFalse(valid[10, 4, 4])
        self.assertTrue(valid[10, 16, 16])  # Inside the box but far from the face.
        self.assertTrue(valid[13, 3, 3])  # Combined distance exceeds the radius.

    def test_prepare_reads_tiff_and_masks_padding(self):
        z, y, x = np.ogrid[:70, :56, :56]
        center = np.array([34, 28, 8])
        vertices, _ = ellipsoid(center, [12, 8, 10], [0, 0, 0])
        mask = ((z-34)/12)**2+((y-28)/8)**2+((x-8)/10)**2 < 1
        volume = np.where(mask, 1000, 0).astype(np.uint16)
        state = dict(shape=list(volume.shape), grain_surface=dict(vertices_zyx=vertices,
                     faces=sphere()[1], supported=vertices[:, 2] >= 0, voxel_um=64,
                     t0_zyx=[65, 28, 20]))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"test.tif"
            tifffile.imwrite(path, volume, photometric="minisblack")
            with patch.object(g, "PATCH", 64):
                image, target, valid, mesh = g.prepare(path, state, None, lambda: None)
        self.assertEqual(image.shape, (64,)*3)
        self.assertTrue(np.all(image[:, :, :20] == 0))
        self.assertFalse(valid[:, :, :20].any())
        self.assertTrue((valid & (target > .5)).any())
        self.assertEqual(mesh.shape, (300, 3))

    def test_background_patches_can_show_grain_but_only_supervise_safe_background(self):
        z, y, x = np.ogrid[:96, :64, :64]
        center = [55, 32, 32]
        vertices, _ = ellipsoid(center, [6, 8, 9], [0, 0, 0])
        bright = (((z-55)/6)**2+((y-32)/8)**2+((x-32)/9)**2 < 1) | ((z+y+x) % 17 == 0)
        volume = np.where(bright, 1000, 0).astype(np.uint16)
        state = dict(shape=list(volume.shape), grain_surface=dict(vertices_zyx=vertices,
                     faces=sphere()[1], supported=np.ones(len(vertices), bool),
                     voxel_um=64, t0_zyx=[65, 32, 32]))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"test.tif"
            tifffile.imwrite(path, volume, photometric="minisblack")
            with patch.object(g, "PATCH", 64):
                patches = list(g.background_patches(state, 4, np.random.default_rng(42)))
                self.assertEqual(len(patches), 4)
                gap = g.NEGATIVE_GAP_UM/64
                overlaps_grain = False
                for background in patches:
                    image, target, valid, mesh = g.prepare(path, state, None, lambda: None,
                                                           background=background)
                    self.assertEqual(mesh.shape, (0, 3))
                    self.assertFalse(target.any())
                    self.assertGreaterEqual(valid.sum()*g.PITCH_UM**3, g.MIN_NEGATIVE_VOLUME_UM3)
                    step = g.PITCH_UM/64
                    origin = background.origin
                    axes = origin[:, None]+step*np.arange(64)
                    supervised = axes[np.arange(3)[:, None], np.asarray(np.where(valid))].T
                    self.assertTrue(np.all(supervised[:, 0] <= 65))
                    clear = (supervised <= vertices.min(0)-gap) | (supervised >= vertices.max(0)+gap)
                    self.assertTrue(clear.any(axis=1).all())
                    grain_index = np.rint((center-origin)/step).astype(int)
                    if np.all((grain_index >= 0) & (grain_index < 64)):
                        overlaps_grain = True
                        self.assertFalse(valid[tuple(grain_index)])
                        self.assertGreater(image[tuple(grain_index)], 0)
                    _, warped, keep = g.augment(image, target, valid, mesh, np.random.default_rng(42))
                    self.assertFalse(warped.any())
                    self.assertTrue(keep.any())
                self.assertTrue(overlaps_grain)

    def test_augmentation_keeps_mesh_in_patch_and_varies_3d_pose(self):
        vertices, _ = ellipsoid([32, 32, 32], [10, 25, 9], [0, 0, 0])
        rng = np.random.default_rng(42)
        matrices = []
        for _ in range(24):
            matrix, offset = g.augmentation_matrix(vertices, (64,)*3, rng)
            forward = np.linalg.inv(matrix)
            moved = (vertices-offset) @ forward.T
            self.assertTrue(np.all((moved >= 0) & (moved <= 63)))
            np.testing.assert_array_less(.95-1e-10, np.linalg.svd(forward, compute_uv=False))
            np.testing.assert_array_less(np.linalg.svd(forward, compute_uv=False), 1.05+1e-10)
            matrices.append(forward)
        self.assertTrue(any(m[1, 1] < -.8 for m in matrices))
        self.assertTrue(any(abs(m[0, 1]) > .1 and abs(m[0, 2]) > .1 for m in matrices))

    def test_augmentation_transforms_input_and_target_together_without_leaking_labels(self):
        vertices, _ = ellipsoid([16, 16, 16], [9, 6, 5], [0, 0, 0])
        target = g.mesh_mask(vertices, sphere()[1], 32).astype(np.float32)
        valid = np.ones_like(target, bool)
        valid[:, :, :10] = False
        image, heatmap, keep = g.augment(target, target, valid, vertices, np.random.default_rng(42))
        self.assertFalse(np.array_equal(heatmap, target))
        factor = image.max()/heatmap.max()
        self.assertTrue(.85 <= factor <= 1.15)
        np.testing.assert_allclose(image, heatmap*factor, atol=1e-6)
        self.assertFalse(np.array_equal(keep, valid))
        self.assertLess(keep.sum(), valid.sum())
