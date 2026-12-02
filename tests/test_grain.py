import unittest
from unittest.mock import Mock

import numpy as np

from rice_root_atlas_assistant.grain import (EDITOR_ABOVE_T0_MM, annotation_bounds, bounds, ellipsoid, outside_crop,
                                             refine, sphere, validate_annotation)


class GrainTests(unittest.TestCase):
    def test_bounds_and_anchor(self):
        lo, hi = bounds((400, 400, 400), [220.5, 15, 310], 100)
        np.testing.assert_equal(lo, [21, 0, 210])
        np.testing.assert_equal(hi, [220, 115, 399])

    def test_editor_adds_only_upper_margin_and_clips_at_scan_end(self):
        shape = (400, 400, 400)
        record = dict(t0_zyx=[220.5, 15, 310], voxel_um=100)
        lo, hi = annotation_bounds(shape, record)
        extended = dict(record, crop_above_t0_mm=EDITOR_ABOVE_T0_MM)
        edit_lo, edit_hi = annotation_bounds(shape, extended)
        np.testing.assert_equal(edit_lo, lo)
        np.testing.assert_equal(edit_hi, hi + [100, 0, 0])
        np.testing.assert_equal(annotation_bounds((280, *shape[1:]), extended)[1], [279, 115, 399])

    def test_above_t0_contour_can_be_saved_with_editor_window(self):
        shape = (400,)*3
        center = [220, 200, 200]
        radii = [30, 20, 20]
        vertices, _ = ellipsoid(center, radii, [0]*3)
        record = dict(status="confirmed", t0_zyx=[200]*3, voxel_um=100, center_zyx=center,
                      radii=radii, angles=[0]*3, vertices_zyx=vertices, faces=sphere()[1],
                      supported=np.ones(len(vertices), bool))
        validate_annotation(dict(record, crop_above_t0_mm=EDITOR_ABOVE_T0_MM), shape)
        with self.assertRaisesRegex(ValueError, "truncated region"):
            validate_annotation(record, shape)

    def test_closed_surface_finds_bright_and_dark_boundaries(self):
        center = np.array([30., 30., 30.])
        radii = [16., 9., 7.]
        angles = [30, 10, 5]
        base, _ = ellipsoid(center, radii, angles)
        shape = (61,)*3
        from scipy.spatial.transform import Rotation
        coords = np.indices(shape).reshape(3, -1).T
        local = Rotation.from_euler("xyz", angles, degrees=True).inv().apply(coords-center)
        mask = np.sum((local/(np.array(radii)*1.13))**2, axis=1).reshape(shape) <= 1
        for image in (mask, ~mask):
            v, valid = refine(image.astype(float), np.zeros(3), np.array(shape)-1,
                              center, radii, angles, 5, 2)
            self.assertGreater(valid.sum(), 290)
            target = center+(base-center)*1.13
            self.assertLess(np.mean(abs(np.linalg.norm(v-center, axis=1) -
                                        np.linalg.norm(target-center, axis=1))), .7)
            faces = sphere()[1]
            edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))
            record = dict(status="confirmed", t0_zyx=[60, 30, 30], voxel_um=100,
                          center_zyx=center, radii=radii, angles=angles, vertices_zyx=v,
                          faces=faces, supported=valid)
            validate_annotation(record, shape)
            with self.assertRaises(ValueError):
                validate_annotation(dict(record, vertices_zyx=v+100), shape)
        with self.assertRaisesRegex(ValueError, "No supported boundary"):
            refine(np.ones(shape), np.zeros(3), np.array(shape)-1, center, radii, angles, 5, 2)

    def test_native_fit_near_upper_crop_edge(self):
        z, y, x = np.ogrid[:351, :51, :51]
        center = np.array([325.5, 25., 25.])
        radii = [15., 8., 8.]
        angles = [0, 0, 0]
        lo, hi = np.array([0, 0, 0]), np.array([341, 50, 50])
        volume = (((z-center[0])/14)**2 + ((y-25)/9)**2 + ((x-25)/9)**2 <= 1)
        # A stride-2 preview ends at Z=340, but the seed is inside the native crop.
        base, _ = ellipsoid(center, radii, angles)
        self.assertGreater(base[:, 0].max(), 340)
        v, valid = refine(volume, lo, hi, center, radii, angles, 5, 2)
        self.assertTrue(valid[base[:, 0].argmax()])
        self.assertGreater(valid.sum(), 280)
        self.assertTrue(np.all((v >= lo) & (v <= hi)))
        self.assertLess(v[:, 0].max(), base[:, 0].max()-.25)

    def test_bright_envelope_uses_outer_flank_with_equal_intensity_ends(self):
        z, y, x = np.ogrid[:81, :81, :81]
        center = np.full(3, 40.)
        radius = np.sqrt((z-40)**2 + (y-40)**2 + (x-40)**2)
        shell = np.clip(np.minimum(22-radius, radius-18)+.5, 0, 1)
        # Place the seed closer to the inner flank; the paired peaks should still pick the outer one.
        fitted, supported = refine(shell, np.zeros(3), np.full(3, 80),
                                   center, [19]*3, [0]*3, 7, 2, voxel_um=50)
        self.assertGreater(supported.sum(), 270)
        self.assertLess(np.quantile(abs(np.linalg.norm(fitted[supported]-center, axis=1)-22), .95), .5)

    def test_does_not_follow_stronger_nearby_structure(self):
        z, y, x = np.ogrid[:81, :81, :81]
        radius = np.sqrt((z-40)**2 + (y-40)**2 + (x-40)**2)
        tissue = np.clip(20-radius+.5, 0, 1)
        root = ((y-40)**2+(x-66)**2 < 9).astype(float)*4
        center = np.full(3, 40.)
        seed, _ = ellipsoid(center, [20]*3, [0]*3)
        fit, supported = refine(tissue+root, np.zeros(3), np.full(3, 80),
                                center, [20]*3, [0]*3, 10, 2)
        near_root = seed[:, 2] > 57
        self.assertGreater(supported[near_root].sum(), near_root.sum()*.7)
        self.assertLess(np.max(np.linalg.norm(fit[near_root]-center, axis=1)), 21)

    def test_polarity_can_change_on_the_same_grain(self):
        z, y, x = np.ogrid[:71, :71, :71]
        radius = np.sqrt((z-35)**2 + (y-35)**2 + (x-35)**2)
        image = np.clip(20-radius+.5, 0, 1)*np.clip((z-35)/4, -1, 1)
        center = np.full(3, 35.)
        seed, _ = ellipsoid(center, [18]*3, [0]*3)
        fit, supported = refine(image, np.zeros(3), np.full(3, 70), center, [18]*3, [0]*3, 6, 2)
        for hemisphere in (seed[:, 0] < 30, seed[:, 0] > 40):
            accepted = hemisphere & supported
            self.assertGreater(accepted.sum(), .9*hemisphere.sum())
            self.assertLess(np.max(abs(np.linalg.norm(fit[accepted]-center, axis=1)-20)), .5)
        self.assertTrue((~supported).any())
        np.testing.assert_array_equal(fit[~supported], seed[~supported])

    def test_partial_grain_at_scan_edge_with_stake_mask(self):
        z, y, x = np.ogrid[:71, :71, :71]
        center = np.array([35., 35., 7.])
        radii = [16., 9., 10.]
        angles = [0, 0, 0]
        t0, pitch = [65, 35, 18], 250
        volume = (((z-35)/17)**2 + ((y-35)/10)**2 + ((x-7)/11)**2 <= 1)
        lo, hi = bounds(volume.shape, t0, pitch)
        np.testing.assert_equal(lo[2], 0)
        stake = dict(nodes=[[0, 35, 17], [65, 35, 17]], axes=np.eye(2), radii=[2, 2])
        seed, _ = ellipsoid(center, radii, angles)
        missing = outside_crop(seed, lo, hi)
        v, valid = refine(volume, lo, hi, center, radii, angles, 5, 2, masks=[stake])
        _, unmasked = refine(volume, lo, hi, center, radii, angles, 5, 2)
        self.assertGreater(missing.sum(), 0)
        self.assertGreater(valid.sum(), 100)
        self.assertLess(valid.sum(), unmasked.sum())
        self.assertFalse(valid[missing].any())
        np.testing.assert_array_equal(v[missing], seed[missing])
        self.assertGreater(np.max(np.linalg.norm(v[valid]-seed[valid], axis=1)), .5)
        record = dict(status="confirmed", t0_zyx=t0, voxel_um=pitch, truncated=True,
                      center_zyx=center, radii=radii, angles=angles, vertices_zyx=v,
                      faces=sphere()[1], supported=valid)
        validate_annotation(record, volume.shape)
        with self.assertRaisesRegex(ValueError, "truncated region"):
            validate_annotation(dict(record, truncated=False), volume.shape)
        with self.assertRaisesRegex(ValueError, "truncated region"):
            validate_annotation(dict(record, supported=valid | missing), volume.shape)
        with self.assertRaisesRegex(ValueError, "No ellipsoid vertices"):
            refine(volume, lo, hi, center-[0, 0, 25], radii, angles, 5, 2)

    def test_shoot_to_grain_only_in_full_wizard(self):
        from rice_root_atlas_assistant.wizard_panel import PlantWizard
        for only in (None, "shoot"):
            w = Mock(only=only, shoot_t0=[2, 3, 4], shoot_voxel_um=100)
            w.editor.volume.shape = (100,)*3
            PlantWizard.save_shoot(w, None)
            self.assertEqual(w.to_grain.called, only is None)
            self.assertEqual(w.accept.called, only == "shoot")
