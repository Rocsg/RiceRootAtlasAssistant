import unittest

import numpy as np

from rice_root_atlas_assistant.stake_circle import follow, partial_outline


class CircularTrackingTests(unittest.TestCase):
    def test_partial_outline_can_recover_a_center_outside_the_image(self):
        y, x = np.ogrid[:100, :100]
        image = 20 + 100*((y-102)**2 + (x-48)**2 <= 20**2)
        incorrect = (np.array([88., 48.]), np.array([10., 20.]), np.eye(2), .5)
        result = partial_outline(image, np.array([100., 47.]), 20., incorrect)
        self.assertIsNotNone(result)
        center, radii, _, coverage = result
        np.testing.assert_allclose(center, [102., 48.], atol=1.)
        np.testing.assert_allclose(radii, [20., 20.])
        self.assertLess(coverage, .5)

    def test_nearly_circular_track_with_contact_and_partial_edge(self):
        z, y, x = np.ogrid[:201, :128, :136]
        cy = 40 + .32*z
        cx = 65 + .015*z
        disk = (y-cy)**2 + (x-cx)**2 <= 25**2
        volume = np.asarray(10 + 70*disk + np.random.default_rng(42).normal(0, .8, disk.shape))
        volume[:, 30:38, 84:110] += 45
        anchors = [dict(z=k, center=np.array([40+.32*k, 65+.015*k]), radii=np.array([25., 25.]))
                   for k in (50, 150)]
        track = follow(volume, *anchors, 25.)
        self.assertIsNotNone(track)
        radius, nodes = track
        self.assertEqual((nodes[0][0], nodes[-1][0]), (0, 200))
        self.assertAlmostEqual(radius, 25.)
        for k, center in nodes:
            np.testing.assert_allclose(center, [40+.32*k, 65+.015*k], atol=2.)

    def test_missing_interval_or_elongated_anchor_is_not_bridged(self):
        y, x = np.ogrid[:100, :100]
        image = 20 + 100*((y-48)**2+(x-50)**2 <= 20**2)
        volume = np.broadcast_to(image, (201, *image.shape)).copy()
        volume[75:126] = 0
        first = dict(z=50, center=np.array([48., 50.]), radii=np.array([20., 20.]))
        second = dict(z=150, center=np.array([48., 50.]), radii=np.array([20., 20.]))
        self.assertIsNone(follow(volume, first, second, 20.))
        self.assertIsNone(follow(volume, dict(first, radii=np.array([13., 27.])), second, 20.))
