import unittest

import numpy as np

from rice_root_atlas_assistant.transition_smoothing import smooth_crossings


class SmoothingTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((9, 9), 4)
        self.mask = np.ones_like(self.depth, dtype=bool)
        self.tissue = np.ones((16, *self.depth.shape))

    def test_attenuates_one_bin_spike_with_bounded_displacement(self):
        self.depth[4, 4] = 5
        out = smooth_crossings(self.depth, self.mask, self.tissue)
        self.assertEqual(out[4, 4], 4.5)
        self.assertLessEqual(abs(out-self.depth).max(), .5)

    def test_no_motion_into_air_or_across_gaps_and_large_steps(self):
        self.depth[4, 4] = 6
        self.tissue[5, 4, 4] = 0
        self.assertEqual(smooth_crossings(self.depth, self.mask, self.tissue)[4, 4], 6)
        self.mask[:, 3:6:2] = False
        self.depth[:, 4] = 6
        self.depth[:, 6:] += 5
        np.testing.assert_array_equal(smooth_crossings(self.depth, self.mask, self.tissue), self.depth)
        self.mask[:] = True
        self.depth[:, 4] = 4
        np.testing.assert_array_equal(smooth_crossings(self.depth, self.mask, self.tissue), self.depth)

    def test_preserves_tilt_even_at_component_edge(self):
        self.depth += np.arange(9)
        self.mask[1:4, 3:6] = False
        np.testing.assert_array_equal(smooth_crossings(self.depth, self.mask, self.tissue), self.depth)
