import unittest

import numpy as np

from rice_root_atlas_assistant.section_vote import SectionGuide


class SectionTests(unittest.TestCase):
    def test_registered_translation_in_forward_and_reverse_planes(self):
        image = np.random.default_rng(42).normal(size=(101, 101))
        planes = np.stack([np.roll(image, i, axis=0) for i in range(11)])
        volume = np.moveaxis(planes, 0, 1)
        guide = SectionGuide()
        for i in range(10):
            np.testing.assert_allclose(guide.propose(volume, [50+i,i,50], 1, i+1), [51+i,50])
        np.testing.assert_allclose(guide.propose(volume, [60,10,50], 1, 9), [59,50])

    def test_abstains_without_distinct_match_or_at_edge(self):
        y,x = np.indices((101,101))
        for image in (np.ones_like(x), (x+y)%5):
            volume = np.repeat(image[None], 12, axis=0)
            guide = SectionGuide()
            for i in range(10):
                self.assertIsNone(guide.propose(volume, [i,50,50], 0, i+1))
            self.assertIsNone(SectionGuide().propose(volume, [0,20,20], 0, 1))
