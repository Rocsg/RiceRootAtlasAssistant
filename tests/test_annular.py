import unittest

import numpy as np

from rice_root_atlas_assistant.annular import AnnularGuide
from rice_root_atlas_assistant.core import trace


class AnnularTests(unittest.TestCase):
    def test_uniform_core_of_either_polarity_at_two_physical_scales(self):
        y,x = np.ogrid[:125,:125]
        for um in (8.,15.):
            disk = np.hypot(y-61,x-65)*um <= 300
            for bright in (False,True):
                plane = np.where(disk==bright,180,30).astype('B')
                volume = np.broadcast_to(plane,(60,*plane.shape))
                path = trace(volume,[10,61,61],[0,61,61],max_points=30,voxel_um=um)
                self.assertEqual(len(path),30)
                self.assertLess(np.linalg.norm(path[-1,1:]-[61,65]),2)

    def test_no_circle_in_flat_field_or_isolated_wall(self):
        guide = AnnularGuide(10.)
        for plane in (np.ones((120,120)), np.indices((120,120))[1]>65):
            vol = np.broadcast_to(plane.astype(float),(60,*plane.shape))
            self.assertIsNone(guide.locate(vol,np.array([30,60,60]),np.array([1.,0,0])))
