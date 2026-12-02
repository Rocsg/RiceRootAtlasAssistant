import unittest
from unittest.mock import patch
import numpy as np
from rice_root_atlas_assistant import deep_seeds as ds
from rice_root_atlas_assistant.local_maps import build_progressive_tile


class DeepStartTests(unittest.TestCase):
    def test_roll_preserves_forward_axis_and_zoom(self):
        z,y,x=np.indices((34,35,36))
        vol=z*100+y*10+x
        p=np.array([[16.,16.,16.]])
        for theta in (-12,0,12):
            cube=ds._cubes(vol,p,[10,16,16],np.deg2rad([theta]),np.array([1.1]))[0]
            self.assertAlmostEqual(cube[8,8,8],vol[16,16,16])
            self.assertAlmostEqual(cube[9,8,8]-cube[8,8,8],110.,places=3)

    def test_refines_local_peak_without_dense_scan(self):
        calls={1:[],2:[]}
        seed=np.array([115,304,306])
        till=np.array([115,294,296])
        def score(volume,p,tiller,model,*,voxel_size=1):
            points=till+(p-tiller)*voxel_size
            calls[voxel_size].extend(points.tolist())
            return np.exp(-((points-[115,334,296])**2).sum(axis=1)/1000)/voxel_size
        with patch.object(ds,"predict",side_effect=score):
            tile=build_progressive_tile(np.broadcast_to(np.uint8(0),(260,700,700)),seed,till,{})
        self.assertIn([115,334,296],calls[1])
        self.assertEqual(len(calls[2]),21*61*61)
        np.testing.assert_equal(np.diff(np.unique(np.asarray(calls[2])[:,2])),10)
        self.assertLessEqual(len(calls[1]),12*125)
        self.assertAlmostEqual(np.nanmax(tile.scores),1.)
