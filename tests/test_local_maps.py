import unittest
from threading import Event
from unittest.mock import patch
import numpy as np

from rice_root_atlas_assistant.local_maps import build_radial_tile, build_tile, compose


class LocalMapTests(unittest.TestCase):
    def test_bounded_inference_and_cached_interpolation(self):
        volume = np.broadcast_to(np.uint8(0), (301, 800, 900))
        calls = []

        def predict(region, z, _):
            calls.append(z)
            self.assertEqual(region.shape[1:], (600,600))
            return np.full((600,600), z/255, np.float32)

        tile = build_tile(volume, (130,350,420), predict, None)
        self.assertEqual(calls, list(range(30,231,10)))
        newer = ((100,130), np.array([115,125]), np.ones((2,5,5),np.uint8)*255)
        scores = compose([tile,newer], 120, (800,900))
        self.assertEqual(scores[100,130], 1)
        self.assertEqual(scores[5,5], 0)
        self.assertAlmostEqual(compose([tile], 123, (800,900))[100,130], 123/255)
        self.assertIsNone(compose([tile], 231, (800,900)))
        self.assertEqual(len(calls), 21)

    def test_sparse_radial_tile_interpolates_in_tiff_coordinates_only(self):
        volume = np.broadcast_to(np.uint8(0), (10000,900,1250))
        seed = np.array([302,157,732])
        tiller = seed + [3,-1,7]
        counts = []

        def linear_score(vol, pts, centre, model):
            self.assertIs(vol,volume)
            np.testing.assert_array_equal(centre,tiller)
            counts.append(len(pts))
            return (pts @ [2,3,5])/10000

        with patch("rice_root_atlas_assistant.seed_net.predict", linear_score):
            tile = build_radial_tile(volume,seed,tiller,{})
        self.assertLessEqual(max(counts),512)
        self.assertEqual(sum(counts), tile.scores.size)
        self.assertLessEqual(sum(counts),21*61*61)
        self.assertEqual(tile.axes[1][:2].tolist(), [0,7])
        # All axes off-grid, including a shortened edge cell.
        z,y,x = 311,3,809
        heat = compose([tile], z, volume.shape[1:])
        self.assertAlmostEqual(heat[y,x], (2*z+3*y+5*x)/10000, places=6)
        self.assertTrue(np.isnan(heat[899,1249]))
        self.assertTrue(np.isnan(compose([tile],tiller[0],volume.shape[1:])[tuple(tiller[1:])]))
        self.assertIsNone(compose([tile],403,volume.shape[1:]))

        stop = Event()
        def cancel_batch(vol, pts, *args):
            stop.set()
            return np.zeros(len(pts))
        with patch("rice_root_atlas_assistant.seed_net.predict", side_effect=cancel_batch) as fn:
            self.assertIsNone(build_radial_tile(volume,seed,tiller,{},stop))
            self.assertEqual(fn.call_count,1)
