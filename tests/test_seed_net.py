import json
import unittest

import numpy as np

from rice_root_atlas_assistant import seed_net


class SeedNetTest(unittest.TestCase):
    def test_predicts_an_unseen_synthetic_start_and_restores_weights(self):
        z, y, x = np.ogrid[:33, :70, :85]
        volume = sum(180*np.exp(-((z-16)**2+(y-cy)**2+(x-cx)**2)/42)
                     for cy,cx in [(20,20), (50,60)]).astype(np.float32)
        tiller = [16,32,39]
        seeds = [[16,20,20], [16,50,60]]
        refs = [tiller, tiller]
        model = seed_net.fit(volume, seeds[:1], refs[:1])
        yy,xx = np.indices(volume.shape[1:])
        points = np.column_stack((np.full(yy.size,16),yy.ravel(),xx.ravel()))
        heat = seed_net.predict(volume, points, tiller, model).reshape(yy.shape)
        self.assertEqual(heat.shape, volume.shape[1:])
        self.assertGreater(heat[50,60], heat[1,1]+.5)
        self.assertLessEqual(np.linalg.norm(np.array(np.unravel_index(
            heat[40:,48:].argmax(), heat[40:,48:].shape))-[10,12]), 2)
        restored = json.loads(json.dumps(model))
        np.testing.assert_array_equal(seed_net.predict(volume, points, tiller, restored), heat.ravel())
        next_model = seed_net.fit(volume, seeds, refs, restored)
        self.assertNotEqual(model["weights"], next_model["weights"])
        self.assertEqual(next_model["trained"], 2)

    def test_each_candidate_has_its_own_outward_axis(self):
        z,y,x = np.ogrid[:41,:45,:49]
        volume = (11*z+3*y+x).astype(">u2")
        tiller = np.array([16,18,20])
        points = tiller + np.array([[0,0,0], [4,3,0], [-4,0,3], [0,-5,0]])
        valid, patches = seed_net.aligned_features(volume,points,tiller)
        np.testing.assert_array_equal(valid,[False,True,True,True])
        patches = patches.reshape(-1,3,3,3)
        expected = points[1:] @ [11,3,1]
        np.testing.assert_allclose(patches[:,1,1,1], expected)
        np.testing.assert_allclose(patches[:,2,1,1], expected+4*(points[1:]-tiller) @ np.array([11,3,1])/5)
        self.assertFalse(seed_net.annotations([dict(seed=tiller,talle=1)], [tiller])[0].size)
        with self.assertRaisesRegex(ValueError,"direction"):
            seed_net.fit(volume,[tiller],[tiller])
