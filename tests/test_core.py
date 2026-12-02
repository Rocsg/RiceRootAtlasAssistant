from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from scipy import ndimage as ndi

from rice_root_atlas_assistant.core import recenter, root_names, splice, straighten, trace


class AssistantTests(unittest.TestCase):
    def test_default_root_names_continue_after_z_without_collision(self):
        names = root_names([{"talle": 1, "type": "R"} for _ in range(27)])
        self.assertEqual((names[0], names[25], names[26]), ("T1_Ra", "T1_Rz", "T1_Raa"))
        self.assertEqual(root_names([{"talle": 1, "type": "lat"}]), ["T1_lat"])

    def test_beam_prefers_center_and_uses_long_history(self):
        from rice_root_atlas_assistant.core import beam_vote
        scores = np.zeros((5, 5))
        dist = np.full((5, 5), 3.)
        straight = np.column_stack((np.arange(101), np.full(101, 2.), np.full(101, 2.)))
        early_bend = straight.copy()
        early_bend[:51, 2] += np.linspace(-15, 0, 51)
        voted = beam_vote(scores,dist,0,101,[0,0],straight)
        self.assertGreater(voted[2,2],voted[2,3])
        self.assertNotEqual(voted[2,3],beam_vote(scores,dist,0,101,[0,0],early_bend)[2,3])
        wider = beam_vote(scores,dist,0,101,[0,0],straight,radius_um=50.)
        narrower = beam_vote(scores,dist,0,101,[0,0],straight,radius_um=1000.)
        self.assertGreater(wider[2,3],narrower[2,3])
        neural_scores = scores.copy()
        neural_scores[2,3] = .03
        combined = beam_vote(neural_scores,dist,0,101,[0,0],straight)
        self.assertGreater(combined[2,2],combined[2,3])
        neural_scores[2,3] = .1
        combined = beam_vote(neural_scores,dist,0,101,[0,0],straight)
        self.assertGreater(combined[2,3],combined[2,2])
        np.testing.assert_equal(beam_vote(scores,dist,0,101,[0,0],straight[-10:]),scores)
        blocked = scores.copy()
        blocked[2,2] = -np.inf
        self.assertEqual(beam_vote(blocked,dist,0,101,[0,0],straight)[2,2],-np.inf)

    def test_beam_reduces_drift_in_synthetic_iodine_puddle(self):
        z,y,x = np.ogrid[:150,:61,:61]
        tube = ((y-30)**2+(x-25)**2<=16) & (z<145)
        puddle = ((y-30)**2+(x-31)**2<=36) & (z>=60) & (z<100)
        volume = np.uint8(tube | puddle)*150
        with patch("rice_root_atlas_assistant.core.beam_vote",side_effect=lambda scores,*args,**kwargs: scores):
            baseline = trace(volume,[5,30,25],[1,30,25])
        guided = trace(volume,[5,30,25],[1,30,25])
        def error(path):
            section = path[(path[:,0]>=60) & (path[:,0]<100)]
            self.assertEqual(len(section),40)
            return np.abs(section[:,2]-25).mean()
        self.assertGreater(error(baseline),5.)
        self.assertLess(error(guided),1.)

    def test_beam_follows_minimum_radius_quarter_turn(self):
        angle = np.linspace(0, np.pi/2, 501)
        ref = np.c_[15+10*np.sin(angle), np.full(len(angle),20), 15+10*(1-np.cos(angle))]
        bg = np.ones((60,41,60), bool)
        bg[tuple(np.rint(ref).astype(int).T)] = False
        volume = np.uint8(ndi.distance_transform_edt(bg)<=3)*150
        path = trace(volume,ref[0],[5,20,15],voxel_um=10.,radius_um=100.)
        self.assertLessEqual(np.linalg.norm(path[-1]-ref[-1]),2.)

    def test_capture_selects_other_core_not_same_tube_flank(self):
        from rice_root_atlas_assistant.core import GrowthGuard
        root = dict(talle=1,type="R1",path=[[0,6,4],[20,6,4]])
        guard = GrowthGuard(None,[root])
        dist = np.zeros((14,14))
        dist[6,4],dist[6,8],dist[6,9] = 5,2,4
        scores = np.where(dist>=2,dist,-np.inf)
        scores[6,8]=4.9
        def select(direction):
            return guard.avoid_capture(scores,dist,0,10,[0,0],[9,6,9],np.asarray(direction))
        ranked,reason=select([1,0,0])
        self.assertEqual(reason,"T1_R1")
        self.assertEqual(np.unravel_index(ranked.argmax(),ranked.shape),(6,9))
        # If there is no separate geometric core, a neural peak on the shoulder is eligible.
        def shoulder(candidates):
            return np.all(candidates==[10,6,8],axis=1)
        ranked,_=guard.avoid_capture(scores,dist,0,10,[0,0],[9,6,8],np.array([1,0,0]),shoulder)
        self.assertEqual(np.unravel_index(ranked.argmax(),ranked.shape),(6,8))
        ranked,reason=select([0,0,1])
        self.assertIsNone(reason)
        self.assertEqual(np.unravel_index(ranked.argmax(),ranked.shape),(6,4))
        dist[6,9]=0
        scores[6,8:10]=-np.inf
        self.assertFalse(np.isfinite(select([1,0,0])[0]).any())

    def test_estimated_connection_leaves_tube_for_straight_tail(self):
        from rice_root_atlas_assistant.core import tiller_guess
        z,y,x=np.ogrid[:45,:30,:30]
        vol=np.uint8((z>=17)&((y-15)**2+(x-15)**2<=16))*140
        g=tiller_guess(vol,[35,15,15],[5,15,15])
        path=np.array(g["path"])
        np.testing.assert_equal(path[[0,-1]],[[35,15,15],[5,15,15]])
        self.assertEqual(path[g["last_tracked"],0],17)
        self.assertEqual(len(path),g["last_tracked"]+2)
        g=tiller_guess(np.zeros_like(vol),[35,15,15],[5,15,15])
        self.assertEqual(g["last_tracked"],0)
        self.assertEqual(len(g["path"]),2)
    def test_growth_guard_uses_sustained_direction_and_coincident_line(self):
        from rice_root_atlas_assistant.core import GrowthGuard
        path = np.column_stack((np.arange(20),np.zeros((20,2))))
        guard = GrowthGuard(None,[dict(talle=1,type="R1",path=path)])
        for segment in (path[:9],path[:9][::-1]):
            self.assertIn("T1_R1",guard.stop_reason(segment+[0,2,0]))
        self.assertIsNone(guard.stop_reason(path[:9,::-1]+[5,0,-4]))
        self.assertIsNone(guard.stop_reason(path[:9]+[0,4,0]))
        guard = GrowthGuard([0,0,0])
        for angle,stops in ((44,True),(46,False)):
            direction=np.array([-np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0])
            seg = [1000,0,0]+np.arange(10)[:,None]*direction
            self.assertEqual(bool(guard.stop_reason(seg)),stops)
            self.assertIsNone(guard.stop_reason(seg[:7]))

    def test_smooth_line_and_arc_step(self):
        from rice_root_atlas_assistant.core import smooth_centerline
        line = smooth_centerline([[0,0,0], [0,0,0], [0,0,3.7]])
        np.testing.assert_allclose(line[:,2], [0,1,2,3,3.7])
        raw = np.column_stack([np.arange(24), np.arange(24)%2, np.zeros(24)])
        line = smooth_centerline(raw)
        np.testing.assert_array_equal(line[[0,-1]],raw[[0,-1]])
        self.assertLess(np.ptp(line[4:-4,1]), .05)
    def test_gradual_uturn_and_stop_reason(self):
        ang = np.linspace(0, np.pi, 601)
        ref = np.c_[12+30*np.sin(ang), np.full(len(ang),20), 12+30*(1-np.cos(ang))]
        bg = np.ones((60,41,86), bool)
        bg[tuple(np.rint(ref).astype(int).T)] = False
        image = np.uint8(ndi.distance_transform_edt(bg) <= 4)*150
        log = []
        path = trace(image, ref[0], [2,20,12], report=log.append)
        self.assertLessEqual(np.linalg.norm(path[-1]-ref[-1]), 4)
        self.assertTrue(np.all(image[tuple(path.astype(int).T)]))
        self.assertTrue(any("Turn" in entry for entry in log))
        self.assertIn("Stopped", log[-1])

    def test_splice_and_recenter(self):
        z,y,x = np.ogrid[:70,:45,:45]
        image = np.uint8(((x-22)**2+(y-22)**2 <= 25) & (z < 65))*130
        path = np.c_[np.arange(10,41), np.full(31,22), np.full(31,22)]
        extended = splice(image, path, (50,22,22))
        np.testing.assert_array_equal(extended[:31], path)
        self.assertGreater(extended[-1,0], 50)
        wrong = path.copy()
        wrong[20:,1] += 8
        corrected = splice(image, wrong, (45,22,22), last_good=path[19])
        np.testing.assert_array_equal(corrected[:20], path[:20])
        self.assertLess(np.abs(corrected[:,1]-22).max(), .01)
        with self.assertRaises(ValueError):
            splice(image, path, (50,22,22), last_good=(20,0,0))
        offset = path + [0,2,0]
        refined, count = recenter(image, offset)
        self.assertEqual(count, len(path)-2)
        np.testing.assert_allclose(refined[5:-5], path[5:-5], atol=.01)
        np.testing.assert_array_equal(refined[[0,-1]], offset[[0,-1]])

    def test_radial_direction_all_axes_and_signs(self):
        for axis in range(3):
            for sign in (-1, 1):
                z, y, x = np.ogrid[:41, :41, :41]
                image = np.broadcast_to((y-20)**2 + (x-20)**2 <= 16, (41, 41, 41))
                image = np.moveaxis(image.astype("uint8")*150, 0, axis)
                tiller = np.full(3, 20)
                tiller[axis] -= 10*sign
                path = trace(image, [20]*3, tiller)
                np.testing.assert_allclose(np.diff(path[:,axis]), sign)
                self.assertEqual(len(path), 21)
                stack = straighten(image, path)
                self.assertTrue(np.all(stack[:,16,16] == 150))

    def test_names_per_tiller(self):
        roots = [dict(talle=t, type="R12") for t in (1,2,1)]
        self.assertEqual(root_names(roots), ["T1_R12a", "T2_R12", "T1_R12b"])
        codes = ["R123","lat-A_02","lat-A_02","lat-A_02a"]
        self.assertEqual(root_names([dict(talle=1,type=c) for c in codes]),
                         ["T1_R123","T1_lat-A_02b","T1_lat-A_02c","T1_lat-A_02a"])
        for bad in ("","a/b","été","a b",".","r\n"):
            with self.assertRaises(ValueError):
                root_names([dict(talle=1,type=bad)])

    def test_reference_root_if_available(self):
        resources = Path(__file__).resolve().parents[2]/"napari-curviewer/tests/resources"
        if not resources.is_dir():
            self.skipTest("Volume de référence du dépôt voisin absent")
        vol = tifffile.imread(resources/"imgtest_02_one_root_high_res.tif")
        ref = np.loadtxt(resources/"centralline_02.csv", delimiter=",")[:,::-1]
        path = trace(vol, ref[1], ref[0])
        distances = [np.linalg.norm(path[path[:,0]==z][0,1:]-p)
                     for z,*p in ref[2:] if z in path[:,0]]
        self.assertGreaterEqual(len(distances), 7)
        self.assertLess(max(distances), 4)


if __name__ == "__main__":
    unittest.main()
