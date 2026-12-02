import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant import core
from rice_root_atlas_assistant.spline import fit_line, fit_preview


class SplineTests(unittest.TestCase):
    def test_preview_reuses_contours_when_extending_either_end(self):
        z,y,x = np.ogrid[:42,:40,:40]
        volume = np.asarray(150*((y-18)**2+(x-20-z/16)**2<=64),dtype=np.uint8)
        path = np.column_stack((np.arange(42),np.full(42,19),np.full(42,21)))
        cache = core.RecenteringCache()
        for indices, expected in ((slice(10,30),(0,20)), (slice(10,36),(17,26)),
                                  (slice(6,36),(0,7)), (slice(6,36),None)):
            raw = path[indices]
            config = dict(volume=volume,shape=volume.shape,anchors=[10])
            reference,info = fit_preview(raw,**config)
            with patch.object(core,"_measure_center_shifts",wraps=core._measure_center_shifts) as read:
                cached,meta = fit_preview(raw,**config,recenter_cache=cache)
            self.assertEqual([call.args[2:4] for call in read.call_args_list],
                             [] if expected is None else [expected])
            np.testing.assert_array_equal(cached,reference)
            self.assertEqual(meta,info)
        raw = path[6:36].copy()
        raw[10,1] += 2
        expected,count = core.recenter(volume,raw)
        cached,n = cache.recenter(volume,raw)
        np.testing.assert_array_equal(cached,expected)
        self.assertEqual(n,count)

    def test_cache_bounds_measurement_windows(self):
        path = np.column_stack((np.arange(1024),np.zeros((1024,2))))
        def measure(volume,path,start,stop,radius,max_shift):
            return np.zeros((stop-start,3)),np.zeros(stop-start,dtype=bool)
        cache = core.RecenteringCache()
        volume = object()
        with patch.object(core,"_measure_center_shifts",side_effect=measure) as read:
            cache.recenter(volume,path[:-64])
            self.assertTrue(all(c.args[3]-c.args[2]<=256 for c in read.call_args_list))
            read.reset_mock()
            cache.recenter(volume,path)
            self.assertEqual([c.args[2:4] for c in read.call_args_list],[(957,1024)])

    def test_wide_root_is_centered_without_moving_ends(self):
        z,y,x = np.ogrid[:55,:91,:91]
        vol = np.broadcast_to(210*((y-45)**2+(x-45)**2<=20**2),(55,91,91)).astype(np.uint8)
        path = np.c_[z.ravel(),np.full(55,48),np.full(55,45)]
        line,info = fit_preview(path, radius_um=100, volume=vol, shape=vol.shape)
        self.assertEqual(info["measured_centers"],53)
        self.assertLess(np.mean(abs(line[10:-10,1]-45)),1)
        np.testing.assert_allclose(line[[0,-1]],path[[0,-1]])

    def test_contour_guides_single_spline_and_preserves_anchor(self):
        z,y,x = np.ogrid[:80,:40,:40]
        vol = np.broadcast_to(200*((y-20)**2+(x-20)**2<=4**2),(80,40,40)).astype(np.uint8)
        path = np.c_[z.ravel(),np.full(80,22),np.full(80,20)]
        line, info = fit_preview(path, radius_um=100, anchors=[41], volume=vol, shape=vol.shape)
        self.assertGreater(info["measured_centers"],0)
        self.assertLess(np.mean(abs(line[:,1]-20)),1.5)
        self.assertLess(np.min(np.linalg.norm(line-path[41],axis=1)),1e-8)
        self.assertEqual(info["applied_tolerance_um"],35)

    def test_relax_only_when_needed_and_flag_departures(self):
        path = np.c_[np.arange(100),np.full(100,20.),np.full(100,20.)]
        path[40:44,1] += 8
        line, info = fit_preview(path)
        self.assertGreater(info["applied_tolerance_um"],35)
        self.assertLessEqual(info["max_deviation_um"],80)
        self.assertTrue(info["review_indices"])
        np.testing.assert_allclose(line[[0,-1]],path[[0,-1]])

    def test_reduces_jitter_without_moving_endpoints(self):
        z = np.arange(161)
        path = np.c_[z,20+2*(-1)**z,np.full(len(z),20)]
        path[[0,-1],1] = 20
        line,info = fit_line(path, radius_um=100)
        np.testing.assert_allclose(line[[0,-1]],path[[0,-1]])
        self.assertLess(np.std(line[:,1]-20),.7)
        self.assertLessEqual(info["max_deviation_um"],35)

    def test_isolated_spike_is_optional_but_anchor_is_not(self):
        path = np.column_stack([np.arange(80), np.full(80,20), np.full(80,20)])
        path[40,1] += 14
        line, info = fit_line(path, radius_um=100)
        self.assertEqual(info["rejected"], [40])
        np.testing.assert_allclose(line[:,1:],20)
        np.testing.assert_allclose(np.diff(line[:,0]),1)
        with self.assertRaisesRegex(ValueError, "ZYX"):
            fit_line(path, anchors=[40])

    def test_bend_with_known_physical_radius(self):
        angle = np.linspace(0,np.pi/2,100)
        path = np.c_[30*np.cos(angle),30*np.sin(angle),np.ones(100)]
        line, info = fit_line(path, radius_um=100)
        self.assertLessEqual(info["max_deviation_um"],35)
        a,b = np.diff(line,axis=0)[:-1],np.diff(line,axis=0)[1:]
        k = 2*np.linalg.norm(np.cross(a,b),axis=1)/(
            np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1))
        self.assertLessEqual(k.max()/10,1/100)
        np.testing.assert_allclose(line[[0,-1]],path[[0,-1]],atol=1e-10)
        with self.assertRaisesRegex(ValueError, "ZYX"):
            fit_line(path,voxel_um=1,radius_um=100,tolerance_um=.1)

    def test_default_radius_is_one_millimetre(self):
        path = np.c_[np.arange(100),np.full(100,20.),np.full(100,20.)]
        _,info = fit_preview(path)
        self.assertEqual(info["radius_um"],1000.)
        self.assertFalse(info["relaxed"])

    def test_impossible_radius_still_gives_bounded_global_spline(self):
        path=np.c_[np.arange(50),np.full(50,20),np.full(50,20)]
        path[22,1]=35
        line,info=fit_preview(path,anchors=[22],shape=(50,36,40))
        self.assertTrue(info["relaxed"])
        self.assertGreater(len(info["review_indices"]),0)
        self.assertGreater(len(line),len(path))
        for p in path[[0,22,-1]]:
            self.assertEqual(np.linalg.norm(line-p,axis=1).min(),0)
        self.assertTrue(((line>=0)&(line<=[49,35,39])).all())
