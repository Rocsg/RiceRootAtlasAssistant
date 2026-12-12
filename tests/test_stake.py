from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant import stake
from rice_root_atlas_assistant.ray_pick import brightest_voxel, overview_masks, section_masks
from rice_root_atlas_assistant.views import Companion, overview
from rice_root_atlas_assistant.widget import Assistant


def example():
    z,y,x = np.ogrid[:121,:75,:80]
    cy,cx = 31+z/30, 40-z/30
    volume = (6+190*(((y-cy)/9)**2+((x-cx)/13)**2<=1)).astype(np.uint8)
    t = np.arange(6)*np.pi/3
    points = np.c_[np.full(6,60),33+10*np.cos(t),38+14*np.sin(t)]
    return volume,points


def two_ellipses():
    t = np.arange(6)*np.pi/3
    first = np.c_[np.full(6,30), 32+10*np.cos(t), 39+14*np.sin(t)]
    second = np.c_[np.full(6,90), 34+10*np.cos(t), 37+14*np.sin(t)]
    return np.vstack([first,second])


class StakeTests(unittest.TestCase):
    def test_long_stake_keeps_fine_xy_margin(self):
        model = dict(nodes=[[0,60,60],[14800,60,60]],radii=[20,20],axes=[[1,0],[0,1]])
        tex, origin, step = stake.color_mask([model],(14801,120,120),18.2)
        self.assertEqual(step,(29,1,1))
        y,x = np.array([60,80])-origin[1:]
        self.assertEqual(tex[56,y,x+27],255)
        self.assertEqual(tex[56,y,x+28],0)
    def test_atlas_color_mask_uses_only_annotated_stake_geometry(self):
        model = dict(nodes=[[3, 5, 6], [8, 6, 6]], radii=[2, 3],
                     axes=[[1, 0], [0, 1]], absent_z=[[5, 6]])
        texture, origin, step = stake.color_mask([model], (12, 14, 14), 100., margin_um=0)
        self.assertEqual(step, 1)
        actual = np.zeros((12, 14, 14), dtype=bool)
        crop = tuple(slice(a, a+n) for a, n in zip(origin, texture.shape))
        actual[crop] = texture == 255
        z, y, x = np.ogrid[:12, :14, :14]
        np.testing.assert_array_equal(actual, stake.inside(model, z, y, x))
        self.assertFalse(actual[5].any())
        self.assertFalse(actual[2].any())

    def test_atlas_margin_is_500_um_in_xy_only(self):
        model = dict(nodes=[[2,20,20],[8,20,20]],radii=[2,3],axes=[[1,0],[0,1]],absent_z=[[4,5]])
        for voxel, extra in ((100.,5),(50.,10)):
            texture, origin, step = stake.color_mask([model],(12,48,48),voxel)
            self.assertEqual(step,1)
            full = np.zeros((12,48,48),np.uint8)
            full[tuple(slice(i,i+n) for i,n in zip(origin,texture.shape))] = texture
            self.assertEqual(full[3,20,23+extra],255)
            self.assertEqual(full[3,20,24+extra],0)
            self.assertFalse(full[[1,4,5,9]].any())
            self.assertFalse(stake.inside(model,3,20,23+extra))

    def test_two_ellipses_define_tilt_and_varying_shape(self):
        t = np.arange(6)*np.pi/3
        first = np.c_[np.full(6, 10), 20+4*np.cos(t), 30+8*np.sin(t)]
        second = np.c_[np.full(6, 30), 30+10*np.cos(t), 26+5*np.sin(t)]
        shape = (41, 60, 60)
        model = stake.fit_pair(np.vstack([second, first]), shape)
        np.testing.assert_allclose(model["nodes"], [[10, 20, 30], [30, 30, 26]], atol=1e-8)
        self.assertTrue(stake.inside(model, 10, 23.9, 30))
        self.assertFalse(stake.inside(model, 10, 25, 30))
        self.assertTrue(stake.inside(model, 30, 39.9, 26))
        self.assertFalse(stake.inside(model, 30, 41, 26))
        self.assertTrue(stake.inside(model, 20, 31, 28))
        self.assertFalse(stake.inside(model, 20, 25, 35))
        volume = np.full(shape, 91, np.uint8)
        masked = stake.lazy_display(volume, [model]).compute()
        self.assertEqual(masked[20, 25, 28], 0)
        self.assertEqual(masked[0, 15, 32], 91)
        extended = overview_masks([model], shape[0], True)
        self.assertTrue(stake.inside(extended[0], 0, 15, 32))
        self.assertTrue(stake.inside(extended[0], 40, 35, 24))
        self.assertFalse(stake.inside(extended[0], 0, 20, 32))
        fine = overview(volume, [model], True)
        self.assertEqual(fine[0, 5, 11], 0)
        self.assertEqual(fine[13, 12, 8], 0)
        self.assertEqual(overview(volume, [model], False)[0, 5, 11], 91)
        fast = overview(volume, [model], True, fast=True)
        self.assertEqual(fast[0, 2, 5], 0)
        sparse = np.zeros(shape, np.uint8)
        sparse[0, 15, 32] = 100
        np.testing.assert_array_equal(brightest_voxel(sparse, [0, 15, 32], [0, 1, 0], [model]),
                                      [0, 15, 32])
        self.assertIsNone(brightest_voxel(sparse, [0, 15, 32], [0, 1, 0], extended))
        for invalid in (np.vstack([first, first]), np.vstack([first, second[:5]]),
                        np.vstack([first, second[:5], [20, 30, 26]])):
            with self.assertRaises(ValueError):
                stake.fit_pair(invalid, shape)

    def test_follow_interpolate_and_mask(self):
        v,p = example()
        model,notes = stake.track(v,stake.fit(p[[3,0,2,4,1,5]],v.shape))
        self.assertFalse(notes)
        nodes = np.asarray(model["nodes"])
        np.testing.assert_allclose(nodes[:,0],np.arange(0,121,5))
        np.testing.assert_allclose(nodes[:,1],31+nodes[:,0]/30,atol=.51)
        np.testing.assert_allclose(nodes[:,2],40-nodes[:,0]/30,atol=.51)
        displayed = stake.lazy_display(v,[model]).compute()
        self.assertFalse(displayed[v>6].any())
        self.assertTrue((displayed[:,0,0]==6).all())
        np.testing.assert_array_equal(stake.display_block(v,[model],(0,0,0),v.shape,3),
                                      displayed[::3,::3,::3])
        v[:31] = 6
        limited,notes = stake.track(v,stake.fit(p,v.shape))
        self.assertTrue(notes)
        self.assertEqual([n[0] for n in limited["nodes"]],list(range(35,121,5)))
        with self.assertRaises(ValueError):
            stake.fit(p[:5],v.shape)

    def test_partial_tracking_prolongs_its_measured_tilt(self):
        v,p = example()
        v[:31] = 6
        v[91:] = 6
        model,notes = stake.track(v,stake.fit(p,v.shape))
        self.assertEqual(len(notes), 2)
        extended = overview_masks([model], len(v), True)[0]
        nodes = np.asarray(extended["nodes"])
        self.assertEqual([nodes[0,0], nodes[-1,0]], [0,120])
        np.testing.assert_allclose(nodes[[0,-1],1], [31,35], atol=1)
        np.testing.assert_allclose(nodes[[0,-1],2], [40,36], atol=1)
        self.assertEqual(model["nodes"][0][0], 35)
        self.assertEqual(model["nodes"][-1][0], 90)
        self.assertIs(section_masks([model], len(v))[0], model)

    def test_companion_sections_extend_two_ellipse_mask(self):
        app = QApplication.instance() or QApplication([])
        volume, _ = example()
        model = stake.fit_pair(two_ellipses(), volume.shape)
        with patch.object(Companion, "request_overview"):
            companion = Companion(None, volume, (0,255), [model])
            self.addCleanup(companion.close)
            for point in (np.array([0,31,40]), np.array([120,35,36])):
                companion.sync(point, (0,255))
                for plane in companion.sections:
                    row, col = point[[0,plane.axis]] - plane.origin
                    self.assertEqual(plane.image.pixelColor(int(col),int(row)).red(), 0)
                companion.extend.setChecked(False)
                companion.sync(point, (0,255))
                for plane in companion.sections:
                    row, col = point[[0,plane.axis]] - plane.origin
                    self.assertEqual(plane.image.pixelColor(int(col),int(row)).red(), 0)
            companion.set_stake_masks([])
            for plane in companion.sections:
                row, col = point[[0,plane.axis]] - plane.origin
                self.assertEqual(plane.image.pixelColor(int(col),int(row)).red(), 196)

    def test_gaussian_fill_matches_between_xy_xz_and_yz(self):
        app = QApplication.instance() or QApplication([])
        volume, _ = example()
        model = stake.fit_pair(two_ellipses(), volume.shape)
        masks = section_masks([model], len(volume))
        noise = (26, 4)
        xy = stake.lazy_display(volume, masks, noise=noise).compute()
        direct = stake.display_block(volume, masks, (0, 0, 0), volume.shape, noise=noise)
        np.testing.assert_array_equal(xy, direct)
        z, y, x = np.ogrid[tuple(slice(n) for n in volume.shape)]
        hit = stake.inside(masks[0], z, y, x)
        self.assertAlmostEqual(xy[hit].mean(), 26, delta=.2)
        self.assertAlmostEqual(xy[hit].std(), 4, delta=.2)
        np.testing.assert_array_equal(xy[~hit], volume[~hit])
        with patch.object(Companion, "request_overview"):
            companion = Companion(None, volume, (0, 255), [model], background_noise=noise)
        self.addCleanup(companion.close)
        point = np.array([59, 33, 38])
        companion.sync(point, (0, 255))
        for plane in companion.sections:
            row, col = point[[0, plane.axis]] - plane.origin
            self.assertEqual(plane.image.pixelColor(int(col), int(row)).red(), xy[tuple(point)])

    def test_slope_follows_displacements_beyond_search_radius(self):
        z,y,x = np.ogrid[:25,:120,:80]
        dz = z-12
        # First step shifts 6 pixels; the next shifts 10, outside the search
        # around the last center but within reach of the predicted center.
        cy = 60+np.sign(dz)*(np.minimum(abs(dz),5)*1.2 + np.maximum(abs(dz)-5,0)*2)
        v = (190*(((y-cy)/9)**2+((x-40)/13)**2<=1)).astype(np.uint8)
        t = np.arange(6)*np.pi/3
        p = np.c_[np.full(6,12),60+10*np.cos(t),40+14*np.sin(t)]
        model,notes = stake.track(v,stake.fit(p,v.shape))
        self.assertFalse(notes)
        nodes = np.asarray(model["nodes"])
        zs = [0,2,7,12,17,22,24]
        np.testing.assert_array_equal(nodes[:,0],zs)
        np.testing.assert_allclose(nodes[:,1],cy[zs,0,0])
        np.testing.assert_allclose(nodes[:,2],40)

    def test_panel_toggle_resume_and_unmodified_source(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant,"open_views"):
            folder = Path(tmp)
            vol,p = example()
            path = folder/"scan.tif"
            tifffile.imwrite(path,vol)
            w = Assistant(ViewerModel())
            w.load(path,new_folder=folder)
            w.begin_stake()
            w.stake_points.data = p
            self.assertFalse(w.stake_ok.isEnabled())
            self.assertIn("6/12", w.status.text())
            points = two_ellipses()
            w.viewer.dims.set_point(0, 30)
            w.stake_points.data = points[:6]
            self.assertIsNotNone(w.stake_outline)
            self.assertEqual(w.stake_points.mode, "add")
            self.assertIs(w.viewer.layers.selection.active, w.stake_points)
            w.viewer.dims.set_point(0, 90)
            for point in points[6:]:
                w.stake_points.add(point)
            self.assertTrue(w.stake_ok.isEnabled())
            self.assertEqual(len(w.stake_outline.data), 2)
            w.stake_ok.click()
            self.assertEqual(len(w.stakes),1)
            self.assertEqual(int(w.image.data[60,33,38]),0)
            self.assertEqual(int(w.image.data[0,31,40]),0)
            self.assertEqual(int(w.image.data[120,35,36]),0)
            resumed = Assistant(ViewerModel())
            resumed.resume(folder)
            self.assertEqual(int(resumed.image.data[60,33,38]),0)
            self.assertEqual(int(resumed.image.data[0,31,40]),0)
            self.assertEqual(int(resumed.image.data[120,35,36]),0)
            self.assertEqual(resumed.stakes, w.stakes)
            np.testing.assert_allclose(resumed.stakes[0]["nodes"], [[30,32,39], [90,34,37]])
            resumed.begin_stake()
            resumed.begin_stake()
            self.assertEqual(int(resumed.image.data[0,31,40]),0)
            self.assertEqual(int(resumed.image.data[120,35,36]),0)
            resumed.mask_enabled.setChecked(False)
            self.assertEqual(int(resumed.image.data[60,33,38]),196)
            self.assertEqual(int(resumed.image.data[0,31,40]),196)
            self.assertEqual(int(resumed.image.data[120,35,36]),196)
            first = resumed.stakes[0]
            second = dict(axes=first["axes"], radii=first["radii"], nodes=[[60,15,15]])
            resumed.stake_ready((second,[]))
            self.assertEqual(int(resumed.image.data[60,15,15]),0)
            self.assertEqual(resumed.stakes,[second])
            self.assertIn("Tilt is undetermined", resumed.status.text())
            self.assertEqual(int(resumed.image.data[60,33,38]),196)
            resumed.begin_stake()
            resumed.begin_stake()  # Annuler la nouvelle saisie conserve le masque.
            self.assertEqual(int(resumed.image.data[60,15,15]),0)
            reopened = Assistant(ViewerModel())
            reopened.resume(folder)
            self.assertEqual(reopened.stakes,[second])
            np.testing.assert_array_equal(tifffile.imread(path),vol)
