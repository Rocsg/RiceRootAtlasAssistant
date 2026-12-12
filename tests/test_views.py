import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

import numpy as np

from rice_root_atlas_assistant.views import Companion, SectionView, atlas_palette, depth_opacities, overview, section
from rice_root_atlas_assistant.overview_cache import cached_overview, source_stamp


class ViewTests(unittest.TestCase):
    def test_proposed_path_is_opaque_independent_of_depth(self):
        from types import SimpleNamespace
        path = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
        proposed = SimpleNamespace(data=path, face_color=np.ones((2,4)))
        root = SimpleNamespace(data=path, face_color=np.ones((2,4)))
        companion = SimpleNamespace(root_layers=[root], guess_layer=None, proposed_layer=proposed,
                                    pivot=np.zeros(3),
                                    scene=SimpleNamespace(camera=SimpleNamespace(view_direction=np.ones(3))))
        with patch("rice_root_atlas_assistant.views.depth_opacities", return_value=[.2, .3]):
            Companion.shade_paths(companion)
        np.testing.assert_allclose(root.face_color[:,3], .2)
        np.testing.assert_allclose(proposed.face_color[:,3], .9)

    def test_project_reuses_only_matching_fine_overview(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            source = project / "input.tif"
            source.touch()
            volume = np.arange(14*17*23, dtype=np.uint16).reshape(14,17,23)
            mask = dict(nodes=[[3,8,9],[9,8,9]], axes=[[1,0],[0,1]], radii=[3,3])
            compute = Mock(wraps=overview)

            def load(masks=(), extend=True):
                return cached_overview(volume, masks, extend, cancelled=Event(),
                                       project=project, stamp=source_stamp(source), compute=compute)

            load()
            np.testing.assert_array_equal(load(), overview(volume))
            self.assertEqual(compute.call_count, 1)
            for masks, extend in [((mask,),True), ((mask,),False)]:
                compute.reset_mock()
                load(masks, extend)
                np.testing.assert_array_equal(load(masks, extend), overview(volume, masks, extend))
                compute.assert_called_once()
            source.write_bytes(b"changed")
            compute.reset_mock()
            load((mask,),False)
            compute.assert_called_once()
            cache, = (project / "cache").iterdir()
            cache.write_bytes(b"incomplete")
            compute.reset_mock()
            load((mask,),False)
            load((mask,),False)
            compute.assert_called_once()

    def test_hide_tiller_connections(self):
        app = QApplication.instance() or QApplication([])
        with patch.object(Companion,"request_overview"):
            c = Companion(None,np.zeros((30,30,30),np.uint8),(0,255))
        self.addCleanup(c.close)
        path = np.array([[10,10,15],[12,10,15]])
        guess = dict(path=[[10,10,10],[10,10,15]])
        c.set_tiller([[10,10,10]],0)
        c.sync_paths(path,[],guess=guess)
        self.assertTrue(c.guess_layer.visible)
        c.hide_guesses.click()
        self.assertFalse(c.guess_layer.visible)
        self.assertTrue(c.proposed_layer.visible)
        c.sync_paths(None,[dict(talle=1,type="lat",path=path,tiller_guess=dict(guess))])
        c.name_toggle.click()
        self.assertTrue(c.name_lines.visible)
        self.assertTrue(c.root_layers[0].visible)
        self.assertFalse(c.guess_layer.visible)
        c.hide_guesses.click()
        self.assertTrue(c.guess_layer.visible)
        self.assertTrue(c.name_lines.visible)

    def test_endpoint_marker_changes_color_on_acceptance_and_follows_path_visibility(self):
        app = QApplication.instance() or QApplication([])
        with patch.object(Companion, "request_overview"):
            c = Companion(None, np.zeros((70, 70, 70), np.uint8), (0, 255))
        self.addCleanup(c.close)
        path = np.array([[10, 30, 30], [69, 30, 30]])
        endpoint = dict(kind="cut", axis=0, side=1, reason="volume boundary reached")
        c.sync_paths(path, [], endpoint=endpoint, voxel_um=20.)
        draft = c.proposed_endpoint
        self.assertTrue(draft.visible)
        self.assertEqual(draft.color, "#ff21ed")
        self.assertEqual(draft.outline.width, 2)
        roots = [dict(talle=1, type="R", path=path, distal_endpoint=endpoint, spline=dict(voxel_um=20.))]
        c.sync_paths(None, roots)
        self.assertFalse(draft.visible)
        marker = c.root_endpoints[0]
        self.assertTrue(marker.visible)
        self.assertEqual(marker.color, "lime")
        np.testing.assert_allclose(marker.outline.pos, draft.outline.pos)
        self.assertTrue(marker.center.visible)
        c.root_layers[0].visible = False
        self.assertFalse(marker.visible)
        c.remove_root(0)
        self.assertIsNone(marker.outline.parent)
        self.assertIsNone(marker.center.parent)

    def test_root_name_panels_toggle_and_follow_rotation(self):
        app = QApplication.instance() or QApplication([])
        with patch.object(Companion,"request_overview"):
            c = Companion(None,np.zeros((50,50,50),np.uint8),(0,255))
        self.addCleanup(c.close)
        c.show()
        c.set_tiller([[20,20,10],[10,20,35]],0)
        c.sync_paths(None,[dict(talle=i,type="lat-A_2",path=[[20,20,25],[22,20,25]])
                           for i in (1,2)])
        self.assertFalse(c.name_lines.visible)
        c.name_toggle.click()
        self.assertEqual([label.text() for label in c.name_labels],["T1_lat-A_2","T2_lat-A_2"])
        np.testing.assert_equal(c.name_segments[:,1]-c.name_segments[:,0],[[8,0,0],[-8,0,0]])
        positions = []
        for angles in ((0,0,90),(25,60,20)):
            c.scene.camera.center = (20,20,25)
            c.scene.camera.zoom = 2
            c.scene.camera.angles = angles
            app.processEvents()
            c.canvas.canvas.native.grabFramebuffer()
            self.assertTrue(all(label.isVisible() for label in c.name_labels))
            positions.append(c.name_labels[0].pos())
        self.assertNotEqual(*positions)
        c.name_toggle.click()
        self.assertFalse(c.name_lines.visible)
        self.assertTrue(all(label.isHidden() for label in c.name_labels))

    def test_depth_across_paths_and_half_turn(self):
        paths = [np.array([[0,11,0],[5,1,0]]), np.array([[10,0,3]])]
        direction = np.array([1.,0.,0.])
        pivot = (5,1,0)
        alpha = np.concatenate(depth_opacities(paths,direction,pivot))
        self.assertTrue(.9 > alpha[0] > alpha[1] == .5 > alpha[2] > .1)
        np.testing.assert_allclose(np.concatenate(depth_opacities(paths,-direction,pivot)),1-alpha)
        np.testing.assert_allclose(depth_opacities(paths[1:],direction,pivot)[0],alpha[-1:])
        np.testing.assert_allclose(depth_opacities([np.array([[-400,0,0],[400,0,0]])],direction,pivot),
                                   [[.9,.1]],atol=1e-6)

    def test_overview_preserves_voxel_coordinates_and_source(self):
        volume = np.arange(14*17*23).reshape(14, 17, 23)
        reduced = overview(volume)
        self.assertEqual(reduced.shape, (5, 6, 8))
        for ijk in np.ndindex(reduced.shape):
            center = np.array(ijk)*3
            indices = [np.clip(c+np.arange(-1,2),0,n-1) for c,n in zip(center,volume.shape)]
            self.assertEqual(reduced[ijk],round(volume[np.ix_(*indices)].mean()))
        self.assertFalse(np.shares_memory(reduced, volume))

    def test_white_preserves_transparent_foot_and_spreads_highlights(self):
        cmap = atlas_palette(140)
        colors = cmap.map(np.array([29,80,140,200])/255)
        self.assertEqual(colors[0,3],0)
        self.assertLess(colors[1,2],.5)
        np.testing.assert_allclose(colors[2:],1,atol=1e-6)

    def test_atlas_palette_emphasizes_violet_ochre_and_warm_gray_without_changing_opacity(self):
        palette = atlas_palette(80)
        levels = np.array([0, 10, 30, 35, 40, 45, 50, 55, 60, 70, 80, 255]) / 255
        colors = palette.map(levels)
        np.testing.assert_allclose(colors[:, 3], [0, 0, 0, .075, .15, .225, .3, .55, .8, .9, 1, 1],
                                   atol=1e-6)
        violet, ochre, warm_gray = colors[[4, 8, 9], :3]
        self.assertGreater(violet[2] - violet[1], .25)
        self.assertGreater(ochre[1] - ochre[2], .25)
        self.assertLess(ochre[0] - ochre[1], .2)
        self.assertLess(np.ptp(warm_gray), .2)

    def test_fast_overview_samples_original_grid_and_masks(self):
        volume = np.arange(19*25*25).reshape(19,25,25)
        mask = dict(nodes=[[6,6,6],[12,6,6]], axes=np.eye(2), radii=[2,2])
        expected = volume[::6,::6,::6].copy()
        expected[:,1,1] = 0
        np.testing.assert_array_equal(overview(volume,[mask],True,fast=True),expected)

    def test_sections_are_synchronized_at_center_and_edges(self):
        volume = np.arange(23*19*33).reshape(23, 19, 33)
        for point in ((0,0,0), (12,10,13), (22,18,32)):
            for axis in (1,2):
                plane, origin = section(volume, point, axis, width=11)
                self.assertEqual(plane.shape, (11,11))
                indices = np.array([point[0], point[axis]]) - origin
                self.assertEqual(plane[tuple(indices)], volume[point])

    def test_section_navigation_does_not_pick_an_annotation(self):
        self.__class__.app = app = QApplication.instance() or QApplication([])
        for axis in (1, 2):
            with self.subTest(axis=axis):
                view = SectionView(axis)
                self.addCleanup(view.close)
                point = np.array([4, 5, 6])
                view.update_section(np.zeros((10, 11, 12)), point, (0, 1))
                picked, browsed = Mock(), Mock()
                view.picked.connect(picked)
                view.browsed.connect(browsed)
                pos = QPointF(view.rect().center())
                for modifier in (Qt.NoModifier, Qt.ControlModifier):
                    app.sendEvent(view, QWheelEvent(pos, pos, QPoint(), QPoint(0, 120),
                                                   Qt.NoButton, modifier, Qt.NoScrollPhase, False))
                self.assertEqual(view.zoom_level, 1.)
                expected = point.copy()
                expected[3-axis] += 1
                np.testing.assert_array_equal(browsed.call_args.args[0], expected)
                QTest.mousePress(view, Qt.MiddleButton, pos=QPoint(10, 20))
                QTest.mouseRelease(view, Qt.MiddleButton, pos=QPoint(30, 45))
                np.testing.assert_array_equal(view.pan_offset, [25, 20])
                picked.assert_not_called()
                browsed.assert_called_once()

    def test_mask_interpolated_and_extended_on_reduced_grid(self):
        volume = np.full((19,31,25), 91, np.uint8)
        nodes = [[3,9,12], [15,21,12]]
        mask = dict(nodes=nodes, axes=np.eye(2), radii=[2,2])
        expected = volume[::3,::3,::3].copy()
        for z in range(7):
            expected[z, z+2, 4] = 0
        filtered = overview(volume,[mask],True)
        self.assertTrue((filtered[expected==0]==0).all())
        self.assertTrue((filtered[:,0,0]==91).all())
        fast = overview(volume,[mask],True,fast=True)
        self.assertEqual(fast[0,1,2], 0)
        self.assertEqual(fast[-1,4,2], 0)
        expected[[0,-1]] = 91
        filtered = overview(volume,[mask],False)
        self.assertTrue((filtered[expected==0]==0).all())
        self.assertTrue((filtered[[0,-1]]==91).all())
        self.assertTrue(np.all(volume == 91))
        self.assertEqual(len(mask["nodes"]), 2)
