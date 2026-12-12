import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import napari
import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QWidget

from rice_root_atlas_assistant.core import sample_frames, straight_frames
from rice_root_atlas_assistant.anatomy_panel import AnatomyPanel
from rice_root_atlas_assistant.anatomy import (LocalContours, RootContours, anchored_contours, calibration_midpoint,
                                             inner_rim, observed_contours, propose_radii, reference_level, section_overlay,
                                             xylem_preview)
from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.views import Companion
from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant.unrolled import Unrolled, refine_interval


class UnrolledTests(unittest.TestCase):
    def test_anatomy_laptop_navigation(self):
        app = QApplication.instance() or QApplication([])
        owner = QWidget()
        owner.roots = [dict(talle=1, type="R")]
        owner.junction_slot = None
        owner.companion = None
        with patch.object(Unrolled, "refresh"), patch.object(Unrolled, "show_section_frame"), \
                patch("rice_root_atlas_assistant.unrolled.AnatomyPanel", new=lambda _: QWidget()):
            e = Unrolled(owner, owner.roots[0])
            self.addCleanup(e.close)
            e.show()
            app.processEvents()
            starting_zoom = e.scene.camera.zoom
            e.zoom_out.click()
            self.assertAlmostEqual(e.scene.camera.zoom, starting_zoom * .8)
            e.zoom_in.click()
            self.assertAlmostEqual(e.scene.camera.zoom, starting_zoom)
            e.show_strips.setChecked(True)
            app.processEvents()
            initial_height = e.canvas.canvas.native.height()
            e.show_strips.setChecked(False)
            app.processEvents()
            self.assertGreater(e.canvas.canvas.native.height(), initial_height)

    def test_xylem_checkbox_protocol_defaults(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            editor = Mock(half=36)
            editor.owner.image.contrast_limits = (0, 255)
            editor.owner.anatomy_threshold = 60
            editor.owner.anatomy_references = dict(background=20, water=100)
            for protocol, marked in [("ATLAS", True), (" tiller ", True), ("MAZE", False),
                                     ("TILLER-MAZE", True), ("maze + Tiller", True), ("TILLER V2", True),
                                     ("HOLLOW STATIC", False), ("not TILLER", False), ("", False)]:
                plant = dict(id="P1", project="P1/Archi", associated={"Junction_HR": "P1/HR"},
                             metadata={"protocol": protocol})
                (folder/"population.json").write_text(json.dumps(dict(type="population", version=2,
                    image_folder="Images", plants=[plant])))
                for project in ("P1/Archi", "P1/HR"):
                    editor.owner.project = folder/project
                    p = AnatomyPanel(editor)
                    self.assertEqual((p.iodinated.isChecked(), p.cavitated.isChecked()), (marked, marked))
                    p.close()

    def test_inner_rim_requires_a_distributed_bright_ring(self):
        y, x = np.indices((81, 81))
        r = np.hypot(y-41, x-38)
        valid = np.ones(r.shape, bool)
        geometry = [40, 40, 9, 41, 38, 30]
        solid = (r < 30)*100.
        annulus = solid.copy()
        annulus[(r < 22) & (r > 9)] = 20
        fraction, source = inner_rim(annulus, valid, geometry)
        self.assertEqual(source, "detected")
        self.assertAlmostEqual(fraction*30, 22, delta=.8)
        for plane, mask in ((solid, valid), (annulus, x < 38),
                            (np.where(x < 38, solid, annulus), valid)):
            self.assertEqual(inner_rim(plane, mask, geometry), (.87, "estimated"))

    @unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"), "Requires OpenGL")
    def test_inner_rim_review_round_trip(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"tube.tif"
            y, x = np.indices((80, 80))-40
            r = np.hypot(y, x)
            plane = np.select([r < 7, r < 16, r < 20], [160, 20, 100], default=0)
            volume = np.repeat(plane[..., None], 24, axis=2).astype(np.uint8)
            tifffile.imwrite(source, volume)
            path = [[40, 40, i] for i in range(4, 20)]
            root = dict(talle=1, type="R1", seed=path[0], path=path, anchor_indices=[])
            write_project(folder, dict(version=1, source=str(source), shape=list(volume.shape),
                                       talles=[path[0]], racines=[root], brouillon=None, anatomy_threshold=50))
            a = Assistant(ViewerModel())
            with patch.object(Companion, "request_overview"):
                a.resume(folder)
            self.addCleanup(a.close)
            self.addCleanup(a.companion.close)
            a.open_unrolled(a.roots[0])
            self.addCleanup(a.unrolled.close)
            app.processEvents()
            p = a.unrolled.anatomy
            self.assertEqual(p.measurement["inner_rim"]["source"], "detected")
            self.assertEqual(p.contours.shape, (3, 361, 2))
            self.assertTrue(all(ring.visible for ring in a.companion.anatomy_rings))
            i = p.index
            p.inner_percent.setValue(82)
            p.save.click()
            saved = read_project(folder)["racines"][0]["anatomy"][str(i)]
            self.assertEqual(saved["inner_rim"], dict(percent=82., source="manual"))
            a.unrolled.slider.setValue(i+1 if i == 0 else i-1)
            a.unrolled.slider.setValue(i)
            self.assertEqual(p.measurement, saved)

    def test_ctrl_wheel_browses_anatomy_and_path_review_without_placing_centers(self):
        for anatomy in (None, Mock()):
            view = Mock(anatomy=anatomy)
            view.inspect3d.isChecked.return_value = False
            view.slider.value.return_value = 10
            event = Mock()
            event.type.return_value = QEvent.Wheel
            event.modifiers.return_value = Qt.ControlModifier
            event.angleDelta.return_value.y.return_value = 240
            self.assertTrue(Unrolled.eventFilter(view, None, event))
            view.slider.setValue.assert_called_once_with(12)
            view.place.assert_not_called()
            if anatomy is not None:
                anatomy.paint_event.assert_not_called()

    def test_reference_patch_and_xylem_clusters(self):
        plane = np.full((31, 31), 100.)
        valid = np.ones(plane.shape, bool)
        geometry = [15, 15, 9, 15, 15, 13]
        references = {"background": 20, "water": 100}
        plane[10:12, 14:17] = 20
        plane[17:19, 14:17] = 180
        plane[18, 15] = 220
        plane[15, 20] = 1000  # Isolated hot pixel must not drive the threshold.
        plane[15, 10] = 0
        plane[15, 4:7] = 255  # Outside the stele.
        valid[10, 14] = False
        dark, bright, threshold = xylem_preview(plane, valid, geometry, references)
        self.assertEqual(calibration_midpoint(references), 60)
        volume = np.full((9, 9, 9), 20.)
        volume[2:5, 2:7, 2:7] = 100
        volume[4, 4, 4] = 1000
        self.assertEqual(reference_level(volume, (4, 4, 4)), 100)
        self.assertEqual(reference_level(volume, (5, 4, 4)), 20)
        with self.assertRaises(ValueError):
            reference_level(volume, (1, 4, 4))
        with self.assertRaises(ValueError):
            calibration_midpoint({"background": 100, "water": 20})
        self.assertEqual((dark.sum(), bright.sum(), threshold), (5, 6, 160))
        for cavitated, iodinated in ((False, False), (False, True), (True, False)):
            d, b, t = xylem_preview(plane, valid, geometry, references, cavitated=cavitated, iodinated=iodinated)
            self.assertEqual((d.sum(), b.sum(), t), (5*cavitated, 6*iodinated, 160 if iodinated else None))
        self.assertIsNone(xylem_preview(np.full_like(plane, 100), valid, geometry, references)[2])

    def test_calibrated_contour_finds_outer_transition(self):
        y, x = np.indices((72, 72)) - 36
        r = np.hypot(y, x)
        plane = np.select([r <= 7, r <= 13, r <= 20], [180., 110., 78.], default=20.)
        contours = RootContours(plane[None], 36, outer_level=60)
        contours.scan(1)
        np.testing.assert_allclose(contours.raw[0], [7, 20], atol=.7)
        np.testing.assert_array_equal(observed_contours(plane, (36, 36), 0),
                                      observed_contours(plane, (36, 36)))

    def test_first_tiller_calibration_and_anatomy_window(self):
        app = QApplication.instance() or QApplication([])
        viewer = napari.Viewer(show=False)
        self.addCleanup(viewer.close)
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            source = folder/"tube.tif"
            y, x = np.indices((76, 76)) - 38
            r = np.hypot(y, x)
            plane = np.select([r <= 8, r <= 16], [100, 75], default=20).astype(np.uint8)
            volume = np.repeat(plane[..., None], 40, axis=2)
            volume[36:41, 36:41, 4:9] = 180
            volume[12:17, 12:17, 4:9] = 40
            tifffile.imwrite(source, volume)
            path = [[38, 38, i] for i in range(4, 36)]
            root = dict(talle=1, type="R1", seed=path[0], path=path, anchor_indices=[])
            a = Assistant(viewer)
            self.addCleanup(a.close)
            a.load(source, new_folder=folder)
            gated = (a.stake_button, a.start_button, a.up_button, a.code)
            self.assertTrue(all(not w.isEnabled() for w in gated))
            self.assertTrue(a.add_tiller_button.isEnabled())
            self.assertTrue(a.show_views_action.isEnabled())
            viewer.window._qt_window.show()
            a.marker.add(path[0])
            a.add_tiller_button.click()
            a.marker.add([38, 38, 6])
            a.cancel_tiller_button.click()
            self.assertEqual(read_project(folder)["talles"], [])
            self.assertTrue(all(not w.isEnabled() for w in gated))
            a.add_tiller_button.click()
            a.marker.add([38, 38, 0])
            self.assertIn("0/3", a.tiller_calibration_hint.text())
            viewer.reset_view()
            app.processEvents()
            canvas = viewer.window._qt_viewer.canvas
            transform = canvas.layer_to_visual[a.image].node.get_transform("visual", "canvas")
            xy = transform.map([6, 38, 0])
            QTest.mouseClick(canvas.native, Qt.LeftButton, pos=QPoint(*np.rint(xy[:2]/xy[3]).astype(int)))
            self.assertEqual(list(a.tiller_samples["water"].values()), [180])
            a.marker.add(next(iter(a.tiller_samples["water"])))
            self.assertIn("1/3", a.tiller_calibration_hint.text())
            for x in (12, 18):
                a.pick_companion_section([38, 38, x])
            self.assertIn("background", a.tiller_calibration_hint.text())
            for x in (22, 24, 28):
                a.marker.add([38, 38, x])
            self.assertIn("0/3", a.tiller_calibration_hint.text())
            self.assertEqual(read_project(folder)["talles"], [])
            for x in (6, 12):
                a.marker.add([14, 14, x])
            self.assertEqual(read_project(folder)["talles"], [])
            with patch.object(a, "save_project", side_effect=OSError("test write failure")):
                a.marker.add([14, 14, 18])
            self.assertEqual(a.tillers, [])
            self.assertIsNone(a.anatomy_references)
            self.assertIsNone(a.background_noise)
            self.assertTrue(all(not w.isEnabled() for w in gated))
            self.assertIn("test write failure", a.tiller_calibration_hint.text())
            for x in (6, 12, 18):
                a.marker.add([14, 14, x])
            state = read_project(folder)
            self.assertEqual(state["talles"], [path[0]])
            self.assertEqual(state["anatomy_threshold"], 60)
            self.assertEqual(state["anatomy_references"], {"background": 20, "water": 100})
            voxels = np.concatenate([volume[12:17, 12:17, x-2:x+3].ravel() for x in (6, 12, 18)])
            np.testing.assert_allclose(state["background_noise"], [voxels.mean(), voxels.std()])
            self.assertTrue(all(w.isEnabled() for w in gated))
            a.marker.add([40, 40, 8])
            a.add_tiller()
            self.assertEqual(len(a.tillers), 2)
            self.assertIsNone(a.pending_tiller)
            write_project(folder, dict(read_project(folder), racines=[root]))
            viewer = napari.Viewer(show=False)
            self.addCleanup(viewer.close)
            a = Assistant(viewer)
            self.addCleanup(a.close)
            a.resume(folder)
            window = viewer.window._qt_window
            window.resize(987, 812)
            window.show()
            app.processEvents()
            a.open_unrolled(a.roots[0])
            e = a.unrolled
            self.addCleanup(e.close)
            app.processEvents()
            self.assertEqual(e.size(), window.size())
            p = e.anatomy

            self.assertEqual(p.references, {"background": 20, "water": 100})
            self.assertEqual(p.threshold.value(), 60)
            self.assertFalse(p.threshold.isEnabled())
            self.assertAlmostEqual(p.controls[5].value(), 16, delta=.8)
            self.assertNotIn("presumed void", p.summary.text())
            p.cavitated.click()
            self.assertIn("presumed void", p.summary.text())
            self.assertNotIn("presumed iodine", p.summary.text())
            p.iodinated.click()
            self.assertIn("presumed iodine", p.summary.text())
            e.resize(910, 780)
            self.assertEqual(e.width(), 910)

    def test_two_longitudinal_axes_display_distinct_center_planes(self):
        from rice_root_atlas_assistant.unrolled import Longitudinal
        app = QApplication.instance() or QApplication([])
        stack = np.arange(3*5*5, dtype=np.uint8).reshape(3,5,5)
        first, second = Longitudinal(1), Longitudinal(2)
        first.set_stack(stack, (0,255))
        second.set_stack(stack, (0,255))
        for section in range(3):
            for offset in range(5):
                self.assertEqual(first.image.pixelColor(section, offset).red(), int(stack[section,2,offset]))
                self.assertEqual(second.image.pixelColor(section, offset).red(), int(stack[section,offset,2]))
        first.close()
        second.close()

    def test_refine_propagates_on_curved_baseline_and_respects_controls(self):
        s = np.linspace(0,np.pi/2,101)
        base = np.column_stack((60+50*np.cos(s),60+50*np.sin(s),np.full(101,20.)))
        edited = base.copy()
        edited[[5,95],2] += [4,-2]
        result = refine_interval(base,edited,[5,55,95],[5,95],(150,150,50))
        np.testing.assert_array_equal(result[[5,55,95]],edited[[5,55,95]])
        np.testing.assert_allclose(result[[30,75],2],[22,19])
        np.testing.assert_array_equal(result[:,:2],base[:,:2])
        np.testing.assert_array_equal(result[[0,-1]],base[[0,-1]])

    def test_distant_picks_leave_a_gap_and_taper_to_zero_at_100_voxels(self):
        x = np.arange(600.)
        base = np.column_stack((np.full_like(x, 20), np.full_like(x, 20), x))
        edited = base.copy()
        edited[[120,420],1] += 4
        result = refine_interval(base, edited, [], [120,420], (50,50,600))
        distance = np.minimum(abs(x-120),abs(x-420))
        np.testing.assert_array_equal(result[distance>=100],base[distance>=100])
        self.assertGreater(result[219,1],base[219,1])
        self.assertLess(result[219,1]-base[219,1],.01)
        np.testing.assert_array_equal(result[[120,420]],edited[[120,420]])

    def test_undo_picks_restores_current_cycle_only(self):
        self.app = QApplication.instance() or QApplication([])
        self.viewer = ViewerModel()
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            source = folder/"tube.tif"
            volume = np.zeros((48,48,600),np.uint8)
            volume[22:27,22:27,:] = 195
            tifffile.imwrite(source,volume)
            raw = [[24,24,x] for x in range(4,595,2)]
            draft = dict(talle=1,type="R",seed=raw[0],path=raw,anchor_indices=[])
            write_project(folder,dict(version=1,source=str(source),shape=list(volume.shape),
                                       talles=[raw[0]],racines=[],brouillon=draft))
            a = Assistant(self.viewer)
            self.addCleanup(a.close)
            a.resume(folder)
            e = Unrolled(a)
            self.addCleanup(e.close)

            def pick(section, offset):
                e.slider.setValue(section)
                e.place(e.half+offset,e.half)

            initial = a.preview.data.copy()
            self.assertFalse(e.undo_picks_button.isEnabled())
            pick(120,2)
            self.assertTrue(e.undo_picks_button.isEnabled())
            arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(initial,axis=0),axis=1))]
            outside = abs(arc-arc[120]) >= 100
            np.testing.assert_array_equal(a.preview.data[outside],initial[outside])
            e.undo_picks_button.click()
            np.testing.assert_array_equal(a.proposal,raw)
            np.testing.assert_array_equal(a.preview.data,initial)
            self.assertIsNone(a.manual_preview)
            self.assertEqual(len(e.verified.data),0)

            pick(120,2)
            pick(420,-2)
            e.refine_button.click()
            self.assertIn("Refinement computed", e.status.text())
            self.assertFalse(e.undo_picks_button.isEnabled())
            baseline = read_project(folder)["brouillon"]
            baseline_preview = a.preview.data.copy()
            baseline_green = e.verified.data.copy()
            self.assertEqual(len(baseline_green),2)
            outside &= abs(arc-arc[420]) >= 100
            np.testing.assert_array_equal(baseline_preview[outside],initial[outside])
            np.testing.assert_array_equal(np.asarray(baseline["manual_preview"]["line"])[outside],initial[outside])

            pick(120,3)  # Reconfirm an existing green point, at a new position.
            pick(520,2)
            self.assertEqual(len(e.verified.data),3)
            self.assertTrue(e.refine_button.isEnabled())
            e.undo_picks_button.click()
            np.testing.assert_array_equal(a.preview.data,baseline_preview)
            np.testing.assert_array_equal(e.verified.data,baseline_green)
            saved = read_project(folder)["brouillon"]
            for key in ("path","anchor_indices","center_corrections","manual_preview"):
                self.assertEqual(saved[key],baseline[key])
            self.assertFalse(e.undo_picks_button.isEnabled())
            self.assertFalse(e.refine_button.isEnabled())

    def test_global_radius_profile_and_refit(self):
        model = RootContours(np.zeros((320,2,2)),36)
        observed = np.tile([36.,36.,7.,36.,36.,18.], (320,1))
        observed[:,2] += np.arange(320)*.005
        observed[120:146,5] += 6  # Too long for the old seven-section filter.
        observed[133,5] += 2
        with patch("rice_root_atlas_assistant.anatomy.observed_contours",
                   side_effect=[None if 45<=i<=50 else v for i,v in enumerate(observed)]):
            for _ in range(20):
                model.scan(16)
        model.refit({})
        np.testing.assert_allclose(model.radii[:,1], 18, atol=.01)
        np.testing.assert_allclose(model.radii[100:200,0],observed[100:200,2], atol=.02)
        self.assertEqual(model.worst({}), 133)
        anchor = dict(geometry=[36,36,7.5,36,36,19], dark_px=0)
        model.refit({"133":anchor})
        np.testing.assert_allclose(model.radii[133], [7.5,19])
        self.assertLessEqual(np.abs(np.diff(model.radii,axis=0)).max(), .01000001)
        self.assertAlmostEqual(model.radii[183,1], 18.5)
        self.assertAlmostEqual(model.radii[234,1], 18)
        self.assertNotEqual(model.worst({"133":anchor}),133)
        model.refit({"133":anchor,"135":dict(geometry=observed[135],dark_px=12)})
        self.assertTrue(model.conflict[134])
        np.testing.assert_allclose(model.radii[135],observed[135,[2,5]])

    def test_contours_use_distance_and_only_readable_anchors(self):
        a = np.array([36,35,4,35,34,10])
        b = a + [2,-2,1,1,2,4]
        records = {"1": dict(geometry=a, dark_px=0), "4": dict(geometry=b, dark_px=8),
                   "2": dict(geometry=b*2, dark_px=None)}
        distance = [0, 2, 3, 4, 10, 11]
        base = np.zeros(6)
        np.testing.assert_allclose(anchored_contours(records,distance,3,lambda i:(base,""))[0], a+.25*(b-a))
        records = {"8":dict(geometry=a, dark_px=0)}
        for i in range(17):
            expected = a*max(0, 1-abs(i-8)/6)
            np.testing.assert_allclose(anchored_contours(records,range(17),i,lambda j:(base,""))[0], expected)

    def test_edge_fit_and_isolated_outlier(self):
        y, x = np.indices((72,72))-36
        stack = []
        for i in range(11):
            root = np.hypot(y-1, x+1) <= (24 if i==5 else 18+i*.1)
            stele = np.hypot(y+1,x-1) <= 7
            stack.append(90*root+120*stele)
        model = LocalContours(np.array(stack),36)
        for i in (3,5):
            geometry, status = model(i)
            np.testing.assert_allclose(geometry, [35,37,7,37,35,18+i*.1], atol=.8)
            self.assertIn("Uncertain" if i==5 else "Consistent edges", status)

    def test_anatomy_concentric_disks(self):
        y, x = np.indices((72,72))-36
        r = np.hypot(y,x)
        plane = np.select([r<=6, r<=18], [210,90], default=0)
        plane[(x<0) & (r>6) & (r<=18)] = 35
        np.testing.assert_allclose(propose_radii(plane,(36,36)), (6,18), atol=1)
        valid = np.ones_like(plane, dtype=bool)
        geometry = (36,36,6,36,36,18)
        _, area, dark, reason = section_overlay(plane,valid,geometry,40)
        cortex = (r>6) & (r<=18)
        self.assertEqual((area,dark,reason), (cortex.sum(), (cortex & (x<0)).sum(), ""))
        valid[36,20] = False
        self.assertTrue(section_overlay(plane,valid,geometry,40)[-1])

    def test_oblique_curved_frame_matches_source_intensity(self):
        z,y,x = np.indices((48,48,48))
        frames = straight_frames([[10,20,18],[18,24,21],[27,22,29]])
        stack = sample_frames((100*z+10*y+x).astype(float),frames,6)
        centers,rows,cols = frames
        for r,c in [(6,6),(3,8),(9,5)]:
            source = centers+(r-6)*rows+(c-6)*cols
            np.testing.assert_allclose(stack[:,r,c],source @ [100,10,1])

    @unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),"Requires OpenGL")
    def test_editor_gestures_and_persistence(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"tube.tif"
            volume = np.zeros((48,48,60),np.uint8)
            volume[23:26,22:25,:] = 195
            tifffile.imwrite(source,volume)
            raw = [[24,24,x] for x in range(4,55,2)]
            draft = dict(talle=1,type="R1",seed=raw[0],path=raw,anchor_indices=[])
            write_project(folder,dict(version=1,source=str(source),shape=list(volume.shape),
                                      talles=[raw[0]],racines=[],brouillon=draft))
            a = Assistant(ViewerModel())
            with patch.object(Companion,"request_overview"):
                a.resume(folder)
            self.addCleanup(a.close)
            self.addCleanup(a.companion.close)
            c = a.companion
            app.processEvents()
            def pixel(canvas,layer,xyz):
                node = canvas.canvas.layer_to_visual[layer].node
                p = node.get_transform("visual","canvas").map(xyz)
                return QPoint(*np.rint(p[:2]/p[3]).astype(int))
            QTest.mouseDClick(c.canvas.canvas.native,Qt.LeftButton,pos=pixel(c.canvas,c.proposed_layer,
                                                                            c.proposed_layer.data[20,::-1]))
            app.processEvents()
            e = a.unrolled
            self.assertIsNotNone(e)
            self.assertIsNone(e.anatomy)
            self.assertFalse(e.refine_button.isEnabled())
            self.assertTrue(c.unrolled_frame.visible)
            first_square = c.unrolled_frame.pos.copy()
            self.assertFalse(any(r.visible for r in c.anatomy_rings))
            self.assertEqual(c.unrolled_frame.width, 2)
            self.assertEqual(c.unrolled_frame.color, "white")
            stack = e.image.data
            e.slider.setValue(30)
            app.processEvents()
            square = c.unrolled_frame.pos[:, ::-1]
            self.assertFalse(np.array_equal(first_square, c.unrolled_frame.pos))
            center, row, col = (axis[30] for axis in e.frames)
            np.testing.assert_allclose(square[0], center-(e.half+.5)*(row+col), atol=1e-5)
            np.testing.assert_allclose(square[1]-square[0], 2*e.half*col, atol=1e-5)
            np.testing.assert_allclose(square[2]-square[1], 2*e.half*row, atol=1e-5)
            np.testing.assert_array_equal(square[0], square[-1])
            xy = pixel(e.canvas,e.marker,[e.half+3,e.half-2,0])
            QTest.mouseClick(e.canvas.canvas.native,Qt.LeftButton,pos=xy)
            app.processEvents()
            self.assertEqual(len(a.center_corrections),1)
            e.confirm()
            self.assertFalse(e.refine_button.isEnabled())
            rec = a.center_corrections[0]
            self.assertEqual(rec["index"],15)
            np.testing.assert_allclose(rec["after"],e.frames[0][30]-2*e.frames[1][30]+3*e.frames[2][30],atol=.3)
            e.slider.setValue(12)
            e.confirm()
            self.assertEqual(len(a.center_corrections),2)
            self.assertTrue(e.refine_button.isEnabled())
            np.testing.assert_array_equal(e.verified.size, [4, 4])
            np.testing.assert_array_equal(a.preview.data[30],np.asarray(rec["after"],dtype=a.preview.data.dtype))
            self.assertIs(e.image.data,stack)
            e.place(0,0)
            self.assertIn("hors du TIFF",e.status.text())
            a.undo()
            e.confirm()
            self.assertIn("refreshed",e.status.text())
            e.refresh()
            self.assertIsNot(e.image.data,stack)
            self.assertEqual(read_project(folder)["brouillon"]["center_corrections"],[rec])
            e.slider.setValue(30)
            e.confirm()
            e.slider.setValue(6)
            e.place(e.half+3,e.half+1)
            prior = a.proposal.copy()
            old_stack = e.image.data
            anchors = a.anchors.copy()
            e.refine_button.click()
            self.assertIn("Refinement computed",e.status.text())
            self.assertFalse(e.refine_button.isEnabled())
            self.assertIsNot(old_stack,e.image.data)
            np.testing.assert_equal(prior[anchors],a.proposal[anchors])
            self.assertGreater(np.linalg.norm(prior[9]-a.proposal[9]),.1)
            np.testing.assert_allclose(read_project(folder)["brouillon"]["path"],a.proposal)
            e.inspect3d.setChecked(True)
            self.assertEqual(e.scene.dims.ndisplay,3)
            np.testing.assert_array_equal(e.verified.size, [3,3])
            original_3d_sizes = c.proposed_layer.size.copy()
            with patch.object(a.center_flow,"maybe_train"):
                a.accept()
            self.assertIsNone(a.unrolled)
            self.assertFalse(c.unrolled_frame.visible)
            self.assertEqual(len(read_project(folder)["racines"][0]["center_corrections"]),2)
            layer = c.root_layers[0]
            self.assertTrue(np.all(a.root_layers[0].size == 4))
            np.testing.assert_array_equal(layer.size, original_3d_sizes)
            base = layer.face_color.copy()
            QTest.mouseDClick(c.canvas.canvas.native,Qt.LeftButton,pos=pixel(c.canvas,layer,layer.data[20,::-1]))
            self.assertIs(a.unrolled.root,a.roots[0])
            editor = a.unrolled
            panel = editor.anatomy
            self.assertTrue(panel.isVisible())
            editor.slider.setValue(20)
            self.assertEqual(panel.index, 20)
            self.assertNotIn("anatomy", editor.root)
            panel.controls[2].setValue(2)
            panel.controls[5].setValue(5)
            center, row, col = (axis[20] for axis in editor.frames)
            panel.inner_percent.setValue(82)
            self.assertEqual(panel.measurement["inner_rim"], dict(percent=82., source="manual"))
            circles = np.reshape(panel.measurement["geometry"], (2,3)).tolist()
            circles.append([*circles[1][:2], 5*.82])
            self.assertEqual(len(c.anatomy_rings), len(circles))
            for ring, (cy,cx,r) in zip(c.anatomy_rings, circles):
                self.assertTrue(ring.visible)
                delta = ring.pos[:,::-1] - (center+(cy-editor.half)*row+(cx-editor.half)*col)
                np.testing.assert_allclose(np.linalg.norm(delta,axis=1), r, atol=1e-5)
                np.testing.assert_allclose(delta @ np.cross(row,col), 0, atol=1e-5)
            self.assertFalse(panel.save.isEnabled())
            panel.threshold.setValue(80)
            panel.lock.click()
            self.assertFalse(panel.threshold.isEnabled())
            self.assertTrue(panel.save.isEnabled())
            app.processEvents()
            native = editor.canvas.canvas.native
            spot = pixel(editor.canvas, panel.layer, [editor.half,editor.half,0])
            def wheel(delta):
                event = QWheelEvent(QPointF(spot),QPointF(native.mapToGlobal(spot)),QPoint(),QPoint(0,delta),
                                    Qt.NoButton,Qt.NoModifier,Qt.NoScrollPhase,False)
                QApplication.sendEvent(native,event)
                app.processEvents()
            def check_stroke():
                frame = native.grabFramebuffer()
                edge = panel.outlines[1]
                mapped = edge.get_transform("visual","canvas").map(edge.pos[0])
                x,y = np.rint(mapped[:2]/mapped[3]*frame.devicePixelRatio()).astype(int)
                colors = [frame.pixelColor(int(x+k),int(y)) for k in range(-5,6)]
                width = sum(c.green()>180 and c.red()<110 for c in colors)
                self.assertIn(width, (1,2))
            check_stroke()
            starting_zoom = editor.scene.camera.zoom
            wheel(360)
            self.assertGreater(editor.scene.camera.zoom, starting_zoom)
            self.assertEqual(editor.slider.value(),20)
            check_stroke()
            for circle, hit in ((0,1), (1,2)):
                old = panel.handle_xy.copy()
                old_geometry = panel.measurement["geometry"].copy()
                xy = panel.handles.get_transform("visual","canvas").map(old[hit])
                press = QPoint(*np.rint(xy[:2]/xy[3]).astype(int))
                end = press+QPoint(8,6)
                QTest.mousePress(native, Qt.LeftButton, pos=press)
                QTest.mouseMove(native, end)
                QTest.mouseRelease(native, Qt.LeftButton, pos=end)
                np.testing.assert_allclose(panel.handle_xy[hit ^ 1], old[hit ^ 1], atol=.13)
                self.assertGreater(np.linalg.norm(panel.handle_xy[hit]-old[hit]), .4)
                other = slice(2*(1-circle), 2*(1-circle)+2)
                np.testing.assert_array_equal(panel.handle_xy[other], old[other])
                for field, value in zip(panel.controls,old_geometry):
                    field.setValue(value)
            wheel(-360)
            panel.brush.setCurrentIndex(2)
            panel.blind.setChecked(True)
            target = pixel(editor.canvas, panel.layer, [editor.half+4,editor.half,0])
            QTest.mouseClick(editor.canvas.canvas.native,Qt.LeftButton,pos=target)
            self.assertTrue(np.any(panel.labels == 2))
            self.assertLess(panel.measurement["dark_px"], panel.measurement["predicted_dark_px"])
            for key in ("path", "stele", "aerenchyma"):
                editor.owner.set_root_review(0, key, True)
            self.assertTrue(panel.dirty)
            panel.save.click()
            self.assertFalse(panel.dirty)
            self.assertEqual(editor.root["review"], {"path": True, "stele": False, "aerenchyma": False})
            self.assertEqual(read_project(folder)["anatomy_threshold"], 80)
            self.assertEqual(read_project(folder)["racines"][0]["anatomy"]["20"], panel.measurement)
            editor.slider.setValue(21)
            self.assertFalse(panel.labels.any())
            self.assertIn("correction locale", panel.summary.text())
            self.assertNotIn("21", editor.root["anatomy"])
            panel.controls[5].setValue(7)
            editor.slider.setValue(24)
            panel.controls[5].setValue(9)
            panel.save.click()
            editor.slider.setValue(22)
            self.assertAlmostEqual(panel.controls[5].value(), 7)
            editor.slider.setValue(20)
            self.assertTrue(np.any(panel.labels == 2))
            panel.brush.setCurrentIndex(3)
            QTest.mouseClick(editor.canvas.canvas.native,Qt.LeftButton,pos=target)
            self.assertIsNone(panel.measurement["dark_px"])
            editor.anatomy_toggle.click()
            self.assertIsNone(panel.layer)
            self.assertFalse(any(r.visible for r in c.anatomy_rings))
            editor.anatomy_toggle.click()
            self.assertIsNotNone(panel.layer)
            editor.inspect3d.setChecked(True)
            self.assertIsNone(panel.layer)
            self.assertFalse(any(r.visible for r in c.anatomy_rings))
            editor.inspect3d.setChecked(False)
            self.assertTrue(panel.isVisible())
            self.assertTrue(c.unrolled_frame.visible)
            np.testing.assert_array_equal(a.unrolled.line,a.roots[0]["path"])
            a.unrolled.confirm()
            self.assertIsNone(read_project(folder)["brouillon"])
            a.unrolled.close()
            self.assertFalse(any(r.visible for r in c.anatomy_rings))
            self.assertFalse(c.unrolled_frame.visible)
            QTest.mouseClick(c.canvas.canvas.native,Qt.LeftButton,pos=pixel(c.canvas,layer,layer.data[20,::-1]))
            self.assertIs(c.selected_path,layer)
            np.testing.assert_array_equal(layer.face_color[:,:3],1)
            c.shade_paths()
            np.testing.assert_allclose(layer.face_color[:,3],base[:,3])
            QTest.mouseClick(c.canvas.canvas.native,Qt.LeftButton,pos=QPoint(2,2))
            self.assertIsNone(c.selected_path)
            np.testing.assert_allclose(layer.face_color,base)
            a.show()
            item=a.root_list.item(0)
            a.scroll.ensureWidgetVisible(a.root_list)
            QTest.mouseClick(a.root_list.viewport(),Qt.LeftButton,pos=a.root_list.visualItemRect(item).center())
            self.assertIs(c.selected_path,layer)
            np.testing.assert_array_equal(layer.face_color[:,:3],1)
            QTest.mouseClick(a.status,Qt.LeftButton)
            self.assertIsNone(c.selected_path)
            np.testing.assert_allclose(layer.face_color,base)
