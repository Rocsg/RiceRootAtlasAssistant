import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.views import Companion
from rice_root_atlas_assistant.widget import Assistant


@unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),
                     "Requires a Qt/OpenGL display")
class CenterDragTests(unittest.TestCase):
    def test_quick_click_target_then_track_both_sides_and_accept(self):
        from tempfile import TemporaryDirectory
        from time import monotonic
        from types import SimpleNamespace

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"tube.tif"
            z, y, x = np.ogrid[:141, :60, :60]
            tube = (z >= 8) & (z <= 134) & ((y-30)**2+(x-30)**2 <= 36)
            tifffile.imwrite(source, tube.astype("uint8")*150)
            write_project(folder, dict(version=1, source=str(source), shape=list(tube.shape),
                                       talles=[[4, 30, 30]], junction_slot=1, racines=[], brouillon=None))
            a = Assistant(ViewerModel())
            with patch.object(Companion, "request_overview"):
                a.resume(folder)
            try:
                a.fit_fields[0].setValue(25)
                c = a.companion
                actions = c.root_actions
                app.processEvents()

                def wait():
                    deadline = monotonic()+10
                    while (actions.worker is not None or a.center_flow.cancel is not None
                           or a.center_flow.growing is not None):
                        app.processEvents()
                        self.assertLess(monotonic(), deadline)

                def gesture(delta):
                    event = SimpleNamespace(type="mouse_press", modifiers=(), button=1,
                                            pos=np.array([20., 100.]))
                    callback = c.pick_tiller(None, event)
                    next(callback)
                    event.pos = event.pos + delta
                    event.type = "mouse_release"
                    list(callback)

                with patch.object(c, "tiller_layer", None), patch.object(c, "voxel_at",
                        return_value=np.array([70, 30, 33])):
                    gesture(8)
                    self.assertTrue(actions.buttons["target"].isHidden())
                    gesture(0)
                    self.assertFalse(actions.buttons["target"].isHidden())
                    self.assertEqual(actions.buttons["target"].x(), 70)
                    self.assertEqual(actions.timer.interval(), 5000)
                    actions.timer.timeout.emit()
                    self.assertTrue(actions.buttons["target"].isHidden())
                    gesture(0)
                    actions.buttons["target"].click()
                    wait()
                    self.assertTrue(actions.cylinder.visible, a.status.text())
                    actions.buttons[1].click()
                    wait()
                    self.assertTrue(actions.buttons[1].isHidden())
                    self.assertFalse(actions.buttons[-1].isHidden())
                    with patch.object(c, "voxel_at", return_value=np.array([89, 30, 32])):
                        gesture(0)
                        wait()
                    self.assertFalse(actions.buttons[1].isHidden(), a.status.text())
                    actions.buttons[1].click()
                    wait()
                    upper = a.proposal.copy()
                    self.assertIn([89, 30, 30], upper[a.anchors].tolist())
                    actions.buttons[-1].click()
                    wait()
                    np.testing.assert_equal(a.proposal[-len(upper):], upper)
                    self.assertFalse(actions.buttons["accept"].isHidden())
                    with patch.object(a.center_flow, "maybe_train"):
                        actions.buttons["accept"].click()
                    self.assertEqual(len(read_project(folder)["racines"]), 1)
                    self.assertTrue(all(button.isHidden() for button in actions.buttons.values()))
            finally:
                a.retire()
                a.close()

    def test_shift_pick_xy_restart_both_sides_and_undo(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from time import monotonic
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder/"volume.tif"
            z,y,x = np.ogrid[:42,:40,:40]
            tube = ((x-20)**2+(y-18)**2<=16) & (z>=2) & (z<=39)
            tifffile.imwrite(source, tube.astype(np.uint8)*150)
            raw = np.array([[z,18,20] for z in range(8,33)])
            draft = dict(talle=1,type="R",seed=raw[0].tolist(),path=raw.tolist(),
                         anchor_indices=[12],interior_click=raw[12].tolist())
            write_project(folder,dict(version=1,source=str(source),shape=list(tube.shape),
                                      talles=[[1,18,20]],racines=[],brouillon=draft))
            a = Assistant(ViewerModel())
            with patch.object(Companion,"request_overview"):
                a.resume(folder)
            c = a.companion
            try:
                c.scene.camera.angles = (25,18,-40)
                c.scene.camera.center = tuple(raw[12])
                c.scene.camera.zoom = 8
                app.processEvents()
                for idx in (6,18):
                    layer = c.proposed_layer
                    j = np.linalg.norm(layer.data-raw[idx],axis=1).argmin()
                    transform = c.canvas.canvas.layer_to_visual[layer].node.get_transform("visual","canvas")
                    p = transform.map(layer.data[j,::-1])
                    e = SimpleNamespace(type="mouse_press",modifiers=("Shift",),button=1,pos=p[:2]/p[3])
                    cb = c.pick_tiller(None,e)
                    next(cb)
                    e.type = "mouse_release"
                    list(cb)
                    self.assertIsNotNone(a.slice_edit)
                    np.testing.assert_equal(a.focus,raw[idx])
                    self.assertTrue(a.growth_marker.visible)
                    self.assertIn("pause",c.tracking_status.text())
                    np.testing.assert_equal(a.proposal,raw)
                    a.marker.add(raw[idx]+[1,2,0])  # wrong slice cannot trim
                    np.testing.assert_equal(a.proposal,raw)
                    wrong_side = 40 if idx < 12 else 1
                    a.viewer.dims.set_current_step(0,wrong_side)
                    self.assertFalse(a.growth_marker.visible)
                    a.marker.add([wrong_side,20,20])
                    self.assertIsNone(a.center_flow.cancel)
                    np.testing.assert_equal(a.proposal,raw)
                    a.pick_draft_center(j)
                    target = raw[idx+1]+[0,2,0]
                    a.viewer.dims.set_current_step(0,int(target[0]))
                    np.testing.assert_equal(a.growth_marker.data[0],raw[idx+1])
                    self.assertIsNone(a.center_flow.cancel)
                    a.marker.add(target)
                    self.assertEqual(c.tracking_status.text(), "Calculating…")
                    until = monotonic()+8
                    while a.center_flow.growing is not None or a.center_flow.cancel is not None:
                        app.processEvents()
                        self.assertLess(monotonic(),until)
                    rec, = a.center_corrections
                    self.assertTrue(c.tracking_status.isHidden())
                    np.testing.assert_equal(rec["before"],raw[idx+1])
                    np.testing.assert_equal(a.proposal[rec["index"]],target)
                    if idx<12:
                        self.assertLess(a.proposal[0,0],target[0])
                        np.testing.assert_equal(a.proposal[-13:],raw[12:])
                    else:
                        self.assertGreater(a.proposal[-1,0],target[0])
                        np.testing.assert_equal(a.proposal[:13],raw[:13])
                    self.assertEqual(read_project(folder)["brouillon"]["center_corrections"],[rec])
                    a.undo()
                    np.testing.assert_equal(a.proposal,raw)
            finally:
                c.close()
                a.close()

    def test_canvas_drag_undo_resume_and_accept(self):
        app = QApplication.instance() or QApplication([])
        folder = Path.cwd()/(".drag-test-"+uuid4().hex)
        folder.mkdir()
        self.addCleanup(shutil.rmtree, folder)
        source = folder/"volume.tif"
        volume = np.zeros((40, 40, 52), np.uint8)
        raw = np.array([[20, 18, x] for x in range(6, 43, 2)])
        volume[20, 18, :] = 128
        tifffile.imwrite(source, volume)
        draft = dict(talle=1, type="R1", seed=raw[0].tolist(), path=raw.tolist(), anchor_indices=[6])
        write_project(folder, dict(version=1, source=str(source), shape=list(volume.shape),
                                  talles=[raw[0].tolist()], racines=[], brouillon=draft))

        def resume():
            a = Assistant(ViewerModel())
            with patch.object(Companion, "request_overview"):
                a.resume(folder)
            self.addCleanup(a.close)
            self.addCleanup(a.companion.close)
            a.companion.scene.camera.angles = (25, 18, -40)
            a.companion.scene.camera.perspective = 35
            a.companion.scene.camera.center = tuple(raw[9])
            a.companion.scene.camera.zoom = 7
            app.processEvents()
            return a

        a = resume()
        c = a.companion
        line = c.proposed_layer.data.copy()
        j = int(np.linalg.norm(line-raw[9], axis=1).argmin())
        self.assertNotEqual(j, 9)  # fitted line resampled at 1 voxel, raw at 2
        node = c.canvas.canvas.layer_to_visual[c.proposed_layer].node
        transform = node.get_transform("visual", "canvas")

        def project(p):
            homogeneous = transform.map(p[::-1])
            return homogeneous[:3]/homogeneous[3]

        before = project(line[j])
        def mouse(kind, xy):
            held = kind != QEvent.MouseButtonRelease
            event = QMouseEvent(kind, QPointF(*xy), QPointF(*xy),
                                Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton,
                                Qt.LeftButton if held else Qt.NoButton, Qt.AltModifier)
            QApplication.sendEvent(c.canvas.canvas.native, event)

        end = before[:2]+[4, -13]
        mouse(QEvent.MouseButtonPress, project(line[2])[:2])
        self.assertIsNone(c.center_drag)  # confirmed segment is not editable
        mouse(QEvent.MouseButtonRelease, project(line[2])[:2])
        mouse(QEvent.MouseButtonPress, before[:2])
        mouse(QEvent.MouseMove, end)
        QApplication.sendEvent(c.canvas.canvas.native, QEvent(QEvent.UngrabMouse))
        np.testing.assert_array_equal(c.proposed_layer.data, line)
        self.assertFalse(a.center_corrections)

        def drag():
            mouse(QEvent.MouseButtonPress, before[:2])
            mouse(QEvent.MouseMove, end)
            np.testing.assert_array_equal(a.proposal, raw)
            np.testing.assert_allclose(project(c.proposed_layer.data[j]), [*end, before[2]], atol=1e-4)
            self.assertFalse(read_project(folder)["brouillon"].get("center_corrections"))
            mouse(QEvent.MouseButtonRelease, end)

        with patch.object(a.center_flow, "stop_growth", wraps=a.center_flow.stop_growth) as stop:
            drag()
            stop.assert_called_once()
        edited = a.proposal.copy()
        np.testing.assert_array_equal(edited[:7], raw[:7])
        np.testing.assert_array_equal(edited[13:], raw[13:])
        self.assertFalse(np.array_equal(edited[8], raw[8]))
        self.assertEqual(a.anchors, [6, 9])
        record = dict(before=raw[9].tolist(), after=edited[9].tolist(), index=9)
        self.assertEqual(a.center_corrections, [record])
        a.undo()
        np.testing.assert_array_equal(a.proposal, raw)
        self.assertEqual(a.anchors, [6])
        self.assertEqual(a.center_corrections, [])
        drag()
        a.companion.hide()
        b = resume()
        np.testing.assert_array_equal(b.proposal, edited)
        np.testing.assert_array_equal(b.preview.data, a.preview.data)
        self.assertEqual(b.center_corrections, [record])
        b.trim_to_anchor()
        np.testing.assert_array_equal(b.proposal, edited[:10])
        np.testing.assert_array_equal(b.preview.data, a.preview.data[:j+1])
        trimmed = resume()
        np.testing.assert_array_equal(trimmed.preview.data, b.preview.data)
        trimmed.companion.hide()
        b.undo()
        np.testing.assert_array_equal(b.preview.data, a.preview.data)
        # The 1 mm curvature target may shift the extended cubic by up to 3 µm.
        b.proposal = np.vstack([b.proposal, [20, 18, 44]])
        b.controls()
        np.testing.assert_allclose(b.preview.data[:-1], a.preview.data,atol=.3)
        for i in b.anchors:
            self.assertLess(np.linalg.norm(b.preview.data-b.proposal[i],axis=1).min(),1e-8)
        with patch.object(b.center_flow, "maybe_train"):
            b.accept()
        state = read_project(folder)
        self.assertIsNone(state["brouillon"])
        self.assertEqual(state["racines"][0]["center_corrections"], [record])
        self.assertEqual(state["racines"][0]["anchor_indices"], [6, 9])
