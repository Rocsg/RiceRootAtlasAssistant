import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qtpy.QtCore import QPoint, Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDialog, QPushButton, QWidget

from rice_root_atlas_assistant.project import MANIFEST, read_project, write_project
from rice_root_atlas_assistant.shoot_points import FIELD
from rice_root_atlas_assistant.shoot_point_views import ShootPointDialog
from rice_root_atlas_assistant import transition_mesh_views as mesh_views
from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant.wizard_panel import PlantWizard


def project():
    return dict(version=2, source="plant.tif", shape=[19, 31, 57], talles=[[2, 4, 6]],
                junction_slot=1, racines=[], brouillon=None,
                shoot_transition=dict(t0_zyx=[2, 4, 6], z=8, voxel_um=100),
                junction_mask=dict(t0_zyx=[2, 4, 6], voxel_um=100, shoot_z=8,
                                   origin_zyx=[1, 1, 1], size_zyx=[3, 5, 7], step=2,
                                   manual_slices=[0], runs=[[0, 1, 2, 4]]))


class ProjectTests(unittest.TestCase):
    def test_bad_groups_rejected_on_read_and_before_overwriting(self):
        group = dict(tiller_id=2, points_zyx=[[18, 30, 56]])
        valid = dict(project(), **{FIELD: [group]})
        with TemporaryDirectory() as folder:
            path = Path(folder)/MANIFEST
            write_project(folder, valid)
            original = path.read_bytes()
            self.assertEqual(read_project(folder), valid)
            for bad in (None, {}, [False], [group, group], [dict(group, tiller_id=True)],
                        [dict(group, tiller_id=0)], [dict(group, points_zyx=[])],
                        [dict(group, points_zyx=[[1, 2, 3]]*2)],
                        *([dict(group, points_zyx=[p])] for p in ([1, 4], [19, 0, 0],
                          [0, -1, 0], [0, 1, 57], [0, 2.5, 3], [0, 1, True]))):
                with self.subTest(bad=bad):
                    broken = dict(valid, **{FIELD: bad})
                    with self.assertRaises(ValueError):
                        write_project(folder, broken)
                    self.assertEqual(path.read_bytes(), original)
                    path.write_text(json.dumps(broken), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_project(folder)
                    path.write_bytes(original)


class Editor(QWidget):
    save_wizard_state = Assistant.save_wizard_state
    companion = background_noise = None

    def snapshot(self):
        return dict(self.loaded_state)


class PointDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.editor = e = Editor()
        self.addCleanup(e.close)
        e.project = Path(folder.name)
        e.source = Path("plant.tif")
        e.loaded_state = project()
        write_project(e.project, e.loaded_state)
        e.volume = np.zeros(e.loaded_state["shape"])
        e.image = Mock(contrast_limits=(0, 1))
        e.stakes = []
        e.fit_fields = [Mock(value=lambda: 100)]
        e.junction_slot = 1
        e.tillers = e.loaded_state["talles"]

    def dialog(self):
        dialog = ShootPointDialog(self.editor, (4, 10, 20))
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        return dialog

    def test_joint_brush_drag_undo_save_and_prediction_are_independent_of_contours(self):
        from rice_root_atlas_assistant import brush_map, shoot_brush

        editor = self.editor
        original = editor.loaded_state["junction_mask"]
        base = np.ones(editor.volume.shape, np.int8)
        brush_map.save(editor, (base, np.zeros(3), 1.), [], joint=True)
        wizard = PlantWizard(editor, only="junction_mask")
        self.addCleanup(wizard.close)
        wizard.begin()
        wizard.show()
        wizard.activateWindow()
        self.app.processEvents()
        views = wizard.junction_mask_views
        brush = views.brush
        self.assertIs(views.tabs.currentWidget(), brush)
        self.assertIsNotNone(brush.grid)
        brush.radius.setValue(1)
        brush.classes.setCurrentIndex(3)
        xy = brush.planes[0]
        pos = xy.image_rect.center()
        end = pos + QPoint(xy.image_rect.width()//5, 0)
        QTest.mousePress(xy.image, Qt.LeftButton, pos=pos)
        QTest.mouseMove(xy.image, end)
        QTest.mouseRelease(xy.image, Qt.LeftButton, pos=end)
        self.assertGreater(len(brush.stamps), 1)
        QTest.keyClick(wizard, Qt.Key_Z, Qt.ControlModifier)
        QTest.qWait(150)  # QPushButton shortcuts animate before emitting clicked.
        self.assertEqual(brush.stamps, [])
        QTest.mouseClick(xy.image, Qt.LeftButton, pos=pos)
        point = tuple(brush.stamps[0]["center"])
        self.assertEqual([p.slider.value() for p in brush.planes], list(point))
        self.assertNotIn(shoot_brush.SEGMENTATION, read_project(editor.project))
        wizard.apply.click()
        state = read_project(editor.project)
        self.assertEqual(state["junction_mask"], original)
        self.assertEqual(state[shoot_brush.SEGMENTATION][0]["label"], 4)
        self.assertNotIn(shoot_brush.FIELD, state)
        self.assertEqual(brush_map.load(editor, field=brush_map.JOINT)[0][point], 1)
        self.assertEqual(brush_map.load(editor, corrected=True, field=brush_map.JOINT)[0][point], 0)
        editor.loaded_state[shoot_brush.SEGMENTATION][0]["label"] = 2
        legacy = (np.full_like(base, 2), np.zeros(3), 1.)
        brush_map.save(editor, legacy, [], joint=True)
        corrected = brush_map.load(editor, corrected=True, field=brush_map.JOINT, legacy_shoot=legacy)
        self.assertEqual(corrected[0][point], 2)
        self.assertEqual(corrected[0][0, 0, 0], 4)

    def test_joint_brush_without_mask_recovers_and_saves_only_human_stamps(self):
        from rice_root_atlas_assistant import shoot_brush

        del self.editor.loaded_state["junction_mask"]
        write_project(self.editor.project, self.editor.loaded_state)
        wizard = PlantWizard(self.editor, only="junction_mask")
        wizard.begin()
        brush = wizard.junction_mask_views.brush
        brush.mode.setCurrentIndex(0)
        brush.classes.setCurrentIndex(brush.classes.findData(5))
        brush.planes[1].picked.emit((5, 4, 9))
        self.assertTrue(wizard.apply.isEnabled())
        wizard.reject()
        self.assertNotIn(shoot_brush.SEGMENTATION, read_project(self.editor.project))
        reopened = PlantWizard(self.editor, only="junction_mask")
        self.addCleanup(reopened.close)
        reopened.begin()
        self.assertEqual(reopened.junction_mask_views.brush.stamps, brush.stamps)
        reopened.apply.click()
        saved = read_project(self.editor.project)
        self.assertNotIn("junction_mask", saved)
        self.assertEqual(saved[shoot_brush.SEGMENTATION][0]["axis"], 1)
        self.assertEqual(saved[shoot_brush.SEGMENTATION][0]["label"], 5)
        self.assertFalse((self.editor.project/"junction-mask-draft.npz").exists())

    def test_brush_ball_syncs_only_on_click_and_disk_does_not_save_until_commit(self):
        from rice_root_atlas_assistant.shoot_brush_views import BrushDialog
        from rice_root_atlas_assistant.shoot_brush import FIELD as BRUSH
        dialog = BrushDialog(self.editor)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        self.assertTrue(dialog.ball)
        dialog.mode.setCurrentIndex(0)
        p = dialog.planes[1]
        point = (7,p.slider.value(),14)
        before = list(dialog.cursor)
        dialog.at(p,point,False)
        self.assertEqual(list(dialog.cursor),before)
        p.picked.emit(point)
        self.assertEqual(dialog.stamps[0]["axis"],1)
        dialog.mode.setCurrentIndex(1)
        dialog.at(p,point,False)
        self.assertEqual([v.slider.value() for v in dialog.planes],before)
        self.assertEqual(len(dialog.stamps),1)
        p.picked.emit(point)
        self.assertEqual([v.slider.value() for v in dialog.planes],list(point))
        for plane in dialog.planes:
            next_point = list(point)
            next_point[plane.plane_axes[0]] += 1
            dialog.at(plane,next_point,False)
            dialog.clear_hover()
            self.assertEqual([v.slider.value() for v in dialog.planes],list(point))
            self.assertEqual(list(dialog.cursor),list(point))
        self.assertEqual(dialog.stamps[-1]["axis"],-1)
        dialog.undo.click()
        self.assertNotIn(BRUSH,read_project(self.editor.project))
        dialog.save.click()
        saved = read_project(self.editor.project)
        self.assertEqual(saved[BRUSH],dialog.stamps)
        reopened = BrushDialog(self.editor)
        self.addCleanup(reopened.close)
        reopened.at(reopened.planes[1],point,True)
        reopened.reject()
        self.assertEqual(read_project(self.editor.project),saved)

    def test_map_only_human_corrections_become_examples(self):
        from rice_root_atlas_assistant.shoot_brush_views import BrushDialog
        from rice_root_atlas_assistant import brush_segmentation, brush_map, shoot_brush
        grid = (np.ones(self.editor.volume.shape,np.uint8),np.zeros(3),1.)
        d = BrushDialog(self.editor,correction=True)
        self.addCleanup(d.close)
        with patch.object(brush_segmentation,"predict",return_value=grid):
            d.generate.click()
        point = (4,8,12)
        d.radius.setValue(2)
        d.classes.setCurrentIndex(1)
        d.at(d.planes[0],point,True)
        d.save.click()
        state = read_project(self.editor.project)
        self.assertEqual(len(state[shoot_brush.FIELD]),1)
        with np.load(self.editor.project/state[brush_map.FIELD]["file"]) as f:
            self.assertEqual(f["labels"][point],2)
            self.assertEqual(f["base"][point],1)
        reopened = BrushDialog(self.editor,correction=True)
        self.addCleanup(reopened.close)
        self.assertIsNotNone(reopened.grid)
        reopened.classes.setCurrentIndex(2)
        reopened.at(reopened.planes[0],point,True)
        reopened.reject()
        self.assertEqual(read_project(self.editor.project),state)

    def test_brush_wheel_keeps_other_frames_frozen_and_right_click_erases(self):
        from qtpy.QtCore import QEvent, QPointF
        from qtpy.QtGui import QMouseEvent, QWheelEvent
        from rice_root_atlas_assistant.shoot_brush_views import BrushDialog
        d = BrushDialog(self.editor)
        self.addCleanup(d.close)
        d.show()
        self.app.processEvents()
        xy,xz,yz = d.planes
        peers = [p.image.pixmap().cacheKey() for p in (xy,yz)]
        pos = xz.image_rect.center()
        initial = [p.slider.value() for p in d.planes]
        for modifier in (Qt.NoModifier,Qt.ControlModifier):
            e = QWheelEvent(QPointF(pos),QPointF(xz.image.mapToGlobal(pos)),QPoint(),QPoint(0,120),
                            Qt.NoButton,modifier,Qt.NoScrollPhase,False)
            self.app.sendEvent(xz.image,e)
            self.app.sendEvent(xz.image,QMouseEvent(QEvent.MouseMove,QPointF(pos+QPoint(1,1)),
                               Qt.NoButton,Qt.NoButton,modifier))
            self.assertEqual([p.image.pixmap().cacheKey() for p in (xy,yz)],peers)
            self.assertEqual([p.slider.value() for p in d.planes],
                             [initial[0],initial[1]+int(modifier==Qt.ControlModifier),initial[2]])
        self.assertEqual([p.zoom_level for p in d.planes],[0,1,0])
        self.assertFalse(d.stamps)
        QTest.mouseClick(xz.image,Qt.RightButton,pos=pos)
        self.assertEqual(d.stamps[-1]["label"],0)
        QTest.mouseClick(xz.image,Qt.LeftButton,pos=pos)
        self.assertEqual(d.stamps[-1]["label"],1)

    def test_orthogonal_boundary_edit_undo_validate_then_close(self):
        vertices = np.array([[8.,8.,12.],[8.,16.,12.],[8.,8.,20.]])
        faces = np.array([[0,1,2]])
        dialog = mesh_views.BoundaryDialog(self.editor,1,vertices,faces,[8,10,14])
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        original = vertices.copy()
        with patch.object(mesh_views.store, "save_mesh", return_value="Validated") as save, \
                patch.object(mesh_views.store, "load_labels", return_value=(
                    np.ones((8,3,7),np.uint8),np.array([5,7,9]),2.)):
            dialog.planes[1].picked.emit((11,13,18))
            self.assertFalse(np.array_equal(original,dialog.vertices),dialog.status.text())
            np.testing.assert_array_equal(vertices,original)
            self.assertEqual([p.slider.value() for p in dialog.planes],[11,13,18])
            dialog.undo.click()
            np.testing.assert_array_equal(dialog.vertices,original)
            save.assert_not_called()
            dialog.planes[2].picked.emit((11,13,18))
            dialog.validate.click()
            save.assert_called_once()
            self.assertTrue(dialog.show_labels.isEnabled())
            self.assertEqual(dialog.status.text(),"Validated")
            dialog.close()
            save.assert_called_once()

    def test_dialog_can_maximize_and_restore_without_accepting(self):
        dialog = self.dialog()
        self.assertTrue(dialog.windowFlags() & Qt.WindowMaximizeButtonHint)
        dialog.showMaximized()
        self.app.processEvents()
        self.assertTrue(dialog.isMaximized())
        dialog.showNormal()
        self.app.processEvents()
        self.assertFalse(dialog.isMaximized())
        self.assertTrue(dialog.isVisible())
        self.assertNotIn(FIELD, self.editor.loaded_state)

    def click_voxel(self, dialog, y, x):
        plane = dialog.plane
        rect = plane.image_rect
        h, w = plane.plane_shape
        pos = QPoint(rect.x()+int((x-plane.start[2]+.5)*rect.width()/w),
                     rect.y()+int((y-plane.start[1]+.5)*rect.height()/h))
        QTest.mouseClick(plane.image, Qt.LeftButton, pos=pos)

    def test_click_navigate_group_undo_save_then_reload_and_cancel(self):
        d = self.dialog()
        self.click_voxel(d, 9, 26)
        self.click_voxel(d, 9, 26)
        d.plane.image.control_scrolled.emit(2)
        d.plane.image.zoomed.emit(1)
        d.plane.image.panned.emit(12, -20)
        self.click_voxel(d, 11, 24)
        d.new.click()
        d.plane.slider.setValue(12)
        self.click_voxel(d, 10, 23)
        d.group.setCurrentIndex(0)
        d.points.setCurrentRow(1)
        self.assertEqual(d.plane.slider.value(), 6)
        d.remove.click()
        d.undo.click()
        self.assertEqual(d.points.currentItem().text(), "24, 11, 6")
        expected = [dict(tiller_id=1, points_zyx=[[4, 9, 26], [6, 11, 24]]),
                    dict(tiller_id=2, points_zyx=[[12, 10, 23]])]
        self.assertEqual(read_project(self.editor.project), project())
        with patch.object(self.editor, "save_wizard_state", side_effect=OSError("disk full")):
            d.save.click()
            self.assertTrue(d.isVisible())
            self.assertIn("disk full", d.status.text())
        d.save.click()
        self.assertEqual(d.result(), QDialog.Accepted)
        saved = read_project(self.editor.project)
        self.assertEqual({k: v for k, v in saved.items() if k != "global_annotation_history"},
                         dict(project(), **{FIELD: expected}))
        self.assertEqual(saved["global_annotation_history"]["tiller"]["mode"], "Man")
        self.editor.loaded_state = read_project(self.editor.project)
        d = self.dialog()
        d.remove.click()
        d.reload.click()
        self.assertEqual(d.points.count(), 2)
        d.group.setCurrentIndex(1)
        self.assertEqual(d.plane.slider.value(), 12)
        d.remove.click()
        d.cancel.click()
        self.assertEqual(self.editor.loaded_state, saved)
        self.assertEqual(read_project(self.editor.project), saved)

    def test_shoot_wizard_and_shortcut_open_editor_without_writing(self):
        for only in (None, "shoot"):
            with self.subTest(only=only), patch.object(PlantWizard, "render"), \
                    patch("rice_root_atlas_assistant.shoot_model.checkpoint_folder",
                          return_value=self.editor.project):
                wizard = PlantWizard(self.editor, only=only)
                self.addCleanup(wizard.close)
                if only:
                    wizard.begin()
                else:
                    wizard.to_shoot()
                wizard.show()
                seen = []

                def dismiss():
                    dialog = self.app.activeModalWidget()
                    self.assertIsInstance(dialog, ShootPointDialog)
                    seen.append(dialog.generated)
                    self.assertEqual(dialog.save.isVisible(),not dialog.generated)
                    dialog.reject()

                QTimer.singleShot(0, dismiss)
                wizard.point_button.click()
                QTimer.singleShot(0, dismiss)
                wizard.generated_button.click()
                self.assertEqual(seen, [False, True])
                self.assertEqual(wizard.stage, "shoot")
                self.assertEqual(read_project(self.editor.project), project())
                wizard.reject()

    def test_points_only_review_skips_legacy_model_and_can_continue_without_scalar(self):
        state = self.editor.loaded_state
        del state["shoot_transition"]
        state[FIELD] = [dict(tiller_id=7, points_zyx=[[11, 3, 14]])]
        write_project(self.editor.project, state)
        saved = read_project(self.editor.project)
        (self.editor.project/"active.safetensors").touch()
        with patch.object(PlantWizard, "render"), patch.object(PlantWizard, "start") as infer, \
                patch.object(PlantWizard, "to_grain") as next_stage, \
                patch("rice_root_atlas_assistant.shoot_model.checkpoint_folder",
                      return_value=self.editor.project):
            wizard = PlantWizard(self.editor)
            self.addCleanup(wizard.close)
            wizard.to_shoot()
            infer.assert_not_called()
            self.assertIn("points: 1", wizard.point_button.text())
            self.assertFalse(any(b.text() == "Save shoot boundary Z" for b in wizard.findChildren(QPushButton)))
            self.assertEqual(wizard.apply.text(), "Continue")
            wizard.apply.click()
            next_stage.assert_called_once()
            self.assertEqual(read_project(self.editor.project), saved)
