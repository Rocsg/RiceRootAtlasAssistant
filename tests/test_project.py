from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtCore import QPoint, Qt
from qtpy.QtWidgets import QApplication, QLineEdit
from qtpy.QtTest import QTest

from rice_root_atlas_assistant.junction_views import JunctionViews
from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.widget import Assistant, RootNameValidator


class ProjectTests(unittest.TestCase):
    def test_journal_records_saved_annotations_but_not_navigation_or_failed_creation(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", RICE_ATLAS_INSTANCE="dev"):
            project = Path(tmp)
            state = dict(version=1, source="scan.tif", shape=[16, 16, 16], talles=[], racines=[])
            write_project(project, state, create=True)
            with self.assertRaises(FileExistsError):
                write_project(project, state, create=True)
            annotated = dict(state, talles=[[5, 6, 7]], junction_slot=1)
            write_project(project, annotated)
            write_project(project, dict(annotated, navigation={"z": 7}))
            events = [json.loads(path.read_text()) for path in (project/"journal").glob("*.json")]
            self.assertCountEqual([event["action"] for event in events],
                                  ["project_created", "annotations_saved"])
            event = next(event for event in events if event["action"] == "annotations_saved")
            self.assertEqual(event["fields"], ["talles", "junction_slot"])
            self.assertEqual(event["instance"], "dev")
            self.assertTrue(event["user"])
            self.assertTrue(event["timestamp"].endswith("+00:00"))

    def test_masked_project_can_pick_t0_after_detector_failure_or_without_running_it(self):
        from qtpy.QtWidgets import QPushButton

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"), \
                patch("rice_root_atlas_assistant.junction.detect",
                      side_effect=ValueError("Incompatible junction model")) as detect:
            folder = Path(tmp)
            source = folder / "source.tif"
            tifffile.imwrite(source, np.zeros((32,)*3, np.uint8), photometric="minisblack")
            editor = Assistant(ViewerModel())
            try:
                editor.load(source, new_folder=folder)
                mask = dict(nodes=[[0, 3, 3], [31, 3, 3]], radii=[2, 2],
                            axes=[[1, 0], [0, 1]], material="unknown")
                editor.accept_wizard_stake(mask)
                steps = {button.text(): button for button in editor.wizard_step_buttons}
                self.assertEqual(set(steps), {"Background", "Stake", "Junction center", "Stones", "Segmentation"})
                for level in (10, 15):
                    steps["Junction center"].click()
                    dialog = editor.wizard_window
                    if level == 10:
                        with self.assertRaisesRegex(ValueError, "Incompatible"):
                            dialog.future.result(timeout=5)
                        dialog.poll()
                        self.assertIn("Incompatible", dialog.status.text())
                    else:
                        next(button for button in dialog.findChildren(QPushButton)
                             if button.text() == "Edit T0 manually").click()
                    app.processEvents()
                    self.assertIsNone(dialog.future)
                    detect.assert_called_once()
                    xy = next(view for view in dialog.findChildren(JunctionViews) if view.isVisible()).planes[0]
                    xy.slider.setValue(level)
                    self.assertTrue(dialog.apply.isVisible())
                    self.assertEqual(dialog.apply.text(), "Save T0")
                    self.assertFalse(dialog.apply.isEnabled())
                    rect = xy.image_rect
                    click = QPoint(rect.x()+rect.width()//4, rect.y()+rect.height()//3)
                    expected = list(xy.native_point(click))
                    QTest.mouseClick(xy.image, Qt.LeftButton, pos=click)
                    self.assertEqual(list(xy.point), expected)
                    self.assertTrue(dialog.apply.isEnabled())
                    dialog.apply.click()
                    self.assertIsNone(editor.wizard_window)
                    state = read_project(folder)
                    self.assertEqual(state["talles"], [expected])
                    self.assertEqual(state["tuteurs"], [mask])
                    self.assertTrue(editor.start_button.isEnabled())
            finally:
                if editor.wizard_window is not None:
                    editor.wizard_window.reject()
                editor.retire()
                editor.close()

    def test_background_then_manual_t0_enables_immediate_tracking_without_stake(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.refresh_shared_model"):
            folder = Path(tmp)
            source = folder / "source.tif"
            y, x = np.ogrid[:41, :41]
            volume = np.random.default_rng(42).integers(58, 65, (48, 41, 41), dtype=np.uint8)
            volume[:, (y-20)**2+(x-20)**2 <= 25] = 160
            tifffile.imwrite(source, volume, photometric="minisblack")
            editor = Assistant(ViewerModel())
            try:
                editor.load(source, new_folder=folder)
                self.assertFalse(editor.start_button.isEnabled())
                steps = {button.text(): button for button in editor.wizard_step_buttons}
                steps["Background"].click()
                background = editor.wizard_window
                background.future.result(timeout=5)
                background.poll()
                self.assertTrue(background.apply.isEnabled())
                background.apply.click()
                self.assertIsNone(editor.wizard_window)
                self.assertIsNotNone(read_project(folder).get("background_noise"))

                t0 = [30, 20, 20]
                editor.set_focus(t0)
                steps["Junction center"].click()
                center = editor.wizard_window
                self.assertIsNone(center.future)
                views = center.findChild(JunctionViews)
                self.assertEqual(list(views.cursor), t0)
                xy = views.planes[0]
                xy.slider.setValue(31)
                self.assertFalse(center.apply.isEnabled())
                xy.slider.setValue(t0[0])
                app.processEvents()
                QTest.mouseClick(xy.image, Qt.LeftButton, pos=QPoint(xy.image_rect.center()))
                self.assertTrue(center.apply.isEnabled())
                self.assertIsNone(read_project(folder).get("junction_slot"))
                center.apply.click()

                self.assertIsNone(editor.wizard_window)
                state = read_project(folder)
                self.assertEqual(state["junction_slot"], 1)
                self.assertEqual(state["talles"], [t0])
                self.assertFalse(state.get("tuteurs"))
                self.assertEqual(editor.tiller.currentText(), "T0")
                self.assertTrue(editor.start_button.isEnabled())
                self.assertTrue(editor.up_button.isEnabled())

                editor.marker.data = [[20, 20, 20]]
                with patch.object(editor.center_flow, "next_chunk") as next_chunk:
                    editor.start_button.click()
                next_chunk.assert_called_once_with()
                self.assertGreater(len(editor.proposal), 1)
                self.assertLess(editor.proposal[-1, 0], 20)
                self.assertIsNotNone(read_project(folder)["brouillon"])
            finally:
                if editor.wizard_window is not None:
                    editor.wizard_window.reject()
                editor.retire()
                editor.close()

    def test_junction_t0_preserves_existing_association_and_is_default_on_reopen(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            source = folder / "source.tif"
            tifffile.imwrite(source, np.zeros((32,)*3, np.uint8), photometric="minisblack")
            editor = Assistant(ViewerModel())
            editor.load(source, new_folder=folder)
            editor.accept_wizard_junction([10, 12, 14])
            self.assertEqual(editor.tiller.currentText(), "T0")
            editor.store_tiller(np.array([20, 18, 16]))
            self.assertEqual(editor.tiller.currentText(), "T1")
            editor.close()

            state = read_project(folder)
            state.pop("junction_slot")
            state["talles"][0][0] = 10.25
            roots = [dict(talle=i, type="R", seed=[2, i, 2], path=[[2, i, 2], [4, i, 2]],
                          tiller_guess=None) for i in (1, 2)]
            state["racines"] = roots
            write_project(folder, state)
            editor = Assistant(ViewerModel())
            editor.resume(folder)
            editor.accept_wizard_junction([10, 12, 14], existing_slot=1)
            migrated = read_project(folder)
            self.assertEqual(migrated["talles"][0], [10.25, 12, 14])
            self.assertEqual([r["talle"] for r in migrated["racines"]], [1, 2])
            self.assertEqual([r["path"] for r in migrated["racines"]], [r["path"] for r in roots])
            self.assertEqual(editor.root_labels(), ["T0_Ra", "T1_Ra"])
            editor.tiller.setCurrentIndex(1)
            editor.save_project()
            editor.close()

            reopened = Assistant(ViewerModel())
            reopened.resume(folder)
            self.assertEqual(reopened.tiller.currentText(), "T0")
            self.assertEqual(reopened.root_list.item(0).text(), "T0_Ra")
            self.assertEqual(reopened.root_list.item(1).text(), "T1_Ra")
            reopened.close()

    def test_distal_cut_survives_draft_resume_validation_and_export(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            source = folder / "source.tif"
            z, y, x = np.ogrid[:48, :41, :41]
            tube = ((y-20)**2+(x-20)**2 <= 25) & (z >= 0)
            tifffile.imwrite(source, np.uint8(tube)*160, photometric="minisblack")
            first = Assistant(ViewerModel())
            self.addCleanup(first.close)
            first.load(source, new_folder=folder)
            first.store_tiller(np.array([2, 20, 20]))
            first.marker.data = [[8, 20, 20]]
            first.propose()
            expected = dict(kind="cut", reason="volume boundary reached", axis=0, side=1)
            self.assertEqual(read_project(folder)["brouillon"]["distal_endpoint"], expected)

            state = read_project(folder)
            state["brouillon"]["distal_endpoint"] = dict(kind="unknown", reason="uncertain center")
            write_project(folder, state)
            resumed = Assistant(ViewerModel())
            self.addCleanup(resumed.close)
            resumed.resume(folder)
            expected["reason"] = "distal path reaches the volume edge"
            self.assertEqual(resumed.draft_endpoint, expected)
            resumed.accept()
            self.assertEqual(read_project(folder)["racines"][0]["distal_endpoint"], expected)
            export = resumed.export(folder)
            data = json.loads((export / "annotations.json").read_text())
            self.assertEqual(data["racines"][0]["distal_endpoint"], expected)

    def test_calibration_for_new_and_existing_projects_is_applied_once(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant,"open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            source = folder/"volume.tif"
            tifffile.imwrite(source,np.zeros((8,8,8),np.uint8),imagej=True,
                             resolution=(.2,.2),metadata={"axes":"ZYX","unit":"um","spacing":5})
            new = folder/"new"
            new.mkdir()
            first = Assistant(ViewerModel())
            self.addCleanup(first.close)
            first.load(source,new_folder=new)
            state = read_project(new)
            self.assertEqual(state["spline_settings_um"],[5.,1000.,35.])
            self.assertIn("TIFF calibration",first.console.toPlainText())

            old = folder/"old"
            old.mkdir()
            roots = [dict(seed=[4,3,4],path=[[4,3,4],[5,4,4]],type="A1",talle=1)]
            write_project(old,dict(version=1,source=str(source),shape=[8]*3,talles=[[1,1,1]],
                                   racines=roots,brouillon=None,spline_settings_um=[12,100,35]))
            resumed = Assistant(ViewerModel())
            self.addCleanup(resumed.close)
            resumed.resume(old)
            migrated = read_project(old)
            self.assertEqual(migrated["spline_settings_um"],[5.,1000.,35.])
            self.assertEqual(migrated["racines"][0]["path"],roots[0]["path"])
            resumed.fit_fields[0].setValue(7)
            resumed.fit_fields[1].setValue(800)
            resumed.save_project()
            again = Assistant(ViewerModel())
            self.addCleanup(again.close)
            again.resume(old)
            self.assertEqual([f.value() for f in again.fit_fields[:2]],[7.,800.])

    def test_missing_or_anisotropic_calibration_warns_and_preserves_voxel(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant,"open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"), \
                patch("napari.utils.notifications.show_warning") as warning:
            folder = Path(tmp)
            for name, metadata in (("partial",{"axes":"ZYX","unit":"um"}),
                                   ("anisotropic",{"axes":"ZYX","unit":"um","spacing":3})):
                source = folder/f"{name}.tif"
                tifffile.imwrite(source,np.zeros((8,8,8),np.uint8),imagej=True,
                                 resolution=(.2,.2),metadata=metadata)
                project = folder/name
                project.mkdir()
                write_project(project,dict(version=1,source=str(source),shape=[8]*3,talles=[],
                                           racines=[],brouillon=None,spline_settings_um=[12,100,35]))
                assistant = Assistant(ViewerModel())
                self.addCleanup(assistant.close)
                assistant.resume(project)
                self.assertEqual(read_project(project)["spline_settings_um"],[12.,1000.,35.])
                self.assertIn("No usable isotropic TIFF calibration",assistant.console.toPlainText())
                self.assertIn("12 µm/voxel", warning.call_args.args[0])

            source = folder / "uncalibrated.tif"
            tifffile.imwrite(source, np.zeros((8, 8, 8), np.uint8), photometric="minisblack")
            project = folder / "new"
            project.mkdir()
            assistant = Assistant(ViewerModel())
            self.addCleanup(assistant.close)
            assistant.load(source, new_folder=project)
            state = read_project(project)
            self.assertEqual(state["spline_settings_um"][0], 13.)
            self.assertNotIn("voxel_size_um", state)
            self.assertIn("13 µm/voxel", warning.call_args.args[0])

    def test_name_drops_only_invalid_characters(self):
        self.app = app = QApplication.instance() or QApplication([])
        field = QLineEdit()
        field.setValidator(RootNameValidator(field))
        QTest.keyClicks(field, "a/%B")
        self.assertEqual(field.text(), "aB")
        field.setCursorPosition(1)
        clipboard = app.clipboard()
        original = clipboard.text()
        self.addCleanup(clipboard.setText, original)
        clipboard.setText(" /é🌱-2_!")
        field.paste()
        self.assertEqual((field.text(),field.cursorPosition()), ("a-2_B",4))

    def test_legacy_detector_is_ignored_without_changing_annotations(self):
        roots = [dict(seed=[4,3,4], path=[[4,3,4],[5,4,4]], type="A1", talle=1)]
        state = dict(version=1, source="volume.tif", shape=[9]*3, talles=[[1,1,1]],
                     racines=roots, brouillon=dict(roots[0], type=""),
                     reseau_centre=dict(active="centre.pt", roots=["a"*64]))
        for obsolete in (None, {"architecture": "unknown"}, "malformed"):
            with self.subTest(obsolete=obsolete), patch.object(
                    Path, "read_text", return_value=json.dumps(dict(state, reseau_departs=obsolete))):
                self.assertEqual(read_project("."), state)

    def test_resume_annotations_draft_and_counts(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            source = folder/"source.tif"
            z, y, x = np.ogrid[:48,:40,:40]
            tubes = (((x-20)**2+(y-20)**2<25) | ((x-32)**2+(y-20)**2<25))
            tifffile.imwrite(source, np.uint8(tubes & (z<45))*160)
            first = Assistant(ViewerModel())
            first.load(source, new_folder=folder)
            with self.assertRaises(FileExistsError):
                write_project(folder, {}, create=True)
            first.marker.data = [[2,20,20]]
            first.add_tiller()
            for z in (5, 6, 7):
                first.marker.add([z,20,20])
            for z in (5, 6, 7):
                first.marker.add([z,8,8])
            first.marker.data = [[10,20,20]]
            first.propose()
            self.assertIsNotNone(first.fit_info)
            self.assertIsNotNone(first.fit_info)
            first.fit_fields[1].setValue(110)
            self.assertEqual(first.fit_info["radius_um"],110)
            visible = first.preview.data.copy()
            first.code.setText("R12")
            first.accept_button.click()
            np.testing.assert_array_equal(first.roots[-1]["path"],visible)
            self.assertNotIn("reseau_departs", json.loads((folder/"projet-racines.json").read_text()))
            first.marker.data = [[15,20,32]]
            first.propose()
            first.code.setText("A2")
            first.marker.add([20,20,32])
            first.marker.add([21,20,32])
            np.testing.assert_array_equal(first.marker.data,[[21,20,32]])
            first.arm()
            first.marker.correction = True  # Simulate a project saved by the former two-click mode.
            first.marker.add([16,20,32])
            first.add_companion_marker([22,20,32])
            first.marker.add([23,20,32])
            np.testing.assert_array_equal(first.marker.data,[[16,20,32],[23,20,32]])
            first.code.editingFinished.emit()
            resumed = Assistant(ViewerModel())
            with patch("rice_root_atlas_assistant.widget.DEBUG_PROJECT", folder):
                resumed.debug_button.click()
            self.assertEqual(resumed.roots, first.roots)
            self.assertEqual(resumed.tillers, first.tillers)
            np.testing.assert_array_equal(resumed.proposal, first.proposal)
            self.assertEqual(resumed.code.text(), "A2")
            self.assertFalse(resumed.marker.correction)
            np.testing.assert_array_equal(resumed.marker.data,first.marker.data[-1:])
            self.assertIn("Previous two-click correction interrupted", resumed.status.text())
            self.assertEqual(resumed.counts.item(0, 2).text(), "1")
            np.testing.assert_array_equal(resumed.seed, first.seed)
            resumed.accept()
            state = read_project(folder)
            self.assertEqual(len(state["racines"]), 2)
            self.assertIsNone(state["brouillon"])
            self.assertEqual(resumed.counts.rowCount(), 2)
            resumed.marker.data = [[19, 20, 20]]
            self.assertEqual(read_project(folder)["points_en_attente"], [[19,20,20]])
            resumed.delete_root(0)
            self.assertEqual(resumed.root_list.count(), 1)
            self.assertEqual(resumed.root_list.item(0).text(), "T1_A2")
            self.assertEqual(resumed.counts.rowCount(), 1)
            again = Assistant(ViewerModel())
            again.resume(folder)
            np.testing.assert_array_equal(again.marker.data, [[19,20,20]])
            self.assertEqual(again.root_list.count(), 1)
            self.assertEqual(again.roots, resumed.roots)
