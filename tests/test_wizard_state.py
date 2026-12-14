"""Exercise the editor's prompt/save contract without starting a Qt application."""
from pathlib import Path
import logging
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant.project import read_project
from rice_root_atlas_assistant.diagnostics import RecentLog
from rice_root_atlas_assistant.stake import inside
from rice_root_atlas_assistant.stake_detection import StakeDetectionUncertain
from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant.wizard_panel import PlantWizard
from rice_root_atlas_assistant.wizard_background import estimate_background


class EditorStub:
    offer_wizard = Assistant.offer_wizard
    mark_wizard_offered = Assistant.mark_wizard_offered
    save_wizard_state = Assistant.save_wizard_state
    accept_wizard_background = Assistant.accept_wizard_background
    retired = False
    wizard_window = companion = None

    def __init__(self, path):
        self.project = path
        self.loaded_state = dict(version=2, source="plant.tif", shape=[30]*3,
                                 talles=[], racines=[], brouillon=None)
        self.isVisible = Mock(return_value=True)
        self.mask_enabled = Mock()
        self.mask_enabled.isChecked.return_value = False
        self.run_action = Mock()
        self.open_wizard = Mock()
        self.message = Mock()

    def snapshot(self):
        return dict(self.loaded_state)


class WizardStateTests(unittest.TestCase):
    def test_enter_validates_only_the_current_slice(self):
        from qtpy.QtCore import Qt
        from qtpy.QtTest import QTest
        from qtpy.QtWidgets import QApplication, QWidget
        from rice_root_atlas_assistant.junction_mask_views import JunctionMaskViews

        app = QApplication.instance() or QApplication([])
        editor = QWidget()
        editor.volume = np.zeros((12, 16, 16))
        editor.stakes = []
        editor.fit_fields = [Mock(value=lambda: 500)]
        editor.project = editor.source = Path("test")
        with patch.object(PlantWizard, "render"), patch.object(PlantWizard, "log_event"), \
                patch.object(PlantWizard, "accept_stake_slice") as anchor, \
                patch.object(PlantWizard, "commit") as save:
            wizard = PlantWizard(editor)
            wizard.stage = "stake"
            wizard.slice_ok.show()
            wizard.apply.setEnabled(True)
            wizard.show()
            app.processEvents()
            try:
                wizard.apply.setFocus()
                QTest.keyClick(wizard.apply, Qt.Key_Return)
                anchor.assert_called_once()
                wizard.slice_ok.setEnabled(False)
                QTest.keyClick(wizard.apply, Qt.Key_Return)
                anchor.assert_called_once()
                wizard.stage = "junction_mask"
                views = JunctionMaskViews(editor.volume, (0, 1), [5, 8, 8], 500, None,
                                          [0, 0, 0], 1, editor.volume.shape, None)
                wizard.junction_mask_views = views
                wizard.junction_layout.addWidget(views)
                views.show()
                views.image.setFocus()
                for points in ([(2, 2), (2, 9)], [(2, 2), (2, 9), (9, 9)]):
                    views.drafts[5] = points.copy()
                    views.refresh()
                    QTest.keyClick(views.image, Qt.Key_Enter, Qt.KeypadModifier)
                    self.assertEqual(5 in views.anchors, len(points) == 3)
                save.assert_not_called()
            finally:
                wizard.close()

    def test_running_or_unaccepted_path_blocks_every_wizard_shortcut(self):
        for only in (None, "background", "stake", "junction", "shoot", "grain", "stones", "junction_mask"):
            for draft, growing in ((np.zeros((2, 3)), None), (None, Mock())):
                with self.subTest(only=only, has_draft=draft is not None):
                    editor = Mock(proposal=draft, wizard_window=None)
                    editor.center_flow.growing = growing
                    with patch("rice_root_atlas_assistant.widget.QMessageBox.warning") as popup, \
                            patch("rice_root_atlas_assistant.wizard_panel.PlantWizard") as dialog:
                        Assistant.open_wizard(editor, only=only)
                    popup.assert_called_once_with(editor, "Wizard unavailable",
                                                 "Accept or discard the current path before starting the wizard.")
                    dialog.assert_not_called()
                    editor.mark_wizard_offered.assert_not_called()

    def test_progress_bar_tracks_running_worker_and_hides_on_failure(self):
        wizard = Mock()
        wizard.future = wizard.pool.submit.return_value
        wizard.future.done.return_value = False
        PlantWizard.start(wizard, estimate_background, Mock())
        callbacks = wizard.pool.submit.call_args.kwargs
        wizard.progress_bar.setRange.assert_called_once_with(0, 0)
        wizard.progress_bar.show.assert_called_once_with()
        for fraction, text, expected in ((.25, "Z=25/100", 25), (.75, "Z=75/100", 75)):
            callbacks["progress"](text)
            callbacks["advance"](fraction)
            PlantWizard.poll(wizard)
            wizard.status.setText.assert_called_with(text)
            wizard.progress_bar.setRange.assert_called_with(0, 100)
            wizard.progress_bar.setValue.assert_called_with(expected)
        wizard.future.done.return_value = True
        wizard.future.result.side_effect = ValueError("Invalid image")
        PlantWizard.poll(wizard)
        wizard.progress_bar.hide.assert_called_once_with()
        wizard.status.setText.assert_called_with("Invalid image")

    def test_shortcuts_start_only_the_requested_step(self):
        for only in (None, "background", "stake", "junction", "shoot", "grain", "stones", "junction_mask"):
            with self.subTest(only=only):
                wizard = Mock()
                wizard.only = only
                wizard.editor.loaded_state = {}
                PlantWizard.begin(wizard)
                self.assertEqual(wizard.to_stake.called, only == "stake")
                self.assertEqual(wizard.to_junction.called, only == "junction")
                self.assertEqual(wizard.to_shoot.called, only == "shoot")
                self.assertEqual(wizard.to_grain.called, only == "grain")
                self.assertEqual(wizard.to_stones.called, only == "stones")
                self.assertEqual(wizard.to_junction_mask.called, only == "junction_mask")
                if only in (None, "background"):
                    wizard.start.assert_called_once_with(estimate_background, wizard.editor.volume)
                else:
                    wizard.start.assert_not_called()

    def test_saved_background_shortcut_and_full_wizard_do_not_recalculate_or_write(self):
        for only in (None, "background"):
            wizard = Mock(only=only, stage="background", background=None)
            wizard.editor.loaded_state = {"background_noise": [12., 3.]}
            PlantWizard.begin(wizard)
            wizard.start.assert_not_called()
            wizard.review_action.assert_called_once_with("Re-estimate background", wizard.rerun_background)
            PlantWizard.commit(wizard)
            wizard.editor.accept_wizard_background.assert_not_called()

    def test_grain_advances_to_stones_only_in_full_wizard(self):
        for only in (None, "grain"):
            wizard = Mock(only=only)
            PlantWizard.finish_grain(wizard)
            self.assertEqual(wizard.to_stones.called, only is None)
            self.assertEqual(wizard.accept.called, only == "grain")

    def test_primary_confirmation_keeps_saved_absences_without_writing(self):
        for stage in ("shoot", "grain"):
            wizard = Mock(stage=stage, keep_shoot_absence=True, keep_grain_absence=True)
            PlantWizard.commit(wizard)
            getattr(wizard, "finish_"+stage).assert_called_once_with()
            getattr(wizard, "save_"+stage).assert_not_called()
            wizard.editor.save_wizard_state.assert_not_called()

    def test_stones_advance_to_junction_mask_only_in_full_wizard(self):
        for only in (None, "stones"):
            wizard = Mock(only=only, stage="stones", scan_ceiling=4095., stone_results=[])
            PlantWizard.commit(wizard)
            self.assertEqual(wizard.to_junction_mask.called, only is None)
            self.assertEqual(wizard.accept.called, only == "stones")

    def test_stones_saves_only_kept_candidates(self):
        wizard = Mock(stage="stones", scan_ceiling=4095., stone_results=[
            dict(keep=True, runs=[[0, 0, 0, 2]]),
            dict(keep=False, runs=[[1, 1, 1, 2]]),
        ])
        wizard.stone_rim_width.value.return_value = 80.
        PlantWizard.commit(wizard)
        wizard.editor.accept_wizard_stones.assert_called_once_with(
            dict(ceiling=4095., runs=[[0, 0, 0, 2]], hidden=True, margin_um=80.))
        wizard.accept.assert_called_once()

    def test_ctrl_scroll_changes_slice_in_stake_and_stones_without_editing(self):
        for stage in ("stake", "stones"):
            wizard = Mock(stage=stage)
            wizard.slider.value.return_value = 15
            PlantWizard.scroll_preview_slice(wizard, -2.)
            wizard.slider.setValue.assert_called_once_with(13)
            wizard.stone_rim_width.setValue.assert_not_called()
            wizard.scan_stones.assert_not_called()

    def test_confirm_background_continues_only_in_full_wizard(self):
        for only in (None, "background"):
            with self.subTest(only=only):
                wizard = Mock()
                wizard.stage = "background"
                wizard.only = only
                PlantWizard.commit(wizard)
                wizard.editor.accept_wizard_background.assert_called_once_with(wizard.background)
                self.assertEqual(wizard.to_stake.called, only is None)
                self.assertEqual(wizard.accept.called, only == "background")

    def test_existing_stake_opens_without_redetection_and_rerun_is_explicit(self):
        wizard = Mock()
        wizard.editor.fit_fields = [Mock()]
        wizard.editor.fit_fields[0].value.return_value = 10.
        wizard.editor.loaded_state = {"voxel_size_um": {"x": 10., "y": 10., "z": 10.}}
        wizard.editor.stakes = [dict(validated=True, nodes=[[3, 5, 5], [12, 5, 5]],
                                     axes=[[1, 0], [0, 1]], radii=[6., 6.], margin_um=10., voxel_um=10.)]
        wizard.stake_present = set()
        with patch("rice_root_atlas_assistant.wizard_panel.QMessageBox.question") as question:
            PlantWizard.to_stake(wizard)
        question.assert_not_called()
        wizard.start.assert_not_called()
        wizard.rerun_stake.show.assert_called_once()
        self.assertEqual(wizard.mask["radii"], [5., 5.])
        self.assertEqual(wizard.editor.stakes[-1]["radii"], [6., 6.])
        wizard.to_junction.assert_not_called()
        PlantWizard.to_stake(wizard, redetect=True)
        wizard.start.assert_called_once()
        wizard.editor.accept_wizard_stake.assert_not_called()

    def test_stake_uses_3d_at_start_if_available_and_never_uses_2d(self):
        wizard = Mock()
        wizard.editor.stakes = []
        wizard.editor.fit_fields = [Mock()]
        wizard.editor.fit_fields[0].value.return_value = 10.
        wizard.editor.loaded_state = {"voxel_size_um": {"x": 10., "y": 10., "z": 10.}}
        for available in (True, False):
            with self.subTest(available=available), \
                    patch("rice_root_atlas_assistant.stake_training.load_active_templates",
                          return_value=["geometry"]) as templates, \
                    patch("rice_root_atlas_assistant.stake_segformer3d.checkpoint") as checkpoint, \
                    patch("rice_root_atlas_assistant.stake_segformer3d.predictor") as predictor, \
                    patch("rice_root_atlas_assistant.stake_detection.detect") as detect:
                # to_stake captures the function imports before scheduling the worker.
                checkpoint.return_value.is_file.return_value = available
                detect.return_value = ({}, {"observations": [{"outline_method": "segformer3d"}]})
                PlantWizard.to_stake(wizard)
                run = wizard.start.call_args.args[0]
                _, details = run(wizard.editor.volume, 10., progress=Mock(), advance=Mock())
                templates.assert_called_once_with(geometry_only=True)
                self.assertIs(detect.call_args.kwargs["context_predictor"],
                              predictor.return_value if available else None)
                self.assertTrue(detect.call_args.kwargs["stabilize_center"])
                self.assertEqual(predictor.call_count, int(available))
                self.assertIn("1 contours" if available else "Geometry only", details["library"])

    def test_slice_ok_pins_the_contour_between_manual_ellipses(self):
        wizard = Mock()
        wizard.stage = "stake"
        wizard.future = None
        wizard.ellipse_corrections = {}
        wizard.stake_absent_z = [[4, 4]]
        wizard.stake_fixed_absence = [[4, 4]]
        wizard.stake_missing = set()
        wizard.stake_present = set()
        wizard.editor.volume.shape = (10, 40, 40)
        wizard.refresh_stake_absence.side_effect = lambda: PlantWizard.refresh_stake_absence(wizard)
        wizard.original_mask = wizard.mask = {
            "nodes": [[z, y, 10.] for z, y in ((0, 7.), (2, 10.), (4, 30.), (6, 14.), (8, 20.))],
            "ellipses": [{"z": z, "axes": [[1., 0.], [0., 1.]], "radii": [3., 3.]}
                         for z in (0, 2, 4, 6, 8)],
        }
        wizard.apply_ellipse_correction.side_effect = lambda *a, **kw: (
            PlantWizard.apply_ellipse_correction(wizard, *a, **kw))
        for z in (2, 6, 6):
            wizard.slider.value.return_value = z
            PlantWizard.accept_stake_slice(wizard)
        self.assertEqual(sorted(wizard.ellipse_corrections), [2, 6])
        self.assertEqual(wizard.apply_ellipse_correction.call_count, 2)
        wizard.apply_ellipse_correction(9, [19., 10.], [3., 3.], [[1., 0.], [0., 1.]])
        self.assertEqual(wizard.mask["nodes"], [[0, 10., 10.], [2, 10., 10.], [6, 10., 10.], [9, 19., 10.]])
        wizard.slider.value.return_value = 4
        self.assertIsNone(PlantWizard.current_mask(wizard))
        wizard.margin.value.return_value = 10.
        wizard.voxel_um = 10.
        self.assertEqual(PlantWizard.mask_to_apply(wizard)["absent_z"], [[4, 4]])

    def test_no_stake_expands_both_ways_and_slice_ok_shortens_it(self):
        wizard = Mock()
        wizard.stage = "stake"
        wizard.future = None
        wizard.editor.volume.shape = (21, 40, 40)
        wizard.stake_fixed_absence = []
        wizard.stake_missing = set()
        wizard.stake_present = {5}
        wizard.ellipse_corrections = {}
        wizard.original_mask = wizard.mask = {
            "nodes": [[0, 10., 10.], [20, 10., 10.]],
            "ellipses": [{"z": z, "axes": [[1., 0.], [0., 1.]], "radii": [3., 3.]} for z in (0, 20)],
        }
        wizard.refresh_stake_absence.side_effect = lambda: PlantWizard.refresh_stake_absence(wizard)
        wizard.apply_ellipse_correction.side_effect = lambda *a, **kw: (
            PlantWizard.apply_ellipse_correction(wizard, *a, **kw))
        wizard.slider.value.return_value = 10
        PlantWizard.toggle_stake_absence(wizard)
        self.assertEqual(wizard.stake_absent_z, [[6, 20]])
        for z in (8, 15):
            wizard.slider.value.return_value = z
            PlantWizard.accept_stake_slice(wizard)
        self.assertEqual(wizard.stake_absent_z, [[9, 14]])
        wizard.slider.value.return_value = 10
        PlantWizard.toggle_stake_absence(wizard)
        self.assertEqual(wizard.stake_absent_z, [])

    def test_detected_mask_defaults_to_five_percent_radius_margin(self):
        wizard = Mock()
        wizard.stage = "stake"
        wizard.voxel_um = 10.
        wizard.editor.volume = [None] * 30
        wizard.future.done.return_value = True
        wizard.future.result.return_value = (
            dict(nodes=[[0, 10., 10.], [29, 10., 10.]],
                 ellipses=[dict(radii=[190., 210.]), dict(radii=[200., 200.])]),
            dict(library="Test", review_z=10, notes=[]))
        wizard.margin.value.return_value = 100.
        PlantWizard.poll(wizard)
        wizard.margin.setValue.assert_called_once_with(100.)

    def test_technical_log_has_run_id_and_is_written_to_disk(self):
        wizard = Mock()
        wizard.run_id = "1234abcd"
        wizard.started_at = monotonic()
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wizard.log"
            logger = logging.Logger("test-wizard")
            logger.addHandler(RecentLog(path))
            with patch("rice_root_atlas_assistant.wizard_panel.diagnostics.wizard_log", logger):
                PlantWizard.log_event(wizard, "Stopped at Z=12: ambiguous template.")
            content = path.read_text()
            self.assertIn("Wizard[1234abcd]", content)
            self.assertIn("Stopped at Z=12: ambiguous template.", content)

    def test_unconfirmed_ellipses_are_previewed_but_not_accepted(self):
        axes = [[1., 0.], [0., 1.]]
        candidates = [dict(nodes=[[z, y, 10.]], axes=axes, radii=[r, r],
                           ellipses=[dict(z=z, axes=axes, radii=[r, r])])
                      for z, y, r in ((5, 10., 4.), (23, 16., 6.))]
        wizard = Mock()
        wizard.future.done.return_value = True
        wizard.future.result.side_effect = StakeDetectionUncertain(
            "Tracking stopped. Isolated previews, no mask.", candidates, review_z=12)
        wizard.candidate_index = 0
        wizard.mask = None
        wizard.stake_absent_z = []
        wizard.info = {}
        wizard.ellipse_model = lambda z: PlantWizard.ellipse_model(wizard, z)
        wizard.tracking_preview = lambda z: PlantWizard.tracking_preview(wizard, z)
        wizard.stage = "stake"
        wizard.inspect_slice = lambda: PlantWizard.inspect_slice(wizard)
        PlantWizard.poll(wizard)
        wizard.status.setText.assert_called_with("Tracking stopped. Isolated previews, no mask.")
        wizard.inspect.setEnabled.assert_called_once_with(True)
        wizard.slider.setValue.assert_called_with(5)
        wizard.apply.setEnabled.assert_not_called()
        wizard.inspect_slice()
        wizard.slider.setValue.assert_called_with(23)
        wizard.slider.value.return_value = 23
        preview = PlantWizard.current_mask(wizard)
        self.assertEqual(preview["nodes"], [c["nodes"][0] for c in candidates])
        self.assertTrue(inside(preview, 23, 16, 10))
        wizard.slider.value.return_value = 12
        preview = PlantWizard.current_mask(wizard)
        for z in range(5, 24):
            y = 10 + (z-5)*6/18
            self.assertTrue(inside(preview, z, y, 10))
        for z in (4, 24):
            wizard.slider.value.return_value = z
            guess = PlantWizard.current_mask(wizard)
            self.assertEqual(guess["nodes"], [[z, 10. if z == 4 else 16., 10.]])
        wizard.inspect_slice()
        wizard.slider.setValue.assert_called_with(12)
        wizard.mask_to_apply = lambda: PlantWizard.mask_to_apply(wizard)
        PlantWizard.commit(wizard)
        wizard.editor.accept_wizard_stake.assert_not_called()
        wizard.status.setText.assert_called_with("Not saved: No reliable automatic stake mask to confirm.")

    def test_confirm_never_saves_the_unverified_interpolation(self):
        axes = [[1., 0.], [0., 1.]]
        first = dict(z=5, radii=[4., 4.], axes=axes)
        last = dict(z=10, radii=[4., 4.], axes=axes)
        wizard = Mock()
        wizard.stage = "stake"
        wizard.mask = dict(nodes=[[5, 10., 10.], [10, 10., 10.]], radii=[4., 4.],
                           axes=axes, ellipses=[first, last])
        wizard.stake_absent_z = []
        wizard.stake_missing = set()
        wizard.stake_present = set()
        wizard.margin.value.return_value = 2.
        wizard.voxel_um = 2.
        wizard.editor.fit_fields = [Mock()]
        wizard.editor.fit_fields[0].value.return_value = 2.
        wizard.material.currentText.return_value = "bamboo"
        wizard.mask_to_apply = lambda: PlantWizard.mask_to_apply(wizard)
        # A visible interpolation is not the model to persist.
        wizard.current_mask.return_value = dict(nodes=[[5, 10., 10.], [23, 16., 10.]])
        PlantWizard.commit(wizard)
        saved = wizard.editor.accept_wizard_stake.call_args.args[0]
        self.assertEqual([node[0] for node in saved["nodes"]], [5, 10])
        self.assertEqual(saved["radii"], [5., 5.])
        self.assertTrue(saved["validated"])
        self.assertEqual(saved["voxel_um"], 2.)
        wizard.to_junction.assert_called_once_with()
        wizard.accept.assert_not_called()
        wizard.only = "stake"
        wizard.to_junction.reset_mock()
        PlantWizard.commit(wizard)
        wizard.to_junction.assert_not_called()
        wizard.accept.assert_called_once_with()

    def test_stake_zoom_keeps_crop_at_both_mask_boundaries(self):
        axes = [[1., 0.], [0., 1.]]
        wizard = Mock()
        wizard.stage = "stake"
        wizard.ellipse_corrections = {}
        wizard.stake_absent_z = []
        wizard.stake_missing = set()
        wizard.stake_present = set()
        wizard.mask = dict(nodes=[[5, 6., 24.], [10, 34., 32.]], radii=[6., 4.], axes=axes,
                           ellipses=[dict(z=z, radii=[6., 4.], axes=axes) for z in (5, 10)])
        wizard.candidates = []
        wizard.future = None
        wizard.stake_zoom_level = 0.
        wizard.stake_pan = np.zeros(2)
        wizard.voxel_um = 2.
        wizard.margin.value.return_value = 4.
        wizard.zoom.isChecked.return_value = True
        wizard.mask_to_apply = lambda: PlantWizard.mask_to_apply(wizard)
        wizard.current_mask = lambda: PlantWizard.current_mask(wizard)
        wizard.ellipse_model = lambda z: PlantWizard.ellipse_model(wizard, z)
        wizard.info = {}
        wizard.tracking_preview = lambda z: PlantWizard.tracking_preview(wizard, z)
        plane = np.arange(60)[:, None] + np.arange(80)
        wizard.editor.volume = np.broadcast_to(plane, (16, *plane.shape))
        wizard.editor.image.contrast_limits = (0, 255)
        from qtpy.QtCore import QSize
        wizard.preview.contentsRect.return_value.size.return_value = QSize(800, 600)
        images = []

        def capture(data, width, height, *_):
            images.append(np.asarray(data).reshape(height, width, 3).copy())

        with patch("rice_root_atlas_assistant.wizard_panel.QImage") as image, \
                patch("rice_root_atlas_assistant.wizard_panel.QPixmap"):
            image.side_effect = capture
            for boundary, outside in ((5, 4), (10, 11)):
                for z in (boundary, outside):
                    wizard.slider.value.return_value = z
                    PlantWizard.render(wizard)
                edge, raw = images[-2:]
                self.assertEqual(raw.shape, (29, 29, 3))
                orange = np.all(edge == [255, 170, 0], axis=2)
                cyan = np.all(raw == [0, 220, 255], axis=2)
                self.assertTrue(orange.any())
                self.assertTrue(cyan.any())
                np.testing.assert_array_equal(edge[~(orange | cyan)], raw[~(orange | cyan)])
                wizard.correct.setEnabled.assert_called_with(True)
            wizard.zoom.isChecked.return_value = False
            PlantWizard.render(wizard)
            self.assertEqual(images[-1].shape, (60, 80, 3))

    def test_conflicting_calibration_requires_explicit_choice(self):
        wizard = Mock()
        wizard.stage = "background"
        wizard.editor.fit_fields = [Mock()]
        wizard.editor.fit_fields[0].value.return_value = 13.
        wizard.editor.loaded_state = {"voxel_size_um": {"x": 18.198, "y": 18.198, "z": 18.198}}
        wizard.editor.stakes = []
        from qtpy.QtWidgets import QMessageBox
        with patch("rice_root_atlas_assistant.wizard_panel.QMessageBox.question",
                   return_value=QMessageBox.Cancel):
            PlantWizard.to_stake(wizard)
        self.assertEqual(wizard.stage, "background")
        wizard.start.assert_not_called()
        with patch("rice_root_atlas_assistant.wizard_panel.QMessageBox.question",
                   return_value=QMessageBox.Yes):
            PlantWizard.to_stake(wizard)
        self.assertEqual(wizard.voxel_um, 18.198)
        self.assertEqual(wizard.start.call_args.args[2], 18.198)
        wizard.editor.fit_fields[0].setValue.assert_not_called()

    def test_missing_calibration_does_not_silently_run(self):
        wizard = Mock()
        wizard.stage = "background"
        wizard.editor.fit_fields = [Mock()]
        wizard.editor.fit_fields[0].value.return_value = 13.
        wizard.editor.loaded_state = {}
        wizard.editor.stakes = []
        from qtpy.QtWidgets import QMessageBox
        with patch("rice_root_atlas_assistant.wizard_panel.QMessageBox.question",
                   return_value=QMessageBox.Cancel):
            PlantWizard.to_stake(wizard)
        self.assertEqual(wizard.stage, "background")
        wizard.start.assert_not_called()
        with patch("rice_root_atlas_assistant.wizard_panel.QMessageBox.question",
                   return_value=QMessageBox.Yes):
            PlantWizard.to_stake(wizard)
        self.assertEqual(wizard.voxel_um, 13.)
        self.assertEqual(wizard.start.call_args.args[2], 13.)

    def test_decision_is_per_project_and_relaunchable(self):
        for yes in (True, False):
            with self.subTest(yes=yes), TemporaryDirectory() as folder, \
                    patch("rice_root_atlas_assistant.widget.QMessageBox") as box:
                box.Yes, box.No, box.Question = 1, 2, 4
                editor = EditorStub(Path(folder))
                editor.offer_wizard()
                editor.offer_wizard()
                box.return_value.open.assert_called_once()
                finish = box.return_value.finished.connect.call_args.args[0]
                finish(box.Yes if yes else box.No)
                self.assertEqual(editor.run_action.called, yes)
                resumed = EditorStub(Path(folder))
                resumed.loaded_state = read_project(folder)
                resumed.offer_wizard()
                self.assertEqual(box.call_count, 1)

    def test_background_save_is_independent_and_atomic(self):
        with TemporaryDirectory() as folder:
            editor = EditorStub(Path(folder))
            editor.accept_wizard_background({"noise": [18., 3.]})
            saved = read_project(folder)
            self.assertEqual(saved["background_noise"], [18., 3.])
            self.assertNotIn("tuteurs", saved)
            with patch("rice_root_atlas_assistant.widget.write_project", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    editor.accept_wizard_background({"noise": [20., 4.]})
            self.assertEqual(editor.background_noise, [18., 3.])
