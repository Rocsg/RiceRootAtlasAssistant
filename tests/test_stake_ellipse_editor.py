import os
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDialog, QDoubleSpinBox, QWidget

from rice_root_atlas_assistant.stake import geometry_at, interpolate_corrections
from rice_root_atlas_assistant.stake_ellipse_editor import EllipseHandles, NapariSlicePan, StakePreview
from rice_root_atlas_assistant.wizard_panel import PlantWizard


def scroll(widget, ticks, modifier=Qt.NoModifier):
    p = QPointF(widget.rect().center())
    QApplication.sendEvent(widget, QWheelEvent(p, p, QPoint(), QPoint(0, 120*ticks),
                                              Qt.NoButton, modifier, Qt.NoScrollPhase, False))


def pan(widget, start, delta, *, space=False):
    if space:
        QTest.keyPress(widget, Qt.Key_Space)
    modifier = Qt.NoModifier if space else Qt.ShiftModifier
    QTest.mousePress(widget, Qt.LeftButton, modifier, pos=start)
    QTest.mouseRelease(widget, Qt.LeftButton, modifier, pos=start+delta)
    if space:
        QTest.keyRelease(widget, Qt.Key_Space)


class EllipseEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stake_preview_separates_wheel_zoom_slice_and_middle_drag(self):
        widget = StakePreview()
        self.addCleanup(widget.close)
        zoom, slices, moved = Mock(), Mock(), Mock()
        widget.zoomed.connect(zoom)
        widget.control_scrolled.connect(slices)
        widget.panned.connect(moved)
        scroll(widget, 1)
        scroll(widget, -2, Qt.ControlModifier)
        zoom.assert_called_once_with(1.)
        slices.assert_called_once_with(-2.)
        QTest.mousePress(widget, Qt.MiddleButton, pos=QPoint(15, 25))
        QTest.mouseRelease(widget, Qt.MiddleButton, pos=QPoint(45, 50))
        moved.assert_called_once_with(25., 30.)
        self.assertIsNone(widget.pan_pointer)

    def test_middle_drag_pans_napari_xy_without_changing_z(self):
        native = QWidget()
        self.addCleanup(native.close)
        canvas = SimpleNamespace(native=native, view=None,
                                 _map_canvas2world=lambda xy, _: (0, xy[1]*.5, xy[0]*.5))
        scene = SimpleNamespace(dims=SimpleNamespace(ndisplay=2),
                                camera=SimpleNamespace(center=(123., 80., 70.)))
        gesture = NapariSlicePan(canvas, scene)
        QTest.mousePress(native, Qt.MiddleButton, pos=QPoint(15, 25))
        QTest.mouseRelease(native, Qt.MiddleButton, pos=QPoint(45, 50))
        self.assertEqual(scene.camera.center, (123., 67.5, 55.))
        self.assertIsNone(gesture.pointer)
        QTest.keyPress(native, Qt.Key_Space)
        QTest.mousePress(native, Qt.LeftButton, pos=QPoint(15, 25))
        QTest.mouseRelease(native, Qt.LeftButton, pos=QPoint(45, 50))
        QTest.keyRelease(native, Qt.Key_Space)
        self.assertEqual(scene.camera.center, (123., 55., 40.))
        self.assertFalse(gesture.space_held)

    def test_drag_all_four_radius_handles_and_move_centre_near_image_edge(self):
        widget = EllipseHandles(np.zeros((40, 50)), [5, 6], [8, 10], (0, 1), 100)
        received = []
        widget.moved.connect(lambda *args: received.append(args))
        widget.show()
        self.addCleanup(widget.close)

        def drag(index, dy, dx):
            widget.set_geometry(5, 6, 8, 10, 0)
            self.app.processEvents()
            y, x = np.rint(widget.handle_positions()[index]).astype(int)
            QTest.mousePress(widget, Qt.LeftButton, pos=QPoint(x, y))
            QTest.mouseRelease(widget, Qt.LeftButton, pos=QPoint(x+dx, y+dy))
            return received[-1]

        d = 20/widget.scale
        np.testing.assert_allclose(drag(1, 20, 0), [5, 6, 8+d, 10])
        np.testing.assert_allclose(drag(2, 0, 20), [5, 6, 8, 10+d])
        np.testing.assert_allclose(drag(3, -20, 0), [5, 6, 8+d, 10])
        np.testing.assert_allclose(drag(4, 0, -20), [5, 6, 8, 10+d])
        np.testing.assert_allclose(drag(0, 20, 20), [5+d, 6+d, 8, 10])
        center = widget.center.copy()
        scale = widget.scale
        scroll(widget, 1)
        self.assertGreater(widget.scale, scale)
        np.testing.assert_array_equal(widget.center, center)
        scroll(widget, -1)
        self.assertEqual(widget.scale, scale)

    def test_panning_over_a_handle_moves_only_the_view(self):
        widget = EllipseHandles(np.zeros((100, 120)), [50, 60], [8, 10], (0, 1), 200)
        self.addCleanup(widget.close)
        moved = Mock()
        widget.moved.connect(moved)
        for space in (False, True):
            before = widget.handle_positions()[0]
            y, x = np.rint(before).astype(int)
            pan(widget, QPoint(x, y), QPoint(30, 20), space=space)
            np.testing.assert_allclose(widget.handle_positions()[0]-before, [20, 30])
            np.testing.assert_array_equal(widget.center, [50, 60])
            np.testing.assert_array_equal(widget.radii, [8, 10])
            moved.assert_not_called()
        self.assertFalse(widget.space_held)
        self.assertIsNone(widget.pan_pointer)

    def test_corrected_knots_override_automatic_geometry_only_between_anchors(self):
        axes = np.eye(2).tolist()
        zs = [0, 10, 20, 30, 40]
        base = dict(nodes=[[z, 80 if z == 20 else 0, 0] for z in zs],
                    ellipses=[dict(z=z, axes=axes, radii=[2, 4]) for z in zs])
        corrections = {30: ([30, 10], [4, 8], axes), 10: ([10, 0], [2, 4], axes)}
        single = interpolate_corrections(base, {10: corrections[10]})
        self.assertEqual(single["nodes"][2], [20, 80, 0])
        result = interpolate_corrections(base, corrections)
        center, radii, _ = geometry_at(result, 20)
        np.testing.assert_allclose(center, [20, 5])
        np.testing.assert_allclose(radii**2, ([10, 40]))
        self.assertEqual(result["nodes"][0], base["nodes"][0])
        self.assertEqual(result["nodes"][-1], base["nodes"][-1])
        corrections[20] = ([60, 20], [3, 5], axes)
        result = interpolate_corrections(base, corrections)
        np.testing.assert_allclose(geometry_at(result, 15)[0], [35, 10])
        np.testing.assert_allclose(geometry_at(result, 25)[0], [45, 15])

    def test_editing_cyan_replaces_auto_across_the_stack(self):
        editor = QWidget()
        editor.stakes = []
        editor.project = Path("test-project")
        editor.source = Path("scan.tif")
        editor.volume = np.zeros((51, 60, 60), dtype=np.uint8)
        editor.image = SimpleNamespace(contrast_limits=(0, 255))
        editor.fit_fields = [Mock(**{"value.return_value": 20.})]
        editor.accept_wizard_stake = Mock()
        axes = np.eye(2).tolist()

        def model(nodes):
            return dict(nodes=nodes, axes=axes, radii=[4., 6.],
                        ellipses=[dict(z=z, axes=axes, radii=[4., 6.]) for z, *_ in nodes])

        with patch.object(PlantWizard, "log_event"):
            wizard = PlantWizard(editor, only="stake")
            self.addCleanup(wizard.close)
            wizard.stage = "stake"
            base = model([[0, 16., 22.], [10, 20., 22.], [20, 24., 22.]])
            wizard.original_mask = wizard.mask = base
            wizard.info = {"tracking_previews": [model([[20, 24., 22.], [45, 34., 22.]])]}
            wizard.slider.setValue(30)
            self.assertTrue(wizard.correct.isEnabled())
            self.assertIn("cyan", wizard.position.text())

            with patch.object(QDialog, "exec_", return_value=QDialog.Rejected):
                wizard.correct.click()
            self.assertIs(wizard.mask, base)

            def correct_dialog(dialog):
                y, x, r, s, _ = dialog.findChildren(QDoubleSpinBox)
                self.assertAlmostEqual(y.value(), 28.)
                y.setValue(32.)
                r.setValue(5.)
                return QDialog.Accepted

            with patch.object(QDialog, "exec_", correct_dialog):
                wizard.correct.click()
            self.assertEqual(wizard.mask["nodes"], [[z, 32., 22.] for z in (0, 30, 50)])
            self.assertIn("orange", wizard.position.text())
            center, radii, _ = geometry_at(wizard.mask, 25)
            np.testing.assert_allclose(center, [32., 22.])
            np.testing.assert_allclose(radii**2, [25., 36.])
            wizard.slider.setValue(35)
            self.assertTrue(wizard.correct.isEnabled())
            self.assertIn("orange", wizard.position.text())
            np.testing.assert_allclose(geometry_at(wizard.current_mask(), 35)[0], [32., 22.])
            editor.accept_wizard_stake.assert_not_called()
            wizard.commit()
            saved = editor.accept_wizard_stake.call_args.args[0]
            self.assertEqual(saved["nodes"][-1][0], 50)
            self.assertEqual(saved["absence_marks"]["present"], [30])

    def test_failed_detection_can_start_a_mask_in_editor_and_zoom(self):
        editor = QWidget()
        editor.stakes = []
        editor.project = Path("test-project")
        editor.source = Path("scan.tif")
        plane = np.broadcast_to(np.arange(80, dtype=np.uint8), (60, 80))
        editor.volume = np.broadcast_to(plane, (51, *plane.shape))
        editor.image = SimpleNamespace(contrast_limits=(0, 255))
        editor.fit_fields = [Mock(**{"value.return_value": 20.})]
        editor.accept_wizard_stake = Mock()
        with patch.object(PlantWizard, "log_event"):
            wizard = PlantWizard(editor, only="stake")
            self.addCleanup(wizard.close)
            wizard.stage = "stake"
            wizard.future = Mock()
            wizard.future.result.side_effect = ValueError("Detector failed")
            wizard.poll()
            self.assertTrue(wizard.correct.isEnabled())
            self.assertFalse(wizard.correct.isHidden())
            self.assertIn("cyan", wizard.position.text())
            np.testing.assert_allclose(geometry_at(wizard.current_mask(), 0)[0], [29.5, 39.5])
            scroll(wizard.preview, 2)
            self.assertEqual(wizard.stake_zoom_level, 2)
            self.assertEqual(wizard.slider.value(), 0)
            pixmap = wizard.preview.pixmap()
            sample = QPoint(pixmap.width()//2, 0)
            for space in (False, True):
                old_pixel = wizard.preview.pixmap().toImage().pixelColor(sample).red()
                pan(wizard.preview, wizard.preview.rect().center(), QPoint(60, 0), space=space)
                self.assertLess(wizard.preview.pixmap().toImage().pixelColor(sample).red(), old_pixel)
                self.assertEqual(wizard.slider.value(), 0)
                np.testing.assert_allclose(geometry_at(wizard.current_mask(), 0)[0], [29.5, 39.5])
            scroll(wizard.preview, -2)
            self.assertEqual(wizard.stake_zoom_level, 0)

            with patch.object(QDialog, "exec_", return_value=QDialog.Accepted):
                wizard.correct.click()
                self.assertTrue(wizard.apply.isEnabled())
                wizard.slider.setValue(20)
                self.assertTrue(wizard.correct.isEnabled())
                self.assertIn("orange", wizard.position.text())
                wizard.correct.click()
            self.assertTrue(wizard.apply.isEnabled())
            wizard.slider.setValue(30)
            self.assertIn("orange", wizard.position.text())
            editor.accept_wizard_stake.assert_not_called()
            wizard.commit()
            saved = editor.accept_wizard_stake.call_args.args[0]
            self.assertEqual([n[0] for n in saved["nodes"]], [0, 20, 50])
