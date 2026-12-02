import unittest
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant.grain import ellipsoid, sphere, xy_intersections
from rice_root_atlas_assistant.grain_brush import brush_points, correct_surface


class GrainBrushTests(unittest.TestCase):
    def test_single_cursor_point_updates_circle_and_samples_only_inside_the_crop(self):
        from rice_root_atlas_assistant.grain_views import GrainViews

        view = Mock(brush_xy=None, pending_stroke={"points_zyx": []},
                    lo=np.array([5, 10, 15]), hi=np.array([25, 30, 35]))
        view.xy_z.value.return_value = 15
        canvas = view.xy_canvas.canvas
        cursor = Mock()
        cursor.x.return_value = 40
        cursor.y.return_value = 80
        canvas._map_canvas2world.return_value = (20.5, 25.5)
        GrainViews.point_brush(view, cursor)
        self.assertEqual(view.brush_xy, (25.5, 20.5))
        np.testing.assert_array_equal(view.sample_brush.call_args.args[0], [15, 20.5, 25.5])
        view.update_brush_marks.assert_called_once_with()

        canvas._map_canvas2world.return_value = (20.5, 36.)
        GrainViews.point_brush(view, cursor)
        self.assertIsNone(view.brush_xy)
        self.assertEqual(view.sample_brush.call_count, 1)
        self.assertEqual(view.update_brush_marks.call_count, 2)

    def test_brush_diameter_sets_constraint_radius_in_native_voxels(self):
        stroke = dict(points_zyx=[[10, 10, 10]], diameter_mm=.30)
        points = brush_points(stroke, 30, np.zeros(3), np.full(3, 20))
        self.assertEqual(points.shape, (9, 3))
        np.testing.assert_allclose(np.linalg.norm(points[1:]-points[0], axis=1), 5)
        np.testing.assert_array_equal(points[:, 0], np.full(9, 10))

    def test_space_records_without_click_and_release_finishes_once(self):
        from qtpy.QtCore import QEvent, Qt
        from rice_root_atlas_assistant.grain_views import GrainViews

        view = Mock(pending_stroke=None, drag=None)
        view.active_brush_mode.return_value = "out"
        view.brush_diameter.value.return_value = .30
        view.brush_position.return_value = (10, 20)
        view.window.return_value.isActiveWindow.return_value = True
        view.xy_z.value.return_value = 22
        xy, scene = view.xy_canvas.canvas.native, view.canvas.canvas.native

        def send(kind, *, button=Qt.NoButton, modifiers=Qt.NoModifier, canvas=xy, repeat=False):
            event = Mock()
            event.type.return_value = kind
            event.button.return_value = button
            event.key.return_value = Qt.Key_Space
            event.isAutoRepeat.return_value = repeat
            event.modifiers.return_value = modifiers
            event.angleDelta.return_value.y.return_value = 120
            return GrainViews.eventFilter(view, canvas, event)

        with patch("rice_root_atlas_assistant.grain_views.super", create=True) as parent:
            parent.return_value.eventFilter.return_value = False
            self.assertFalse(send(QEvent.Wheel))
            view.xy_z.setValue.assert_not_called()
            self.assertTrue(send(QEvent.Wheel, modifiers=Qt.ControlModifier))
            view.xy_z.setValue.assert_called_once_with(23)
            self.assertFalse(send(QEvent.MouseButtonPress, button=Qt.LeftButton))
            self.assertFalse(send(QEvent.MouseButtonPress, button=Qt.LeftButton, canvas=scene))
            view.begin_drag.assert_not_called()
            self.assertFalse(send(QEvent.MouseButtonPress, button=Qt.RightButton))
            self.assertTrue(send(QEvent.ShortcutOverride, canvas=scene))
            self.assertIsNone(view.pending_stroke)
            self.assertTrue(send(QEvent.KeyPress, canvas=scene))
            self.assertEqual(view.pending_stroke["mode"], "out")
            self.assertEqual(view.pending_stroke["diameter_mm"], .30)
            self.assertFalse(send(QEvent.MouseMove))
            self.assertTrue(send(QEvent.KeyRelease, repeat=True))
            view.finish_brush.assert_not_called()
            self.assertTrue(send(QEvent.KeyRelease, canvas=scene))
            view.point_brush.assert_called_once_with((10, 20))
            view.update_brush_pointer.assert_called_once_with()
            view.finish_brush.assert_called_once_with()

    def test_stroke_is_queued_until_applied_or_undone(self):
        from rice_root_atlas_assistant.grain_views import GrainViews

        stroke = dict(mode="in", points_zyx=[[10, 10, 10]], diameter_mm=.30)
        before = np.zeros((300, 3))
        after = np.ones_like(before)
        view = Mock(pending_stroke=stroke, strokes=[], queued_strokes=[], brush_undo=[],
                    fitted_vertices=before, lo=np.zeros(3), hi=np.full(3, 100),
                    faces=sphere()[1], anchor=dict(voxel_um=100))
        view.params.return_value = (np.full(3, 50), np.full(3, 10), np.zeros(3))
        GrainViews.finish_brush(view)
        self.assertIsNone(view.pending_stroke)
        self.assertEqual(view.queued_strokes, [stroke])
        self.assertIs(view.fitted_vertices, before)
        with patch("rice_root_atlas_assistant.grain_views.correct_surface", return_value=after):
            GrainViews.apply_brush_strokes(view)
        self.assertEqual(view.queued_strokes, [])
        self.assertEqual(view.strokes, [stroke])
        self.assertIs(view.fitted_vertices, after)
        GrainViews.undo_brush(view)
        self.assertIs(view.fitted_vertices, before)
        self.assertEqual(view.strokes, [])

    def test_undo_restores_exact_previous_mesh_and_removes_last_stroke(self):
        from rice_root_atlas_assistant.grain_views import GrainViews

        before, first, second = (np.full((300, 3), step) for step in range(3))
        view = Mock(fitted_vertices=second, brush_undo=[before, first], strokes=["in", "out"], queued_strokes=[])
        GrainViews.undo_brush(view)
        np.testing.assert_array_equal(view.fitted_vertices, first)
        self.assertEqual(view.strokes, ["in"])
        view.display_surface.assert_called_once_with()
        GrainViews.undo_brush(view)
        np.testing.assert_array_equal(view.fitted_vertices, before)
        self.assertEqual(view.strokes, [])
        GrainViews.undo_brush(view)
        self.assertEqual(view.display_surface.call_count, 2)

    def test_in_out_correct_the_slice_locally_and_reject_a_conflict(self):
        center = np.full(3, 60.)
        mesh, _ = ellipsoid(center, [28, 20, 20], [0, 0, 0])
        faces = sphere()[1]
        lo, hi = np.zeros(3), np.full(3, 120.)

        def right_edge(vertices):
            _, segments = xy_intersections(vertices[faces], 60)
            a, b = segments.transpose(1, 0, 2)
            crossings = (a[:, 0] > 60) != (b[:, 0] > 60)
            a, b = a[crossings], b[crossings]
            fraction = (60-a[:, 0])/(b[:, 0]-a[:, 0])
            return np.max(a[:, 1]+fraction*(b[:, 1]-a[:, 1]))

        initial = right_edge(mesh)
        locked = mesh[:, 2] < 60
        for mode, shift in (("in", 2), ("out", -2), ("out", -13)):
            with self.subTest(mode=mode):
                points = [[60, 60, initial+shift], [60, 61, initial+shift]]
                stroke = dict(mode=mode, points_zyx=points)
                edited = correct_surface(mesh, faces, center, lo, hi, locked, [stroke], 100)
                self.assertGreater(np.sign(shift)*(right_edge(edited)-points[0][2]), .25)
                np.testing.assert_array_equal(edited[locked], mesh[locked])
                with self.assertRaisesRegex(ValueError, "Conflicting strokes"):
                    opposite = dict(stroke, mode="out" if mode == "in" else "in")
                    correct_surface(edited, faces, center, lo, hi, locked, [stroke, opposite], 100)
