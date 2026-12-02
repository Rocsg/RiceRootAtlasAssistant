import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rice_root_atlas_assistant.grain import bounds, ellipsoid, outside_crop, sphere, validate_annotation, xy_intersections
from rice_root_atlas_assistant.grain_redraw import (close_drawn_outline, closed_mesh, contour_surface,
                                                    exterior_outline, redraw_surface)


class GrainRedrawTests(unittest.TestCase):
    def setUp(self):
        self.shape = (220,)*3
        self.anchor = dict(t0_zyx=[180, 100, 100], voxel_um=100)
        self.lo, self.hi = bounds(self.shape, self.anchor["t0_zyx"], self.anchor["voxel_um"])
        self.center, self.radii, self.angles = [100]*3, [35, 20, 30], [0]*3
        vertices, _ = ellipsoid(self.center, self.radii, self.angles)
        self.mesh = vertices, sphere()[1], np.ones(len(vertices), dtype=bool)
        t = np.linspace(0, 2*np.pi, 80, endpoint=False)
        self.outline = np.column_stack((100+22*np.cos(t), 100+28*np.sin(t)))

    def cut(self, mesh, z, outline, anchors=()):
        return redraw_surface(*mesh, z, outline, 10, anchors, self.lo, self.hi)

    @staticmethod
    def edges(segments):
        return {tuple(sorted(map(tuple, np.round(seg, 8)))) for seg in segments}

    def section(self, mesh, z):
        return self.edges(xy_intersections(mesh[0][mesh[1]], z)[1])

    def test_exact_contour_and_unchanged_sections_outside_band(self):
        result = self.cut(self.mesh, 100, self.outline[::-1])
        self.assertTrue(closed_mesh(*result[:2]))
        expected = np.stack((self.outline, np.roll(self.outline, -1, axis=0)), axis=1)
        self.assertEqual(self.section(result, 100), self.edges(expected))
        for z in (89, 111):
            # Clipped triangles can split a straight segment at the seam.
            # Check geometric equality in both directions, not segmentation.
            old, new = (xy_intersections(m[0][m[1]], z)[1] for m in (self.mesh, result))
            for points, segments in ((old, new), (new, old)):
                a, b = segments.transpose(1, 0, 2)
                delta = b-a
                relative = points.reshape(-1, 1, 2)-a
                t = np.clip(np.sum(relative*delta, axis=2)/np.sum(delta**2, axis=1), 0, 1)
                distance = np.linalg.norm(relative-t[..., None]*delta, axis=2)
                self.assertLess(float(distance.min(axis=1).max()), 1e-8)

    def test_nearby_redraw_preserves_anchor_and_round_trips_annotation(self):
        first = self.cut(self.mesh, 100, self.outline)
        second = self.cut(first, 104, self.outline+1, [100])
        self.assertEqual(self.section(first, 100), self.section(second, 100))
        record = dict(self.anchor, status="confirmed", center_zyx=self.center, radii=self.radii,
                      angles=self.angles, truncated=False, redrawn_slices=[100, 104],
                      vertices_zyx=second[0].tolist(), faces=second[1].tolist(), supported=second[2].tolist())
        validate_annotation(json.loads(json.dumps(record)), self.shape)
        record["faces"].pop()
        with self.assertRaisesRegex(ValueError, "Invalid remeshed"):
            validate_annotation(record, self.shape)

    def test_remesh_on_last_visible_slice_preserves_trace_and_unsupported_cap(self):
        anchor = dict(t0_zyx=[105, 100, 100], voxel_um=100)
        lo, hi = bounds(self.shape, anchor["t0_zyx"], anchor["voxel_um"])
        vertices, faces, _ = self.mesh
        missing = outside_crop(vertices, lo, hi)
        mesh = vertices, faces, ~missing
        z = int(hi[0])
        result = redraw_surface(*mesh, z, self.outline, 10, (), lo, hi)
        drawn, rebuilt_faces, support = result
        self.assertTrue(closed_mesh(drawn, rebuilt_faces))
        expected = np.stack((self.outline, np.roll(self.outline, -1, axis=0)), axis=1)
        self.assertEqual(self.section(result, z), self.edges(expected))
        self.assertTrue(support[drawn[:, 0] == z].all())
        outside = outside_crop(drawn, lo, hi)
        seam = drawn[:, 0] == z+10
        self.assertTrue(seam.any() and outside[seam].all())
        self.assertFalse(support[outside].any())
        self.assertEqual(set(map(tuple, drawn[drawn[:, 0] > z+10])),
                         set(map(tuple, vertices[vertices[:, 0] > z+10])))
        record = dict(anchor, status="confirmed", center_zyx=self.center, radii=self.radii,
                      angles=self.angles, truncated=True, redrawn_slices=[z], vertices_zyx=drawn.tolist(),
                      faces=rebuilt_faces.tolist(), supported=support.tolist())
        validate_annotation(json.loads(json.dumps(record)), self.shape)
        with self.assertRaisesRegex(ValueError, "truncated region"):
            validate_annotation(dict(record, supported=(support | seam).tolist()), self.shape)
        outside_envelope = drawn.copy()
        outside_envelope[outside, 0] += 100
        with self.assertRaisesRegex(ValueError, "truncated region"):
            validate_annotation(dict(record, vertices_zyx=outside_envelope.tolist()), self.shape)

    def test_save_with_unapplied_draft_writes_only_applied_geometry(self):
        from qtpy.QtWidgets import QMessageBox
        from rice_root_atlas_assistant.grain_views import GrainViews
        from rice_root_atlas_assistant.project import MANIFEST, write_project
        from rice_root_atlas_assistant.wizard_panel import PlantWizard

        vertices, faces, supported = self.cut(self.mesh, 100, self.outline)
        views = Mock(has_redraw_draft=True, fitted=True, fitted_vertices=vertices, faces=faces,
                     supported=supported, anchor=self.anchor, shape=self.shape, lo=self.lo, hi=self.hi,
                     strokes=[], queued_strokes=[], redrawn_slices=[100], contours=None)
        views.params.return_value = tuple(np.asarray(p) for p in (self.center, self.radii, self.angles))
        views.annotation.side_effect = lambda **kwargs: GrainViews.annotation(views, **kwargs)
        wizard = Mock(grain_views=views)
        wizard.grain_capture.isChecked.return_value = False
        with TemporaryDirectory() as folder, patch(
                "rice_root_atlas_assistant.wizard_panel.QMessageBox",
                SimpleNamespace(question=Mock(side_effect=[QMessageBox.No, QMessageBox.Yes]),
                                Yes=QMessageBox.Yes, No=QMessageBox.No)):
            wizard.editor.save_wizard_state.side_effect = lambda **updates: write_project(folder, updates)
            PlantWizard.save_grain(wizard)
            wizard.editor.save_wizard_state.assert_not_called()
            views.discard_redraw_draft.assert_not_called()
            wizard.finish_grain.assert_not_called()
            PlantWizard.save_grain(wizard)
            record = json.loads((Path(folder)/MANIFEST).read_text())["grain_surface"]
            self.assertEqual(record["redrawn_slices"], [100])
            np.testing.assert_array_equal(record["vertices_zyx"], vertices)
            np.testing.assert_array_equal(record["faces"], faces)
            views.discard_redraw_draft.assert_called_once()
            wizard.finish_grain.assert_called_once()

    def test_loft_add_replace_undo_and_save_exact_sections(self):
        from rice_root_atlas_assistant.grain_views import GrainViews

        view = Mock(contours={}, contour_undo=[], fitted=False, redrawn_slices=[], has_redraw_draft=False,
                    anchor=self.anchor, shape=self.shape, strokes=[], queued_strokes=[])
        view.set_loft.side_effect = lambda *args: GrainViews.set_loft(view, *args)
        shapes = {90: self.outline, 110: self.outline + 1, 100: self.outline[::2] - 1}
        for z, trace in shapes.items():
            view.redraw_draft = np.column_stack((np.full(len(trace), z), trace))
            GrainViews.apply_loft_contour(view, z)
            self.assertEqual(view.fitted, len(view.contours) >= 2)
        for z, trace in shapes.items():
            expected = np.stack((trace, np.roll(trace, -1, axis=0)), axis=1)
            self.assertEqual(self.section((view.fitted_vertices, view.faces), z), self.edges(expected))
        record = GrainViews.annotation(view)
        restored = json.loads(json.dumps(record))
        validate_annotation(restored, self.shape)
        self.assertEqual(restored["redrawn_slices"], [90, 100, 110])
        self.assertEqual(len(restored["contours_yx"]), 3)
        reopened = Mock(fields=[], contour_undo=[], redraw_undo=[], brush_undo=[])
        with patch("rice_root_atlas_assistant.grain_views.QSignalBlocker", return_value=MagicMock()):
            GrainViews.show_record(reopened, restored, "Previously confirmed surface.")
        self.assertEqual(sorted(reopened.contours), [90, 100, 110])
        for z, trace in shapes.items():
            np.testing.assert_array_equal(reopened.contours[z], trace)
        new = self.outline + 2
        view.redraw_draft = np.column_stack((np.full(len(new), 100), new))
        GrainViews.apply_loft_contour(view, 100)
        self.assertEqual(len(view.contours), 3)
        GrainViews.undo_slice_contour(view)
        np.testing.assert_array_equal(view.fitted_vertices, restored["vertices_zyx"])
        GrainViews.undo_slice_contour(view)
        GrainViews.undo_slice_contour(view)
        self.assertFalse(view.fitted)
        self.assertEqual(list(view.contours), [90])

    def test_loft_closes_a_concave_section_without_filling_its_notch(self):
        from rice_root_atlas_assistant.grain_mask import mesh_mask

        trace = np.array([[2, 2], [12, 2], [12, 7], [7, 7], [7, 12], [2, 12]], float)
        vertices, faces, _ = contour_surface({2: trace, 12: trace[::-1]})
        self.assertTrue(closed_mesh(vertices, faces))
        mask = mesh_mask(vertices, faces, 15)
        self.assertTrue(mask[6, 4, 9])
        self.assertFalse(mask[6, 9, 9])
        self.assertFalse(mask[:2].any() or mask[13:].any())

    def test_crossed_trace_is_rejected(self):
        outline = np.array([[80, 80], [115, 115], [80, 120], [110, 80]])
        with self.assertRaisesRegex(ValueError, "crosses itself"):
            self.cut(self.mesh, 100, close_drawn_outline(outline, 2))
        with self.assertRaisesRegex(ValueError, "touching at a single point"):
            exterior_outline(outline)

    def test_overlapping_loops_use_their_concave_exterior_in_the_mesh(self):
        trace = np.array([[-15, -20], [10, -20], [10, 5], [-15, 5], [-15, -20],
                          [-5, -5], [15, -5], [15, 20], [-5, 20], [-5, -5]]) + 100
        expected = np.array([[-15, -20], [10, -20], [10, -5], [15, -5],
                             [15, 20], [-5, 20], [-5, 5], [-15, 5]]) + 100
        perimeter = exterior_outline(trace)
        expected_edges = np.stack((expected, np.roll(expected, -1, axis=0)), axis=1)
        self.assertEqual(self.section(self.cut(self.mesh, 100, perimeter), 100), self.edges(expected_edges))
        self.assertIs(exterior_outline(self.outline), self.outline)

    def test_short_closure_overshoot_is_trimmed_and_applied(self):
        start = self.outline[0]
        tail = start + np.array([[.2, .5], [-.3, .7]])
        trace = np.vstack((self.outline, start, tail))
        with self.assertRaisesRegex(ValueError, "crosses itself"):
            self.cut(self.mesh, 100, trace)
        repaired = close_drawn_outline(trace, 2)
        np.testing.assert_array_equal(repaired, self.outline)
        expected = np.stack((self.outline, np.roll(self.outline, -1, axis=0)), axis=1)
        self.assertEqual(self.section(self.cut(self.mesh, 100, repaired), 100), self.edges(expected))
        np.testing.assert_array_equal(close_drawn_outline(self.outline, 2), self.outline)
