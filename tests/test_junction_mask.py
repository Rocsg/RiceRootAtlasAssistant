import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMessageBox

from rice_root_atlas_assistant import junction_mask as jm
from rice_root_atlas_assistant.junction_mask_views import JunctionMaskViews
from rice_root_atlas_assistant.project import read_project, write_project


class JunctionMaskTests(unittest.TestCase):
    def test_color_mask_preserves_thin_edges_and_unmasked_voxels(self):
        mask = np.zeros((5, 6, 8), dtype=bool)
        mask[2:4, 3:5, 4:7] = True
        mask[2, 4, 5] = False
        record = jm.annotation(mask, [10, 20, 30], 2, [10, 20, 30], 250, None, set())
        texture, origin = jm.color_mask(record)
        self.assertEqual(origin, [14, 26, 38])
        self.assertEqual(texture.dtype, np.uint8)
        np.testing.assert_array_equal(texture, 255 * mask[2:4, 3:5, 4:7])

    def test_atlas_fade_uses_physical_euclidean_distance_in_all_directions(self):
        source = np.zeros((3, 5, 7), dtype=bool)
        source[1, 2, 3] = True
        record = jm.annotation(source, [10, 20, 30], 2, [10, 20, 30], 25, None, set())
        texture, origin = jm.color_fade(record)
        self.assertEqual(origin, [6, 18, 30])
        z, y, x = np.ogrid[-3:4, -3:4, -3:4]
        # A grid cell spans 50 µm, so cells three steps away are on the cutoff.
        np.testing.assert_allclose(texture, 1 - np.sqrt(z*z + y*y + x*x) / 3)
        self.assertEqual(texture[3, 3, 3], 1)
        self.assertEqual(texture[6, 3, 3], 0)
        self.assertLess(texture[6, 4, 3], 0)
        np.testing.assert_array_equal(jm.decode(record), source)

    def test_atlas_fade_cutoff_can_fall_between_coarse_mask_samples(self):
        record = jm.annotation(np.ones((1, 1, 1), dtype=bool),
                               [10]*3, 2, [10]*3, 125, None, set())
        texture, _ = jm.color_fade(record)
        # Interpolating from the center to the next grid point at 250 µm
        # puts the zero crossing at 150 µm, not at the next grid point.
        self.assertAlmostEqual(float(.4*texture[1, 1, 1] + .6*texture[2, 1, 1]), 0)

    def test_sparse_legacy_contours_render_as_volume_and_save_interpolated_runs(self):
        sparse = np.zeros((9, 8, 8), dtype=bool)
        sparse[[2, 5], 2:6, 2:6] = True
        anchors = {2, 5, 7}  # The last marked slice is explicitly empty.
        original = sparse.copy()
        args = ([0]*3, 1, [4]*3, 500, None)
        legacy = jm.annotation(sparse, *args, set())
        del legacy["interpolated"]
        legacy["manual_slices"] = sorted(anchors)
        legacy_runs = legacy["runs"].copy()

        saved = jm.annotation(sparse, *args, anchors)
        # Inspect the encoded runs directly so read-time repair cannot hide a save bug.
        occupied = {z for z, _, _, _ in saved["runs"]}
        self.assertEqual(occupied, {2, 3, 4, 5, 6})
        expected = jm.decode(saved)
        np.testing.assert_array_equal(expected[2:6], np.repeat(sparse[2:3], 4, axis=0))
        np.testing.assert_array_equal(expected[sorted(anchors)], sparse[sorted(anchors)])
        np.testing.assert_array_equal(sparse, original)
        np.testing.assert_array_equal(jm.decode(legacy), expected)
        texture, origin = jm.color_mask(legacy)
        self.assertEqual(origin, [2, 2, 2])
        np.testing.assert_array_equal(texture, 255 * expected[2:7, 2:6, 2:6])
        self.assertEqual(legacy["runs"], legacy_runs)

    def test_coloring_uses_only_the_saved_mask_matching_current_anchors(self):
        from rice_root_atlas_assistant.widget import Assistant

        t0 = [7, 9, 11]
        record = jm.annotation(np.ones((2, 2, 2), dtype=bool), [6, 8, 10], 2, t0, 100, 11, set())
        shoot = dict(t0_zyx=t0, voxel_um=100, z=11)
        state = dict(junction_slot=1, talles=[t0], junction_mask=record, shoot_transition=shoot)
        companion = Mock()
        editor = SimpleNamespace(loaded_state=state, companion=companion,
                                 fit_fields=[Mock(**{"value.return_value": 100})])
        Assistant.sync_junction_zone(editor)
        companion.set_junction_zone.assert_called_with(record)
        state["shoot_transition"] = dict(shoot, z=12)
        Assistant.sync_junction_zone(editor)
        companion.set_junction_zone.assert_called_with(None)
        state["shoot_transition"] = dict(shoot, z=None)
        state["junction_mask"] = dict(record, shoot_z=None)
        Assistant.sync_junction_zone(editor)
        companion.set_junction_zone.assert_called_with(state["junction_mask"])
        editor.fit_fields[0].value.return_value = 110
        Assistant.sync_junction_zone(editor)
        companion.set_junction_zone.assert_called_with(None)

    def propose(self, volume):
        return jm.proposal(volume, [20, 20, 20], 250, 32, [0, 0, 0], 1, list(volume.shape),
                           [], [], (0, 100), (0, 1),
                           check=lambda: None, progress=lambda _: None, advance=lambda _: None)

    def test_proposal_keeps_shoot_connected_center_not_whole_root_or_neighbor(self):
        volume = np.zeros((40, 50, 40), np.uint8)
        volume[13:37, 15:26, 15:26] = 100
        volume[2:13, 20, 20] = 100  # root physically connected to the base
        volume[6:37, 34:43, 16:25] = 100  # separate, thick object
        mask = self.propose(volume)
        self.assertTrue(mask[20, 20, 20])
        self.assertTrue(mask[32, 20, 20])
        self.assertFalse(mask[33:].any())
        self.assertFalse(mask[:12].any())
        self.assertFalse(mask[:, 34:].any())
        self.assertFalse((mask & (volume == 0)).any())

        volume[25, :27] = 0
        with self.assertRaisesRegex(ValueError, "No thick tissue path"):
            self.propose(volume)

    def test_correction_interpolation_and_project_round_trip(self):
        mask = np.zeros((7, 9, 9), dtype=bool)
        mask[0, 0, 0] = mask[-1, -1, -1] = True
        section = jm.rasterize([(1, 1), (1, 7), (7, 7), (7, 1)], (9, 9))
        mask[1] = section
        mask[4] = section
        jm.interpolate(mask, {1, 4, 5})
        np.testing.assert_array_equal(mask[2], section)
        self.assertFalse(mask[5].any())
        self.assertTrue(mask[0, 0, 0] and mask[-1, -1, -1])

        rec = jm.annotation(mask, [1, 2, 3], 2, [7, 9, 11], 100, 11, {1, 4, 5})
        state = dict(version=2, source="plant.tif", shape=[30]*3, talles=[[7, 9, 11]],
                     racines=[], brouillon=None, junction_mask=rec)
        with TemporaryDirectory() as folder:
            write_project(Path(folder), state)
            reloaded = read_project(folder)
            saved = jm.saved_annotation(reloaded, [7, 9, 11], 100, 11)
            np.testing.assert_array_equal(jm.decode(saved), mask)
            self.assertEqual(saved["manual_slices"], [1, 4, 5])
            self.assertIsNone(jm.saved_annotation(reloaded, [7, 9, 11], 100, 10))
            self.assertIsNone(jm.saved_annotation(reloaded, [8, 9, 11], 100, 11))
            self.assertIsNone(jm.saved_annotation(reloaded, [7, 9, 11], 110, 11))
            saved["runs"].append([7, 0, 0, 1])
            write_project(Path(folder), reloaded)
            with self.assertRaisesRegex(ValueError, "junction mask run"):
                read_project(folder)

    def test_crop_grid_is_bounded_and_includes_shoot_boundary_vicinity(self):
        shape = (10000, 10000, 10000)
        t0 = (1001, 2300, 2200)
        shoot_z = 3001
        origin, step, size = jm.grid(shape, t0, 10, shoot_z)
        zs, ys, xs = jm.axes(origin, step, size)
        self.assertLessEqual(max(size), jm.MAX_GRID_SIDE)
        self.assertLessEqual(abs(zs[np.abs(zs-shoot_z).argmin()]-shoot_z), step/2)
        self.assertTrue(all(0 <= a[0] <= a[-1] < n for a, n in zip((zs, ys, xs), shape)))

    def test_editing_grid_refines_proposal_without_extending_above_shoot(self):
        shape, t0, pitch, shoot_z = (350, 350, 350), [150]*3, 100, 221
        volume = np.broadcast_to(np.uint8(0), shape)
        origin, step, size = jm.grid(shape, t0, pitch, shoot_z)
        coarse_origin, coarse_step, coarse_size = jm.grid(
            shape, t0, pitch, shoot_z, max_side=jm.PROPOSAL_GRID_SIDE)
        self.assertEqual(step, 1)
        self.assertEqual(coarse_step, 2)
        with patch.object(jm, "proposal", return_value=np.ones(coarse_size, dtype=bool)) as propose:
            mask = jm.editing_proposal(volume, t0, pitch, shoot_z, origin, step, size, [], [],
                                       (0, 100), None, check=lambda: None,
                                       progress=lambda _: None, advance=lambda _: None)
            self.assertEqual(propose.call_args.args[4:7], (coarse_origin, coarse_step, coarse_size))
        zs = jm.axes(origin, step, size)[0]
        self.assertEqual(mask.shape, tuple(size))
        self.assertTrue(mask[zs == shoot_z].all())
        self.assertFalse(mask[zs > shoot_z].any())

    def test_legacy_grid_does_not_shift_nondivisible_saved_planes(self):
        record = dict(origin_zyx=[3, 8, 10], step=3, size_zyx=[150]*3)
        self.assertEqual(jm.editing_grid(record), ([3, 8, 10], 3, [150]*3))


class JunctionMaskViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_tissue_prediction_is_directly_savable_and_ignores_axis_overlay(self):
        size = (11,)*3
        view = JunctionMaskViews(np.zeros(size), (0, 100), [5]*3, 400, 6, [0]*3, 1, size, None,
                                 detectors=("root_axes", "junction_tissue"))
        self.addCleanup(view.close)
        tissue = np.zeros(size)
        tissue[4:8, 4:7, 4:7] = .8
        tissue[8, 0, 0] = .9
        tissue[3, 5, 5] = .49
        view.show_scores({"root_axes": np.full(size, .99), "junction_tissue": tissue})
        self.assertTrue(view.can_review_save)
        self.assertIsNone(view.score_choice.currentData())
        np.testing.assert_array_equal(jm.decode(view.annotation()), tissue >= .5)
        view.score_choice.setCurrentIndex(view.score_choice.findData("root_axes"))
        np.testing.assert_array_equal(view.axis_scores_on_slice(5), np.where(tissue[5] >= .5, 0, .99))
        view.show_mask.setChecked(False)
        np.testing.assert_array_equal(view.axis_scores_on_slice(5), np.where(tissue[5] >= .5, 0, .99))
        self.assertEqual(view.root_threshold.value(), 50)
        view.root_threshold.setValue(95)
        np.testing.assert_array_equal(jm.decode(view.annotation()), tissue >= .5)

    def test_axis_overlay_clips_against_saved_mask_and_follows_edits(self):
        size = (11,)*3
        mask = np.zeros(size, dtype=bool)
        mask[5, 3:8, 3:8] = True
        saved = jm.annotation(mask, [0]*3, 1, [5]*3, 400, None, {5})
        view = JunctionMaskViews(np.zeros(size), (0, 100), [5]*3, 400, None, [0]*3, 1, size, saved,
                                 detectors=("root_axes",))
        self.addCleanup(view.close)
        view.show_scores({"root_axes": np.ones(size)})
        np.testing.assert_array_equal(view.axis_scores_on_slice(5), ~mask[5])
        view.empty_slice()
        self.assertTrue(view.axis_scores_on_slice(5).all())

    def test_run_preserves_existing_mask_or_empty_manual_anchor(self):
        size = (11,)*3
        view = JunctionMaskViews(np.zeros(size), (0, 100), [5]*3, 400, None, [0]*3, 1, size, None,
                                 detectors=("junction_tissue",))
        self.addCleanup(view.close)
        view.empty_slice()
        view.show_scores({"junction_tissue": np.ones(size)})
        self.assertEqual(view.anchors, {5})
        self.assertFalse(view.can_review_save)
        with patch("rice_root_atlas_assistant.junction_mask_views.QMessageBox.question",
                   return_value=QMessageBox.Yes):
            view.use_tissue.click()
        self.assertTrue(view.can_review_save)
        self.assertFalse(view.mask[5].any())
        self.assertTrue(view.mask[4].all())

    def test_pending_contours_survive_reopening_and_apply_atomically(self):
        shape = (16, 20, 24)

        def editor():
            return JunctionMaskViews(np.zeros(shape), (0, 100), [5, 10, 12], 500, None,
                                     [0, 0, 0], 1, shape, None)

        valid = [(5, 6), (5, 18), (15, 18), (15, 6)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "junction-mask-draft.npz"
            original = editor()
            self.addCleanup(original.close)
            self.assertFalse(original.enable_recovery(path))
            original.drafts = {5: valid, 8: valid[:2]}
            original.mask[3, 10, 12] = True
            original.anchors.add(3)
            original.edited()
            original.checkpoint()

            view = editor()
            self.addCleanup(view.close)
            self.assertTrue(view.enable_recovery(path))
            self.assertEqual(view.anchors, {3})
            self.assertTrue(view.mask[3, 10, 12])
            self.assertTrue(view.can_review_save)
            self.assertFalse(view.can_save)
            with self.assertRaisesRegex(ValueError, "Z=8"):
                view.apply_pending_contours()
            self.assertEqual(view.index, 8)
            self.assertFalse(view.mask[5].any())
            self.assertEqual(set(view.drafts), {5, 8})
            view.drafts[8] = valid
            view.apply_pending_contours()
            self.assertEqual(view.annotation()["manual_slices"], [3, 5, 8])
            np.testing.assert_array_equal(view.mask[6], view.mask[5])
            np.testing.assert_array_equal(view.mask[7], view.mask[8])
            self.assertFalse(view.mask[:3].any())
            self.assertFalse(view.mask[9:].any())
            view.clear_recovery()
            view.checkpoint()
            self.assertFalse(path.exists())

    def test_reopening_legacy_mask_preserves_native_anchors_and_samples(self):
        lowres = np.zeros((8, 10, 12), dtype=bool)
        lowres[3, 2:8, 3:9] = True
        t0, origin = [10, 12, 14], [2, 4, 6]
        original = jm.annotation(lowres, origin, 2, t0, 100, None, {3, 4})
        origin, step, size = jm.editing_grid(original)
        view = JunctionMaskViews(np.zeros((40,)*3), (0, 100), t0, 100, None,
                                 origin, step, size, original)
        self.addCleanup(view.close)
        self.assertEqual(step, 1)
        self.assertEqual(view.anchors, {6, 8})
        self.assertEqual(view.zs[[6, 8]].tolist(), [8, 10])
        self.assertFalse(view.mask[8].any())
        np.testing.assert_array_equal(view.mask[::2, ::2, ::2], lowres)
        self.assertEqual(original["step"], 2)
        self.assertEqual(view.annotation()["step"], 1)

    def test_joint_overlay_does_not_replace_manual_mask_or_binary_scores(self):
        shape = (12, 16, 16)
        view = JunctionMaskViews(np.zeros(shape), (0, 1), [5, 8, 8], 400, None,
                                 [0, 0, 0], 1, shape, None, detectors=("root_axes", "joint_tissue"))
        self.addCleanup(view.close)
        view.mask[5, 4, 4] = True
        view.anchors.add(5)
        previous = view.mask.copy()
        view.show_scores({"root_axes": np.zeros(shape)})
        view.show_scores({"joint_tissue": np.ones(shape, dtype=np.int8)})
        self.assertEqual(view.score_choice.currentData(), "joint_tissue")
        self.assertIn("root_axes", view.scores)
        self.assertEqual(view.anchors, {5})
        np.testing.assert_array_equal(view.mask, previous)

    def test_primary_joint_action_and_collapsed_comparisons(self):
        size = (12, 16, 16)
        for trained in (True, False):
            kinds = ("root_axes", "joint_tissue") + (("joint_segformer3d",) if trained else ())
            view = JunctionMaskViews(np.zeros(size), (0, 1), [5, 8, 8], 400, None,
                                     [0, 0, 0], 1, size, None, detectors=kinds)
            self.addCleanup(view.close)
            view.show()
            self.assertTrue(view.run_joint_net.isVisible())
            self.assertEqual(view.run_joint_net.isEnabled(), trained)
            self.assertFalse(view.run_detectors.isVisible())
            self.assertFalse(view.run_joint.isVisible())
            view.other_models.click()
            self.assertTrue(view.run_detectors.isVisible())
            self.assertTrue(view.run_joint.isVisible())
            view.close()

    def test_draw_replace_and_keep_draft_when_browsing(self):
        shape = (16, 20, 24)
        view = JunctionMaskViews(np.zeros(shape), (0, 100), [5, 10, 12], 500, None,
                                 [0, 0, 0], 1, shape, None)
        self.addCleanup(view.close)
        view.resize(850, 600)
        view.show()
        self.app.processEvents()
        rect = view.image_rect

        def click(y, x):
            pos = QPoint(rect.x()+int((x+.5)*rect.width()/24), rect.y()+int((y+.5)*rect.height()/20))
            QTest.mouseClick(view.image, Qt.LeftButton, pos=pos)

        for p in [(5, 6), (5, 18), (15, 18), (15, 6)]:
            click(*p)
        self.assertFalse(view.can_save)
        view.slider.setValue(6)
        self.assertFalse(view.apply_outline.isEnabled())
        view.slider.setValue(5)
        view.apply_outline.click()
        self.assertTrue(view.can_save)
        self.assertTrue(view.mask[5, 10, 12])
        self.assertFalse(view.mask[6].any())
        view.slider.setValue(8)
        view.drafts[8] = [(5, 6), (5, 18), (15, 18), (15, 6)]
        view.refresh()
        view.apply_outline.click()
        self.assertTrue(view.mask[6, 10, 12])
        self.assertTrue(view.mask[7, 10, 12])
        self.assertFalse(view.mask[9:].any())
        view.empty.click()
        self.assertFalse(view.mask[8].any())
        view.slider.setValue(5)
        view.empty.click()
        self.assertFalse(view.can_save)
