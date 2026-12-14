from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant import junction_detectors as jd, junction_mask as jm


class JunctionDetectorTests(unittest.TestCase):
    def test_joint_training_accepts_brush_only_and_never_uses_the_predicted_map(self):
        import tifffile
        from rice_root_atlas_assistant import shoot_brush
        from rice_root_atlas_assistant.population import create_population, add_plant, read_population
        from rice_root_atlas_assistant.project import read_project, write_project

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            create_population(folder)
            volume = np.indices((33,)*3).sum(axis=0).astype("uint8")
            tifffile.imwrite(folder/"source.tif", volume)
            add_plant(folder, folder/"source.tif", "plant", {})
            project = folder/read_population(folder)["plants"][0]["project"]
            marks = [dict(center=[16, 16, i], radius=1, axis=0, label=k)
                     for i, k in zip((4, 12, 20, 28), (1, 2, 3, 4))]
            state = dict(read_project(project), talles=[[16]*3], junction_slot=1,
                         spline_settings_um=[25, 1000, 50], joint_region_map={"file": "not-training-data.npz"})
            state[shoot_brush.JOINT_FIELD] = marks
            state[shoot_brush.FIELD] = [dict(marks[1], label=2), dict(marks[2], label=2),
                                        dict(marks[1], center=[16, 16, 8], label=1)]
            state[shoot_brush.SEGMENTATION] = [dict(marks[1], center=[16, 16, 24], label=5),
                                               dict(marks[0], center=[16, 16, 16], label=0)]
            write_project(project, state)
            with patch.object(jd, "catalogue", return_value={"key": {"folder": str(folder)}}):
                scans = list(jd.specimens(folder, ["key"], "joint_tissue", lambda _: None, lambda: None,
                                          pitch_um=100, offsets=np.arange(-4, 5)*100, include_brush=True))
            (_, _, y, known), = scans
            np.testing.assert_array_equal(y[4, 4, 1:8], [1, 2, 4, -1, 3, 4, 0])
            self.assertEqual(known.sum(), 6)
            self.assertEqual(y[4, 4, 4], -1)

    def test_axis_targets_exclude_the_estimated_tiller_connection(self):
        axes = tuple(np.arange(16) for _ in range(3))
        root = {"path": [[9, 6, 6], [12, 6, 6]], "review": {"path": True},
                "tiller_guess": {"kind": "estimated", "last_tracked": 1,
                                 "path": [[9, 6, 6], [7, 6, 6], [1, 6, 6]]}}
        image = np.ones((16,)*3, dtype=np.float32)
        target, known = jd.root_labels({"racines": [root]}, axes, 1, image)
        self.assertTrue(target[10, 6, 6])
        self.assertFalse(target[3, 6, 6] or known[3, 6, 6])

    def test_cube_uses_physical_coordinates_and_checked_centerline(self):
        axes = jd.crop_axes((250, 260, 270), 100)
        self.assertEqual(len(axes[0]), 101)
        self.assertEqual((axes[0][0], axes[0][-1]), (50, 450))
        image = np.zeros((jd.SIZE,)*3, dtype=np.float32)
        image[48:53, 78:83, 48:53] = .9  # unannotated bright tissue
        state = {"racines": [
            {"path": [[20, 260, 270], [480, 260, 270]], "review": {"path": True}},
            {"path": [[100, 220, 270], [200, 220, 270]]},
        ]}
        target, known = jd.root_labels(state, axes, 4, image)
        self.assertTrue(target[:, 50, 50].all())
        self.assertFalse(target[:, 40].any())
        self.assertFalse(known[50, 80, 50])
        self.assertTrue(known[0, 0, 0] and not target[0, 0, 0])

    def test_junction_volume_adds_axis_negatives_but_keeps_annotated_axes(self):
        axes = tuple(np.arange(9) for _ in range(3))
        tissue_mask = np.zeros((9,)*3, dtype=bool)
        tissue_mask[[2, 6], 2:6, 2:6] = True
        record = jm.annotation(tissue_mask, [0]*3, 1, [4]*3, 400, None, {2, 6})
        tissue, _ = jd.tissue_labels(record, axes, 1)
        state = {"racines": [{"path": [[1, 3, 3], [7, 3, 3]], "review": {"path": True}}]}
        bright = np.ones_like(tissue, dtype=np.float32)
        target, known = jd.root_labels(state, axes, 1, bright, junction_tissue=tissue)
        self.assertTrue(target[4, 3, 3] and known[4, 3, 3])
        self.assertTrue(known[4, 5, 5] and not target[4, 5, 5])
        self.assertFalse(known[0, 5, 5] or known[4, 7, 7])

    def test_interpolated_volume_supervises_tissue_including_explicit_empty(self):
        mask = np.ones((11, 11, 11), dtype=bool)
        mask[6] = False
        mask[4, :, :4] = False
        record = jm.annotation(mask, [45]*3, 1, [50]*3, 400, None, {4, 6})
        labels, known = jd.tissue_labels(record, jd.crop_axes([50]*3, 400), 1)
        self.assertTrue(known[50, 50, 50] and labels[50, 50, 50])
        self.assertTrue(known[49, 45, 45] and not labels[49, 45, 45])
        self.assertTrue(known[49, 50, 50] and labels[49, 50, 50])
        self.assertTrue(known[51, 50, 50] and not labels[51, 50, 50])
        self.assertFalse(known[49, 44, 44])
        self.assertFalse(known[48].any() or known[52].any())
        self.assertFalse(labels[48].any() or labels[52].any())

    def test_legacy_mask_interpolates_anchors_before_resampling(self):
        record = dict(size_zyx=[11, 5, 5], origin_zyx=[10]*3, step=1,
                      manual_slices=[0, 10], runs=[[z, 2, 1, 4] for z in (0, 10)])
        axes = (np.array([8., 10., 12., 14., 16., 18., 20., 22.]), np.arange(10, 15), np.arange(10, 15))
        target, known = jd.tissue_labels(record, axes, 2)
        self.assertEqual(target.shape, (8, 5, 5))
        self.assertEqual(int(target.sum()), 6*3)
        self.assertTrue(known[1:-1].all())
        self.assertFalse(known[[0, -1]].any())

    def test_root_axis_tube_intersects_cells_at_150_um_not_one_full_cell(self):
        axes = jd.crop_axes([200]*3, 100)
        image = np.zeros((jd.SIZE,)*3, dtype=np.float32)

        def cross_section(y):
            root = {"path": [[195, y, 200], [205, y, 200]], "review": {"path": True}}
            target, _ = jd.root_labels({"racines": [root]}, axes, 4, image)
            return set(map(tuple, np.argwhere(target[50])))

        self.assertEqual(cross_section(200), {(50, 50)})
        self.assertEqual(cross_section(200.5), {(50, 50), (51, 50)})
        self.assertEqual(cross_section(200.49), {(50, 50)})

    def test_axis_rasterization_covers_continuous_segments_not_just_vertices(self):
        cells = jd.axis_cells(np.array([[0, 1.4, 1], [5, 1.4, 1]]), (6, 5, 5))
        self.assertEqual(set(map(tuple, cells.T)), {(z, y, 1) for z in range(6) for y in (1, 2)})
        # A diagonal near a box corner can be outside the Euclidean tube.
        cells = jd.axis_cells(np.array([[0, 1.23, 1.23], [5, 1.23, 1.23]]), (6, 5, 5))
        self.assertNotIn((2, 2, 2), set(map(tuple, cells.T)))

    def test_t0_crop_resamples_and_normalizes(self):
        v = np.zeros((55,)*3, dtype=np.uint16)
        v[10:46, 22:34, 22:34] = 100
        t0 = (27,)*3
        image, valid = jd.image_crop(v, jd.crop_axes(t0, 400), 1, (), None, lambda: None)
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(int(valid.sum()), v.size)
        self.assertEqual(image[50, 50, 50], 1)
        self.assertFalse(valid[0].any())
    def test_root_axis_tube_covers_cells_two_indices_away_on_fine_grid(self):
        pitch = 156.25
        path = np.array([[0, 1.49, 1], [1, 2.49, 1]])
        cells = set(map(tuple, jd.axis_cells(path, (4, 5, 4), pitch_um=pitch).T))
        self.assertIn((1, 3, 1), cells)
        self.assertIn((0, 1, 1), cells)
        self.assertNotIn((1, 4, 1), cells)

    def test_two_plant_bootstrap_and_one_complete_holdout_from_ten(self):
        names = [("/pop", f"{i:02d}") for i in range(10)]
        x = np.zeros((2, 10), dtype=np.float32)
        x[:, 0] = 1
        x[:, 1] = [-1, 1]
        y = np.array([False, True])
        known = np.ones(2, dtype=bool)
        seen = []

        def fake_fit(negative, positive, check):
            seen.append((len(negative), len(positive)))
            return np.array([0., 1.] + [0.]*8)

        with TemporaryDirectory() as loc, patch.object(jd, "fit", side_effect=fake_fit), \
                patch.object(jd, "acquisition_rows", return_value=((x[:1], x[1:]),)*3), \
                patch.object(jd, "specimens") as specimens:
            for n in (1, 2, 10):
                groups = names[:n]
                if n == 10:
                    groups = [*groups, names[-1]]  # associated scan of the same plant
                specimens.return_value = [(group, x, y, known) for group in groups]
                logs = []
                opts = dict(kind="junction_tissue", cancelled=Event(), progress=logs.append)
                if n == 1:
                    with self.assertRaisesRegex(ValueError, "Need 2"):
                        jd.train_and_activate(Path(loc), [], **opts)
                    self.assertFalse(jd.checkpoint("junction_tissue", Path(loc)).exists())
                else:
                    jd.train_and_activate(Path(loc), [], **opts)
                    self.assertTrue(jd.checkpoint("junction_tissue", Path(loc)).exists())
                    self.assertIn(f"Held-out validation plants: {'pop/09' if n == 10 else 'none'}.", logs)
                    scope = "held-out plant" if n == 10 else "same plants as training"
                    self.assertTrue(any(f"Reserved azimuth +90° ({scope})" in line for line in logs))
            self.assertEqual(seen, [(2, 2), (9, 9)])

    def test_training_azimuths_tilts_and_physical_shifts(self):
        rng = np.random.default_rng(42)
        for _ in range(30):
            angles, tilts, shifts = zip(*jd.augmentation_parameters(rng))
            self.assertTrue(all(-180 <= angle < 75 or 105 <= angle <= 180 for angle in angles))
            self.assertEqual(np.count_nonzero(np.any(np.asarray(tilts) != 0, axis=1)), 2)
            self.assertLessEqual(np.abs(tilts).max(), 12)
            lengths = np.sort(np.linalg.norm(shifts, axis=1))
            self.assertTrue(((50 <= lengths[:-1]) & (lengths[:-1] <= 500)).all())
            self.assertTrue(500 < lengths[-1] <= 2000)

    def test_image_and_sparse_labels_move_together_but_only_image_changes_brightness(self):
        image = np.zeros((9,)*3, dtype=np.float32)
        image[4, 5, 4] = 2.
        target = image > 0
        known = np.zeros_like(target)
        known[4, 3:6, 3:6] = True
        bright, y, keep = jd.augment(image, target, known, 90, [0, 0],
                                      np.array([400, 0, 0]), 1.15)
        np.testing.assert_array_equal(y[1:], np.rot90(target, axes=(1, 2))[:-1])
        np.testing.assert_array_equal(keep[1:], np.rot90(known, axes=(1, 2))[:-1])
        self.assertFalse(keep[0].any())
        self.assertAlmostEqual(float(bright[y][0]), 2.3, places=6)
        self.assertEqual(np.count_nonzero(bright > 1e-6), 1)

    def test_training_augments_brightness_but_validation_keeps_native_intensities(self):
        image = np.ones((9,)*3, dtype=np.float32)
        target = np.zeros_like(image, dtype=bool)
        target[3:6, 3:6, 3:6] = True
        known = np.ones_like(target)
        with patch.object(jd, "features", side_effect=lambda image, *_: image[..., None]):
            training, native, rotated = jd.acquisition_rows(image, target, known, np.random.default_rng(42),
                                                             np.random.default_rng(43), "root_axes",
                                                             lambda: None, lambda _: None)
        self.assertTrue((native[1] == 1).all() and (rotated[1] == 1).all())
        self.assertTrue((training[1] < 1).any() and (training[1] > 1).any())

    def test_fit_learns_to_separate_labelled_examples(self):
        rng = np.random.default_rng(42)
        negative = np.c_[np.ones(100), rng.normal(-1, .2, 100)]
        positive = np.c_[np.ones(20), rng.normal(1, .2, 20)]
        beta = jd.fit(negative, positive, lambda: None)
        self.assertTrue((negative @ beta < 0).all())
        self.assertTrue((positive @ beta > 0).all())

    def test_learned_proposal_stays_near_t0_and_under_shoot(self):
        score = np.zeros((20,)*3)
        score[6:15, 8:12, 8:12] = .8
        score[3:17, 16:19, 16:19] = .9
        mask = jd.tissue_proposal(score, [10]*3, 400, 12, [0]*3, 1, score.shape)
        self.assertTrue(mask[10, 10, 10])
        self.assertFalse(mask[13:].any() or mask[:, 16:].any())
