import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant import joint_tissue as joint


class JointTissueTests(unittest.TestCase):
    def test_brush_wins_over_history_and_ignores_unpainted_and_invalid_voxels(self):
        axes = [np.arange(12)]*3
        valid = np.ones((12,)*3, bool)
        valid[4, 4, 5] = False
        state = dict(talles=[[6]*3], junction_slot=1, spline_settings_um=[100],
                     racines=[dict(review=dict(path=True), path=[[2, 2, 2], [2, 2, 5]])])
        stamps = [dict(center=[2, 2, 2], radius=1, label=4, axis=0),
                  dict(center=[4, 4, 4], radius=1, label=2, axis=-1),
                  dict(center=[7, 7, 7], radius=1, label=3, axis=-1),
                  dict(center=[9, 9, 9], radius=1, label=1, axis=-1),
                  dict(center=[9, 9, 9], radius=1, label=0, axis=-1)]
        with patch.object(joint.jd, "axis_cells", return_value=np.array([[2, 2], [2, 2], [2, 5]])):
            labels = joint.joint_labels(state, None, axes, 1, 100, valid, valid, stamps=stamps)
        self.assertEqual(labels[2, 2, 2], 0)
        self.assertEqual(labels[2, 2, 5], 1)
        self.assertEqual(labels[4, 4, 4], 2)
        self.assertEqual(labels[7, 7, 7], 3)
        self.assertEqual(labels[4, 4, 5], -1)
        self.assertEqual(labels[9, 9, 9], -1)
        self.assertEqual(labels[0, 0, 0], -1)

    def test_root_validation_excludes_unknown_and_distinguishes_false_positives(self):
        from rice_root_atlas_assistant.joint_segformer3d import matrix, metric_text, validation_metrics
        cm = matrix(np.array([1, 1, 1, 2, 2, 0, -1]), np.array([1, 1, 2, 1, 2, 1, 1]))
        metrics = validation_metrics(cm)
        self.assertAlmostEqual(metrics["root_precision"], 2/4)
        self.assertAlmostEqual(metrics["root_recall"], 2/3)
        self.assertAlmostEqual(metrics["root_dice"], 4/7)
        self.assertAlmostEqual(metrics["junction_as_root"], .5)
        self.assertAlmostEqual(metrics["junction_precision"], 1/2)
        self.assertAlmostEqual(metrics["junction_recall"], 1/2)
        self.assertEqual(metrics["background_dice"], 0)
        summary = metric_text(metrics)
        self.assertEqual(len(summary.splitlines()), 1)
        self.assertIn("root 57.1%/50.0%/66.7%", summary)
        self.assertIn("junction 50.0%/50.0%/50.0%", summary)
        self.assertIn("grain n/a/n/a/n/a", summary)
        self.assertIn("background 0.0%/n/a/0.0%", summary)
        self.assertIn("grain 100.0%/100.0%/100.0%", metric_text(validation_metrics(np.eye(4, dtype=int))))

    def test_conflicts_unknown_and_invalid_voxels_are_not_classes(self):
        labels = joint.exclusive(np.array([1]*6+[0], bool), np.array([
            [1, 0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0]], bool))
        np.testing.assert_array_equal(labels, [0, 1, 2, 3, -1, -1, -1])

    def test_reviewed_path_not_connector_and_no_stale_grain(self):
        axes = [np.arange(12)]*3
        valid = np.ones((12,)*3, bool)
        record = {"t0_zyx": [6]*3, "voxel_um": 400}
        roots = [{"review": {"path": True}, "path": [[1, 3, 3], [3, 3, 3]],
                  "tiller_guess": {"path": [[3, 3, 3], [10, 3, 3]]}}]
        state = dict(racines=roots, grain_surface=dict(status="confirmed", t0_zyx=[7]*3))
        with patch.object(joint.jd, "tissue_labels", return_value=(~valid, valid)):
            labels = joint.joint_labels(state, record, axes, 1, 400, valid, ~valid)
        self.assertEqual(labels[2, 3, 3], 1)
        self.assertEqual(labels[8, 3, 3], -1)

    def test_joint_argmax_has_four_exclusive_classes(self):
        rows = [np.repeat(np.eye(4)[i:i+1], 10, axis=0) for i in range(4)]
        beta = joint.fit([rows], lambda: None)
        np.testing.assert_array_equal((np.eye(4) @ beta).argmax(axis=1), np.arange(4))

    def test_complement_negatives_have_physical_guard_and_preserve_tissues(self):
        axes = [np.arange(12)]*3
        valid = np.ones((12,)*3, bool)
        reviewed = valid.copy()
        reviewed[0] = False
        tissue, grain = ~valid, ~valid
        tissue[4, 4, 5] = grain[4, 5, 4] = True
        root = np.array([[4], [4], [4]])
        record = {"t0_zyx": [6]*3, "voxel_um": 100}
        state = dict(racines=[{"review": {"path": True}, "path": [[4]*3, [5]*3]}],
                     grain_surface=dict(record, status="confirmed", vertices_zyx=[[0]*3], faces=[]))
        dark = ~valid
        dark[5, 5, 5] = True
        with patch.object(joint.jd, "tissue_labels", return_value=(tissue, reviewed)), \
                patch.object(joint.jd, "axis_cells", return_value=root), \
                patch.object(joint, "mesh_mask", return_value=grain):
            y = joint.joint_labels(state, record, axes, 1, 100, valid, dark)
        self.assertEqual(y[4, 4, 4], 1)
        self.assertEqual(y[5, 5, 5], -1)  # 173 µm, even if dark
        self.assertEqual(y[6, 4, 4], 0)  # exactly 200 µm
        self.assertEqual(y[4, 4, 5], 2)
        self.assertEqual(y[4, 5, 4], 3)
        self.assertEqual(y[0, 0, 0], -1)
