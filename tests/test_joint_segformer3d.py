import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant import joint_segformer3d as joint


class JointSegFormerTests(unittest.TestCase):
    def test_epoch_balances_and_interleaves_augmented_scans(self):
        scans = ["T377", "Specimen_01"]
        order = list(joint.epoch_scans(scans, np.random.default_rng(42)))
        self.assertEqual(len(order), 2*joint.VIEWS_PER_SCAN)
        for i in range(0, len(order), 2):
            self.assertCountEqual(order[i:i+2], scans)

    def test_reserved_rotation_and_training_alignment(self):
        labels = np.zeros((8,)*3, dtype=np.int8)
        labels[1:3, 5:7, :2] = 3
        image = labels.astype(np.float32)
        scan = image, labels, None
        rng = np.random.default_rng(42)
        x, y = joint.sample(scan, rng, validation=True)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(y[1, 7, 5], 3)
        self.assertEqual(np.count_nonzero(y), 8)
        with patch.object(joint, "augmentation", return_value=(np.diag([1., 1., -1.]), np.zeros(3), 1.2)):
            x, y = joint.sample(scan, rng)
        np.testing.assert_array_equal(y, labels[:, :, ::-1])
        np.testing.assert_array_equal(x > 0, y > 0)
        for _ in range(100):
            self.assertGreater(abs(abs(joint.draw_angle(rng))-90), joint.jd.VALIDATION_AZIMUTH_MARGIN_DEG)

    def test_augmented_gain_scale_and_translation_bounds(self):
        rng = np.random.default_rng(42)
        params = [joint.augmentation(rng) for _ in range(2000)]
        vertical = np.array([inv[0]/np.linalg.norm(inv[0]) for inv, _, _ in params])
        tilts = np.rad2deg(np.arccos(np.clip(vertical[:, 0], -1, 1)))
        self.assertLessEqual(tilts.max(), 4.)
        self.assertAlmostEqual((tilts > 1e-5).mean(), .25, delta=.04)
        self.assertTrue(np.all(np.isclose(vertical[:, 1]*vertical[:, 2], 0)))
        gains = np.array([g for _, _, g in params])
        scales = np.array([abs(np.linalg.det(inv))**(-1/3) for inv, _, _ in params])
        shifts = np.array([s for _, s, _ in params])
        self.assertTrue(np.all((gains >= .70) & (gains <= 1.30)))
        self.assertAlmostEqual(gains.mean(), 1, delta=.01)
        self.assertAlmostEqual(gains.std(), .10, delta=.01)
        self.assertTrue(np.all((scales >= .90) & (scales <= 1.10)))
        self.assertAlmostEqual(scales.mean(), 1, delta=.005)
        self.assertAlmostEqual(np.isclose(scales, 1).mean(), .5, delta=.05)
        distances = np.linalg.norm(shifts, axis=1)*joint.PITCH_UM
        self.assertLessEqual(distances.max(), 500)
        self.assertAlmostEqual((distances == 0).mean(), .5, delta=.05)

    def test_bounded_loss_balances_reviewed_classes_only(self):
        t = joint.net._torch()
        y = np.array([-1]*8+[0]*16+[1]*4+[3], dtype=np.int8)
        with patch.object(joint, "SUPERVISED_PER_CLASS", 3):
            ids = joint.supervised_indices(y, np.random.default_rng(42))
        np.testing.assert_array_equal(np.bincount(y[ids], minlength=4), [3, 3, 0, 1])
        scores = t.randn(4, len(y), requires_grad=True)
        value = joint.loss(t, scores, y, ids)
        ref = -scores.log_softmax(0)
        expected = sum(ref[k, ids[y[ids] == k]].mean() for k in (0, 1, 3))/3
        t.testing.assert_close(value, expected)
        value.backward()
        np.testing.assert_array_equal(scores.grad.abs().sum(0).numpy() > 0, np.isin(np.arange(len(y)), ids))
        self.assertFalse(len(joint.supervised_indices(y[:8], np.random.default_rng(42))))

    def test_dense_uses_one_whole_block(self):
        t = joint.net._torch()
        image = np.zeros((joint.SIZE,)*3, dtype=np.float32)
        # Broadcast inexpensive scores; the important contract is one call, not stitching.
        def score(x):
            self.assertEqual(tuple(x.shape), (1, 372, 372, 372))
            return t.arange(4, dtype=t.int8)[:, None, None, None].expand(4, *image.shape)

        model, check = Mock(side_effect=score), Mock()
        labels = joint.dense(t, model, image, "cpu", check)
        model.assert_called_once()
        self.assertEqual(labels.shape, image.shape)
        self.assertEqual(labels.dtype, np.int8)
        self.assertTrue((labels == 3).all())

    def test_distinct_path_and_no_legacy_loader(self):
        old = Path("library/junction-detectors/joint-segformer3d.pt")
        self.assertNotEqual(joint.checkpoint(Path("library")), old)
        t = joint.net._torch()
        with patch.object(joint.net, "_backend", return_value=("cpu", "CPU")), \
                patch.object(joint, "checkpoint", return_value=old), \
                patch.object(t, "load", return_value=dict(architecture="joint-brats-4stage-t0-v1",
                             classes=joint.CLASSES, encoder_sha256=joint.net.SHA256)):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                joint.predict(None, None, None, None, None, None, None, None, check=Mock(), progress=Mock())

    def test_activation_replaces_only_after_save_and_final_check(self):
        t, staged, path = Mock(), Mock(), Path("candidate-destination")
        with self.assertRaisesRegex(ValueError, "cancelled"):
            joint.activate(t, {}, staged, path, Mock(side_effect=[None, ValueError("cancelled")]))
        t.save.assert_called_once_with({}, staged)
        staged.replace.assert_not_called()
        t.save.side_effect = OSError("full")
        with self.assertRaises(OSError):
            joint.activate(t, {}, staged, path, Mock())
        staged.replace.assert_not_called()
        t.save.side_effect = None
        joint.activate(t, {}, staged, path, Mock())
        staged.replace.assert_called_once_with(path)

    @unittest.skipUnless(os.environ.get("RICE_TEST_WHOLE372_CUDA") == "1",
                         "opt-in full-size GPU check; requires cached official encoder")
    def test_whole372_cuda_forward_backward(self):
        t = joint.net._torch()
        self.assertTrue(t.cuda.is_available())
        raw = t.load(joint.net._verified_source(), map_location="cpu", weights_only=True)
        prefix = "segformer_encoder."
        weights = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix) and v.is_floating_point()}
        t.cuda.reset_peak_memory_stats()
        model = joint.model_for(t, weights).cuda()
        model.unfreeze_tail()
        opt = t.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        self.assertEqual(joint.SIZE, 372)
        self.assertAlmostEqual(joint.SIZE*joint.PITCH_UM, 40_000)
        image = t.rand(1, 372, 372, 372, device="cuda")
        y = np.full((372,)*3, -1, dtype=np.int8)
        y[:128] = np.arange(128, dtype=np.int8)[:, None, None] % 4
        ids = joint.supervised_indices(y, np.random.default_rng(42))
        scores = model(image)
        self.assertEqual(tuple(scores.shape), (4, 372, 372, 372))
        value = joint.loss(t, scores, y, ids)
        self.assertTrue(value.isfinite())
        value.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        for param in (model.refine.weight, model.decode[0].weight, model.encoder[model.names.index("norm4.weight")]):
            self.assertGreater(param.grad.abs().max().item(), 0)
        opt.step()
        t.cuda.synchronize()
        peak = t.cuda.max_memory_reserved()
        print(f"{t.cuda.get_device_name()}: allocated {t.cuda.max_memory_allocated()/2**20:.0f} MiB, "
              f"reserved {peak/2**20:.0f} MiB; {len(ids)} supervised voxels, loss {value.item():.4f}")
        self.assertLess(peak, 8*2**30)
