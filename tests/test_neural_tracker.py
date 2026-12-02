import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from rice_root_atlas_assistant import neural_tracker as tracker


def root():
    path = [[z, 24, 24] for z in range(8, 56)]
    return dict(path=path, seed=path[0], center_corrections=[
        dict(index=11, before=[19, 26, 25], after=path[11])])


def tube():
    y, x = np.ogrid[:52, :52]
    return np.broadcast_to(np.exp(-((y-24)**2+(x-24)**2)/6).astype("f"), (80,52,52))


class GeometryTests(unittest.TestCase):
    def test_encoder_stride_is_explicit_and_default_is_unchanged(self):
        try:
            torch = tracker._torch()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        weights = {key: torch.ones(shape) if key.endswith("running_var") else torch.zeros(shape)
                   for key,shape in tracker._SHAPES.items()}
        blocks = torch.zeros((1,17,17,17))
        with torch.inference_mode():
            default = tracker._stage(weights,blocks)
            explicit = tracker._stage(weights,blocks,stride=4)
            dense = tracker._stage(weights,blocks,stride=1)
        self.assertEqual(tuple(default.shape), (1,32,5,5,5))
        self.assertEqual(tuple(dense.shape), (1,32,17,17,17))
        self.assertTrue(torch.equal(default,explicit))
        with self.assertRaises(ValueError):
            tracker._stage(weights,blocks,stride=2)

    def test_cpu_override_skips_cuda_probe(self):
        with patch.dict(os.environ,RICE_ATLAS_DEVICE="cpu"), patch.object(tracker,"_torch") as torch:
            self.assertEqual(tracker._backend.__wrapped__()[0],"cpu")
            torch.return_value.cuda.is_available.assert_not_called()

    def test_radial_start_and_density_independent_roll_on_curve(self):
        seed = np.array([12.,10.,20.])
        tiller = seed-[1.,2.,3.]
        _,radial = tracker._frame([seed],tiller)
        np.testing.assert_allclose(radial[0],[1,2,3]/np.sqrt(14))
        self.assertIsNone(tracker._frame([seed],seed))
        steps = np.array([[1.,2.,3.],[2.,3.,2.],[3.,2.,1.],[3.,1.,2.],[2.,1.,3.]])
        coarse = np.vstack([seed,seed+np.cumsum(steps*2,axis=0)])
        fine = np.vstack([np.linspace(a,b,12,endpoint=False) for a,b in zip(coarse,coarse[1:])]
                         +[coarse[-1:]])
        _,axes = tracker._frame(fine,tiller)
        np.testing.assert_allclose(axes,tracker._frame(coarse,tiller)[1],atol=1e-10)
        np.testing.assert_allclose(axes @ axes.T,np.eye(3),atol=1e-10)
        axes_by_step = [tracker._frame(fine[:i],tiller)[1] for i in range(1,len(fine)+1)]
        self.assertTrue(all(a[1] @ b[1]>.95 for a,b in zip(axes_by_step,axes_by_step[1:])))
        r = dict(path=fine.tolist(),seed=seed,tiller_zyx=tiller)
        history,_,_ = next(tracker._examples(r,4))
        np.testing.assert_array_equal(history,seed[None])

    def test_reversed_and_resampled_path_and_raw_correction_index(self):
        r = root()
        r["raw_path"] = r["path"][::2]
        r["center_corrections"][0] = dict(index=5, before=[18,27,24], after=[18,24,24])
        r["path"] = r["path"][::-1]
        examples = list(tracker._examples(r, 2))
        self.assertEqual(len(examples), 3)
        history, target, before = examples[-1]
        np.testing.assert_array_equal(target, [18,24,24])
        np.testing.assert_array_equal(before, [18,27,24])
        np.testing.assert_array_equal(history[-1], [13,24,24])

    def test_abstains_without_context_signal_or_forward_space(self):
        v = tube()
        for h in ([], [[1,1,1]], [[2,2,2]]*3, [[77,24,24],[78,24,24],[79,24,24]]):
            self.assertIsNone(tracker.predict({"architecture": tracker.ARCH,"encoder": {}}, v, h))
        self.assertIsNone(tracker.predict({"architecture": tracker.ARCH,"encoder": {}}, np.zeros_like(v), root()["path"]))

    def test_missing_checkpoint_has_actionable_status(self):
        with patch.dict(os.environ, RICE_SEGFORMER3D_WEIGHTS="missing-test-weights.pt"):
            ok, message = tracker.availability()
            self.assertFalse(ok)
            self.assertTrue("PyTorch" in message or tracker.OFFICIAL in message)


class PretrainedTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ready, why = tracker.availability()
        if not ready:
            raise unittest.SkipTest(why)
        cls.v = tube()
        cls.model = tracker.train(cls.v, [root()])

    def setUp(self):
        self.file = Path(f".test-centreline-{uuid4().hex}.pt")
        self.addCleanup(self.file.unlink, missing_ok=True)

    def test_official_weights_follow_unseen_transverse_tube_and_abstain_at_fork(self):
        self.assertGreater(self.model["weak"], 0)
        self.assertEqual(self.model["strong"], 1)
        # Unseen location and tangent; history is one voxel off-centre.
        v = self.v.transpose(1,0,2)
        h = [[24,35,25], [24,38,25], [24,41,25]]
        point = tracker.predict(self.model, v, h)
        self.assertIsNotNone(point)
        np.testing.assert_allclose(point, [24,46,24], atol=1.)
        y, x = np.ogrid[:52,:52]
        fork = sum(np.exp(-((y-24)**2+(x-c)**2)/4) for c in (20,28))
        split = self.v.copy()
        split[46:] = fork
        self.assertIsNone(tracker.predict(self.model, split, [[34,24,24],[38,24,24],[42,24,24]]))

    def test_portable_cpu_roundtrip_and_warm_start_without_source(self):
        tracker.save(self.model, self.file)
        with patch.dict(os.environ, RICE_SEGFORMER3D_WEIGHTS="absent.pt"):
            loaded = tracker.load(self.file)
            h = root()["path"][-3:]
            np.testing.assert_array_equal(tracker.predict(loaded,self.v,h),
                                          tracker.predict(self.model,self.v,h))
            old = loaded["head"].clone()
            r = root()
            r["center_corrections"] = []
            updated = tracker.train(self.v, [r], previous=loaded)
            self.assertTrue(loaded["head"].equal(old))
            self.assertFalse(updated["head"].equal(old))
            self.assertEqual(updated["head"].device.type, "cpu")

    def test_rejects_invalid_head_and_forged_stage(self):
        torch = tracker._torch()
        for bad in (dict(self.model, head=torch.zeros(3)),
                    dict(self.model, head=self.model["head"]*float("nan")),
                    dict(self.model, encoder={**self.model["encoder"], "norm1.bias": torch.zeros(32)})):
            torch.save(bad, self.file)
            with self.assertRaises(ValueError):
                tracker.load(self.file)

    def test_old_orientation_reuses_only_verified_encoder(self):
        old = dict(self.model,architecture=tracker.OLD_ARCH,head=self.model["head"][:67]+10)
        tracker._torch().save(old,self.file)
        with self.assertRaisesRegex(ValueError,"Legacy centerline frame"):
            tracker.load(self.file)
        model = tracker.train(self.v,[root()],previous=tracker.load(self.file,allow_legacy=True))
        np.testing.assert_allclose(model["head"],self.model["head"],atol=1e-6)

    def test_cuda_failure_retries_same_patch_on_cpu(self):
        h = root()["path"][-3:]
        with patch.object(tracker,"_backend",return_value=("cpu","CPU")):
            expected = tracker.predict(self.model,self.v,h)
        with patch.object(tracker,"_backend",return_value=("cuda","CUDA")), \
                patch.object(tracker,"_cuda_encoder",side_effect=RuntimeError("test CUDA")), \
                patch.object(tracker,"_cuda_failure",None), self.assertLogs("rice_root_atlas_assistant"):
            np.testing.assert_array_equal(tracker.predict(self.model,self.v,h),expected)
            self.assertIn("repli CUDA",tracker.device_status())
