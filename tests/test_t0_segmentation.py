import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant import junction_detectors as jd, t0_segmentation as t0


class T0SegmentationTests(unittest.TestCase):
    def test_junction_has_more_augmentations_without_using_validation_azimuth(self):
        rng = np.random.default_rng(42)
        for kind, expected in (("junction_tissue", (24, 6, 3)), ("root_axes", (8, 2, 1))):
            with self.subTest(kind=kind):
                variants = list(jd.augmentation_parameters(rng, count=t0.AUGMENTED_PASSES[kind]))
                angles, tilts, shifts = map(np.asarray, zip(*variants))
                lengths = np.linalg.norm(shifts, axis=1)
                self.assertEqual((len(variants), int(np.any(tilts != 0, axis=1).sum()),
                                  int((lengths > 500).sum())), expected)
                self.assertTrue(((angles < 75) | (angles >= 105)).all())
                self.assertTrue(((50 <= lengths) & (lengths <= 2000)).all())

    def test_cube_geometry_and_complete_overlap(self):
        axes = jd.crop_axes((500, 300, 400), 10, t0.OFFSETS)
        self.assertEqual(len(axes[0]), 256)
        self.assertEqual((axes[0][0]+axes[0][-1])/2, 500)
        self.assertEqual(len(axes[0])*(axes[0][1]-axes[0][0])*10, 40_000)
        self.assertEqual(len(list(t0.tiles((256,)*3))), 125)
        volume = np.arange(13**3, dtype=np.float32).reshape((13,)*3)/1000
        out = t0.blend(volume, lambda tile, _: tile, lambda: None, tile=6, stride=4)
        np.testing.assert_allclose(out, volume, atol=1e-6)

    def test_wizard_dispatches_to_new_model(self):
        expected = np.ones((3,)*3)
        with patch.object(t0, "predict", return_value=expected) as predict:
            result = jd.predict(None, [1]*3, 10, [], None, [0]*3, 1, [3]*3, jd.KINDS,
                                check=lambda: None, progress=lambda _: None, advance=lambda _: None)
        self.assertEqual(list(result), list(jd.KINDS))
        self.assertEqual([call.kwargs["kind"] for call in predict.call_args_list], list(jd.KINDS))

    def test_root_tile_balance_respects_unknown_voxels(self):
        origins = [(i, 0, 0) for i in range(8)]
        blocks = [(origin, (slice(i, i+1), slice(None), slice(None))) for i, origin in enumerate(origins)]
        target = np.zeros((8, 2, 2), dtype=bool)
        known = np.ones_like(target)
        target[1, 0, 0] = True
        known[-1] = False
        target[-1] = True
        with patch.object(t0, "tiles", return_value=blocks):
            root = t0.supervised_tiles(target, known, "root_axes", np.random.default_rng(42))
            tissue = t0.supervised_tiles(target, known, "junction_tissue", np.random.default_rng(42))
        self.assertEqual(len(root), 2)
        self.assertEqual(root[0][0], origins[1])
        self.assertEqual(len(tissue), 7)
        self.assertNotIn(origins[-1], [origin for origin, _ in tissue])

    def test_real_pretrained_tile_backprop_only_updates_tail_and_head(self):
        try:
            torch = t0.net._torch()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not t0.net.source_path().is_file():
            self.skipTest("Pretrained SegFormer3D checkpoint not installed")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder, _ = t0.net.initial_ranker()
        encoder = {key: value.to(device) for key, value in encoder.items()}
        decoder = t0.head(torch).to(device)
        for key in t0.net._TAIL:
            encoder[key].requires_grad_(True)
        x = torch.rand((1, t0.TILE, t0.TILE, t0.TILE), dtype=torch.float64, device=device)
        target = x[0] > .7
        known = torch.zeros_like(target)
        known[::2] = True
        with torch.autocast(device, enabled=device == "cuda"):
            score = t0.logits(torch, encoder, decoder, x, (96, 96, 96))
        self.assertEqual(tuple(score.shape), (t0.TILE,)*3)
        self.assertEqual(score.dtype, torch.float32)
        loss = t0.masked_loss(torch, score, target, known)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(v.grad is not None for v in decoder.parameters()))
        self.assertTrue(all((v.grad is not None) == (k in t0.net._TAIL) for k, v in encoder.items()))
        alternate = target ^ ~known
        torch.testing.assert_close(loss, t0.masked_loss(torch, score, alternate, known))

        decoder = t0.head(torch, kind="root_axes").to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            score = t0.logits(torch, encoder, decoder, x, (96, 96, 96))
        self.assertEqual(tuple(score.shape), (t0.TILE,)*3)
        target = x[0] > .96
        loss = t0.masked_loss(torch, score, target, known)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(v.grad is not None for v in decoder.parameters()))
