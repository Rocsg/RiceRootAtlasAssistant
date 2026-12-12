import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from rice_root_atlas_assistant import tiller_surface as model


class TillerSurfaceTests(unittest.TestCase):
    def test_outward_rays_and_horizontal_fallback(self):
        half = np.array([4, 2, 2])
        origin = np.array([10, 10, 10])
        for z in (7, 10, 22):
            point = [z, 20, 24]
            grid, valid = model.radial_grid(point, origin, 200., half)
            center = grid[:,2,2]
            np.testing.assert_allclose(center[4], point)
            self.assertTrue(valid[:,2,2].all())
            self.assertTrue((np.diff(np.linalg.norm(center-origin,axis=1)) > 0).all())
            if z <= 10:
                np.testing.assert_allclose(center[:,0], z)
            else:
                self.assertTrue((np.diff(center[:,0]) > 0).all())
                np.testing.assert_allclose(np.cross(center-origin, np.array(point)-origin), 0, atol=1e-10)

    def test_leaf_score_increases_and_is_half_at_a_known_boundary(self):
        t = model.net._torch()
        logits = t.tensor([[-100., -100., 100., -100., -100.]])
        t.testing.assert_close(model.leaf_score(logits, 1), t.tensor([[0.,0.,.5,1.,1.]]))
        scores = model.leaf_score(t.randn(6,29), 1)
        self.assertTrue((scores.diff(dim=1) >= -1e-7).all())

    def test_surface_regularizer_preserves_slope_and_ignores_gaps(self):
        t = model.net._torch()
        def loss(depth, mask):
            scores = t.full((1,9,3,5), -100.)
            scores.scatter_(1,t.tensor(depth).view(1,1,1,5).expand(1,1,3,5),100.)
            return model.surface_bending(t,scores,mask).item()
        tissue = t.ones((1,9,3,5))
        self.assertAlmostEqual(loss([1,2,3,4,5],tissue),0.)
        self.assertGreater(loss([1,2,7,4,5],tissue),0.)
        tissue[...,2] = 0
        self.assertAlmostEqual(loss([1,2,7,4,5],tissue),0.)

    def test_radial_training_supervises_click_and_only_tissue_on_each_side(self):
        t = model.net._torch()
        logits = t.tensor([[-2.,-1.,2.,0.,0.]], requires_grad=True)
        target = t.tensor([2])
        air = t.zeros_like(logits)
        score = model.leaf_score(logits,1)
        base = t.nn.functional.cross_entropy(logits,target)+(score[0,2]-.5).square()
        t.testing.assert_close(model.radial_loss(t,logits,target,air),base)
        tissue = t.tensor([[0.,1.,1.,1.,0.]])
        expected = base + (score[0,1].square()+(1-score[0,3]).square())/2
        loss = model.radial_loss(t,logits,target,tissue)
        t.testing.assert_close(loss,expected)
        loss.backward()
        self.assertLess(logits.grad[0,2].item(),0)

    def test_transverse_augmentations_keep_clicked_voxel_and_radial_direction(self):
        shape = 2*(model.HALF+model.PAD)+1
        image = np.zeros((2,*shape),np.float32)
        image[1] = np.arange(shape[0])[:,None,None]
        image[(0, *tuple(model.HALF+model.PAD))] = 1
        rng = np.random.default_rng(42)
        for _ in range(40):
            crop, point = model.draw(image,rng,True)
            self.assertGreater(crop[(0,*point)],0)
            np.testing.assert_array_equal(np.diff(crop[1],axis=0),1)

    def test_cube_views_keep_sparse_queries_aligned(self):
        t = model.net._torch()
        n = 8
        cube = np.arange(n**3, dtype=np.float32).reshape((n,)*3)
        p = (1, 4, 6)
        rays = np.zeros((6,1,1,1), dtype=np.float32)
        rays[:,0,0,0] = [cube[p], 1, 1, *(2*(np.array(p)+.5)/n-1)]
        for turns in range(4):
            for mirror in (False, True):
                view = model.cube_view(t, cube, "cpu", turns, mirror, 1.2)
                query, _ = model.ray_batch(t, [(rays, p)], "cpu", turns, mirror, 1.2)
                actual = t.nn.functional.grid_sample(view[:,None], query[:,[5,4,3]].movedim(1,-1),
                                                     align_corners=False)
                t.testing.assert_close(actual[:,0], query[:,0])

    def test_cube_matches_joint_ct_and_rejects_unsupported_clicks(self):
        joint = model.joint
        volume = np.indices((19,25,29))[1].astype(np.float32)
        t0, pitch = np.array([4,12,14]), 200.
        with patch.multiple(joint, SIZE=16, OFFSETS=(np.arange(16)-7.5)*pitch, PITCH_UM=pitch):
            cube = model.sample_cube(volume, t0, pitch, [], [10., 1.], lambda: None)
            image, valid = model.jd.image_crop(volume, model.jd.crop_axes(t0, pitch, joint.OFFSETS),
                                               1., [], [10., 1.], lambda: None)
            np.testing.assert_array_equal(cube[0], image)
            np.testing.assert_array_equal(cube[1], valid)
            half = np.ones(3, dtype=int)
            for point, expected in (([5,15,14], True), ([5,10,14], False)):
                rays, coords = model.patch_at(cube, point, t0, pitch, half, volume.shape)
                np.testing.assert_allclose(coords[1,1,1], point)
                self.assertEqual(bool(rays[1,1,1,1]), expected)
            for point in ([-2,15,14], [5,23,14]):
                with self.assertRaisesRegex(ValueError, "outside valid CT"):
                    model.patch_at(cube, point, t0, pitch, half, volume.shape)

    @unittest.skipUnless(os.environ.get("RICE_TEST_WHOLE372_CUDA") == "1", "opt-in whole-cube GPU check")
    def test_whole372_cuda_radial_step(self):
        t = model.net._torch()
        self.assertEqual(model.joint.SIZE, 372)
        self.assertEqual(model.joint.SIZE*model.joint.PITCH_UM, 40_000)
        t.cuda.reset_peak_memory_stats()
        network = model.network(t, model.pretrained_encoder(t)).cuda()
        network.unfreeze_tail()
        opt = t.optim.AdamW(p for p in network.parameters() if p.requires_grad)
        cube = t.rand(1,372,372,372,device="cuda")
        rays = t.rand(model.BATCH,6,29,21,21,device="cuda")
        rays[:,2] = 1
        context = network.encode(cube)
        logits = network(context, rays)
        loss = (-logits.log_softmax(1)[:,14,10,10].mean()
                + .05*model.surface_bending(t, logits, rays[:,1]))
        loss.backward()
        for p in (network.refine[0].weight, network.fuse[0].weight,
                  network.encoder[network.names.index("norm4.weight")]):
            self.assertTrue(t.isfinite(p.grad).all() and p.grad.abs().max() > 0)
        self.assertIsNone(network.encoder[network.names.index("norm1.weight")].grad)
        opt.step()
        t.cuda.synchronize()
        print(f"Radial 372³: loss {loss.item():.4f}; peak {t.cuda.max_memory_reserved()/2**20:.0f} MiB reserved")

    def test_from_saved_points_to_curved_surface_and_cancel_safe_activation(self):
        with patch.multiple(model.joint, SIZE=64, PITCH_UM=300., OFFSETS=(np.arange(64)-31.5)*300.):
            self.check_synthetic_workflow()

    @unittest.skipUnless(os.environ.get("RICE_TEST_WHOLE372_CUDA") == "1", "opt-in whole-cube GPU check")
    def test_from_saved_points_to_surface_whole372(self):
        self.assertEqual(model.joint.SIZE, 372)
        self.check_synthetic_workflow()

    def check_synthetic_workflow(self):
        z, y, x = np.indices((61, 51, 51))
        height = np.maximum(24, 34-((y-25)**2+(x-25)**2)/20)
        volume = np.where(z >= height, 180, 90).astype(np.uint8)
        xy = [(25, 25), (25, 33), (17, 25), (25, 12), (34, 29)]
        points = [[int(np.ceil(height[0,i,j])), i, j] for i,j in xy]
        with TemporaryDirectory(dir=".") as tmp, patch.multiple(model, EPOCHS=6, VIEWS_PER_POINT=2):
            root = Path(tmp)
            (root/"scan").mkdir()
            tifffile.imwrite(root/"scan"/"ct.tif", volume)
            t0 = [2,25,25]
            state = dict(source="ct.tif", shape=list(volume.shape), spline_settings_um=[200],
                         junction_slot=1, talles=[t0],
                         tiller_transition_points=[dict(tiller_id=1, points_zyx=points)],
                         shoot_transition={"z": 2}, background_noise=[0, 1])
            with patch.object(model, "catalogue", return_value={"key": {"folder": str(root)}}), \
                    patch.object(model, "read_population", return_value={"plants": [{"id": "p","project": "scan"}]}), \
                    patch.object(model, "read_project", return_value=state), \
                    patch.object(model, "source_allowed", return_value=True):
                stop = Event()
                legacy = root/"shoot-models/tiller-radial-segformer3d-brats-v1.pt"
                legacy.parent.mkdir()
                legacy.write_bytes(b"old patch model")
                metrics = []
                with patch.object(model, "scalars", side_effect=lambda epoch, **kw: metrics.append((epoch, kw))):
                    model.train_and_activate(root, ["key"], cancelled=stop, progress=lambda _: None)
                self.assertEqual(legacy.read_bytes(), b"old patch model")
                record = model.net._torch().load(model.checkpoint(root), weights_only=True)
                best = min((m["validation_mae_um"], epoch) for epoch,m in metrics if "validation_mae_um" in m)
                self.assertEqual((record["reserved_mae_um"], record["epoch"]), best)
                previous = model.checkpoint(root).read_bytes()
                stop.set()
                with self.assertRaisesRegex(ValueError, "cancelled"):
                    model.train_and_activate(root, ["key"], cancelled=stop, progress=lambda _: None)
                self.assertEqual(previous, model.checkpoint(root).read_bytes())
            xyz, step = model.surface(volume, [30, 25, 25], 200, [], [0, 1], root, t0=t0)
            z, y, x = xyz.T
            expected = np.maximum(24, 34-((y-25)**2+(x-25)**2)/20)
            self.assertGreater(len(z), 100)
            self.assertLess(np.mean(abs(z-expected)), 3*step)
