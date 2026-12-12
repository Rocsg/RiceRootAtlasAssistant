import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant import shoot_model as net
from rice_root_atlas_assistant.shoot_transition import (
    IMAGE_SIZE, ShootCrop, crossing, locate, saved_annotation, search_bounds,
    target_score, validate_annotation,
)

if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant.shoot_views import ShootViews
from rice_root_atlas_assistant import shoot_training
from rice_root_atlas_assistant.wizard_panel import PlantWizard


class ShootTransitionTests(unittest.TestCase):
    def test_target_is_a_laplace_ramp_over_one_mm(self):
        np.testing.assert_allclose(target_score([-500, 0, 500]), [.05, .5, .95])
        values = target_score(np.arange(-1000, 1001))
        self.assertTrue(np.all(np.diff(values) > 0))
        np.testing.assert_allclose(values, 1-values[::-1])

    def test_window_uses_native_planes_and_never_extends_below_t0(self):
        self.assertEqual(search_bounds(400, 50.25, 100), (51, 250))
        self.assertEqual(search_bounds(180, 50.25, 100), (51, 179))
        annotation = dict(t0_zyx=[50.25, 1, 10], voxel_um=100, z=120)
        validate_annotation(annotation, (400, 20, 20))
        self.assertIs(saved_annotation({"shoot_transition": annotation}, [50.25, 1, 10], 100), annotation)
        self.assertIsNone(saved_annotation({"shoot_transition": annotation}, [51, 1, 10], 100))
        self.assertIsNone(saved_annotation({"shoot_transition": annotation}, [50.25, 1, 10], 90))
        with self.assertRaises(ValueError):
            validate_annotation(dict(annotation, z=50), (400, 20, 20))

    def test_crop_channels_and_edge_padding(self):
        volume = np.indices((30, 30, 30), dtype=np.float32)[0]
        crop = ShootCrop(volume, [2, 0, 15], 1000, [], None)
        gray = crop.image(10)
        context = crop.image(10, context=True)
        self.assertEqual(gray.shape, (3, IMAGE_SIZE, IMAGE_SIZE))
        np.testing.assert_array_equal(gray[0], gray[2])
        np.testing.assert_array_equal(gray[0], context[1])
        self.assertTrue((context[:, 0] == 0).all())
        self.assertTrue(np.all(np.diff(context[:, IMAGE_SIZE//2, IMAGE_SIZE//2]) > 0))

    def test_coarse_detection_refines_to_native_crossing(self):
        crop = Mock(lo=0, hi=150, voxel_um=100)
        crop.image.side_effect = lambda z, context: z
        result = locate(crop, lambda zs: target_score((zs-52)*100))
        self.assertEqual(result.z, 52)
        self.assertEqual(result.scores[52], .5)
        self.assertLess(len(result.scores), 151)

    def test_abstains_without_persistent_evidence(self):
        z = np.arange(60)
        self.assertIsNone(crossing(z, np.ones(60), 100))
        self.assertIsNone(crossing(z, np.where(z >= 55, .9, .1), 100))
        self.assertIsNone(crossing(z, np.where((z >= 15) & (z <= 30), .9, .1), 100))
        self.assertEqual(crossing(z, np.where((z == 5) | (z >= 25), .9, .1), 100), 25)

    def test_saving_records_review_not_proposal(self):
        wizard = Mock(shoot_t0=[5, 8, 8], shoot_voxel_um=100)
        wizard.finish_shoot.side_effect = lambda: PlantWizard.finish_shoot(wizard)
        wizard.editor.volume.shape = (300, 17, 17)
        PlantWizard.save_shoot(wizard, 90)
        wizard.editor.save_wizard_state.assert_called_once_with(
            shoot_transition=dict(t0_zyx=[5, 8, 8], voxel_um=100, z=90))
        wizard.accept.assert_called_once_with()

    def test_orthogonal_view_clamps_z_to_search_window(self):
        app = QApplication.instance() or QApplication([])
        views = ShootViews(np.zeros((40, 35, 40)), [5.1, 15, 20], 1000, (0, 1), [], None, None)
        self.assertEqual(views.z, 6)
        views.browse(0, 30)
        self.assertEqual(views.z, 25)
        self.assertEqual([p.cursor[0] for p in views.planes], [25]*3)
        views.close()

    def test_multiscale_head_unfreezes_only_the_tail_and_roundtrips(self):
        try:
            torch, config, encoder = net.backend()
        except ValueError as exc:
            self.skipTest(str(exc))
        torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        model = net.build(encoder(config(hidden_sizes=[8, 16, 20, 32], depths=[1]*4))).to(torch_device)
        model.train()
        net.unfreeze(model, 1)
        self.assertTrue(all(not p.requires_grad for module in net.encoder_stage(model, 2)
                            for p in module.parameters()))
        self.assertTrue(all(p.requires_grad for module in net.encoder_stage(model, 3)
                            for p in module.parameters()))
        images = np.zeros((2, 3, 32, 32), dtype=np.float32)
        result = model(torch.from_numpy(images).to(torch_device))
        self.assertEqual(tuple(result.shape), (2,))
        result.sum().backward()
        self.assertIsNotNone(next(model.projections[0].parameters()).grad)
        self.assertIsNotNone(next(net.encoder_stage(model, 3)[0].parameters()).grad)
        self.assertIsNone(next(net.encoder_stage(model, 2)[0].parameters()).grad)
        with TemporaryDirectory() as folder:
            net.save(model, Path(folder), context=True)
            predict, context = net.load_predictor(folder)
            model.eval()
            self.assertTrue(context)
            expected = model(torch.from_numpy(images).to(torch_device)).sigmoid().detach().cpu().numpy()
            np.testing.assert_allclose(predict(images), expected, atol=1e-6)
            net.save(model, Path(folder), context=False, packed=True)
            predict, context = net.load_predictor(folder)
            self.assertFalse(context)
            np.testing.assert_allclose(predict(images), expected, atol=1e-6)

    def test_training_validation_accepts_float64_crops_and_saves_checkpoint(self):
        torch, config, encoder = net.backend()
        model = net.build(encoder(config(hidden_sizes=[8, 16, 20, 32], depths=[1]*4)))
        crop = Mock(lo=0, hi=20, voxel_um=1000)
        crop.image.side_effect = lambda z, context: np.full((3, 32, 32), z/20, dtype=np.float64)
        rows = [((Path("population"), str(i)), Path(f"plant{i}.tif"), {}, {"z": 10})
                for i in range(2)]
        with TemporaryDirectory() as folder, \
                patch.object(shoot_training, "open_crop", return_value=crop), \
                patch.object(net, "pretrained", return_value=model):
            output = Path(folder)/"model"
            messages = []
            shoot_training.train(rows, output, epochs=1, warmup=2, tail=0,
                                 context=False, batch_size=8, report=messages.append, replace=True,
                                 patches_per_epoch=8)
            self.assertTrue((output/net.CHECKPOINT).is_file())
            self.assertTrue(any(message.startswith("Validation:") for message in messages))
            self.assertTrue(any("held-out slice bands" in message for message in messages))
            predict, context = net.load_predictor(output)
            self.assertFalse(context)
            self.assertEqual(predict(np.zeros((1, 3, 32, 32), dtype=np.float64)).shape, (1,))

    def test_reserved_slices_are_disjoint_and_context_does_not_overlap(self):
        crop = Mock(lo=0, hi=2000, voxel_um=10)
        zs = shoot_training.example_slices(crop, 800)
        self.assertEqual(zs[0], 0)
        self.assertEqual(zs[-1], 2000)
        train, val = shoot_training.split_slices(zs, crop, context=True)
        self.assertTrue(len(train) and len(val))
        self.assertGreater(np.min(abs(train[:, None]-val[None, :])), 100)

    def test_augmentation_is_shared_across_context_channels(self):
        image = np.zeros((3, 32, 32), dtype=np.float32)
        image[:, 4:14, 8:16] = .7
        result = shoot_training.augment(image, np.random.default_rng(42))
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.all((result >= 0) & (result <= 1)))
        np.testing.assert_array_equal(result[0], result[1])
        np.testing.assert_array_equal(result[0], result[2])
        self.assertFalse(np.array_equal(result, image))

    def test_ten_plants_use_held_out_plants_not_slice_bands(self):
        _, config, encoder = net.backend()
        model = net.build(encoder(config(hidden_sizes=[8, 16, 20, 32], depths=[1]*4)))
        crop = Mock(lo=0, hi=20, voxel_um=1000)
        crop.image.side_effect = lambda z, context: np.full((3, 32, 32), z/20, dtype=np.float32)
        rows = [((Path("population"), str(i)), Path(f"plant{i}.tif"), {}, {"z": 10})
                for i in range(10)]
        with TemporaryDirectory() as folder, \
                patch.object(shoot_training, "open_crop", return_value=crop), \
                patch.object(net, "pretrained", return_value=model):
            messages = []
            shoot_training.train(rows, Path(folder)/"model", epochs=1, warmup=2, tail=0,
                                 context=False, batch_size=8, report=messages.append, replace=True,
                                 patches_per_epoch=8)
            self.assertIn("Validation: held-out plants.", messages)
            held_lines = [m for m in messages if "0 training slices" in m]
            self.assertEqual(len(held_lines), 2)
