from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from rice_root_atlas_assistant import junction as j
from rice_root_atlas_assistant import junction_training as training
from rice_root_atlas_assistant.wizard_panel import PlantWizard


class JunctionTests(unittest.TestCase):
    def test_mask_then_resample_matches_direct_quadrature(self):
        vol = np.random.default_rng(42).integers(0, 256, (67, 43, 45), dtype=np.uint8)
        mask = dict(nodes=[[0, 18, 19], [66, 22, 23]], axes=np.eye(2).tolist(), radii=[6, 8])
        pitch, region = 18.3, slice(1, 12)
        step = j.grid_step(pitch)
        axes = [np.arange(j.grid_count(n, step))*step for n in vol.shape]
        axes[0] = axes[0][region]
        expected = np.zeros(tuple(map(len, axes)), np.float32)
        masked = j.stake.display_block(vol, [mask], (0, 0, 0), vol.shape)
        samples = [j.linear_samples(a, n, j.sample_offsets(step)) for a, n in zip(axes, vol.shape)]
        for (iz, wz), (iy, wy), (ix, wx) in product(*samples):
            expected += masked[np.ix_(iz, iy, ix)] * wz[:, None, None] * wy[None, :, None] * wx
        lo, hi = np.percentile(expected, (5, 99.8))
        expected = np.clip((expected-lo)/(hi-lo), -1, 3)
        actual = j.coarse_volume(vol, pitch, [mask], None, lambda _: None, z_grid=region)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_mask_is_applied_on_native_grid_without_changing_source(self):
        vol = np.indices((41, 43, 45))[0].astype(np.uint8)
        mask = dict(nodes=[[0, 20, 20], [40, 20, 20]], axes=np.eye(2).tolist(), radii=[6, 6])
        original = vol.copy()
        grid = j.coarse_volume(vol, 25., [mask], None, lambda _: None)
        self.assertEqual(grid.shape, (7, 8, 8))
        self.assertLess(grid[3, 3, 3], grid[3, 3, 1])
        np.testing.assert_array_equal(vol, original)

    def test_training_applies_saved_mask_even_with_display_disabled(self):
        vol = np.indices((41, 43, 45))[0].astype(np.uint8)
        mask = dict(nodes=[[0, 20, 20], [40, 20, 20]], axes=np.eye(2).tolist(), radii=[6, 6])
        state = dict(shape=list(vol.shape), talles=[[20]*3], tuteurs=[mask],
                     masquer_tuteurs=False, spline_settings_um=[25.])
        with TemporaryDirectory() as folder:
            source = Path(folder)/"plant.tif"
            tifffile.imwrite(source, vol, photometric="minisblack")
            grid, point, pitch = training.load_grid(source, state, z_grid=slice(2, 9))
            self.assertLess(grid[1, 3, 3], grid[1, 3, 1])
            np.testing.assert_allclose(point, [4/3, 10/3, 10/3])
            self.assertEqual(pitch, 150.)
            np.testing.assert_array_equal(tifffile.imread(source), vol)

    def test_fractional_resampling_uses_the_same_physical_positions(self):
        grids = []
        for pitch, n in ((25., 41), (40., 26), (125., 9)):
            axes = np.ix_(*(np.arange(n)*pitch for _ in range(3)))
            volume = (axes[0] + 2*axes[1] + 3*axes[2]).astype(np.float32)
            # Fix the normalization bounds so this checks physical intensities directly.
            with patch.object(j.np, "percentile", return_value=(0., 6000.)):
                grid = j.coarse_volume(volume, pitch, [], None, lambda _: None)
            self.assertEqual(grid.shape, (7,)*3)
            grids.append(grid[1:-1, 1:-1, 1:-1])
        np.testing.assert_allclose(grids[0], grids[1], atol=1e-6)
        np.testing.assert_allclose(grids[0], grids[2], atol=1e-6)

    def test_augmentation_moves_image_and_label_together(self):
        axis = np.arange(j.PATCH)
        point = np.array([39, 21, 27])
        dist = sum((a-p)**2 for a, p in zip(np.ix_(axis, axis, axis), point))
        vol = np.exp(-dist/16).astype(np.float32)
        patch, target, valid = j.augment_patch(vol, np.zeros(3), point, np.random.default_rng(42))
        self.assertEqual(patch.shape, (96,)*3)
        self.assertEqual(valid.shape, (24,)*3)
        self.assertLess(np.linalg.norm(np.array(np.unravel_index(patch.argmax(), patch.shape))-target), 1)
        heat = j.gaussian([12, 20, 32], 50.)
        self.assertEqual(heat.shape, (24,)*3)
        self.assertEqual(heat[3, 5, 8], 1)
        self.assertAlmostEqual(heat[13, 5, 8], np.exp(-.5), places=6)

    def test_training_region_uses_validated_span_without_fixed_z_margin(self):
        state = dict(shape=[2000, 640, 640], talles=[[530, 320, 320]], spline_settings_um=[20.])
        def mask(lo, hi, **fields):
            return dict(nodes=[[lo, 20, 20], [hi, 20, 20]],
                        ellipses=[dict(z=lo), dict(z=hi)], **fields)

        with self.assertRaisesRegex(ValueError, "no saved stake mask"):
            training.training_region(state)
        manual = mask(400, 1800)
        self.assertEqual(training.training_region(dict(state, tuteurs=[manual])), slice(54, 240))
        with self.assertRaisesRegex(ValueError, "annotated centre"):
            training.training_region(dict(state, tuteurs=[manual], talles=[[1900, 320, 320]]))
        with self.assertRaisesRegex(ValueError, "neither"):
            training.training_region(dict(state, tuteurs=[mask(0, 1999, origin="wizard")]))
        wizard = mask(0, 1999, origin="wizard", validated=True)
        self.assertEqual(training.training_region(dict(state, tuteurs=[wizard])), slice(1, 267))
        self.assertEqual(training.training_region(
            dict(state, talles=[[1829, 320, 320]], tuteurs=[wizard])), slice(1, 267))
        self.assertEqual(training.training_region(dict(state, tuteurs=[wizard, manual])), slice(54, 240))

    def test_sampling_balances_complete_nearby_and_distant_patches(self):
        shape = np.array([260, 125, 111])
        point = np.array([72, 53, 56])
        near, far = training.sample_origins(shape, point, 1000, np.random.default_rng(42))
        for origins in near, far:
            self.assertEqual(origins.shape, (500, 3))
            self.assertTrue(np.all(origins >= 0))
            self.assertTrue(np.all(origins+j.PATCH <= shape))
        mid = (j.PATCH-1)/2
        self.assertTrue(np.all(np.linalg.norm(near+mid-point, axis=1) <= training.NEAR_RADIUS))
        self.assertTrue(np.all(np.linalg.norm(far+mid-point, axis=1) > training.NEAR_RADIUS))
        self.assertEqual(np.count_nonzero(np.all(np.abs(near+mid-point) <= mid, axis=1)), 250)

    def test_padding_is_zero_and_outside_scores_cannot_win(self):
        volume = np.ones((100, 21, 17), np.float32)
        origin = np.zeros(3, dtype=int)
        tile = j.tile_at(volume, origin)
        valid = j.tile_valid(volume.shape, origin)
        self.assertEqual(tile.shape, (96,)*3)
        self.assertEqual(valid.sum(), 24*6*5)
        self.assertTrue(np.all(tile[::4, ::4, ::4][~valid] == 0))
        near, far = training.sample_origins((240, 21, 17), [41, 12, 8], 32, np.random.default_rng(42))
        self.assertTrue(np.all(np.concatenate((near, far))[:, 1:] == 0))

        def predict(_):
            scores = np.full((24,)*3, 10., np.float32)
            scores[valid] = 0.
            scores[10, 3, 2] = 1.
            return scores

        heat = j.tiled_heatmap(volume[:96], predict, lambda _: None, j.GRID_UM)
        self.assertEqual(heat.shape, (24, 6, 5))
        np.testing.assert_array_equal(j.heatmap_peak(heat), [40, 12, 8])

    def test_zoom_out_reads_real_context_and_horizontal_mirror_moves_the_label(self):
        volume = np.ones((120, 120, 120), np.float32)
        origin = np.array([12, 12, 12])
        point = np.array([30., 40., 20.])
        mid = (j.PATCH-1)/2
        rng = Mock()
        rng.uniform.side_effect = [0., np.zeros(2), .9, 1., 0.]
        rng.random.return_value = .1
        image, target, valid = j.augment_patch(volume, origin, point, rng)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(image, 1.)
        np.testing.assert_allclose(target, mid+.9*(point-mid)*[1., 1., -1.])

    def test_validation_requires_more_than_ten_distinct_eligible_plants(self):
        rng = np.random.default_rng(42)
        self.assertIsNone(training.validation_plant(list(range(10)), rng))
        self.assertIn(training.validation_plant(list(range(11)), rng), range(11))

    def test_patch_quotas_spend_exact_global_budget_in_balanced_pairs(self):
        for count in (1, 7, 9, 3000):
            with self.subTest(count=count):
                quotas = training.patch_quotas(6000, count)
                self.assertEqual(len(quotas), count)
                self.assertEqual(sum(quotas), 6000)
                self.assertLessEqual(max(quotas)-min(quotas), 2)
                self.assertTrue(all(q >= 2 and q % 2 == 0 for q in quotas))
        with self.assertRaisesRegex(ValueError, "at least 8"):
            training.patch_quotas(6, 4)

    def test_fit_shares_default_budget_only_across_training_acquisitions(self):
        train = [(("/data/Atlas", f"plant{i}"), Path(f"{i}.tif"), {}) for i in range(7)]
        held = (("/data/Atlas", "held"), Path("held.tif"), {})
        with patch.object(training, "validation_plant", return_value=held[0]), \
                patch.object(training, "training_region"), \
                patch.object(training, "load_grid", return_value=(np.zeros((2, 2, 2)), np.zeros(3), 100.)), \
                patch.object(j.net, "device_status", return_value="test"), \
                patch.object(j.net, "initial_ranker", return_value=({}, None)), \
                patch.object(j, "predictor"), patch.object(j, "peak", return_value=np.zeros(3)), \
                patch.object(training, "sample_origins", side_effect=lambda shape, point, n, rng: (
                    np.zeros((n//2, 3), int), np.zeros((n//2, 3), int))) as sampler, \
                patch.object(training, "fine_tune", return_value={}) as tune:
            model = training.fit([*train, held], training.DEFAULT_PATCHES, 42, lambda _: None)
            self.assertEqual([call.args[2] for call in sampler.call_args_list],
                             [858, 858, 858, 858, 856, 856, 856, 64])
            self.assertEqual(len(tune.call_args.kwargs["validation"][0][3]), 64)
            self.assertEqual(tune.call_args.args[2], 10)
        self.assertEqual(model["patches_per_epoch"], 6000)
        self.assertEqual(model["epochs"], 10)
        self.assertEqual(model["validation_plants"], [held[0]])

    def test_global_peak_across_overlap_nonmultiple_shape_and_padding(self):
        shape = (159, 73, 91)
        axes = np.ix_(*(np.arange(n) for n in shape))
        point = [112, 28, 48]
        volume = np.exp(-sum((a-p)**2 for a, p in zip(axes, point))/120).astype(np.float32)
        peak = j.peak(volume, lambda patch: patch[::4, ::4, ::4], lambda _: None, 100.)
        np.testing.assert_array_equal(peak, point)

    def test_heatmap_checks_cancellation_each_tile_but_logs_every_500_and_end(self):
        volume = np.zeros((24096, 1, 8), np.float32)
        scores = np.broadcast_to(np.arange(24, dtype=np.float32), (24,)*3)
        checks = Mock()
        messages = []
        fractions = []
        with patch.object(j, "tile_at", return_value=None):
            j.peak(volume, lambda _: scores, messages.append, 100., check=checks,
                   advance=fractions.append)
        self.assertEqual(checks.call_count, 501)
        self.assertEqual(fractions, [i/501 for i in range(1, 502)])
        self.assertEqual(messages, [
            "Junction heatmap: scanning 501 tiles.",
            "Junction heatmap: 500/501 tiles processed.",
            "Junction heatmap: 501/501 tiles processed.",
        ])

    def test_wizard_saves_the_proposed_junction_only_on_confirmation(self):
        wizard = Mock()
        wizard.stage = "junction"
        wizard.review_saved_junction = False
        heatmap = j.JunctionHeatmap(np.zeros((3, 3, 3)), (0., 0., 0.), 4.)
        wizard.future.result.return_value = j.JunctionDetection([11, 24, 29], heatmap)
        wizard.show_junction_point.side_effect = (
            lambda point, **_: setattr(wizard, "junction_point", point))
        PlantWizard.poll(wizard)
        wizard.show_junction_point.assert_called_once_with([11, 24, 29], heatmap=heatmap)
        wizard.editor.accept_wizard_junction.assert_not_called()
        PlantWizard.commit(wizard)
        wizard.editor.accept_wizard_junction.assert_called_once_with([11, 24, 29])
        wizard.editor.store_tiller.assert_not_called()

    def test_wizard_reviews_selected_saved_tiller_without_inference_or_edit(self):
        wizard = Mock()
        wizard.only = None
        wizard.editor.junction_slot = None
        wizard.editor.tillers = [[10, 20, 30], [40, 50, 60]]
        wizard.editor.tiller.currentIndex.return_value = 1
        PlantWizard.to_junction(wizard)
        wizard.show_junction_point.assert_called_once_with([40, 50, 60])
        wizard.apply.setText.assert_called_once_with("Confirm existing root-shoot junction")
        wizard.start.assert_not_called()
        PlantWizard.commit(wizard)
        wizard.editor.accept_wizard_junction.assert_called_once_with(wizard.junction_point, existing_slot=2)
        wizard.editor.add_companion_marker.assert_not_called()
        wizard.editor.store_tiller.assert_not_called()
        wizard.to_stones.assert_called_once_with()
        wizard.accept.assert_not_called()

    def test_wizard_uses_detection_without_saved_annotation_or_with_review_disabled(self):
        for enabled, tillers, only in [(True, [], None), (False, [[10, 20, 30]], None),
                                       (True, [[10, 20, 30]], "junction")]:
            with self.subTest(enabled=enabled, tillers=tillers, only=only), patch(
                    "rice_root_atlas_assistant.wizard_panel.REVIEW_SAVED_JUNCTION", enabled):
                wizard = Mock()
                wizard.only = only
                wizard.editor.tillers = tillers
                wizard.editor.junction_slot = None
                wizard.editor.stakes = [{"voxel_um": 12.5}]
                PlantWizard.to_junction(wizard)
                self.assertIs(wizard.start.call_args.args[0], j.detect)
                wizard.apply.setText.assert_called_once_with("Save root-shoot junction as T0")
                if only == "junction":
                    self.assertEqual(wizard.start.call_args.args[2], 12.5)

    def test_center_shortcut_does_not_run_on_unmasked_image(self):
        wizard = Mock()
        wizard.only = "junction"
        wizard.editor.tillers = []
        wizard.editor.stakes = []
        PlantWizard.to_junction(wizard)
        wizard.start.assert_not_called()
        wizard.edit_junction_manually.assert_called_once_with(wizard.editor.focus)

    def test_center_shortcut_offers_manual_edit_for_confirmed_unmasked_t0(self):
        wizard = Mock(only="junction")
        wizard.editor.junction_slot = 1
        wizard.editor.tillers = [[12.2, 20., 30.]]
        wizard.editor.stakes = []
        PlantWizard.to_junction(wizard)
        wizard.show_junction_point.assert_called_once_with([12, 20, 30])
        self.assertTrue(wizard.review_saved_junction)
        label, action = wizard.review_action.call_args.args
        self.assertEqual(label, "Edit T0 manually")
        action()
        wizard.edit_junction_manually.assert_called_once_with([12, 20, 30])
        wizard.start.assert_not_called()

    def test_center_shortcut_reviews_confirmed_t0_until_explicit_rerun(self):
        wizard = Mock(only="junction")
        wizard.editor.junction_slot = 1
        wizard.editor.tillers = [[12.2, 20., 30.]]
        wizard.editor.stakes = [{"voxel_um": 12.5}]
        PlantWizard.to_junction(wizard)
        wizard.start.assert_not_called()
        wizard.show_junction_point.assert_called_once_with([12, 20, 30])
        actions = dict(call.args for call in wizard.review_action.call_args_list)
        self.assertIn("Edit T0 manually", actions)
        actions["Re-run T0 detector"]()
        wizard.to_junction.assert_called_once_with(redetect=True)
        PlantWizard.to_junction(wizard, redetect=True)
        self.assertIs(wizard.start.call_args.args[0], j.detect)
        wizard.editor.accept_wizard_junction.assert_not_called()

    def test_training_uses_explicit_junction_with_multiple_tillers(self):
        state = dict(talles=[[10, 20, 30], [40, 50, 60]])
        self.assertIsNone(training.annotated_junction(state))
        self.assertEqual(training.annotated_junction(dict(state, junction_slot=2)), [40, 50, 60])

    def test_detector_searches_only_trusted_z_and_returns_native_coordinates(self):
        volume = Mock(shape=(2048, 320, 320))
        masks = [dict(ellipses=[{}], nodes=[[0, 0, 0], [1300, 0, 0]])]
        scores = np.zeros((3, 5, 5), np.float32)
        scores[0, 3, 2] = .65
        with TemporaryDirectory() as folder:
            path = Path(folder)/"head.json"
            import json
            path.write_text(json.dumps(dict(architecture=j.ARCH, encoder_sha256=j.net.SHA256)))
            with patch.object(j, "model_path", return_value=path), \
                    patch.object(j.net, "initial_ranker", return_value=({}, None)), \
                    patch.object(j, "predictor"), patch.object(j, "coarse_volume") as coarse, \
                    patch.object(j, "tiled_heatmap", return_value=scores) as tiled:
                detection = j.detect(volume, 19.5, masks, None, progress=lambda _: None)
            self.assertEqual(coarse.call_args.kwargs["z_grid"], slice(1, 169))
            self.assertEqual(tiled.call_args.args[3], 150.)
            self.assertEqual(detection.point, [8, 92, 62])
            self.assertIs(detection.heatmap.scores, scores)
            np.testing.assert_allclose(detection.heatmap.origin, (150/19.5, 0, 0))
            self.assertAlmostEqual(detection.heatmap.step, 600/19.5)

    def test_detector_rejects_previous_grid_before_loading_encoder(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"head.json"
            path.write_text('{"architecture":"junction-s1-tail-heatmap-64-100um-v1"}')
            with patch.object(j, "model_path", return_value=path), \
                    patch.object(j.net, "initial_ranker") as encoder:
                with self.assertRaisesRegex(ValueError, "Train T0 center detector"):
                    j.detect(Mock(), 10., [], None, progress=lambda _: None)
            encoder.assert_not_called()

    def test_manual_correction_is_the_point_saved(self):
        wizard = Mock()
        wizard.stage = "junction"
        wizard.review_saved_junction = False
        PlantWizard.move_junction_point(wizard, (800, 22, 33))
        wizard.editor.accept_wizard_junction.assert_not_called()
        PlantWizard.commit(wizard)
        wizard.editor.accept_wizard_junction.assert_called_once_with([800, 22, 33])
