import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np

from rice_root_atlas_assistant import stake
from rice_root_atlas_assistant import stake_detection
from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.stake_detection import StakeDetectionUncertain, detect


def examples():
    v = (np.arange(48)+.5-24)/16
    disk = (v[:, None]**2+v**2 <= 1).astype(float)
    return [dict(patch=1-disk, radius_um=20., material="dark"),
            dict(patch=disk, radius_um=20., material="bright")]


def scan(cx=35):
    z, y, x = np.ogrid[:33, :72, :80]
    cy = 27 + .35*z + 3*np.sin(z/6)
    dy, dx = y-cy, x-(cx+.08*z)
    angle = .62
    u = np.cos(angle)*dy + np.sin(angle)*dx
    v = -np.sin(angle)*dy + np.cos(angle)*dx
    disk = (u/12)**2 + (v/8)**2 <= 1
    return 32 + 90*disk + np.random.default_rng(42).normal(size=disk.shape), cy.ravel()


class StakeDetectionTests(unittest.TestCase):
    def test_stable_track_measures_one_slice_per_fifty_and_reaches_both_ends(self):
        vol, _ = scan()
        volume = np.broadcast_to(vol[11], (401, *vol.shape[1:]))
        _, diag = detect(volume, 2., examples())
        self.assertEqual(diag["covered_z"], [0, 400])
        self.assertEqual([obs["z"] for obs in diag["observations"]], list(range(0, 401, 50)))

    @patch.object(stake_detection, "TRACK_STEP", 5)
    def test_curved_rotated_and_physical_margin(self):
        vol, cy = scan()
        ts = examples()
        vol.setflags(write=False)
        for t in ts:
            t["patch"].setflags(write=False)
        messages = []
        fractions = []
        model, d = detect(vol, 2., ts, progress=messages.append, advance=fractions.append)
        self.assertTrue(messages and all(isinstance(m, str) for m in messages))
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(fractions[-1], .99)
        self.assertGreater(len(set(fractions)), 5)
        self.assertEqual((model["origin"], model["material"]), ("wizard", "bright"))
        self.assertEqual(d["anchors"], [8, 24])
        self.assertFalse(d["anchor_fallback"])
        self.assertEqual(d["notes"], [])
        self.assertEqual(d["missing_z"], [])
        self.assertIsInstance(d["review_z"], int)
        self.assertEqual(d["review_z"], min(d["observations"], key=lambda h: h["confidence"])["z"])
        self.assertTrue(.5 < d["confidence"] <= 1.)
        zs = [n[0] for n in model["nodes"]]
        self.assertEqual(zs, [e["z"] for e in model["ellipses"]])
        self.assertEqual([zs[0], zs[-1]], [0, len(vol)-1])
        np.testing.assert_allclose(np.array(model["nodes"])[:, 1], cy[zs], atol=1.)
        padded, _ = detect(vol, 2., ts, margin_um=6.)
        for a, b in zip(model["ellipses"], padded["ellipses"]):
            np.testing.assert_allclose(a["radii"], [12., 8.], atol=1.)
            np.testing.assert_allclose(np.subtract(b["radii"], a["radii"]), 3.)
        z = 13  # interpolation and orientation in stake.inside
        y, x = np.ogrid[:vol.shape[1], :vol.shape[2]]
        measured, truth = stake.inside(model, z, y, x), vol[z] > 80
        self.assertGreater((measured & truth).sum()/(measured | truth).sum(), .89)

    def test_partial_disk_and_lost_exterior(self):
        vol, cy = scan(cx=0)
        vol[:5] = 0
        model, diag = detect(vol, 2., examples())
        z, y, x = model["nodes"][0]
        self.assertGreaterEqual(z, 5)
        self.assertAlmostEqual(y, cy[z], delta=1.5)
        self.assertAlmostEqual(x, .08*z, delta=1.5)
        self.assertFalse(stake.inside(model, 0, y, x))
        self.assertLess(diag["review_z"], z)
        self.assertTrue(diag["notes"])

    def test_circular_stake_with_center_outside_field_is_tracked(self):
        y, x = np.ogrid[:100, :100]
        image = 20 + 100*((y-102)**2 + (x-48)**2 <= 20**2)
        volume = np.broadcast_to(image, (31, *image.shape))
        model, diag = detect(volume, 1., examples())
        self.assertEqual(model["material"], "bright")
        self.assertEqual(diag["covered_z"], [0, 30])
        for node, ellipse in zip(model["nodes"], model["ellipses"]):
            np.testing.assert_allclose(node[1:], [102., 48.], atol=1.5)
            np.testing.assert_allclose(ellipse["radii"], [20., 20.], atol=1.5)

    def test_partial_circle_is_reported_for_review(self):
        y, x = np.ogrid[:100, :100]
        image = 20 + 100*((y-102)**2 + (x-48)**2 <= 20**2)
        volume = np.broadcast_to(image, (31, *image.shape))

        def incorrect_fit(image, center, radius):
            return center + [-14., 0.], np.array([10., 20.]), np.eye(2), .5

        messages = []
        with patch.object(stake_detection, "_outline", side_effect=incorrect_fit):
            model, diag = detect(volume, 1., examples(), progress=messages.append)
        self.assertGreater(diag["partial_circles"], 0)
        self.assertTrue(any("nominal radius" in note for note in diag["notes"]))
        self.assertTrue(any("Clipped-image circular fits" in message for message in messages))
        np.testing.assert_allclose(model["nodes"][0][1:], [102., 48.], atol=1.5)

    def test_hollow_material_at_another_voxel_pitch(self):
        pitch, r = 1.25, 16  # same 20 um nominal radius, different scan grid
        y, x = np.ogrid[:85, :96]
        distance = np.hypot(y-42, x-45)
        frame = np.where((distance <= r) & (distance >= .72*r), -2., 4.)
        vol = np.broadcast_to(frame, (12, *frame.shape))
        v = (np.arange(65)+.5-32.5)/65*3
        d = np.hypot(v[:, None], v)
        ring = dict(material="tube", radius_um=20, patch=-((d <= 1) & (d >= .72)).astype(float))
        model, diag = detect(vol, pitch, [*examples(), ring])
        self.assertEqual(model["material"], "tube")
        self.assertEqual(diag["template_index"], 2)
        np.testing.assert_allclose(model["radii"], [r, r], atol=1)

    def test_learned_probabilities_refine_only_compatible_geometry(self):
        vol, _ = scan()
        baseline, _ = detect(vol, 2, examples())

        def segmenter(raw):
            self.assertEqual(raw.shape, (49, 49))
            self.assertGreater(raw.max(), 100)  # raw intensities, not normalized
            return (1/(1+np.exp(-(raw-95)/8))).astype(np.float32)

        refined, d = detect(vol, 2, examples(), segmenter=segmenter)
        self.assertTrue(all(h["learned"] for h in d["observations"]))
        self.assertFalse(np.allclose(refined["radii"], baseline["radii"]))
        np.testing.assert_allclose(refined["radii"], [12, 8], atol=1)
        for bad in (lambda raw: None, lambda raw: np.ones(raw.shape),
                    lambda raw: 1-segmenter(raw)):
            unchanged, d = detect(vol, 2, examples(), segmenter=bad)
            self.assertEqual(unchanged, baseline)
            self.assertFalse(any(h["learned"] for h in d["observations"]))

    @patch.object(stake_detection, "TRACK_STEP", 5)
    def test_missing_ambiguous_and_disconnected(self):
        vol, _ = scan()
        for image in (np.zeros_like(vol), np.concatenate([vol, vol], axis=2)):
            with self.assertRaisesRegex(StakeDetectionUncertain, "two compatible stake contours"):
                detect(image, 2, examples())
        vol[12:22] = 0
        messages = []
        model, d = detect(vol, 2, examples(), progress=messages.append)
        lo, hi = d["covered_z"]
        self.assertEqual(lo, 0)
        self.assertLess(hi, 12)
        self.assertEqual(d["missing_z"], [[hi+1, 32]])
        self.assertTrue(d["notes"][0].startswith("Partial coverage"))
        self.assertEqual(len(d["preview_anchors"]), 2)
        self.assertIn(d["review_z"], range(12, 22))
        self.assertTrue(any("Stopped at Z=" in m and "previous center" in m
                            and "predicted Y=" in m for m in messages))
        self.assertTrue(any("Partial coverage:" in m for m in messages))
        self.assertGreaterEqual(d["confidence"], .60)
        self.assertFalse(stake.inside(model, 24, 33, 37))  # disconnected second anchor

        vol[:8] = 0  # an isolated first anchor cannot confirm a segment
        with self.assertRaisesRegex(StakeDetectionUncertain, "No reliable continuous section") as caught:
            detect(vol, 2, examples())
        error = caught.exception
        self.assertEqual(len(error.candidates), 2)
        self.assertIn(error.review_z, range(12, 22))
        for candidate in error.candidates:
            z, y, x = candidate["nodes"][0]
            self.assertTrue(stake.inside(candidate, z, y, x))
            self.assertFalse(stake.inside(candidate, z+1, y, x))

    def test_anchor_search_moves_inward_and_keeps_reliable_outer_anchor(self):
        for lo, hi, anchors in ((0, 23, [8, 20]), (9, 23, [12, 20]), (13, 19, [14, 18])):
            with self.subTest(lo=lo, hi=hi):
                vol, cy = scan()
                vol[:lo] = vol[hi+1:] = 0
                messages = []
                model, diag = detect(vol, 2, examples(), progress=messages.append)
                self.assertEqual(diag["anchors"], anchors)
                self.assertTrue(diag["anchor_fallback"])
                self.assertTrue(any("closer to the middle" in m for m in messages))
                first, last = diag["covered_z"]
                self.assertLessEqual(lo, first)
                self.assertLessEqual(last, hi)
                self.assertLessEqual(first, anchors[0])
                self.assertGreaterEqual(last, anchors[1])
                for z in (lo-1, hi+1):
                    if 0 <= z < len(vol):
                        self.assertFalse(stake.inside(model, z, cy[z], 36))

    def test_inward_search_cannot_create_mask_from_single_anchor(self):
        vol, _ = scan()
        vol[:12] = vol[13:] = 0
        with self.assertRaisesRegex(StakeDetectionUncertain, "after trying other depths") as caught:
            detect(vol, 2, examples())
        self.assertEqual(len(caught.exception.candidates), 1)
        self.assertEqual(caught.exception.candidates[0]["nodes"][0][0], 12)

    def test_anchor_search_can_retry_at_other_depths(self):
        vol, _ = scan()
        observe = stake_detection._observe

        def obscured(volume, z, ex, predicted=None, *, reasons=None):
            if predicted is None and z not in (4, 28):
                reasons.append("obscured contour")
                return None
            return observe(volume, z, ex, predicted, reasons=reasons)

        with patch.object(stake_detection, "_observe", side_effect=obscured):
            _, diag = detect(vol, 2, examples())
        self.assertEqual(diag["anchors"], [4, 28])
        self.assertEqual(diag["covered_z"], [0, 32])

    def test_two_nearby_middle_slices_seed_tracking_when_distant_search_fails(self):
        vol, _ = scan()
        observe = stake_detection._observe
        messages = []

        def obscured(volume, z, ex, predicted=None, *, reasons=None):
            if predicted is None and z != 16:
                if reasons is not None:
                    reasons.append("obscured contour")
                return None
            return observe(volume, z, ex, predicted, reasons=reasons)

        with patch.object(stake_detection, "_observe", side_effect=obscured):
            _, diag = detect(vol, 2, examples(), progress=messages.append)
        self.assertTrue(diag["anchor_fallback"])
        self.assertEqual(diag["anchors"][0], 16)
        self.assertLessEqual(diag["anchors"][1]-16, 5)
        self.assertEqual(diag["covered_z"], [0, 32])
        self.assertTrue(any("initializing outward tracking vertically" in m for m in messages))

    @patch.object(stake_detection, "TRACK_STEP", 5)
    def test_tracking_reacquires_after_a_missed_station(self):
        vol, cy = scan()
        vol[13] = 0
        model, diag = detect(vol, 2, examples())
        self.assertEqual(diag["covered_z"], [0, 32])
        self.assertEqual(diag["missing_z"], [])
        self.assertEqual(diag["recovered_z"], [13])
        self.assertEqual(diag["review_z"], 13)
        measured = {h["z"] for h in diag["observations"]}
        self.assertNotIn(13, measured)
        self.assertTrue({15, 20} <= measured)
        center, radii, _ = stake.geometry_at(model, 13)
        np.testing.assert_allclose(center, [cy[13], 35+.08*13], atol=1.)
        np.testing.assert_allclose(radii, [8, 12], atol=1.)

    def test_long_reacquisition_respects_four_centimetre_limit(self):
        pitch = 20.
        center = (26, 30)
        y, x = np.ogrid[:60, :64]
        frame = np.uint8(20+100*(((y-center[0])/11)**2+((x-center[1])/8)**2 <= 1))
        templates = [dict(t, radius_um=t["radius_um"]*10) for t in examples()]
        for missing_count, should_bridge in ((1800, True), (2100, False)):
            with self.subTest(missing_count=missing_count):
                volume = np.empty((6501, *frame.shape), np.uint8)
                volume[:] = frame
                volume[2201:2201+missing_count] = 20
                model, diag = detect(volume, pitch, templates)
                if should_bridge:
                    self.assertEqual(diag["covered_z"], [0, 6500])
                    self.assertEqual(len(diag["bridged_z"]), 1)
                    lo, hi = diag["bridged_z"][0]
                    self.assertGreaterEqual(hi-lo, missing_count)
                    self.assertLessEqual((hi-lo)*pitch, 40000)
                    middle = (lo+hi)//2
                    self.assertIn(middle, diag["gap_review_z"])
                    self.assertTrue(stake.inside(model, middle, *center))
                else:
                    self.assertEqual(diag["bridged_z"], [])
                    self.assertFalse(stake.inside(model, 3000, *center))
                    preview = diag["tracking_previews"][0]
                    lo, hi = (n[0] for n in preview["nodes"])
                    self.assertEqual((hi-lo)*pitch, 40000)
                    self.assertTrue(stake.inside(preview, 3000, *center))

    @patch.object(stake_detection, "TRACK_STEP", 5)
    def test_segformer_rescue_recovers_after_failed_templates(self):
        y, x = np.ogrid[:70, :70]
        frame = np.uint8(20+100*((y-35)**2+(x-35)**2 <= 10**2))
        volume = np.broadcast_to(frame, (201, *frame.shape))
        templates = [dict(t, radius_um=t["radius_um"]*10) for t in examples()]
        observe = stake_detection._observe

        def obscured(volume, z, ex, predicted=None, *, reasons=None):
            if predicted is not None and 55 <= z <= 74:
                reasons.append("synthetic template failure")
                return None
            return observe(volume, z, ex, predicted, reasons=reasons)

        messages = []
        with patch.object(stake_detection, "_observe", side_effect=obscured):
            _, diag = detect(volume, 20., templates, progress=messages.append,
                             rescue=lambda patch, valid: (patch > 70).astype(float))
        neural_z = {h["z"] for h in diag["observations"] if h["outline_method"] == "segformer2d"}
        self.assertTrue({60, 65} <= neural_z)
        self.assertTrue(any("SegFormer2D supported stake reacquisition at Z=60, confirmed at Z=65" in m
                            for m in messages))
        self.assertEqual(diag["covered_z"], [0, 200])

    def test_hybrid_never_replaces_geometry_with_reduced_coverage(self):
        volume = np.zeros((100, 3, 3), dtype=np.uint8)
        baseline = ({}, {"covered_z": [0, 90]})
        for bounds, use_hybrid in (([5, 95], False), ([0, 90], False), ([0, 95], True)):
            hybrid = ({}, {"covered_z": bounds})
            rescue = object()
            with self.subTest(bounds=bounds), \
                    patch.object(stake_detection, "detect", side_effect=[baseline, hybrid]) as detector:
                result = stake_detection.detect_with_rescue(volume, 20., [], [], rescue,
                                                            progress=lambda _: None, advance=lambda _: None)
            self.assertIs(result, hybrid if use_hybrid else baseline)
            self.assertNotIn("rescue", detector.call_args_list[0].kwargs)
            self.assertIs(detector.call_args_list[1].kwargs["rescue"], rescue)

    def test_segformer_rescue_uses_visible_pixels_at_edge(self):
        y, x = np.ogrid[:60, :70]
        frame = np.uint8(20+100*((y-9)**2+(x-32)**2 <= 10**2))
        volume = np.broadcast_to(frame, (3, *frame.shape))
        valid_masks = []

        def predict(patch, valid):
            valid_masks.append(valid)
            return (patch > 70).astype(float)

        hit = stake_detection._neural_observe(volume, 1, [9., 32.], [10., 10.], predict)
        self.assertIsNotNone(hit)
        self.assertFalse(valid_masks[0].all())
        np.testing.assert_allclose(hit["center"], [9, 32], atol=.5)

    @patch.object(stake_detection, "TRACK_STEP", 5)
    def test_spline_replaces_isolated_center_and_radius_outliers(self):
        vol, cy = scan()
        observe = stake_detection._observe
        for field in ("center", "radii"):
            with self.subTest(field=field):
                def spurious(volume, z, ex, predicted=None, *, reasons=None):
                    hit = observe(volume, z, ex, predicted, reasons=reasons)
                    if hit and z == 18:
                        hit[field] = (hit[field]+[3.5, 0.] if field == "center"
                                      else hit[field]*1.4)
                    return hit

                with patch.object(stake_detection, "_observe", side_effect=spurious):
                    model, diag = detect(vol, 2, examples())
                self.assertEqual(diag["rejected_z"], [18])
                self.assertEqual(diag["review_z"], 18)
                self.assertEqual(diag["covered_z"], [0, 32])
                center, radii, _ = stake.geometry_at(model, 18)
                np.testing.assert_allclose(center, [cy[18], 35+.08*18], atol=1.)
                np.testing.assert_allclose(radii, [8, 12], atol=1.)

    def test_validation(self):
        vol, _ = scan()
        for pitch, ts, margin in [(0, examples(), 0), (1, [], 0),
                                  (1, examples(), -1), (2, [dict(examples()[0],
                                                                 patch=np.zeros((8, 8)))], 0)]:
            with self.assertRaises(ValueError):
                detect(vol, pitch, ts, margin_um=margin)

    def test_circle_fallback_builds_a_connected_mask(self):
        y, x = np.ogrid[:100, :100]
        frame = np.asarray(10 + 90*((y-48)**2+(x-50)**2 <= 20**2), dtype=np.float32)
        volume = np.broadcast_to(frame, (201, *frame.shape))
        observe = stake_detection._observe
        def lose_local(volume, z, ex, predicted=None, *, reasons=None):
            if predicted is not None:
                reasons.append("synthetic template tracking failure")
                return None
            return observe(volume, z, ex, predicted, reasons=reasons)
        with patch.object(stake_detection, "_observe", side_effect=lose_local):
            model, diagnostics = detect(volume, 1., examples())
        self.assertEqual(diagnostics["method"], "circular_edge")
        self.assertEqual(diagnostics["covered_z"], [0, 200])
        self.assertEqual(model["nodes"][0][0], 0)
        self.assertEqual(model["nodes"][-1][0], 200)
        self.assertEqual(len(model["ellipses"]), len(model["nodes"]))
        self.assertTrue(stake.inside(model, 100, 48, 50))
        self.assertNotIn("preview_anchors", diagnostics)
        with TemporaryDirectory() as folder:
            write_project(folder, dict(version=2, source="raw.tif", shape=list(volume.shape),
                                       talles=[], racines=[], brouillon=None,
                                       tuteurs=[dict(model, voxel_um=1.)]))
            saved = read_project(folder)["tuteurs"][0]
            self.assertEqual(saved["nodes"], model["nodes"])
            self.assertEqual(saved["voxel_um"], 1.)
