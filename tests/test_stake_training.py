import json
import os
from pathlib import Path
import shutil
from threading import Event
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import tifffile

from rice_root_atlas_assistant import shared_model, stake, stake_examples as ex, stake_training as lib
from rice_root_atlas_assistant.population import create_population, POPULATION
from rice_root_atlas_assistant.project import read_project, write_project, MANIFEST


def annotation(zs=(1, 7), **extra):
    ellipses = [dict(z=z, axes=[[1, 0], [0, 1]], radii=[6, 6]) for z in zs]
    return dict(axes=ellipses[0]["axes"], radii=ellipses[0]["radii"],
                nodes=[[z, 18, 19] for z in zs], ellipses=ellipses, **extra)


class StakeTrainingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd()/f".stake-test-{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.library = self.root/"library"
        self.pop = self.root/"population"
        self.index = create_population(self.pop)
        self.projects = []
        yy, xx = np.ogrid[:39, :39]
        self.disk = (yy-18)**2 + (xx-19)**2 <= 6**2

    def project(self, name, models):
        folder = self.pop/name
        folder.mkdir()
        volume = np.zeros((9, 39, 39), np.uint16)
        volume[:] = 700 + 1900*self.disk + np.arange(39)
        tifffile.imwrite(folder/"raw.tif", volume, photometric="minisblack", compression="deflate")
        write_project(folder, dict(version=2, source="raw.tif", shape=list(volume.shape),
                                   talles=[], racines=[], brouillon=None, tuteurs=models,
                                   physical_settings_v1=True, spline_settings_um=[2, 1000, 35]))
        self.projects.append(folder)
        return folder

    def register(self, n=2):
        for i in range(n):
            plant = self.project(f"plant{i}", [annotation()])
            self.index["plants"].append(dict(id=str(i), project=plant.name, metadata={}))
        (self.pop/POPULATION).write_text(json.dumps(self.index))
        return shared_model.register(self.pop, self.library)

    def test_absence_survives_reload_excludes_mask_and_training_context(self):
        absent = stake.update_absent_ranges([[2, 3]], 4, 5, absent=True)
        absent = stake.update_absent_ranges(absent, 2, 2, absent=False)
        self.assertEqual(absent, [[3, 5]])
        marks = dict(missing=[4], present=[2, 6], fixed=[])
        project = self.project("plant", [annotation((1, 4, 7), origin="wizard",
                                                   validated=True, absent_z=absent, absence_marks=marks)])
        model = read_project(project)["tuteurs"][0]
        self.assertEqual(model["absent_z"], [[3, 5]])
        self.assertEqual(model["absence_marks"], marks)
        np.testing.assert_array_equal(stake.inside(model, np.arange(1, 8), 18, 19),
                                      [True, True, False, False, False, True, True])
        self.assertEqual([z for z, *_ in ex.sections(model)], [1, 7])
        planes = []

        def plane(z):
            planes.append(z)
            return np.full((39, 39), z, dtype=np.float32)

        block = ex.context_patch(plane, (9, 39, 39), 1, [18, 19], [1, 1], 1, absent_z=absent)
        self.assertEqual(planes, [0, 1, 2])
        self.assertEqual(block[-1, 24, 24], 2.)

    def test_one_click_trains_segformer_and_activates(self):
        stop, report = Event(), Mock()
        key = uuid4().hex
        with patch.object(lib, "train_candidate", return_value={"id": key}) as train, \
                patch.object(lib, "activate") as activate:
            lib.train_and_activate(self.library, ["population"], cancelled=stop, progress=report)
            train.assert_called_once_with(self.library, ["population"], segformer=True,
                                          cancelled=stop, progress=report)
            activate.assert_called_once_with(self.library, key, cancelled=stop)
            self.assertIn("activated", report.call_args.args[0])

    def test_one_click_does_not_activate_after_failure_or_cancellation(self):
        for error in (ValueError("Invalid training data"), None):
            with self.subTest(error=error):
                stop, report = Event(), Mock()

                def train(*args, **kwargs):
                    if error:
                        raise error
                    stop.set()
                    return {"id": uuid4().hex}

                with patch.object(lib, "train_candidate", side_effect=train), \
                        patch.object(lib, "activate") as activate:
                    with self.assertRaisesRegex(ValueError, "Invalid training data|cancelled"):
                        lib.train_and_activate(self.library, ["population"], cancelled=stop, progress=report)
                    activate.assert_not_called()
                    report.assert_not_called()

    def test_extract_and_exact_material_override_without_project_changes(self):
        self.index.update(version=2, image_folder="raw-images")
        p = self.project("main", [annotation((1, 4, 7), origin="wizard", validated=True,
                                             margin_um=2., material="Bamboo"),
                                  annotation(origin="wizard"), annotation(uncertain=True)])
        a = self.project("associated", [annotation()])
        self.index["plants"].append(dict(id="p", project=p.name, metadata={},
                                         associated={"Junction_HR": a.name}))
        key = self.register(1)
        before = [(f/MANIFEST).read_bytes() for f in self.projects]
        rows = ex.material_labels(self.library, [key])
        self.assertEqual([r[2] for r in rows], ["bamboo", "unknown", "unknown"])
        ex.save_material_labels(self.library, {rows[1][0]: "Carbon"})
        samples = ex.extract(self.library, [key], lambda _: None, lambda: None)
        main = [e for e in samples if e.project == "main"]
        self.assertEqual([e.z for e in main if e.measured], [1, 4, 7])
        self.assertEqual({e.material for e in main}, {"bamboo"})
        self.assertEqual({e.annotation for e in main}, {0})
        self.assertAlmostEqual(main[0].radius_um, 10.)  # 6 voxels * 2 µm minus accepted margin.
        self.assertGreater(main[0].patch[24, 24], 2500)  # Original raw TIFF, not noise or display.
        extra = [e for e in samples if e.project == "associated"]
        self.assertEqual(len(extra), 5)
        self.assertEqual({e.material for e in extra}, {"carbon"})
        self.assertEqual({e.plant for e in extra}, {main[0].plant})
        train, held = lib.split_by_plant(samples)
        self.assertTrue(all(e.measured for e in held))
        self.assertFalse({e.plant for e in train} & {e.plant for e in held})
        self.assertEqual(before, [(f/MANIFEST).read_bytes() for f in self.projects])

    def test_crop_physical_pixel_grid_and_augmentation(self):
        ramp = np.broadcast_to(np.arange(100), (100, 100))
        p, m, radius = ex.sample(ramp, [50, 50], np.diag([16., 64.]), [4., 2.])
        self.assertAlmostEqual(radius, 16.)  # physically circular despite anisotropic pixels
        self.assertAlmostEqual(float(np.diff(p[24]).mean()), 3*radius/ex.SIZE/2, places=5)
        np.testing.assert_array_equal(m, m.T)
        self.assertIsNone(ex.sample(ramp, [0, 0], np.eye(2), [1, 1]))
        scaled = (p-p.min())/(p.max()-p.min())
        aug = list(lib.augment(scaled, m))
        self.assertEqual(len(aug), 4)
        for i, (q, mask) in enumerate(aug):
            np.testing.assert_array_equal(mask, np.rot90(m, i))
            self.assertTrue(np.all((q >= 0) & (q <= 1)))
        self.assertGreater(np.count_nonzero(aug[1][0] == 1), np.count_nonzero(scaled == 1))

    def test_wizard_margin_uses_detection_calibration(self):
        model = annotation(origin="wizard", validated=True, margin_um=2., voxel_um=4.)
        z, center, matrix, measured = next(ex.sections(model, voxel_um=2.))
        self.assertTrue(measured)
        np.testing.assert_allclose(matrix, np.diag([5.5**2, 5.5**2]))
        self.assertNotEqual(ex._annotation_key(("a", "b"), "plant", {"source": "raw"}, model),
                            ex._annotation_key(("a", "b"), "plant", {"source": "raw"},
                                               dict(model, voxel_um=2.)))

    def test_extract_imagej_contiguous_single_page_stack(self):
        key = self.register(2)
        path = self.projects[0]/"raw.tif"
        volume = np.zeros((9, 39, 39), np.uint16)
        volume[:] = 700 + 1900*self.disk + np.arange(39)
        volume += np.arange(len(volume), dtype=np.uint16)[:, None, None] * 100
        tifffile.imwrite(path, volume, imagej=True, truncate=True, metadata={"axes": "ZYX"})
        with tifffile.TiffFile(path) as tif:
            self.assertEqual(len(tif.series[0].pages), 1)
            self.assertEqual(tif.series[0].shape, volume.shape)
        original = path.read_bytes()
        samples = ex.extract(self.library, [key], lambda _: None, lambda: None)
        first = [e for e in samples if e.project == self.projects[0].name]
        self.assertEqual([e.z for e in first], [1, 2, 4, 6, 7])
        self.assertAlmostEqual(first[-1].patch[24, 24] - first[0].patch[24, 24], 600.)
        self.assertEqual(path.read_bytes(), original)
        result = lib.train_candidate(self.library, [key])
        self.assertGreater(result["train_planes"], 0)
        self.assertIsNone(lib.active_id(self.library))

    def test_partial_disk_and_context_are_usable_without_fabricated_targets(self):
        y, x = np.indices((39, 39))
        image = 50 + 200*((y-18)**2 + (x-3)**2 <= 6**2) + x
        patch, mask, radius, valid = ex.sample(
            image, [18, 3], np.diag([36., 36.]), [1., 1.], include_valid=True)
        self.assertAlmostEqual(radius, 6.)
        self.assertTrue((~valid).any())
        self.assertGreater(np.count_nonzero(mask & valid), .6*mask.sum())
        np.testing.assert_array_equal(patch[valid], ex.sample(
            image, [18, 3], np.diag([36., 36.]), [1., 1.])[0][valid])
        self.assertGreater(patch[~valid].max(), patch[~valid].min())
        self.assertIsNone(ex.sample(image, [0, 0], np.diag([36., 36.]), [1., 1.]))

        # Validation Dice must ignore the unobserved, reflected part of the patch.
        predicted = mask.copy()
        predicted[~valid] = ~predicted[~valid]
        example = ex.Example(("pop", "plant"), "plant", 0, 1, True, "unknown",
                             radius, patch, mask, valid)
        scores = lib._evaluate([example], [(patch, predicted, radius, "unknown")], None, lambda: None)
        self.assertAlmostEqual(scores["template_dice"], 1.)

    def test_immutable_versions_manual_activation_and_prediction(self):
        key = self.register(4)
        with patch.dict(os.environ, RICE_ATLAS_LIBRARY=str(self.library)):
            self.assertEqual(lib.load_active_templates(), [])
            self.assertIsNone(lib.load_active_segmenter())
            first = lib.train_candidate(self.library, [key], learned=True)
            self.assertEqual(lib.load_active_templates(), [])
            self.assertEqual(len(first["train_plants"]), 3)
            self.assertEqual(first["scores"]["measured_planes"], 2)
            self.assertGreater(first["scores"]["segmenter_dice"], .9)
            self.assertGreater(first["scores"]["template_dice"], .95)
            lib.activate(self.library, first["id"])
            templates = lib.load_active_templates()
            self.assertTrue(templates)
            for t in templates:
                self.assertEqual(set(t), {"patch", "material", "radius_um"})
                self.assertTrue(isinstance(t["radius_um"], float))
                self.assertAlmostEqual(t["radius_um"], 12.)
                self.assertEqual(t["material"], "unknown")
                self.assertEqual(t["patch"].shape, (ex.SIZE, ex.SIZE))
            predict = lib.load_active_segmenter()
            # Raw crop from a different XY grid at the same physical field of view.
            raw = tifffile.imread(self.projects[0]/"raw.tif")[1, 9:28, 10:29]
            prob = predict(raw)
            self.assertEqual(prob.shape, raw.shape)
            self.assertEqual(prob.dtype, np.float32)
            self.assertGreater(prob[9, 9], .8)
            self.assertLess(prob[0, 0], .2)
            second = lib.train_candidate(self.library, [key])
            self.assertEqual(lib.active_id(), first["id"])
            lib.activate(self.library, second["id"])
            self.assertIsNone(lib.load_active_segmenter())
            self.assertEqual(len(lib.versions()), 2)
            lib.activate(self.library, first["id"])
            self.assertTrue(callable(lib.load_active_segmenter()))
            lib.deactivate()
            self.assertEqual(lib.load_active_templates(), [])
            self.assertIsNone(lib.load_active_segmenter())
            self.assertEqual(len(lib.versions()), 2)
            sources = json.loads((self.library/"stake-models"/"versions"/first["id"]/
                                  "examples.json").read_text())
            self.assertEqual(len(sources), first["train_planes"]+2)
            center_versions = shared_model.versions(self.library)
            self.assertEqual(center_versions, [])

    def test_insufficient_data_and_cancel_never_publish(self):
        key = self.register(1)
        with self.assertRaisesRegex(ValueError, "two distinct plants"):
            lib.train_candidate(self.library, [key])
        cancel = Event()
        cancel.set()
        with self.assertRaisesRegex(ValueError, "cancelled"):
            lib.train_candidate(self.library, [key], cancelled=cancel)
        self.assertEqual(lib.versions(self.library), [])
        self.assertEqual(lib.load_active_templates(self.library), [])
        self.assertFalse(ex.accepted(dict(nodes=[[1, 2, 3]], validated=True)))
        self.assertFalse(ex.accepted(annotation(origin="wizard", validated=False)))
        self.assertFalse(ex.accepted(annotation(origin="wizard", validated=True, uncertain=True)))
        mixed = annotation(origin="wizard", validated=True)
        mixed["ellipses"][1]["uncertain"] = True
        self.assertFalse(ex.accepted(mixed))
