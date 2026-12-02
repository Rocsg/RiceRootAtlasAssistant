import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import tifffile

from rice_root_atlas_assistant.population import (
    POPULATION, add_plant, create_population, read_population, relocate_tiff,
    set_reference_threshold, update_metadata,
)
from rice_root_atlas_assistant.project import MANIFEST, apply_pending_refit, read_project


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.base = Path.cwd() / f".population-test-{uuid4().hex}"
        self.base.mkdir()
        self.addCleanup(shutil.rmtree, self.base)
        self.root = self.base / "experiment"
        create_population(self.root)

    def image(self, path, shape=(5, 6, 7)):
        tifffile.imwrite(path, np.arange(np.prod(shape), dtype="uint16").reshape(shape),
                         photometric="minisblack")
        return path

    def manifest(self, folder, image, **extra):
        folder.mkdir(exist_ok=True)
        state = dict(version=1, shape=[5, 6, 7], source=str(image), talles=[[1, 2, 3]],
                     brouillon=None, racines=[], custom={"vendor": [42]}, reseau_departs=17)
        state.update(extra)
        path = folder / MANIFEST
        path.write_text(json.dumps(state, indent=2))
        return path

    def test_move_index_with_internal_and_external_images(self):
        a = self.image(self.root / "shared.tif")
        b = self.image(self.base / "external.tiff")
        for label, image in (("Témoin 1", a), ("Lot/2", b)):
            add_plant(self.root, image, label, {"treatment": "wet"})
        self.assertEqual(len(list(self.root.rglob("shared.tif"))), 1)
        b.unlink()
        moved = self.root.rename(self.base / "moved")
        plants = read_population(moved)["plants"]
        self.assertEqual([p["id"] for p in plants], ["Témoin 1", "Lot/2"])
        for p in plants:
            project = moved / p["project"]
            state = read_project(project)
            self.assertEqual(state["version"], 2)
            self.assertFalse(Path(state["source"]).is_absolute())
            internal = (project / state["source"]).resolve()
            self.assertTrue(internal.is_relative_to(moved))
            self.assertEqual(tifffile.imread(internal).shape, tuple(state["shape"]))

    def test_copy_all_project_assets_and_backup_original_bytes(self):
        old = self.base / "archive"
        old.mkdir()
        image = self.image(old / "stack.tif")
        path = self.manifest(old, image)
        original = path.read_bytes()
        (old / "model.pt").write_bytes(b"checkpoint")
        plant = add_plant(self.root, path, "archive", {})
        copied = self.root / plant["project"]
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((copied / "model.pt").read_bytes(), b"checkpoint")
        self.assertEqual(next(copied.glob("*.avant-population-*.json")).read_bytes(), original)
        expected = json.loads(original)
        expected["source"] = image.name
        expected["version"] = 2
        self.assertEqual(json.loads((copied / MANIFEST).read_text()), expected)
        self.assertEqual(len(list(copied.glob("*.tif"))), 1)

    def test_existing_portable_project_registered_in_place_unchanged(self):
        image = self.image(self.root / "shared.tif")
        path = self.manifest(self.root / "existing", "../" + image.name, version=2)
        original = path.read_bytes()
        plant = add_plant(self.root, path, "test", {})
        self.assertEqual(plant["project"], "existing")
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.iterdir()), [path])
        with self.assertRaises(ValueError):
            add_plant(self.root, path, "alias", {})
        with self.assertRaises(ValueError):
            add_plant(self.root, image, "test", {})

    def test_registration_upgrades_relative_v1_project_with_exact_backup(self):
        image = self.image(self.root / "internal.tif")
        path = self.manifest(self.root / "legacy", "../" + image.name)
        original = path.read_bytes()
        add_plant(self.root, path, "legacy", {})
        self.assertEqual(json.loads(path.read_text()), dict(json.loads(original), version=2))
        backup, = path.parent.glob("*.avant-population-*.json")
        self.assertEqual(backup.read_bytes(), original)

    def test_replacement_and_relocation_never_overwrite_another_tiff(self):
        old = self.root / "old"
        path = self.manifest(old, "missing.tif")
        with self.assertRaises(FileNotFoundError):
            add_plant(self.root, path, "repair", {})
        image = self.image(self.base / "stack.tif")
        add_plant(self.root, path, "repair", {}, replacement=image)
        original = (old / image.name).read_bytes()
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            relocate_tiff(self.root, old, self.image(image, (8, 6, 7)))
        self.assertEqual(path.read_bytes(), before)
        self.image(image)
        revised = relocate_tiff(self.root, old, image)
        self.assertEqual((old / image.name).read_bytes(), original)
        self.assertNotEqual(revised, old / image.name)
        self.assertEqual(revised, old / read_project(old)["source"])
        self.assertTrue(any(f.read_bytes() == before for f in old.glob("*.avant-*.json")))

    def test_metadata_patch_preserves_unknown_fields_and_identity(self):
        plant = add_plant(self.root, self.image(self.base / "image.tif"), "id", {"extra": 1})
        path = self.root / POPULATION
        data = read_population(self.root)
        data["experiment"] = {"x": 1}
        data["plants"][0]["future"] = "untouched"
        path.write_text(json.dumps(data))
        record = update_metadata(self.root, "id", {"group": "control"})
        self.assertEqual(record["project"], plant["project"])
        data["plants"][0]["metadata"]["group"] = "control"
        self.assertEqual(read_population(self.root), data)

    def test_optional_population_threshold(self):
        path = self.root / POPULATION
        data = read_population(self.root)
        data["custom"] = "untouched"
        path.write_text(json.dumps(data))
        expected = dict(data, reference_threshold=12.5)
        self.assertEqual(set_reference_threshold(self.root, 12.5), expected)
        self.assertEqual(read_population(self.root), expected)
        for invalid in ("12", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                set_reference_threshold(self.root, invalid)
            self.assertEqual(read_population(self.root), expected)
        self.assertEqual(set_reference_threshold(self.root, None), data)
        self.assertEqual(read_population(self.root), data)
        path.write_text(json.dumps(dict(data, reference_threshold=float("-inf"))))
        with self.assertRaises(ValueError):
            read_population(self.root)

    def test_future_versions_and_malformed_manifests_rejected_unchanged(self):
        path = self.manifest(self.base / "old", "missing", version=3)
        for field in ({"version": 3}, {"version": 1, "talles": [[-1, 0, 0]]}):
            state = json.loads(path.read_text())
            state.update(field)
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                add_plant(self.root, path, "id", {})
            self.assertEqual(list(self.root.iterdir()), [self.root / POPULATION])
        index = self.root / POPULATION
        state = read_population(self.root)
        state["version"] = 2
        index.write_text(json.dumps(state))
        with self.assertRaises(ValueError):
            update_metadata(self.root, "id", {})
        self.assertEqual(json.loads(index.read_text()), state)
        with self.assertRaises(FileExistsError):
            create_population(self.root)

    def test_recursive_import_bad_tiffs_and_escaping_projects_rejected(self):
        image = self.image(self.base / "image.tif")
        ancestor = self.manifest(self.base, image)
        with self.assertRaises(ValueError):
            add_plant(self.root, ancestor, "recursive", {})
        for shape in ((6, 7), (1, 5, 8), (2, 2, 2, 2)):
            with self.assertRaises(ValueError):
                add_plant(self.root, self.image(image, shape), "bad", {})
        self.assertEqual(read_population(self.root)["plants"], [])
        data = read_population(self.root)
        data["plants"] = [dict(id="bad", project="../outside", metadata={})]
        (self.root / POPULATION).write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            read_population(self.root)

    def test_failed_registration_rolls_back_both_new_and_converted_projects(self):
        image = self.image(self.base / "stack.tif")
        path = self.manifest(self.root / "existing", image)
        original = path.read_bytes()
        for source in (path, image):
            with self.assertRaises(ValueError):
                add_plant(self.root, source, "bad", {"invalid_json": float("nan")})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(set(self.root.iterdir()), {path.parent, self.root / POPULATION})
            self.assertFalse(read_population(self.root)["plants"])

    def test_refit_keeps_review_only_for_unchanged_path(self):
        from rice_root_atlas_assistant.center_flow import root_id

        volume = np.zeros((5, 6, 7))
        line = [[1, 2, 3], [2, 2, 3]]
        root = dict(seed=line[0], path=line, raw_path=line, talle=1, type="A", review=True)
        project = self.root / "annotated"
        for shifted in (False, True):
            self.manifest(project, "stack.tif", racines=[root], version=2)
            state = read_project(project)
            (project / "recalcul-splines.json").write_text(json.dumps([root_id(root)]))
            with patch("rice_root_atlas_assistant.spline.fit_preview",
                       return_value=(np.asarray(line) + int(shifted), {})):
                apply_pending_refit(project, state, volume)
            self.assertEqual("review" in read_project(project)["racines"][0], not shifted)
