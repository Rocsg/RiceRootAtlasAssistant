import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QDialog
from qtpy.QtCore import Qt

from rice_root_atlas_assistant.population import POPULATION, add_plant, create_population, read_population
from rice_root_atlas_assistant.population_migrate import BACKUP, migrate_population
from rice_root_atlas_assistant.population_panel import _Descriptors
from rice_root_atlas_assistant.population_scan import (scan_experiment, plan_experiment, scan_selected,
                                                        acquisition_groups, create_linked_atlas)
from rice_root_atlas_assistant.import_review import ImportReview
from rice_root_atlas_assistant.project import MANIFEST, read_project, write_project
from rice_root_atlas_assistant.tiff_properties import voxel_size_um, isotropic_voxel_um
from rice_root_atlas_assistant.workspace import Workspace


class ScanTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.volume = np.zeros((5, 6, 7), np.uint8)

    def stack(self, name, **kwargs):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, self.volume, photometric="minisblack", **kwargs)
        return path

    def test_skip_planes_without_decoding_pixels_or_masking_corrupt_tiffs(self):
        image = self.stack("volume.TIF")
        for i, shape in enumerate([(6, 8), (1, 6, 8), (6, 8, 3)]):
            tifffile.imwrite(self.folder / f"plane{i}.tiff", np.zeros(shape, np.uint8),
                             photometric="rgb" if i == 2 else "minisblack")
        (self.folder / "bad.tif").write_bytes(b"bad")
        with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("pixels decoded")):
            plan = plan_experiment(self.folder)
            self.assertEqual(plan.total, 1)
            entries, issues = scan_selected(plan)
        self.assertEqual([e.source for e in entries], [image])
        self.assertEqual(len(issues), 1)
        self.assertIn("bad.tif", issues[0])

    def test_local_review_thresholds_and_confirmed_exclusions(self):
        self.app = QApplication.instance() or QApplication([])
        images = self.folder / "Images"
        image = self.stack("Images/keep/data.TIF")
        many, dirs = images / "many", images / "dirs"
        many.mkdir()
        dirs.mkdir()
        for i in range(99):
            (many / f"{i}.TIFF").hardlink_to(image)
            (dirs / str(i)).mkdir()
        self.assertFalse(plan_experiment(images).needs_review)
        tifffile.imwrite(many / "plane.tif", self.volume[0])
        self.assertFalse(plan_experiment(images).needs_review)
        (many / "99.TIFF").hardlink_to(image)
        (dirs / "99").mkdir()
        plan = plan_experiment(images)
        self.assertEqual(plan.flagged, {Path("many"), Path("dirs")})
        review = ImportReview(plan)
        self.assertEqual(review.excluded(), ["dirs", "many"])
        review.items[Path("dirs")].setCheckState(0, Qt.Unchecked)
        self.assertEqual(review.excluded(), ["many"])
        # A manifest outside the excluded branch must not reintroduce its TIFF.
        project = images / "ref"
        project.mkdir()
        write_project(project, dict(version=1, source="../many/99.TIFF", shape=[5, 6, 7],
                                    racines=[], talles=[], brouillon=None))
        entries, issues = scan_selected(plan_experiment(images), review.excluded())
        self.assertFalse(issues)
        self.assertEqual([entry.source for entry in entries], [image])
        dest = self.folder / "Atlas"
        create_population(dest, images=images, excluded_folders=review.excluded())
        self.assertEqual(read_population(dest)["import_excluded_folders"], ["many"])
        review.close()

    def test_global_review_threshold_without_any_large_single_folder(self):
        source = self.stack("0/0.tif")
        for i in range(20):
            group = self.folder / str(i)
            group.mkdir(exist_ok=True)
            for j in range(50):
                path = group / f"{j}.tif"
                if path != source:
                    path.hardlink_to(source)
        tifffile.imwrite(group / "extra-plane.tif", self.volume[0])
        self.assertFalse(plan_experiment(self.folder).needs_review)
        (group / "50.tif").hardlink_to(source)
        plan = plan_experiment(self.folder)
        self.assertEqual(plan.total, 1001)
        self.assertTrue(plan.needs_review)
        self.assertFalse(plan.flagged)
        with patch.object(ImportReview, "exec_", return_value=QDialog.Rejected), \
                patch("rice_root_atlas_assistant.workspace.scan_selected") as scan:
            self.app = QApplication.instance() or QApplication([])
            host = Workspace(ViewerModel())
            self.assertIsNone(host.review_import(self.folder))
            scan.assert_not_called()
            host.close()

    def test_create_sibling_atlas_and_cancel(self):
        self.app = QApplication.instance() or QApplication([])
        a = self.stack("Images/wet/A/scan.TIF", imagej=True, metadata={"axes":"ZYX", "unit":"um", "spacing":3},
                       resolution=(2, 4))
        self.stack("Images/dry/B/scan.tiff")
        images = self.folder / "Images"
        atlas = self.folder / "Atlas"
        before = set(images.rglob("*"))
        host = Workspace(ViewerModel())
        self.addCleanup(host.close)
        with patch("rice_root_atlas_assistant.workspace.QFileDialog.getExistingDirectory",
                   return_value=str(images)), patch(
                   "rice_root_atlas_assistant.workspace.QInputDialog.getText",
                   side_effect=[("", False), ("Atlas", True), ("Atlas", True)]), patch(
                   "rice_root_atlas_assistant.workspace.QInputDialog.getItem",
                   side_effect=[("Not specified (set later)", True), ("TILLER-MAZE", True)]), patch.object(_Descriptors, "exec_",
                   side_effect=[QDialog.Rejected, QDialog.Accepted]):
            host.population_from_folder()
            self.assertFalse(atlas.exists())
            host.population_from_folder()
            self.assertFalse(atlas.exists())
            host.population_from_folder()
        self.assertEqual(set(images.rglob("*")), before)
        self.assertFalse(list(atlas.rglob("*.tif*")))
        pop = read_population(atlas)
        self.assertEqual((pop["version"], pop["image_folder"]), (2, "Images"))
        plants = pop["plants"]
        self.assertEqual(len(plants), 2)
        self.assertTrue(all(p["metadata"]["protocol"] == "TILLER-MAZE" for p in plants))
        cards = host.dashboard.cards
        self.assertIn("0.5 × 0.25 × 3 µm", cards.item(1).text())
        self.assertIn("Voxel: not specified", cards.item(0).text())
        p = next(p for p in plants if p["id"] == "wet/A/scan")
        state = read_project(atlas / p["project"])
        self.assertEqual((atlas / p["project"] / state["source"]).resolve(), a)
        self.assertEqual(state["voxel_size_um"], {"x": .5, "y": .25, "z": 3.})
        dest = self.folder / "result.csv"
        host.dashboard.export_csv(dest)
        with dest.open(encoding="utf-8-sig") as f:
            rows = {r["id"]:r for r in csv.DictReader(f)}
        self.assertEqual(rows[p["id"]]["voxel_z_um"], "3.0")
        self.assertEqual(rows["dry/B/scan"]["voxel_x_um"], "")

    def test_partial_calibration_and_units(self):
        image = self.stack("nano.tif", imagej=True, resolution=(.1,.05),
                           metadata={"axes":"ZYX","unit":"nm"})
        self.assertEqual(voxel_size_um(image), {"x": .01, "y": .02})
        image = self.stack("cm.tif", resolution=(10000,5000), resolutionunit="CENTIMETER")
        self.assertEqual(voxel_size_um(image), {"x":1., "y":2.})

    def test_import_existing_plant_without_copying_its_source(self):
        source = self.stack("Images/annotated/stack.tif")
        images = self.folder / "Images"
        atlas = self.folder / "Atlas"
        write_project(source.parent, dict(version=2, source=source.name, shape=list(self.volume.shape),
                                        racines=[], talles=[], brouillon=None))
        create_population(atlas, images=images)
        with self.assertRaises(FileExistsError):
            create_population(atlas, images=images)
        record = add_plant(atlas, source.parent / MANIFEST, "existing", {})
        project = atlas / record["project"]
        self.assertEqual((project / read_project(project)["source"]).resolve(), source)
        self.assertTrue(source.is_file())
        self.assertFalse(list(project.rglob("*.tif")))

    def test_migrate_population_preserves_project_files_and_rolls_back_on_error(self):
        source = self.stack("Images/specimen/stack.tif")
        images = self.folder / "Images"
        atlas = self.folder / "Atlas"
        create_population(images)
        for ident in ("A", "B"):
            add_plant(images, source, ident, {"genotype": ident})
        original_population = read_population(images)
        originals = {}
        for record in original_population["plants"]:
            project = images / record["project"]
            (project / "cache").mkdir()
            (project / "cache" / "data.bin").write_bytes(b"cache")
            originals[project.name] = (project / MANIFEST).read_bytes()
        def fail_on_second_project(project, state):
            if project.name == original_population["plants"][1]["project"]:
                raise OSError("test failure")
            write_project(project, state)

        with patch("rice_root_atlas_assistant.population_migrate.write_project",
                   side_effect=fail_on_second_project):
            with self.assertRaisesRegex(OSError, "test failure"):
                migrate_population(images, atlas)
        self.assertFalse(atlas.exists())
        self.assertEqual(read_population(images), original_population)
        for name, manifest in originals.items():
            self.assertEqual((images / name / MANIFEST).read_bytes(), manifest)
        migrate_population(images, atlas)
        self.assertEqual(set(images.iterdir()), {source.parent})
        self.assertEqual(read_population(atlas), dict(original_population, version=2, image_folder="Images"))
        for name, manifest in originals.items():
            project = atlas / name
            self.assertEqual((atlas / BACKUP / name / MANIFEST).read_bytes(), manifest)
            self.assertEqual((project / read_project(project)["source"]).resolve(strict=True), source)
            self.assertEqual((project / "cache" / "data.bin").read_bytes(), b"cache")

    def test_ome_physical_sizes_and_isotropy(self):
        image = self.stack("ome.tif", ome=True, metadata={
            "axes":"ZYX", "PhysicalSizeX":500., "PhysicalSizeXUnit":"nm",
            "PhysicalSizeY":.0005, "PhysicalSizeYUnit":"mm",
            "PhysicalSizeZ":.5, "PhysicalSizeZUnit":"µm"})
        self.assertEqual(voxel_size_um(image), {"x":.5, "y":.5, "z":.5})
        self.assertEqual(isotropic_voxel_um({"x":.5,"y":.5,"z":.5}),.5)
        self.assertIsNone(isotropic_voxel_um({"x":.5,"y":.5}))
        self.assertIsNone(isotropic_voxel_um({"x":.4995,"y":.5,"z":.5005}))
        self.assertIsNone(isotropic_voxel_um({"x":float("nan"),"y":.5,"z":.5}))

    def test_sibling_atlas_groups_and_moves_without_copying(self):
        images = self.folder / "experiment" / "Images"
        for label in ("K28", "T377"):
            for role in ("Archi", "Junction_HR", "Lowarea_HR"):
                self.stack(f"experiment/Images/{label}/{role}/stack.tif")
        before = set(images.rglob("*"))
        entries, issues = scan_experiment(images)
        self.assertFalse(issues)
        groups = acquisition_groups(images, entries)
        atlas = images.parent / "Atlas"
        create_linked_atlas(images, atlas, groups, protocol="MAZE")
        self.assertEqual(before, set(images.rglob("*")))
        self.assertFalse(list(atlas.rglob("*.tif")))
        with self.assertRaises(FileExistsError):
            create_linked_atlas(images, atlas, groups)
        atlas = images.parent.rename(self.folder / "moved") / "Atlas"
        plants = read_population(atlas)["plants"]
        self.assertEqual([p["id"] for p in plants], ["K28", "T377"])
        for p in plants:
            self.assertEqual(p["metadata"].get("protocol"), "MAZE")
            for role, relative in dict(Archi=p["project"], **p["associated"]).items():
                project = atlas / relative
                src = project / read_project(project)["source"]
                self.assertEqual(src.resolve(strict=True), atlas.parent/"Images"/p["id"]/role/"stack.tif")

    def test_scan_prefers_projects_reports_bad_files_and_skips_nested_population(self):
        image = self.stack("data/test.tif")
        for name in ("work", "backup"):
            project = self.folder / name
            project.mkdir()
            write_project(project, dict(version=1, source=str(image), shape=list(self.volume.shape),
                                        racines=[], talles=[], brouillon=None))
        self.stack("other/pop/skip.tif")
        (self.folder / "other/pop" / POPULATION).touch()
        (self.folder / "bad.tif").write_bytes(b"bad")
        with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("pixels decoded")):
            entries, issues = scan_experiment(self.folder)
        self.assertEqual({e.identifier for e in entries}, {"work","backup"})
        self.assertTrue(all(e.conflict for e in entries))
        self.assertEqual(len(issues),1)
