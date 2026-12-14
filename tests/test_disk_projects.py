import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile
from qtpy.QtWidgets import QApplication, QMessageBox
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest

from rice_root_atlas_assistant import admin, disk_panel, disk_projects as dp
from rice_root_atlas_assistant.disk_inventory import PROJECTS, scan_disks
from rice_root_atlas_assistant.population import POPULATION, read_population, source_allowed
from rice_root_atlas_assistant.project import MANIFEST


class DiskProjectsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.disk = self.root / "SUNRICE_00_4TB"
        self.raw = self.disk / "2023-1200_Maze_Pop16"
        self.source = self.raw / "Specimen_01/scan.tif"
        self.source.parent.mkdir(parents=True)
        tifffile.imwrite(self.source, np.zeros((3, 5, 6), np.uint8), photometric="minisblack")
        self.old = self.disk / PROJECTS / "2023-12_Maze_Pop16"
        self.plant = self.old / "plant"
        self.plant.mkdir(parents=True)
        self.manifest = self.plant / MANIFEST
        self.manifest.write_text(json.dumps(dict(version=2, source="../../Images/Specimen_01/scan.tif",
                                                 shape=[3, 5, 6], custom="preserved")))
        (self.old / POPULATION).write_text(json.dumps(dict(type="population", version=2, image_folder="Images",
              plants=[dict(id="specimen", project="plant", metadata={})])))
        for obj, attr, value in [(admin, "is_admin", True), (dp, "mounted_disk", (1, 2)),
                                 (disk_panel, "mounted_disk", (1, 2)), (disk_panel, "inventory_root", self.root)]:
            p = patch.object(obj, attr, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_ambiguous_match_never_attached(self):
        other = self.disk / "other" / self.source.relative_to(self.raw)
        other.parent.mkdir(parents=True)
        other.hardlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "2 complete"):
            dp.match_population(self.old, [self.raw.name, "other"])
        self.assertFalse(list(self.old.glob(".before*")))

    def test_mounted_training_inventory_includes_both_population_layouts(self):
        nested = self.disk / PROJECTS / self.raw.name / "populations" / "Nested"
        nested.mkdir(parents=True)
        (nested / POPULATION).write_text((self.old / POPULATION).read_text())
        offline = self.root / "SUNRICE_02_2TB" / PROJECTS / "Offline"
        offline.mkdir(parents=True)
        (offline / POPULATION).write_text("{}")
        with patch.object(dp, "scan_disks", side_effect=lambda root: scan_disks(
                root, mounted=lambda path: path == self.disk)):
            folders, issues = dp.mounted_populations(self.root)
        self.assertCountEqual(folders, [self.old, nested])
        self.assertEqual(issues, [])

    def test_inventory_continues_after_bad_tiffs_among_sidecars(self):
        self.app = QApplication.instance() or QApplication([])
        mixed = self.disk / "000_mixed"
        mixed.mkdir()
        for name, content in [("empty.tif", b""), ("fake.TIFF", b"not an image"),
                              ("shape.roi", b"roi"), ("data.csv", b"a,b")]:
            (mixed / name).write_bytes(content)
        (mixed / "volume.tif").hardlink_to(self.source)
        with patch.object(disk_panel, "scan_disks", side_effect=lambda root: scan_disks(root, mounted=lambda _: True)), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            panel = disk_panel.DiskPanel()
            panel.refresh()
            panel.begin()
            deadline = monotonic() + 10
            while panel.running and monotonic() < deadline:
                self.app.processEvents()
                sleep(.01)
            self.assertIn("Finished 2 campaigns", panel.progress.text())
            self.assertEqual(len(panel.issues), 2)
            for name in ("empty.tif", "fake.TIFF"):
                self.assertIn(str(mixed / name), panel.progress.text())
            self.assertEqual(dp.read_index(self.disk / PROJECTS / mixed.name), ["volume.tif"])
            self.assertEqual(dp.read_index(self.disk / PROJECTS / self.raw.name), ["Specimen_01/scan.tif"])
            panel.close()

    def test_folded_tree_selection_filters_mosaic_recursively(self):
        self.app = QApplication.instance() or QApplication([])
        folder = self.disk / PROJECTS / self.raw.name
        folder.mkdir()
        (folder / dp.INDEX).write_text(json.dumps(dict(version=1, volumes=[
            "direct.tif", "A/one.tif", "A/sub/two.tif", "AB/three.tif"])))
        (self.root / "SUNRICE_02_2TB").mkdir()
        with patch.object(disk_panel, "scan_disks", side_effect=lambda root: scan_disks(root, mounted=lambda _: True)):
            panel = disk_panel.DiskPanel()
            self.addCleanup(panel.close)
            panel.resize(640, 800)
            panel.show()
            panel.refresh()
            self.app.processEvents()
            tree = panel.tree
            disk = tree.topLevelItem(0)
            self.assertTrue(disk.isExpanded())
            self.assertFalse(tree.topLevelItem(1).isExpanded())
            campaign = next(disk.child(i) for i in range(disk.childCount())
                            if disk.child(i).text(0) == self.raw.name)
            def click(item):
                QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=tree.visualItemRect(item).center())
                self.app.processEvents()
            click(campaign)
            self.assertFalse(campaign.isExpanded())
            self.assertEqual(panel.cards.count(), 4)
            campaign.setExpanded(True)
            sub = campaign.child(0)
            click(sub)
            self.assertFalse(sub.isExpanded())
            self.assertEqual([panel.cards.item(i).data(Qt.UserRole)[2] for i in range(panel.cards.count())],
                             ["A/one.tif", "A/sub/two.tif"])
            sub.setExpanded(True)
            click(sub.child(0))
            self.assertEqual(panel.cards.count(), 1)
            click(campaign)
            self.assertEqual(panel.cards.count(), 4)

    def test_disk_scan_then_attach_and_reopen(self):
        original = self.manifest.read_bytes()
        self.app = QApplication.instance() or QApplication([])
        with patch.object(disk_panel, "scan_disks", side_effect=lambda root: scan_disks(root, mounted=lambda _: True)), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            open_plant = Mock(return_value=None)
            panel = disk_panel.DiskPanel(open_project=open_plant)
            panel.refresh()
            panel.begin()
            deadline = monotonic() + 10
            while panel.running and monotonic() < deadline:
                self.app.processEvents()
                sleep(.01)
            self.assertIn("Finished 1 campaigns", panel.progress.text())
            self.assertEqual(self.manifest.read_bytes(), original)
            row = panel.tree.topLevelItem(0).child(0)
            if row.text(0) != self.raw.name:
                row = panel.tree.topLevelItem(0).child(1)
            panel.tree.setCurrentItem(row)
            volume = panel.cards.item(0)
            self.assertIn("Existing project", volume.toolTip())
            with patch.object(QMessageBox, "exec_", return_value=QMessageBox.Cancel):
                panel.activate(volume, 0)
            open_plant.assert_not_called()
            with patch.object(QMessageBox, "exec_", return_value=QMessageBox.Yes):
                panel.activate(volume, 0)
            open_plant.assert_called_once_with(self.plant)
            backup, = self.old.glob(".before-disk-attachment-*")
            self.assertEqual((backup / "plant" / MANIFEST).read_bytes(), original)
            state = json.loads(self.manifest.read_bytes())
            self.assertEqual((self.plant / state["source"]).resolve(), self.source)
            self.assertEqual(state["custom"], "preserved")
            self.assertTrue(source_allowed(self.old, read_population(self.old), self.source))
            self.assertEqual(len(list(self.disk.rglob("*.tif"))), 1)
            panel.close()
