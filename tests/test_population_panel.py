import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QApplication, QDialog, QListWidget

from rice_root_atlas_assistant import population_panel as ui
from rice_root_atlas_assistant.population import add_plant, create_population, read_population
from rice_root_atlas_assistant.project import MANIFEST, read_project, write_project


class PopulationPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        scratch = TemporaryDirectory(dir=".")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.folder = self.root / "population"
        create_population(self.folder)
        self.tiff = self.root / "scan.tif"
        tifffile.imwrite(self.tiff, np.zeros((8, 8, 8), np.uint8), photometric="minisblack")
        self.open = Mock()

    def add(self, plant_id, **metadata):
        record = add_plant(self.folder, self.tiff, plant_id, metadata)
        return self.folder / record["project"]

    def panel(self):
        panel = ui.PopulationPanel(self.folder, self.open)
        self.addCleanup(panel.close)
        return panel

    def test_protocol_picker_and_batch_fill(self):
        dialog = ui._Descriptors(None, [self.tiff, self.root / "other.tif"])
        self.addCleanup(dialog.close)
        table, col = dialog.table, dialog.protocol_col
        index = table.model().index(0, col)
        delegate = table.itemDelegateForColumn(col)
        editor = delegate.createEditor(dialog, None, index)
        delegate.setEditorData(editor, index)
        self.assertEqual(editor.currentText(), "")
        self.assertIn("72 hours", editor.itemData(editor.findText("HOLLOW DYNAMIC"), Qt.ToolTipRole))
        self.assertGreaterEqual(editor.findText("TILLER-MAZE"), 0)
        editor.setCurrentIndex(editor.findText("TILLER-MAZE"))
        delegate.setModelData(editor, table.model(), index)
        table.setCurrentCell(0, col)
        dialog.fill_column()
        self.assertIn("conducting tissues", table.item(1, col).toolTip())
        self.assertIn("leaf sheath", table.item(1, col).toolTip())
        self.assertEqual([meta["protocol"] for _, _, meta in dialog.records()], ["TILLER-MAZE"] * 2)

    def test_population_cards_fit_two_or_three_per_row(self):
        for plant_id in ("A", "B", "C", "D"):
            self.add(plant_id)
        panel = self.panel()
        panel.show()
        cards = panel.cards
        self.assertGreaterEqual(cards.sizeHint().height(), 1.5 * QListWidget.sizeHint(cards).height())
        self.assertGreaterEqual(cards.viewport().height(), cards.visualItemRect(cards.item(0)).height())
        for width, columns in ((410, 2), (590, 3), (410, 2)):
            with self.subTest(width=width):
                panel.resize(width, 650)
                self.app.processEvents()
                rects = [panel.cards.visualItemRect(panel.cards.item(i)) for i in range(4)]
                self.assertEqual(sum(r.top() == rects[0].top() for r in rects), columns)
                self.assertGreater(rects[columns].top(), rects[0].top())
                self.assertEqual(panel.cards.currentItem().data(Qt.UserRole), "A")

    def test_root_counts_filters_sort_callback_refresh_and_csv(self):
        project = self.add("A", genotype="Z", lot="sélection,1")
        self.add("B", genotype="A")
        root = dict(type="R", talle=1, seed=[1, 1, 1], path=[[1, 1, 1], [2, 2, 2]])
        state = dict(read_project(project), talles=[[1, 1, 1]], anatomy_threshold=0,
                     racines=[dict(root, review={"path": True, "stele": True}),
                              dict(root, review={"path": True}), dict(root, anatomy={})],
                     brouillon=dict(root, review={"aerenchyma": True}))
        write_project(project, state)
        with patch.object(tifffile, "TiffFile", side_effect=AssertionError("dashboard loaded a TIFF")):
            panel = self.panel()
            self.assertIn("Aerenchyma 0/3", panel.cards.item(0).text())
            columns = panel.cards.item(0).data(ui._CardDelegate.role)
            self.assertEqual([col[0] for col in columns], ["Tut.", "T0", "T.St.", "Jon.", "Rac.", "Anato"])
            self.assertIn("TillerStart", panel.cards.item(0).toolTip())
            panel.sort.setCurrentIndex(panel.sort.findData("genotype"))
            self.assertEqual(panel.cards.item(0).data(Qt.UserRole), "B")
            panel.field.setCurrentIndex(panel.field.findData("genotype"))
            panel.value.setCurrentIndex(panel.value.findData("Z"))
            self.assertEqual(panel.cards.count(), 1)
            self.assertEqual(panel.cards.item(0).data(Qt.UserRole), "A")
            panel.status.setCurrentIndex(panel.status.findData("stele"))
            self.assertEqual(panel.cards.count(), 1)
            panel.search.setText("sélection")
            panel.open_button.click()
            self.open.assert_called_once_with(project)
            for r in state["racines"]:
                r.setdefault("review", {})["path"] = True
            write_project(project, state)
            panel.refresh()
            panel.status.setCurrentIndex(panel.status.findData("path"))
            self.assertEqual(panel.cards.count(), 0)
            dest = self.root / "summary.csv"
            panel.export_csv(dest)
        with dest.open(encoding="utf-8-sig", newline="") as stream:
            a, b = csv.DictReader(stream)
        self.assertEqual([a[k] for k in ("roots", "path_checked", "stele_checked", "aerenchyma_checked",
                                         "anatomy_threshold", "metadata.lot")],
                         ["3", "3", "1", "0", "0", "sélection,1"])
        self.assertEqual((b["id"], b["roots"], b["anatomy_threshold"]), ("B", "0", ""))

    def test_thumbnail_projection_and_reuse(self):
        volume = np.zeros((20, 7, 33), np.uint8)
        volume[5, 6, 12] = 100
        state = {"shape": volume.shape}
        path = ui.cache_thumbnail(self.root, volume, state)
        image = QImage(str(path))
        self.assertEqual((image.width(), image.height()), (33, 20))
        self.assertEqual(image.pixelColor(12, 5).red(), 255)
        self.assertEqual(image.pixelColor(12, 6).red(), 0)
        self.assertEqual(ui.cache_thumbnail(self.root, None, state), path)

    def test_long_thumbnail_recenters_from_middle_to_t0_and_stays_inside_volume(self):
        volume = np.zeros((60, 3, 10), np.uint8)
        volume[[2, 30, 48], 2, 4] = 100
        state = {"shape": volume.shape, "talles": [[2, 0, 4], [48, 0, 4]]}
        for slot, expected_z in ((None, 5), (2, 4), (1, 2)):
            with self.subTest(slot=slot):
                state["junction_slot"] = slot
                path = ui.cache_thumbnail(self.root, volume, state)
                image = QImage(str(path))
                self.assertEqual((image.width(), image.height()), (10, 10))
                self.assertEqual([z for z in range(10) if image.pixelColor(4, z).red() == 255],
                                 [expected_z])
                self.assertEqual(ui.cache_thumbnail(self.root, None, state), path)

    def test_mosaic_reframes_legacy_wide_thumbnail_without_loading_the_scan(self):
        project = self.add("A")
        state = dict(read_project(project), shape=[8, 8, 16], talles=[[4, 4, 13]], junction_slot=1)
        write_project(project, state)
        cache = project / ui.THUMBNAIL
        cache.parent.mkdir(exist_ok=True)
        image = QImage(16, 8, QImage.Format_Grayscale8)
        image.fill(Qt.black)
        image.setPixelColor(13, 4, Qt.white)
        self.assertTrue(image.save(str(cache)))
        with patch.object(tifffile, "TiffFile", side_effect=AssertionError("dashboard loaded a TIFF")):
            panel = self.panel()
        icon = panel.cards.item(0).icon().pixmap(8, 8).toImage()
        self.assertEqual((icon.width(), icon.height()), (8, 8))
        self.assertEqual(icon.pixelColor(5, 4).red(), 255)

    def test_batch_import_replacement_and_repair(self):
        old = self.root / "existing"
        old.mkdir()
        write_project(old, dict(version=1, shape=[8, 8, 8], source="missing.tif", talles=[],
                                racines=[], brouillon=None, anatomy_threshold=12))
        panel = self.panel()
        with patch.object(ui.QFileDialog, "getOpenFileNames",
                          return_value=([str(self.tiff), str(old / MANIFEST)], "")), \
                patch.object(ui._Descriptors, "exec_", return_value=QDialog.Accepted), \
                patch.object(panel, "replacement", return_value=self.tiff) as replacement:
            panel.import_plants()
        replacement.assert_called_once_with(old / "missing.tif")
        records = read_population(self.folder)["plants"]
        self.assertEqual([p["id"] for p in records], ["scan", "existing"])
        project = self.folder / records[1]["project"]
        state = read_project(project)
        self.assertEqual(state["anatomy_threshold"], 12)
        (project / state["source"]).unlink()
        panel.refresh()
        panel.status.setCurrentIndex(panel.status.findData("missing"))
        self.assertEqual(panel.cards.count(), 1)
        with patch.object(panel, "replacement", return_value=self.tiff):
            panel.repair_button.click()
        self.assertTrue((project / read_project(project)["source"]).is_file())
        self.assertEqual(panel.cards.count(), 0)

    def test_per_plant_edit_preserves_id_and_untouched_values(self):
        self.add("A", replicate=3, lot="blue")
        panel = self.panel()

        def change(dialog):
            self.assertFalse(dialog.table.item(0, 1).flags() & Qt.ItemIsEditable)
            with patch.object(ui.QInputDialog, "getText", return_value=("Site", True)):
                dialog.new_field()
            dialog.table.item(0, 2 + dialog.keys.index("Site")).setText("Sud")
            dialog.table.item(0, 2 + dialog.keys.index("lot")).setText("")
            return QDialog.Accepted

        with patch.object(ui._Descriptors, "exec_", change):
            panel.edit_button.click()
        self.assertEqual(read_population(self.folder)["plants"][0]["metadata"],
                         {"replicate": 3, "lot": "", "Site": "Sud"})
