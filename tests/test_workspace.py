import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np
import napari
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QFileDialog, QPushButton

from rice_root_atlas_assistant.population import POPULATION, add_plant, create_population, read_population, set_reference_threshold
from rice_root_atlas_assistant.project import read_project, MANIFEST
from rice_root_atlas_assistant import shared_model
from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant.views import Companion
from rice_root_atlas_assistant.workspace import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mounts = Path(tmp.name)
        env = patch.dict("os.environ", RICE_ATLAS_DISK_ROOT=str(self.mounts))
        env.start()
        self.addCleanup(env.stop)

    def test_read_only_disk_catalogue_refresh_and_offline(self):
        from rice_root_atlas_assistant.disk_inventory import PROJECTS, scan_disks
        self.app = QApplication.instance() or QApplication([])
        disk = self.mounts / "SUNRICE_02_2TB"
        (disk / "raw").mkdir(parents=True)
        with patch("rice_root_atlas_assistant.disk_panel.scan_disks",
                   side_effect=lambda root: scan_disks(root, mounted=lambda _: True)), \
                patch.object(shared_model, "catalogue", return_value={}):
            host = Workspace(ViewerModel())
            self.addCleanup(host.close)
            host.show_project_catalogue()
            panel = host.disk_panel
            self.assertEqual(panel.tree.topLevelItem(0).child(0).text(1), "candidate")
            self.assertFalse((disk / PROJECTS).exists())
            (disk / PROJECTS / "raw").mkdir(parents=True)
            panel.findChild(QPushButton).click()
            self.assertEqual(panel.tree.topLevelItem(0).child(0).text(1), "known")
            disk.rename(self.mounts / "detached")
            panel.refresh()
            self.assertEqual(panel.tree.topLevelItem(0).text(1), "offline")
            with patch("rice_root_atlas_assistant.disk_panel.inventory_root",
                       return_value=self.mounts / "missing"):
                panel.refresh()
            self.assertIn("inventory unavailable", panel.summary.text())

    def test_open_project_catalogue_lists_registered_populations_and_browses_elsewhere(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root/"library"
            first, second, external = (root/name for name in ("first", "second", "external"))
            for folder in (first, second, external):
                create_population(folder)
            for folder in (first, second):
                shared_model.register(folder, library)
            missing = root/"missing"
            create_population(missing)
            shared_model.register(missing, library)
            missing.rename(root/"moved")

            with patch.object(shared_model, "library_folder", return_value=library):
                host = Workspace(ViewerModel())
                def button(parent, prefix):
                    return next(b for b in parent.findChildren(QPushButton) if b.text().startswith(prefix))

                button(host.home, "Browse shared data…").click()
                self.assertIs(host.pages.currentWidget(), host.project_catalogue)
                self.assertFalse(button(host.registered_populations, "missing —").isEnabled())
                for folder in (first, second):
                    button(host.registered_populations, f"{folder.name} —").click()
                    self.assertEqual(host.population, folder)
                    self.assertIs(host.pages.currentWidget(), host.dashboard)
                    self.assertEqual(host.back.text(), "Back to data")
                    host.back.click()
                    self.assertIs(host.pages.currentWidget(), host.project_catalogue)
                    self.assertIsNone(host.dashboard)

                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(external/POPULATION), "")):
                    button(host.project_catalogue, "Open another project…").click()
                self.assertEqual(host.population, external)
                host.back.click()
                self.assertEqual(len(host.registered_populations.widget().findChildren(QPushButton)), 3)
                host.back.click()
                self.assertIs(host.pages.currentWidget(), host.home)
                host.close()

    def test_back_to_data_keeps_selected_volume_and_open_folder(self):
        from qtpy.QtWidgets import QTreeWidgetItem
        self.app = QApplication.instance() or QApplication([])
        with patch.object(shared_model, "library_folder", return_value=self.mounts / "library"), \
                patch.object(Assistant, "open_views"):
            folder = self.mounts / "population"
            create_population(folder)
            image = folder / "test.tif"
            tifffile.imwrite(image, np.zeros((32, 32, 32), np.uint8))
            record = add_plant(folder, image, "plant", {})
            host = Workspace(ViewerModel())
            self.addCleanup(host.close)
            host.show_project_catalogue()
            tree = host.disk_panel.tree
            group = QTreeWidgetItem(tree, ["Specimen"])
            volume = QTreeWidgetItem(group, [image.name])
            group.setExpanded(True)
            tree.setCurrentItem(volume)
            host.open_plant(folder / record["project"])
            self.assertEqual(host.back.text(), "Back to data")
            host.back.click()
            self.assertIs(host.pages.currentWidget(), host.project_catalogue)
            self.assertIs(tree.currentItem(), volume)
            self.assertTrue(group.isExpanded())

    def test_standalone_uses_latest_shared_model_and_ignores_old_opt_out(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            create_population(folder)
            image = folder/"test.tif"
            tifffile.imwrite(image, np.zeros((32,32,32), np.uint8))
            add_plant(folder, image, "plant", {})
            project = folder/read_population(folder)["plants"][0]["project"]
            state = read_project(project)
            state["reseau_centre"] = {"use_for_growth": False, "section_vote": True}
            (project/MANIFEST).write_text(json.dumps(state), encoding="utf-8")
            first = folder/"v1"/"centre.pt"
            second = folder/"v2"/"centre.pt"
            with patch("rice_root_atlas_assistant.shared_model.active_path", return_value=first) as latest:
                host = Workspace(ViewerModel())
                host.open_plant(project)
                flow = host.editor.center_flow
                self.assertTrue(flow.population_mode)
                self.assertEqual(flow.shared_file, first)
                self.assertTrue(flow.enabled.isChecked())
                self.assertFalse(flow.section_vote.isChecked())
                self.assertTrue(host.editor.network_panel.isHidden())
                self.assertFalse(hasattr(flow, "grow_button"))
                latest.return_value = second
                flow.refresh_shared_model()
                self.assertEqual(flow.shared_file, second)
                latest.return_value = None
                with self.assertRaisesRegex(ValueError, "No shared model"):
                    flow.refresh_shared_model()
                host.leave_population()
                host.close()

    def test_unverify_requires_confirmation_and_clears_anatomy_atomically(self):
        from qtpy.QtWidgets import QMessageBox
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            create_population(folder)
            image = folder/"test.tif"
            tifffile.imwrite(image, np.zeros((32,32,32), np.uint8))
            add_plant(folder, image, "plant", {})
            project = folder/read_population(folder)["plants"][0]["project"]
            state = read_project(project)
            root = dict(type="R", talle=1, seed=[2,2,2], path=[[2,2,2],[8,2,2]],
                        review=dict(path=True, stele=True, contour=True, aerenchyma=True),
                        anatomy={"0": {"geometry":[1,1,1,2,2,2]}})
            state.update(talles=[[1,1,1]], racines=[root])
            (project/MANIFEST).write_text(json.dumps(state), encoding="utf-8")
            host = Workspace(ViewerModel())
            host.show_population(folder)
            host.open_plant(project)
            editor = host.editor
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
                editor.unverify_root(0)
            self.assertTrue(editor.roots[0]["review"]["path"])
            self.assertIn("anatomy", editor.roots[0])
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes), \
                    patch.object(editor, "save_project", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    editor.unverify_root(0)
            self.assertTrue(editor.roots[0]["review"]["path"])
            self.assertIn("anatomy", editor.roots[0])
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                editor.unverify_root(0)
            saved = read_project(project)["racines"][0]
            self.assertNotIn("anatomy", saved)
            self.assertFalse(any(saved["review"].values()))
            self.assertEqual(editor.root_list.item(0).text(), "T1_Ra")
            self.assertEqual(editor.code.text(), "R")
            host.go_back()
            self.assertIs(host.pages.currentWidget(), host.dashboard)
            self.assertEqual(host.home_button.text(), "Close plant and return to populations")
            host.home_button.click()
            self.assertIs(host.pages.currentWidget(), host.project_catalogue)
            self.assertIsNone(host.editor)
            self.assertIsNone(host.population)
            host.close()

    def test_return_during_overview_and_reopen(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            create_population(folder)
            image = folder / "test.tif"
            tifffile.imwrite(image, np.arange(32**3, dtype=np.uint16).reshape((32,)*3))
            add_plant(folder, image, "plant", {})
            project = folder / read_population(folder)["plants"][0]["project"]
            viewer = napari.Viewer()
            self.addCleanup(viewer.close)
            host = Workspace(viewer)
            viewer.window.add_dock_widget(host, name="Assistant")
            host.show_population(folder)
            host.open_plant(project)
            self.assertTrue((project / "cache" / "population-xz.png").is_file())
            host.editor.companion.opacity.setValue(42)
            host.editor.companion.scene.camera.zoom = 3.25
            host.go_back()
            app.processEvents()
            host.open_plant(project)
            self.assertEqual(host.editor.companion.opacity.value(), 42)
            host.go_back()
            app.processEvents()
            host.close()

    def test_switch_while_3d_overview_is_preparing(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            create_population(folder)
            for name, value in (("A", 0), ("B", 100)):
                image = folder / f"{name}.tif"
                data = np.arange(32**3, dtype=np.uint16).reshape((32,)*3) % 100 + value
                tifffile.imwrite(image, data)
                add_plant(folder, image, name, {})
            a, b = [folder / p["project"] for p in read_population(folder)["plants"]]
            viewer = napari.Viewer()
            self.addCleanup(viewer.close)
            host = Workspace(viewer)
            viewer.window.add_dock_widget(host, name="Assistant")
            host.show_population(folder)
            host.open_plant(a)
            companion = host.editor.companion
            # Exercise worker handoff independently of the test display's OpenGL context.
            viewer.window._qt_viewer.canvas.native.setUpdatesEnabled(False)
            companion.canvas.canvas.native.setUpdatesEnabled(False)
            host.go_back()
            host.open_plant(b)
            deadline = monotonic() + 15
            while monotonic() < deadline and (companion.landmark is None or companion.worker is not None):
                app.processEvents()
                sleep(.02)
            self.assertIsNotNone(companion.landmark)
            self.assertIsNone(companion.worker)
            self.assertGreater(companion.image.data.min(), 100)
            self.assertIs(host.editor.companion, companion)
            host.go_back()
            host.leave_population()
            app.processEvents()
            host.close()

    def test_move_then_switch_and_resume_with_foreign_layer(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            directory = Path(tmp)
            source = directory / "scan.tif"
            tifffile.imwrite(source, np.zeros((12, 12, 12), dtype=np.uint8))
            pop = directory / "experiment"
            pop.mkdir()
            create_population(pop)
            add_plant(pop, source, "A", {"lot": "témoin"})
            add_plant(pop, source, "B", {})
            set_reference_threshold(pop, 63.5)
            pop = pop.rename(directory / "archive")
            source.unlink()
            viewer = ViewerModel()
            foreign = viewer.add_image(np.ones((4, 4, 4)))
            host = Workspace(viewer)
            host.open_manifest(pop / POPULATION)
            a, b = [pop / p["project"] for p in read_population(pop)["plants"]]
            state = read_project(a)
            root = dict(type="R1", talle=1, seed=[2,2,2], path=[[2,2,2],[4,2,2]])
            state.update(talles=[[1,1,1]], racines=[root], brouillon=dict(root, type="Brouillon"), anatomy_threshold=28,
                         future_field={"keep": True})
            (a / MANIFEST).write_text(json.dumps(state), encoding="utf-8")
            host.open_plant(a)
            host.editor.set_root_review(0, "path", True)
            host.editor.set_focus([8, 5, 6])
            with patch.object(host.editor, "save_project", side_effect=OSError("disque plein")):
                with self.assertRaises(OSError):
                    host.go_back()
            self.assertEqual(host.editor.project, a)
            host.go_back()
            app.processEvents()
            self.assertIn(foreign, viewer.layers)
            self.assertEqual(host.editor.project, a)
            host.open_plant(b)
            self.assertEqual(list(viewer.layers)[0], foreign)
            self.assertNotIn("T1_R1", [layer.name for layer in viewer.layers])
            self.assertEqual(host.editor.roots, [])
            self.assertEqual(host.editor.calibration_preview, 63.5)
            self.assertIsNone(host.editor.anatomy_threshold)
            host.go_back()
            host.open_plant(a)
            self.assertEqual(host.editor.code.text(), "Brouillon")
            self.assertEqual(host.editor.anatomy_threshold, 28)
            np.testing.assert_array_equal(host.editor.focus, [8, 5, 6])
            self.assertTrue(host.editor.roots[0]["review"]["path"])
            self.assertTrue(read_project(a)["future_field"]["keep"])
            self.assertFalse(Path(read_project(a)["source"]).is_absolute())
            host.go_back()
            host.leave_population()
            self.assertIsNone(host.population)
            self.assertEqual(list(viewer.layers), [foreign])
            host.close()

    def test_population_keeps_3d_window_and_switches_its_plant(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Companion, "request_overview"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            folder = Path(tmp)
            create_population(folder)
            for name, shape in (("A", (12, 14, 16)), ("B", (16, 18, 20))):
                image = folder / f"{name}.tif"
                tifffile.imwrite(image, np.zeros(shape, dtype=np.uint8))
                add_plant(folder, image, name, {})
            a, b = [folder / p["project"] for p in read_population(folder)["plants"]]
            viewer = napari.Viewer()
            self.addCleanup(viewer.close)
            viewer.window._qt_window.resize(1000, 800)
            host = Workspace(viewer)
            viewer.window.add_dock_widget(host, name="Assistant")
            host.show_population(folder)
            host.open_plant(a)
            editor = host.editor
            companion = editor.companion
            self.assertEqual(companion.size(), host.window().size())
            self.assertEqual(companion.pos().x(), host.window().frameGeometry().right() + 1)
            companion.opacity.setValue(42)
            host.go_back()
            self.assertIs(host.editor, editor)
            self.assertTrue(companion.isVisible())
            with patch.object(editor, "can_leave", return_value=False):
                host.open_plant(b)
            self.assertIs(host.editor, editor)
            self.assertTrue(companion.isVisible())
            with self.assertRaisesRegex(ValueError, "chargement"):
                host.start_editor(lambda _: (_ for _ in ()).throw(ValueError("chargement")))
            self.assertIs(host.editor, editor)
            self.assertTrue(companion.isVisible())
            host.open_plant(b)
            self.assertIs(host.editor.companion, companion)
            self.assertTrue(companion.isVisible())
            self.assertEqual(companion.volume.shape, (16, 18, 20))
            self.assertEqual(companion.opacity.value(), 80)
            companion.picked.emit([5, 6, 7])
            np.testing.assert_array_equal(host.editor.focus, [5, 6, 7])
            self.assertTrue(editor.retired)
            host.go_back()
            host.open_plant(a)
            self.assertIs(host.editor.companion, companion)
            self.assertEqual(companion.opacity.value(), 42)
            self.assertEqual(companion.volume.shape, (12, 14, 16))
            host.go_back()
            host.leave_population()
            app.processEvents()
            host.close()
