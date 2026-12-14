import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, QSettings, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QComboBox, QSplitter

from rice_root_atlas_assistant import shared_panel, stake_segformer3d
from rice_root_atlas_assistant.project import MANIFEST
from rice_root_atlas_assistant.training_events import TrainingDetail, VALIDATION_PREFIX
from rice_root_atlas_assistant.training_storage import TrainingStorage, measure


class SharedPanelTests(unittest.TestCase):
    def test_storage_tracks_cache_and_warns_only_below_ten_percent(self):
        with TemporaryDirectory() as folder:
            library = Path(folder)
            (library / "model.pt").write_bytes(b"ab")
            cache = library / "exemples"
            cache.mkdir()
            (cache / "sample.npz").write_bytes(b"abc")
            stats = measure(library)
            self.assertEqual(stats[:3], (cache, 3, 5))
            self.assertGreater(stats[-1], 0)
            storage = TrainingStorage(library, None)
            gib = 1024**3
            storage.display((cache, 6*gib, 7*gib, "/dev/test", "/models", 9*gib, 100*gib))
            self.assertIn("6.00 GiB", storage.details.text())
            self.assertIn("7.00 GiB", storage.details.text())
            self.assertIn("/dev/test (/models)", storage.details.text())
            self.assertIn("9.0 GiB available of 100.0 GiB", storage.details.text())
            self.assertIn("Low disk space", storage.bar.text())
            storage.display((cache, 6*gib, 7*gib, "/dev/test", "/models", 10*gib, 100*gib))
            self.assertNotIn("Low disk space", storage.bar.text())
            storage.display("offline")
            self.assertTrue(storage.bar.isHidden())
            self.assertIn("offline", storage.details.text())

    def test_library_precedence(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, RICE_ATLAS_LIBRARY="", XDG_DATA_HOME=folder):
            shared = Path(folder) / "shared"
            with patch.object(shared_panel.lib, "SHARED_LIBRARY", shared):
                self.assertEqual(shared_panel.lib.library_folder(), Path(folder)/"RiceRootAtlasAssistant/bibliotheque")
                shared.mkdir()
                self.assertEqual(shared_panel.lib.library_folder(), shared)
                os.environ["RICE_ATLAS_LIBRARY"] = folder
                self.assertEqual(shared_panel.lib.library_folder(), Path(folder).resolve())

    def setUp(self):
        state = TemporaryDirectory()
        self.addCleanup(state.cleanup)
        settings = patch.object(shared_panel, "training_selection",
                                side_effect=lambda: QSettings(str(Path(state.name)/"selection.ini"),
                                                             QSettings.IniFormat))
        settings.start()
        self.addCleanup(settings.stop)
        discovery = patch.object(shared_panel, "mounted_populations", return_value=([], []))
        self.discovery = discovery.start()
        self.addCleanup(discovery.stop)
        role = patch.object(shared_panel.admin, "is_admin", return_value=True)
        role.start()
        self.addCleanup(role.stop)

    def test_discovered_populations_share_exclusions_across_independent_libraries(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)

            def population(name, key):
                path = root / name
                (path / "plant").mkdir(parents=True)
                (path / "plant" / MANIFEST).write_text("{}")
                (path / shared_panel.POPULATION).write_text(json.dumps({
                    "type": "population", "version": 1, "population_id": key,
                    "plants": [{"id": "p", "project": "plant", "metadata": {}}]}))
                return path

            first = population("First", "1"*32)
            second = population("Second", "2"*32)
            self.discovery.return_value = ([first], [])
            with patch.object(shared_panel.lib, "library_folder", return_value=root/"dev"):
                dev = shared_panel.SharedPanel(None)
                self.addCleanup(dev.close)
                self.assertEqual(dev.selected(), {"1"*32})
                self.assertEqual(shared_panel.lib.catalogue(dev.library), {})
                dev.pops.item(0).setCheckState(Qt.Unchecked)

            self.discovery.return_value = ([first, second], [])
            with patch.object(shared_panel.lib, "library_folder", return_value=root/"official"), \
                    patch.object(shared_panel, "create_worker") as create:
                official = shared_panel.SharedPanel(None)
                self.addCleanup(official.close)
                self.assertEqual(official.selected(), {"2"*32})
                official.junction_training.click()
                self.assertEqual(create.call_args.args[2], ["2"*32])
                self.assertEqual(set(shared_panel.lib.catalogue(official.library)), {"2"*32})
                self.assertEqual(shared_panel.lib.catalogue(dev.library), {})
                official.finished()

    def test_regular_user_cannot_start_training(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.admin, "is_admin", return_value=False), \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as worker:
            panel = shared_panel.SharedPanel(None)
            self.assertFalse(panel.junction_training.isEnabled())
            self.assertFalse(panel.backup.isEnabled())
            with self.assertRaises(PermissionError):
                panel.backup_models()
            with self.assertRaises(PermissionError):
                panel.train()
            worker.assert_not_called()
            panel.close()

    def test_backup_does_not_require_population_and_blocks_training(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as create:
            panel = shared_panel.SharedPanel(None)
            panel.backup.click()
            self.assertIs(create.call_args.args[0], shared_panel.model_backup.save)
            self.assertFalse(panel.start.isEnabled())
            self.assertFalse(panel.backup.isEnabled())
            panel.reject()
            panel.finished()
            self.assertTrue(panel.start.isEnabled())
            self.assertTrue(panel.backup.isEnabled())
            panel.close()

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_training_log_can_grow_and_only_keeps_completed_epoch_metrics(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as create_worker:
            panel = shared_panel.SharedPanel(None)
            panel.selected = Mock(return_value={"population"})
            panel.duration = Mock(return_value="05:10")
            panel.resize(700, 650)
            panel.show()
            self.assertTrue(panel.log.isHidden())
            try:
                panel.junction_training.click()
                progress = create_worker.call_args.kwargs["progress"]
                kept = [f"{VALIDATION_PREFIX}Plant A.",
                        "Epoch 1/10 · training loss: 0.02353 · validation loss: 0.01166",
                        "Epoch 2/10 · training loss: 0.01445 · validation unavailable",
                        "Shared junction model activated."]
                progress(kept[0])
                progress(kept[1])
                progress(TrainingDetail("Epoch 2/10: training on 6000 patches."))
                progress(TrainingDetail("  252/6000 patches · running training loss: 0.01445"))
                progress(TrainingDetail("Epoch 2/8: 512/2048 patches; loss 0.0144"))
                progress(kept[2])
                progress(kept[3])
                self.app.processEvents()
                self.assertEqual(panel.log.toPlainText().splitlines(), [f"[05:10] {m}" for m in kept])
                self.assertEqual(panel.validation_info.text(), kept[0])
                self.assertTrue(panel.log.isReadOnly())

                splitter = panel.findChild(QSplitter)
                splitter.setSizes([350, 100])
                handle = splitter.handle(1)
                before = panel.log.height()
                start = handle.rect().center()
                end = start-QPoint(0, 100)
                QTest.mousePress(handle, Qt.LeftButton, pos=start)
                QTest.mouseMove(handle, end)
                QTest.mouseRelease(handle, Qt.LeftButton)
                self.assertGreater(panel.log.height(), before)
                self.assertGreater(panel.log.height(), 145)
            finally:
                panel.finished()
                panel.close()

    def test_buttons_use_fixed_root_variant_and_keep_junction_activation(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as create_worker:
            worker = Mock()
            create_worker.return_value = worker
            panel = shared_panel.SharedPanel(None)
            panel.selected = Mock(return_value={"population"})
            self.assertFalse(panel.findChildren(QComboBox))
            self.assertEqual(panel.start.text(), "Train root tracking model")
            self.assertEqual(panel.junction_training.text(), "Train T0 center detector")
            self.assertEqual(panel.junction_tissue_training.text(), "Train junction tissue detector")
            self.assertEqual(panel.shoot_training.text(), "Train shoot boundary model")
            self.assertEqual(panel.grain_training.text(), "Train grain model")

            panel.start.click()
            args, kwargs = create_worker.call_args
            self.assertIs(args[0], shared_panel.lib.train_candidate)
            self.assertIs(kwargs["tune_tail"], True)
            self.assertIn("30 min", panel.elapsed.text())
            self.assertFalse(panel.junction_training.isEnabled())
            panel.finished()

            panel.junction_training.click()
            args, kwargs = create_worker.call_args
            from rice_root_atlas_assistant.junction_training import train_and_activate
            self.assertIs(args[0], train_and_activate)
            self.assertNotIn("tune_tail", kwargs)
            self.assertFalse(panel.start.isEnabled())
            panel.finished()
            self.assertTrue(panel.start.isEnabled())
            self.assertTrue(panel.junction_training.isEnabled())
            from rice_root_atlas_assistant import brush_segmentation, tiller_surface
            from rice_root_atlas_assistant.training_map import TrainingMap
            self.assertIsInstance(panel.brush_training.parentWidget(), TrainingMap)
            self.assertEqual(panel.brush_training.text(), "Train jonction/tiller from brush")
            self.assertTrue(panel.brush_training.font().bold())
            panel.brush_training.click()
            self.assertIs(create_worker.call_args.args[0], brush_segmentation.train_and_activate)
            panel.finished()
            panel.surface_training.click()
            self.assertIs(create_worker.call_args.args[0], tiller_surface.train_and_activate)
            panel.finished()
            from rice_root_atlas_assistant import joint_segformer3d
            panel.joint_training.click()
            self.assertIs(create_worker.call_args.args[0], joint_segformer3d.train_and_activate)
            self.assertEqual(panel.joint_training.text(), "Train joint root/junction/grain")
            buttons = panel.findChildren(type(panel.joint_training))
            self.assertFalse(any("pilot" in b.text().lower() for b in buttons))
            panel.finished()
            panel.close()

    def test_stake_click_starts_training_directly_in_shared_panel(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as create_worker:
            panel = shared_panel.SharedPanel(None)
            panel.selected = Mock(return_value={"population"})

            self.assertEqual(panel.stake_training.text(), "Train stake SegFormer3D")
            panel.stake_training.click()
            args, kwargs = create_worker.call_args
            self.assertEqual(args, (stake_segformer3d.train_and_activate, Path(folder), ["population"]))
            self.assertIs(kwargs["cancelled"], panel.stop)
            create_worker.return_value.start.assert_called_once_with()
            self.assertIn("Stake training", panel.elapsed.text())
            self.assertFalse(panel.stake_training.isEnabled())
            panel.cancel.click()
            self.assertTrue(panel.stop.is_set())
            panel.finished()
            self.assertTrue(panel.stake_training.isEnabled())
            panel.close()
