import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QComboBox, QSplitter

from rice_root_atlas_assistant import shared_panel, stake_training
from rice_root_atlas_assistant.training_events import TrainingDetail, VALIDATION_PREFIX


class SharedPanelTests(unittest.TestCase):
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
            panel.close()

    def test_stake_click_starts_training_directly_in_shared_panel(self):
        with TemporaryDirectory() as folder, \
                patch.object(shared_panel.lib, "library_folder", return_value=Path(folder)), \
                patch.object(shared_panel, "create_worker") as create_worker:
            panel = shared_panel.SharedPanel(None)
            panel.selected = Mock(return_value={"population"})

            self.assertEqual(panel.stake_training.text(), "Train stake model")
            panel.stake_training.click()
            args, kwargs = create_worker.call_args
            self.assertEqual(args, (stake_training.train_and_activate, Path(folder), ["population"]))
            self.assertIs(kwargs["cancelled"], panel.stop)
            create_worker.return_value.start.assert_called_once_with()
            self.assertIn("Stake training", panel.elapsed.text())
            self.assertFalse(panel.stake_training.isEnabled())
            panel.cancel.click()
            self.assertTrue(panel.stop.is_set())
            panel.finished()
            self.assertTrue(panel.stake_training.isEnabled())
            panel.close()
