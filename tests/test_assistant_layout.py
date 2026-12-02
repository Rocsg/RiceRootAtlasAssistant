import unittest
from types import SimpleNamespace
from unittest.mock import patch

from napari.components import ViewerModel
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QDockWidget, QMainWindow, QPushButton, QWidget

from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant.window_layout import DockResizeTracker


class AssistantLayoutTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])

    def test_controls_are_grouped_and_inspection_precedes_name(self):
        self.viewer = ViewerModel()
        with patch.object(Assistant, "open_unrolled") as inspect:
            editor = Assistant(self.viewer)
            self.addCleanup(editor.close)
            group = editor.inspect_path_button.parentWidget()
            self.assertEqual(group.title(), "Review and validation")
            self.assertLess(group.layout().indexOf(editor.inspect_path_button),
                            group.layout().indexOf(editor.code))
            editor.inspect_path_button.setEnabled(True)
            editor.inspect_path_button.click()
            inspect.assert_called_once_with()
            labels = {button.text() for button in editor.findChildren(QPushButton)}
            for label in ("Poursuivre le suivi combiné", "Continuer (1 clic)",
                          "Corriger (2 clics)", "Repartir de la dernière ancre"):
                self.assertNotIn(label, labels)
            self.assertFalse(hasattr(editor, "fit_status"))
            editor.resize(600, 600)
            editor.show()
            self.app.processEvents()
            width, height = editor.inspect_path_button.width(), editor.scroll.height()
            editor.resize(800, 800)
            self.app.processEvents()
            self.assertGreater(editor.inspect_path_button.width(), width)
            self.assertGreater(editor.scroll.height(), height)

    def test_window_resize_shares_width_with_dock(self):
        window = QMainWindow()
        window.setCentralWidget(QWidget())
        dock = QDockWidget("Assistant")
        dock.setWidget(QWidget())
        window.addDockWidget(Qt.RightDockWidgetArea, dock)
        tracker = DockResizeTracker(window, dock)
        self.addCleanup(window.close)
        window.resize(800, 500)
        window.show()
        self.app.processEvents()
        window.resizeDocks([dock], [250], Qt.Horizontal)
        self.app.processEvents()
        before = dock.width()
        window.resize(1000, 500)
        self.app.processEvents()
        self.app.processEvents()
        self.assertGreaterEqual(dock.width(), before + 80)
        self.assertLessEqual(dock.width(), before + 120)
        grown = dock.width()
        window.resize(800, 500)
        self.app.processEvents()
        self.app.processEvents()
        self.assertLessEqual(dock.width(), grown - 80)
        self.assertGreaterEqual(dock.width(), grown - 120)
        window.resizeDocks([dock], [200], Qt.Horizontal)
        self.app.processEvents()
        manual_width = dock.width()
        window.resize(1000, 500)
        self.app.processEvents()
        self.app.processEvents()
        self.assertGreaterEqual(dock.width(), manual_width + 80)
        self.assertLessEqual(dock.width(), manual_width + 120)

    def test_anatomy_window_starts_at_the_current_main_window_size(self):
        main = QMainWindow()
        self.addCleanup(main.close)
        main.resize(930, 750)
        owner = SimpleNamespace(viewer=SimpleNamespace(window=SimpleNamespace(_qt_window=main)),
                                proposal=object(), unrolled=None)

        def make_window(owner, root):
            window = QWidget(None, Qt.Window)
            window.root = root
            window.resize(700, 630)
            self.addCleanup(window.close)
            return window

        with patch("rice_root_atlas_assistant.widget.Unrolled", side_effect=make_window):
            root = {}
            Assistant.open_unrolled(owner, root)
            self.assertEqual(owner.unrolled.size(), main.size())

            owner.unrolled.resize(810, 680)
            Assistant.open_unrolled(owner, root)
            self.assertEqual((owner.unrolled.width(), owner.unrolled.height()), (810, 680))

            main.resize(970, 790)
            Assistant.open_unrolled(owner, {})
            self.assertEqual(owner.unrolled.size(), main.size())

            Assistant.open_unrolled(owner)
            self.assertEqual((owner.unrolled.width(), owner.unrolled.height()), (700, 630))
