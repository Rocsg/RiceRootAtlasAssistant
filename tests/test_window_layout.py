from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import napari
import numpy as np
import tifffile
from qtpy.QtCore import QRect
from qtpy.QtWidgets import QApplication, QWidget

from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.views import Companion
from rice_root_atlas_assistant.window_layout import visible_geometry, window_geometry, restore_window
from rice_root_atlas_assistant.workspace import Workspace


class WindowLayoutTests(unittest.TestCase):
    def test_offscreen_layout_moves_to_an_available_screen(self):
        screens = [QRect(0,0,800,600), QRect(800,0,800,600)]
        on_second = QRect(900,40,400,300)
        self.assertEqual(visible_geometry(on_second,screens),on_second)
        missing = QRect(2500,100,900,700)
        restored = visible_geometry(missing,screens)
        self.assertTrue(screens[0].contains(restored))
        self.assertEqual(restored.size(),screens[0].size())
        with self.assertRaises(ValueError):
            visible_geometry(missing,[])

    def test_maximized_window_and_invalid_layout(self):
        self.app = QApplication.instance() or QApplication([])
        window = QWidget()
        window.setGeometry(40,50,320,240)
        window.show()
        self.app.processEvents()
        window.showMaximized()
        self.app.processEvents()
        saved = window_geometry(window)
        self.assertEqual(saved["mode"],"maximized")
        window.showNormal()
        restore_window(window,saved)
        self.assertTrue(window.isMaximized())
        with self.assertRaises(ValueError):
            restore_window(window,{"rect":[0,0,-1,100],"mode":"normal"})
        window.close()

    def test_close_reopen_restores_both_windows(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Companion,"request_overview"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            project = Path(tmp)
            source = project/"volume.tif"
            tifffile.imwrite(source,np.zeros((8,8,8),np.uint8))
            write_project(project,dict(version=1,source=str(source),shape=[8]*3,
                                       talles=[],racines=[],brouillon=None))

            def open_viewer():
                viewer = napari.Viewer()
                viewer.window._qt_viewer.canvas.native.setUpdatesEnabled(False)
                host = Workspace(viewer)
                viewer.window.add_dock_widget(host,name="Assistant")
                host.open_plant(project)
                host.editor.companion.canvas.canvas.native.setUpdatesEnabled(False)
                self.app.processEvents()
                return viewer,host

            viewer,host = open_viewer()
            main,companion = viewer.window._qt_window,host.editor.companion
            main.resize(720,550)
            main.move(25,35)
            companion.resize(700,500)
            companion.move(70,80)
            self.app.processEvents()
            expected = dict(main=window_geometry(main),companion=window_geometry(companion))
            with patch.object(host.editor,"save_project",side_effect=OSError("disque plein")), \
                 patch("rice_root_atlas_assistant.widget.QMessageBox.warning") as warning:
                host.editor.save_window_layout_on_close()
                self.assertIn("disque plein",warning.call_args.args[2])
            companion.close()
            self.assertEqual(read_project(project)["window_layout"],expected)
            self.app.processEvents()
            expected = dict(main=window_geometry(main),companion=window_geometry(companion))
            viewer.close()
            self.app.processEvents()
            self.assertEqual(read_project(project)["window_layout"],expected)

            other,host2 = open_viewer()
            try:
                self.assertEqual(window_geometry(other.window._qt_window),expected["main"])
                self.assertEqual(window_geometry(host2.editor.companion),expected["companion"])
            finally:
                other.close()

    def test_switching_projects_restores_each_layout(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Companion,"request_overview"), \
                patch("rice_root_atlas_assistant.center_flow.CenterFlow.maybe_train"):
            directory = Path(tmp)
            source = directory/"volume.tif"
            tifffile.imwrite(source,np.zeros((8,8,8),np.uint8))
            projects = [directory/name for name in ("a","b")]
            for project in projects:
                project.mkdir()
                write_project(project,dict(version=1,source=str(source),shape=[8]*3,
                                           talles=[],racines=[],brouillon=None))
            viewer = napari.Viewer()
            try:
                viewer.window._qt_viewer.canvas.native.setUpdatesEnabled(False)
                host = Workspace(viewer)
                viewer.window.add_dock_widget(host,name="Assistant")
                host.open_plant(projects[0])
                host.editor.companion.canvas.canvas.native.setUpdatesEnabled(False)
                self.app.processEvents()
                main, companion = viewer.window._qt_window, host.editor.companion
                main.move(30,40)
                companion.move(70,80)
                self.app.processEvents()
                expected = dict(main=window_geometry(main),companion=window_geometry(companion))
                host.open_plant(projects[1])
                self.app.processEvents()
                self.assertIs(host.editor.companion,companion)
                main.move(150,160)
                companion.move(190,200)
                self.app.processEvents()
                host.open_plant(projects[0])
                self.app.processEvents()
                self.assertEqual(window_geometry(main),expected["main"])
                self.assertEqual(window_geometry(companion),expected["companion"])
            finally:
                viewer.close()
