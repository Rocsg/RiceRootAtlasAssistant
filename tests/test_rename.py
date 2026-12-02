from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import napari
from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant.center_flow import root_id
from rice_root_atlas_assistant.project import read_project
from rice_root_atlas_assistant.views import Companion
from rice_root_atlas_assistant.widget import Assistant, RenameField


class RenameTests(unittest.TestCase):
    def test_enter_only_from_label_and_list(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Companion,"request_overview"):
            folder = Path(tmp)
            z,y,x = np.ogrid[:45,:40,:40]
            source = folder/"tube.tif"
            tifffile.imwrite(source,np.uint8(((x-20)**2+(y-20)**2<25)&(z<42))*160)
            viewer = napari.Viewer()
            a = Assistant(viewer)
            viewer.window.add_dock_widget(a)
            a.load(source,new_folder=folder)
            c = a.companion
            try:
                a.marker.data=[[2,20,20]]
                a.store_tiller(a.point())
                a.marker.data=[[10,20,20]]
                a.propose()
                a.code.setText("Orig")
                with patch.object(a.center_flow,"maybe_train"):
                    a.accept()
                original_id = root_id(a.roots[0])
                c.resize(820,820)
                c.name_toggle.click()
                c.scene.camera.center = (10,20,20)
                c.scene.camera.zoom = 2
                app.processEvents()
                c.canvas.canvas.native.grabFramebuffer()
                label = c.name_labels[0]
                native = c.canvas.canvas.native
                for key in (Qt.Key_Escape,None,Qt.Key_Return):
                    QTest.mouseClick(native,Qt.RightButton,pos=label.geometry().center())
                    editor = next(e for e in native.findChildren(RenameField) if e.isVisible())
                    self.assertIsInstance(editor,RenameField)
                    self.assertEqual(editor.selectedText(),"Orig")
                    QTest.keyClicks(editor,"new/B")
                    if key is None:
                        QTest.mouseClick(native,Qt.LeftButton,pos=QPoint(8,8))
                    else:
                        QTest.keyClick(editor,key)
                    app.processEvents()
                    expected = "newB" if key==Qt.Key_Return else "Orig"
                    self.assertEqual(read_project(folder)["racines"][0]["type"],expected)
                    self.assertEqual(label.text(),f"T1_{expected}")
                item = a.root_list.item(0)
                pos = a.root_list.visualItemRect(item).center()
                QTest.mouseClick(a.root_list.viewport(),Qt.LeftButton,pos=pos)
                QTest.mouseDClick(a.root_list.viewport(),Qt.LeftButton,pos=pos)
                editor = next(e for e in a.root_list.findChildren(RenameField) if e.isVisible())
                self.assertIsInstance(editor,RenameField)
                QTest.keyClicks(editor,"final-02")
                QTest.keyClick(editor,Qt.Key_Return)
                self.assertEqual(read_project(folder)["racines"][0]["type"],"final-02")
                self.assertEqual(a.root_list.item(0).text(),label.text())
                self.assertEqual(label.text(),"T1_final-02")
                self.assertEqual(root_id(a.roots[0]),original_id)
            finally:
                c.close()
                viewer.close()
                app.processEvents()
