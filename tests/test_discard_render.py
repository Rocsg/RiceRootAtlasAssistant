import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import napari
import numpy as np
import tifffile
from napari.utils.notifications import notification_manager
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox

from rice_root_atlas_assistant.project import read_project
from rice_root_atlas_assistant.widget import Assistant


@unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"),"Requires OpenGL")
class DiscardRenderTests(unittest.TestCase):
    def test_repeat_discard_redraw_and_reuse_in_both_windows(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src=folder/"tube.tif"
            z,y,x=np.ogrid[:45,:40,:40]
            tifffile.imwrite(src,np.uint8(((x-20)**2+(y-20)**2<25)&(z<42))*160)
            viewer=napari.Viewer()
            self.addCleanup(viewer.close)
            a=Assistant(viewer)
            viewer.window.add_dock_widget(a)
            with patch.object(QFileDialog,"getExistingDirectory",return_value=str(folder)), \
                 patch.object(QMessageBox,"question",return_value=QMessageBox.No):
                a.new_project(src)
            c=a.companion
            self.addCleanup(c.close)
            self.assertTrue(QTest.qWaitForWindowExposed(c))
            self.assertEqual(c.screen(),a.screen())
            self.assertTrue(c.screen().availableGeometry().contains(c.geometry().center()))
            self.assertTrue(all(section.isVisible() for section in c.sections))
            c.showMinimized()
            a.show_views_action.trigger()
            self.assertFalse(c.isMinimized())
            errors=[]
            def notice(event):
                if getattr(event,"exception",None):
                    errors.append(str(event.exception))
            notification_manager.notification_ready.connect(notice)
            self.addCleanup(notification_manager.notification_ready.disconnect,notice)
            a.marker.data=[[2,20,20]]
            a.store_tiller(a.point())
            pair=None
            for _ in range(6):
                a.marker.data=[[10,20,20]]
                a.propose()
                if pair is None:
                    pair=(a.preview,c.proposed_layer)
                self.assertEqual(pair,(a.preview,c.proposed_layer))
                for active in (True,False):
                    if not active:
                        a.discard()
                    QApplication.processEvents()
                    viewer.screenshot(canvas_only=True,flash=False)
                    c.canvas.canvas.native.grabFramebuffer()
                    self.assertTrue(all(layer.visible==active for layer in pair))
                self.assertIsNone(read_project(folder)["brouillon"])
            self.assertEqual(errors,[])
