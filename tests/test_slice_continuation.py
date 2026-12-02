from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.widget import Assistant


class SliceContinuationTests(unittest.TestCase):
    def test_cut_preserves_the_amorce_and_other_branch_and_can_be_undone(self):
        from types import SimpleNamespace
        from rice_root_atlas_assistant.views import Companion
        self.app = QApplication.instance() or QApplication([])
        self.viewer = ViewerModel()
        with TemporaryDirectory() as tmp, patch.object(Assistant,"open_views"):
            folder = Path(tmp)
            source = folder/"volume.tif"
            tifffile.imwrite(source, np.full((40,32,32),100,np.uint8))
            raw = np.array([[z,15,15] for z in range(10,31)])
            records = [dict(index=i,before=raw[i].tolist(),after=raw[i].tolist()) for i in (2,18)]
            draft = dict(talle=1,type="R",seed=raw[0].tolist(),path=raw.tolist(),anchor_indices=[2,10,18],
                         interior_click=raw[10].tolist(), center_corrections=records)
            write_project(folder,dict(version=1,source=str(source),shape=[40,32,32],
                                      talles=[[1,15,15]],racines=[],brouillon=draft))
            a = Assistant(self.viewer)
            self.addCleanup(a.close)
            a.resume(folder)
            original = a.preview.data.copy()
            a.cut_button.click()
            a.viewer.dims.set_current_step(0,15)
            a.marker.add([15,4,4])
            self.assertTrue(a.cut_mode)
            np.testing.assert_array_equal(a.proposal,raw)
            a.marker.add(raw[5])
            self.assertFalse(a.cut_mode)
            np.testing.assert_array_equal(a.proposal,raw[5:])
            np.testing.assert_array_equal(a.preview.data,original[5:])
            self.assertEqual(a.center_corrections,[dict(records[1],index=13)])
            self.assertEqual(a.seed.tolist(),raw[5].tolist())
            np.testing.assert_array_equal(read_project(folder)["brouillon"]["path"],raw[5:])
            a.undo()
            np.testing.assert_array_equal(a.proposal,raw)
            self.assertEqual(a.center_corrections,records)
            a.cut_button.click()
            j = int(np.linalg.norm(a.preview.data-raw[15],axis=1).argmin())
            companion = SimpleNamespace(draft_cut_active=lambda: a.cut_mode,draft_at=lambda _: j,
                                        draft_picked=SimpleNamespace(emit=a.pick_draft_center))
            event = SimpleNamespace(button=1,modifiers=(),pos=(10,10),type="mouse_press")
            gesture = Companion.pick_tiller(companion,None,event)
            next(gesture)
            event.type = "mouse_release"
            list(gesture)
            np.testing.assert_array_equal(a.proposal,raw[:16])
            self.assertEqual(a.center_corrections,records[:1])

    def test_click_beyond_either_branch_bridges_and_resumes_without_truncating(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            source = folder/"volume.tif"
            _, y, x = np.ogrid[:50,:40,:40]
            tube = np.broadcast_to((x-20)**2+(y-18)**2 <= 16, (50,40,40))
            tifffile.imwrite(source, tube.astype(np.uint8)*150)
            raw = np.array([[z,18,20] for z in range(15,36)])
            draft = dict(talle=1, type="R", seed=raw[0].tolist(), path=raw.tolist(),
                         anchor_indices=[10], interior_click=raw[10].tolist())
            write_project(folder, dict(version=1, source=str(source), shape=list(tube.shape),
                                       talles=[[5,18,20]], racines=[], brouillon=draft))
            self.viewer = ViewerModel()
            a = Assistant(self.viewer)
            self.addCleanup(a.close)
            a.resume(folder)
            info = dict(a.fit_info, relaxed=True)
            with patch("rice_root_atlas_assistant.widget.fit_preview",
                       return_value=(np.asarray(a.preview.data), info)):
                a.controls()
            self.assertIn("review required", a.accept_button.text())
            self.assertIn("contraintes assouplies", a.accept_button.toolTip())
            with patch("rice_root_atlas_assistant.widget.fit_preview", side_effect=ValueError("test")):
                a.controls()
            self.assertFalse(a.accept_button.isEnabled())
            self.assertIn("Spline impossible", a.status.text())
            self.assertIn("Spline impossible", a.inspect_path_button.toolTip())
            a.controls()
            for inward, picked, target_z in ((True, 5, 10), (False, 15, 40)):
                j = np.linalg.norm(np.asarray(a.preview.data)-raw[picked],axis=1).argmin()
                a.pick_draft_center(j)
                a.viewer.dims.set_current_step(0, target_z)
                a.center_flow.growing = object()
                with patch.object(a.center_flow, "resume_corrected",
                                  wraps=a.center_flow.resume_corrected) as resume, \
                        patch("rice_root_atlas_assistant.core.trace", side_effect=AssertionError("geometric tail")):
                    a.marker.add([target_z,18,20])
                resume.assert_called_once_with(inward)
                queued, queued_inward = a.center_flow.queued_restart
                self.assertIs(queued, a.proposal)
                self.assertEqual(queued_inward, inward)
                a.center_flow.growing = None
                if inward:
                    np.testing.assert_array_equal(a.proposal[-len(raw):], raw)
                    np.testing.assert_array_equal(a.proposal[0], [target_z,18,20])
                else:
                    np.testing.assert_array_equal(a.proposal[:len(raw)], raw)
                    np.testing.assert_array_equal(a.proposal[-1], [target_z,18,20])
                self.assertIsNone(a.slice_edit)
                saved = read_project(folder)["brouillon"]
                np.testing.assert_array_equal(saved["path"], a.proposal)
                a.undo()
                np.testing.assert_array_equal(a.proposal, raw)

            j = np.linalg.norm(np.asarray(a.preview.data)-raw[15],axis=1).argmin()
            a.pick_draft_center(j)
            a.viewer.dims.set_current_step(0, int(raw[16,0]))
            with patch.object(a.center_flow, "resume_corrected") as resume:
                a.marker.add(raw[16]+[0,2,0])
            resume.assert_called_once_with(False)
            self.assertEqual(len(a.center_corrections), 1)
            np.testing.assert_array_equal(a.proposal[-1], raw[16]+[0,2,0])

    def test_click_on_opposite_branch_is_not_a_continuation(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp, patch.object(Assistant, "open_views"):
            folder = Path(tmp)
            source = folder/"volume.tif"
            tifffile.imwrite(source, np.full((40,30,30), 100, np.uint8))
            raw = np.array([[z,15,15] for z in range(10,31)])
            write_project(folder, dict(version=1, source=str(source), shape=[40,30,30],
                talles=[[1,15,15]], racines=[], brouillon=dict(talle=1,type="R",
                seed=raw[0].tolist(),path=raw.tolist(),interior_click=raw[10].tolist())))
            self.viewer = ViewerModel()
            a = Assistant(self.viewer)
            self.addCleanup(a.close)
            a.resume(folder)
            j = np.linalg.norm(np.asarray(a.preview.data)-raw[15],axis=1).argmin()
            a.pick_draft_center(j)
            a.viewer.dims.set_current_step(0, 5)
            with patch.object(a.center_flow, "resume_corrected") as resume:
                a.marker.add([5,15,15])
            resume.assert_not_called()
            np.testing.assert_array_equal(a.proposal, raw)
            self.assertIn("not beyond", a.status.text())
            a.viewer.dims.set_current_step(0, 35)
            with patch.object(a.center_flow, "resume_corrected") as resume:
                a.marker.add([35,-1,15])
            resume.assert_not_called()
            np.testing.assert_array_equal(a.proposal, raw)
            self.assertIn("dans le TIFF", a.status.text())
