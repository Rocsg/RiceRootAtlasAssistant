import tempfile
import unittest
from time import monotonic,sleep
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication

from rice_root_atlas_assistant.core import GrowthGuard, trace_from_interior
from rice_root_atlas_assistant.project import read_project, write_project
from rice_root_atlas_assistant.root_target import find_target, repair_side
from rice_root_atlas_assistant.widget import Assistant


class InteriorTests(unittest.TestCase):
    def test_3d_target_matches_a_tilted_tube_and_draws_two_mm(self):
        z, y, x = np.ogrid[-80:81, -80:81, -80:81]
        slope = np.tan(np.deg2rad([7.5, -5]))
        tube = ((x-z*slope[1])**2 + (y-z*slope[0])**2 <= 8**2).astype("uint8")*150
        target = find_target(tube, [80, 85, 86], [3, 85, 86], 25)
        dz, dy, dx = target.center-80
        np.testing.assert_allclose([dy, dx], dz*slope, atol=1.5)
        np.testing.assert_allclose(target.direction[1:]/target.direction[0], slope, atol=.05)
        vertices, _ = target.mesh()
        self.assertAlmostEqual(np.linalg.norm(vertices[0]-vertices[32])*25, 2000, places=2)
        with self.assertRaisesRegex(ValueError, "No consistent"):
            find_target(np.zeros_like(tube), [80, 85, 86], [3, 85, 86], 25)
        with self.assertRaisesRegex(ValueError, "No .*root"):
            find_target(np.random.default_rng(42).normal(100, 10, tube.shape),
                        [80, 85, 86], [3, 85, 86], 25)

    def test_3d_repair_trims_one_mm_along_selected_side_without_crossing_seed(self):
        from unittest.mock import Mock
        editor = Mock(manual_preview=None, center_corrections=[], anchors=[60])
        editor.fit_fields = [Mock()]
        editor.fit_fields[0].value.return_value = 25
        volume = np.zeros((141, 40, 40), dtype="uint8")
        volume[:, 17:24, 17:24] = 170
        editor.volume = volume
        editor.proposal = np.array([[z, 20, 20] for z in range(10, 131)])
        editor.interior_click = [70, 20, 20]
        for inward, target_z, join_z in ((True, 15, 55), (False, 125, 85), (True, 46, 70)):
            repair_side(editor, [target_z, 20, 22], inward)
            path, anchors = editor.replace.call_args.args
            np.testing.assert_array_equal(path[0 if inward else -1], [target_z, 20, 22])
            self.assertIn([join_z, 20, 20], path[anchors].tolist())
            np.testing.assert_array_equal(path[-61:] if inward else path[:61],
                                          editor.proposal[-61:] if inward else editor.proposal[:61])

    @staticmethod
    def tube():
        z,y,x = np.ogrid[:65,:32,:32]
        return (((z>=11)&(z<=56)&((y-16)**2+(x-16)**2<=16))*170).astype('B')

    def test_tiller_polarity_gap_and_anchor(self):
        for flip in (False,True):
            volume = self.tube()
            tiller = [63 if flip else 3,16,16]
            click = [33,16,16]
            path,i,guess = trace_from_interior(volume,click,tiller)
            self.assertEqual(list(path[:,0]),list(range(56,10,-1) if flip else range(11,57)))
            np.testing.assert_equal(path[i],click)
            np.testing.assert_equal(guess['path'],[path[0],tiller])
            self.assertEqual(guess['last_tracked'],0)

    def test_direction_buttons_share_origin_and_rearm_last_slice(self):
        from time import monotonic
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Assistant,"open_views"):
            folder = Path(tmp)
            source = folder/"tube.tif"
            tifffile.imwrite(source,self.tube())
            a = Assistant(ViewerModel())
            a.load(source,new_folder=folder)
            a.marker.add([63,16,16])
            a.store_tiller(a.point())
            click = [33,16,16]
            a.marker.add(click)
            def wait():
                end = monotonic()+10
                while a.center_flow.cancel is not None or a.center_flow.growing is not None:
                    app.processEvents()
                    self.assertLess(monotonic(),end)
                self.assertIsNotNone(a.slice_edit)
            self.assertFalse(a.interrupt_button.isEnabled())
            a.up_button.click()
            self.assertTrue(a.interrupt_button.isEnabled())
            partial = a.proposal.copy()
            a.interrupt_button.click()
            self.assertFalse(a.interrupt_button.isEnabled())
            end = monotonic()+10
            while a.center_flow.growing is not None:
                app.processEvents()
                self.assertLess(monotonic(),end)
            np.testing.assert_equal(a.proposal,partial)
            a.up_button.click()
            wait()
            self.assertFalse(a.interrupt_button.isEnabled())
            np.testing.assert_equal(a.proposal[[0,-1]],[[56,16,16],click])
            self.assertEqual(a.viewer.dims.current_step[0],56)
            a.marker.add([56,17,16])
            wait()
            np.testing.assert_equal(a.proposal[0],[56,17,16])
            upper = a.proposal.copy()
            from rice_root_atlas_assistant.core import trace_steps
            with patch("rice_root_atlas_assistant.core.trace_steps",wraps=trace_steps) as trace:
                a.start_button.click()
                wait()
                args = trace.call_args
                np.testing.assert_equal(args.args[1],click)
                np.testing.assert_equal(args.kwargs["prefix"],upper[:-1])
                self.assertEqual(args.kwargs["initial_z"],-1)
            np.testing.assert_equal(a.proposal[:len(upper)],upper)
            np.testing.assert_equal(a.proposal[-1],[11,16,16])
            np.testing.assert_equal(np.sum(np.all(a.proposal==click,axis=1)),1)
            a.marker.add([11,17,16])
            wait()
            state = read_project(folder)["brouillon"]
            np.testing.assert_equal(state["path"][-1],[11,17,16])
            np.testing.assert_equal(state["path"][:len(upper)],upper)
            self.assertEqual(state["interior_click"],click)
            a.retire()

    def test_transient_vs_persistent_wide_section(self):
        z,y,x = np.ogrid[:70,:50,:50]
        for thickness,expected in [(3,56),(4,35)]:
            radius = np.where((z>=36)&(z<36+thickness),11,4)
            v = (((z>=10)&(z<=56)&((y-25)**2+(x-25)**2<=radius**2))*170).astype('B')
            path,i,guess = trace_from_interior(v,[25,25,25],[65,25,25])
            self.assertEqual(path[0,0],expected)
            self.assertEqual(i,expected-25)
            self.assertEqual(guess['path'][0][0],expected)

    def test_save_resume_and_validate_single_spline(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Assistant,'open_views'):
            folder = Path(tmp)
            source = folder/'tube.tif'
            tifffile.imwrite(source,self.tube())
            a = Assistant(ViewerModel())
            a.load(source,new_folder=folder)
            a.marker.data=[[3,16,16]]
            a.store_tiller(a.point())
            a.marker.data=[[33,16,16]]
            a.propose(interior=True)
            draft = read_project(folder)['brouillon']
            self.assertEqual(draft['interior_click'],[33,16,16])
            self.assertEqual(draft['seed'],[11,16,16])
            b = Assistant(ViewerModel())
            b.resume(folder)
            b.code.setText('R1')
            with patch.object(b.center_flow,'maybe_train'):
                b.accept()
            root = read_project(folder)['racines'][0]
            self.assertEqual(root['interior_click'],draft['interior_click'])
            self.assertEqual(root['raw_path'][root['anchor_indices'][0]],draft['interior_click'])
            self.assertIn(draft['interior_click'],root['path'])
            self.assertNotIn([3,16,16],root['path'])
            a.close()
            b.close()

    def test_manual_splice_chooses_either_end_and_undo_restores_origin(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Assistant,'open_views'):
            folder = Path(tmp)
            source = folder/'tube.tif'
            volume = self.tube()
            tifffile.imwrite(source,volume)
            raw = [[z,16,16] for z in range(26,43)]
            draft = dict(path=raw,seed=raw[0],talle=1,type="R1",anchor_indices=[8])
            write_project(folder,dict(version=1,source=str(source),shape=list(volume.shape),
                                      talles=[[3,16,16]],racines=[],brouillon=draft))
            a = Assistant(ViewerModel())
            a.resume(folder)
            for proximal in (True,False):
                for correction in (False,True):
                    with self.subTest(proximal=proximal,correction=correction):
                        end = 28 if proximal else 40
                        target = 23 if proximal else 46
                        a.marker.data = ([[end,16,16]] if correction else []) + [[target,16,16]]
                        a.revise(correction)
                        result = read_project(folder)['brouillon']
                        first,last = (11,42) if proximal else (26,56)
                        np.testing.assert_allclose(a.proposal[:,0],np.arange(first,last+1))
                        self.assertEqual(result['seed'],[first,16,16])
                        self.assertIn([34,16,16],[result['path'][i] for i in result['anchor_indices']])
                        a.undo()
                        np.testing.assert_equal(a.proposal,raw)
                        self.assertEqual(read_project(folder)['brouillon']['seed'],raw[0])
            a.close()

    def test_model_handoff_appends_without_replacing_inward_branch(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Assistant,'open_views'):
            folder = Path(tmp)
            source = folder/'tube.tif'
            tifffile.imwrite(source,self.tube())
            a = Assistant(ViewerModel())
            a.load(source,new_folder=folder)
            a.marker.data=[[3,16,16]]
            a.store_tiller(a.point())
            a.center_flow.active='saved.pt'
            a.marker.data=[[33,16,16]]
            with patch.object(a.center_flow,'toggle_growth') as launch:
                a.propose(interior=True)
            launch.assert_called_once_with(from_seed=False)
            np.testing.assert_equal(a.proposal[a.anchors[0]],[33,16,16])
            np.testing.assert_equal(a.proposal[-1],[48,16,16])
            np.testing.assert_equal(a.proposal[0],[30,16,16])
            a.center_flow.model = object()
            frames = []
            from rice_root_atlas_assistant.neural_tracker import _frame
            def score(model,volume,history,*,tiller,voxel_um):
                self.assertIs(model,a.center_flow.model)
                _,axes = _frame(history,tiller)
                frames.append(axes)
                return None
            with patch("rice_root_atlas_assistant.neural_tracker.score_plane",side_effect=score):
                a.center_flow.toggle_growth()
                deadline = monotonic()+10
                while (a.center_flow.growing or a.center_flow.cancel) and monotonic()<deadline:
                    app.processEvents()
                    sleep(.002)
            np.testing.assert_equal(a.proposal[:,0],np.arange(11,57))
            np.testing.assert_equal(a.proposal[a.anchors[0]],[33,16,16])
            np.testing.assert_equal(a.guess["path"],[[11,16,16],[3,16,16]])
            self.assertEqual({f[0,0] for f in frames},{-1.,1.})
            self.assertGreater(a.center_flow.profile.evaluations, 0)
            self.assertIn("Combined tracking profile", a.console.toPlainText())
            self.assertIn("network", a.console.toPlainText())
            for f in frames:
                self.assertAlmostEqual(np.linalg.det(f),1.)
            self.assertFalse(read_project(folder)["brouillon"]["inward_pending"])
            a.close()

    def test_mirrored_return_guard_allows_transverse(self):
        inward = GrowthGuard([0,0,0],inward=True)
        outward = GrowthGuard([0,0,0])
        line = np.array([[i,0,0] for i in range(20,29)])
        self.assertIn("outward",inward.stop_reason(line))
        self.assertIsNone(outward.stop_reason(line))
        self.assertIsNone(inward.stop_reason(line[::-1]))
        self.assertIn("talle",outward.stop_reason(line[::-1]))
        self.assertIsNone(inward.stop_reason([[50,i,0] for i in range(9)]))
