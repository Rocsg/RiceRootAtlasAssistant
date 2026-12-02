import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox

from rice_root_atlas_assistant.center_flow import checkpoint, root_id, grow_chunk
from rice_root_atlas_assistant.project import MANIFEST, read_project
from rice_root_atlas_assistant.widget import Assistant


class CenterFlowTests(unittest.TestCase):
    def test_growth_follows_current_end_and_hides_marker_on_stop(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as d, patch.object(Assistant, "open_views"):
            folder = Path(d)
            source = folder / "scan.tif"
            tifffile.imwrite(source, np.zeros((40, 30, 30), dtype=np.uint8))
            w = Assistant(ViewerModel())
            w.load(source, new_folder=folder)
            w.marker.data = [[2, 15, 15]]
            w.store_tiller(w.point())
            w.proposal = np.array([[15, 15, 15], [16, 15, 15]])
            w.anchors = [1]
            w.guess = {"path": [[15, 15, 15], [2, 15, 15]]}
            camera = SimpleNamespace(center=(0, 0, 0), zoom=3, angles=(10, 20, 30))
            w.companion = SimpleNamespace(scene=SimpleNamespace(camera=camera),tracking_status=QLabel(),
                                          isVisible=lambda: False)
            w.viewer.camera.zoom = 2
            active = w.viewer.layers.selection.active
            flow = w.center_flow
            flow.cancel = flow.chunk_token = Event()
            flow.growth_version = "test.pt"
            flow.inward_pending = True
            flow.last_follow = None
            with patch.object(w, "controls"), patch.object(w, "save_project"), \
                    patch("rice_root_atlas_assistant.center_flow.monotonic", side_effect=[1, 1.1, 1.4]):
                flow.append_chunk((None, ([[12, 14, 13]], ""), False, iter(()), "profil"))
                np.testing.assert_equal(w.focus, [12, 14, 13])
                self.assertEqual(w.viewer.dims.current_step[0], 12)
                self.assertEqual(tuple(w.viewer.camera.center), (12, 14, 13))
                self.assertEqual(camera.center, (12, 14, 13))
                self.assertEqual((w.viewer.camera.zoom, camera.zoom, camera.angles),
                                 (2, 3, (10, 20, 30)))
                self.assertTrue(w.growth_marker.visible)
                self.assertIs(w.viewer.layers.selection.active, active)
                self.assertEqual(w.anchors, [2])
                flow.inward_pending = False
                flow.append_chunk((None, ([[17, 15, 15]], ""), False, iter(()), "profil"))
                np.testing.assert_equal(w.focus, [12, 14, 13])
                flow.append_chunk((None, ([[18, 16, 17]], "Terminé"), False, iter(()), "profil"))
                np.testing.assert_equal(w.focus, [18, 16, 17])
                self.assertFalse(w.growth_marker.visible)
                self.assertIsNone(flow.cancel)
                flow.append_chunk((None, ([[19, 16, 17]], ""), False, iter(()), "profil"))
                np.testing.assert_equal(w.focus, [18, 16, 17])
            w.companion = None
            w.retire()
            self.assertNotIn(w.growth_marker, w.viewer.layers)
            w.close()

    def test_growth_is_bounded_and_preserves_history_on_uncertainty(self):
        volume = np.zeros((30,20,20))
        history = np.array([[z,10,10] for z in range(10)])
        def next_center(model, volume, points):
            return None if points[-1,0] >= 15 else points[-1]+[3,0,0]
        cancel = Event()
        extra,reason = grow_chunk(None,volume,history,cancel,predict=next_center)
        np.testing.assert_equal(extra,[[12,10,10],[15,10,10]])
        self.assertIn("Uncertain",reason)
        self.assertEqual(len(history),10)
        cancel.set()
        def unexpected(*args):
            self.fail("L’inférence ne doit pas partir après une pause.")
        self.assertEqual(grow_chunk(None,volume,history,cancel,predict=unexpected),([], ""))

    def test_first_validation_checkpoints_resume_and_deletion(self):
        app = QApplication.instance() or QApplication([])
        jobs = []

        def record_training(volume, roots, folder, previous, ids, cancelled=None):
            self.assertTrue((folder/"projet-racines.json").exists())
            self.assertEqual([root_id(r) for r in read_project(folder)["racines"]], ids)
            self.assertEqual(roots[0]["tiller_zyx"],[2,20,20])
            jobs.append((ids, previous))
            name = f"test-{len(jobs)}.pt"
            path = checkpoint(folder,name)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"test version")
            return name,ids,{"version":len(jobs)}

        def settle(w):
            deadline = time.monotonic()+10
            while w.center_flow.worker is not None and time.monotonic()<deadline:
                app.processEvents()
                time.sleep(.002)
            self.assertIsNone(w.center_flow.worker)

        with TemporaryDirectory() as d, patch.object(Assistant,"open_views"), \
                patch("rice_root_atlas_assistant.center_flow.train_version",side_effect=record_training):
            folder = Path(d)
            z,y,x = np.ogrid[:45,:40,:40]
            source = folder/"scan.tif"
            tubes = (((x-20)**2+(y-20)**2<25) | ((x-32)**2+(y-20)**2<25))
            tifffile.imwrite(source,np.uint8(tubes&(z<42))*160)
            w = Assistant(ViewerModel())
            w.load(source,new_folder=folder)
            w.marker.data = [[2,20,20]]
            w.store_tiller(w.point())
            w.marker.data = [[10,20,20]]
            w.propose()
            self.assertEqual(jobs,[])
            w.code.setText("R1")
            w.accept()
            settle(w)
            self.assertEqual(len(jobs),1)
            reference = read_project(folder)["reseau_centre"]
            self.assertEqual(reference["active"],"test-1.pt")
            self.assertIsNone(jobs[0][1])
            fresh = Assistant(ViewerModel())
            target = folder/"nouveau"
            target.mkdir()
            with patch.object(QFileDialog,"getExistingDirectory",return_value=str(target)), \
                 patch.object(QMessageBox,"question",return_value=QMessageBox.Yes), \
                 patch.object(QFileDialog,"getOpenFileName",return_value=(str(folder/MANIFEST),"")), \
                 patch("rice_root_atlas_assistant.neural_tracker.load",
                       side_effect=lambda p: {"architecture":"test", "payload":p.read_bytes()}), \
                 patch("rice_root_atlas_assistant.neural_tracker.save",side_effect=lambda data,p: p.write_bytes(data["payload"])):
                fresh.new_project(source)
                settle(fresh)
            state = read_project(target)
            self.assertEqual((state["racines"], state["talles"], state["brouillon"]), ([], [], None))
            net = state["reseau_centre"]
            self.assertEqual(net["roots"], [])
            self.assertEqual(net["active"], net["initial"])
            self.assertTrue(net["use_for_growth"])
            self.assertEqual(checkpoint(target,net["active"]).read_bytes(), b"test version")
            self.assertEqual(read_project(folder)["reseau_centre"], reference)
            w2 = Assistant(ViewerModel())
            w2.resume(folder)
            self.assertIsNone(w2.center_flow.worker)
            self.assertEqual(w2.center_flow.active,reference["active"])
            # Keep this test independent of the optional ML runtime.
            w2.center_flow.enabled.setChecked(False)
            w2.marker.data = [[15,20,32]]
            w2.propose()
            w2.code.setText("R2")
            w2.accept()
            settle(w2)
            self.assertEqual(jobs[1][1],"test-1.pt")
            w2.delete_root(0)
            settle(w2)
            self.assertIsNone(jobs[2][1])
            self.assertTrue(checkpoint(folder,"test-1.pt").exists())
            self.assertEqual(read_project(folder)["reseau_centre"]["active"],"test-3.pt")

    def test_project_checkpoint_path_is_confined(self):
        for name in ("../model.pt","/tmp/model.pt","root.json",None):
            with self.assertRaises(ValueError):
                checkpoint(Path(os.curdir),name)

    def test_hybrid_votes_and_geometry_without_neural_veto(self):
        from rice_root_atlas_assistant.center_flow import hybrid_steps,neural_share
        from rice_root_atlas_assistant.core import trace
        z,y,x=np.ogrid[:110,:30,:30]
        volume=(((z<100)&((y-15)**2+(x-15)**2<=36))*160).astype('B')
        seed,tiller=np.array([4,15,15]),np.array([1,15,15])
        baseline=trace(volume,seed,tiller)
        def follow(weight):
            return np.vstack([seed,*hybrid_steps({},volume,[seed],tiller,weight,from_seed=True)])
        with patch("rice_root_atlas_assistant.neural_tracker.score_plane",return_value=None):
            np.testing.assert_equal(follow(neural_share(1)),baseline)
        def uniform(model,volume,h,*,tiller,voxel_um):
            return np.ones((13,13)),np.array([h[-1,0]+5,15,15]),np.eye(3)[1:]
        with patch("rice_root_atlas_assistant.neural_tracker.score_plane",side_effect=uniform):
            np.testing.assert_equal(follow(neural_share(1)),baseline)
        def suggest(model,volume,h,*,tiller,voxel_um):
            field=np.zeros((13,13))
            field[6,8]=1
            return field,np.array([h[-1,0]+5,15,15]),np.eye(3)[1:]
        with patch("rice_root_atlas_assistant.neural_tracker.score_plane",side_effect=suggest):
            low,high=follow(.1),follow(neural_share(1))
        self.assertGreater(len(low),90)
        self.assertEqual(low[1,2],15)
        self.assertEqual(high[1,2],17)
        self.assertEqual([neural_share(n) for n in (0,1,2,5,100)], [.6, .6, .65, .8, .8])
        self.assertEqual([neural_share(n, imported=True) for n in range(7)],
                         [.7, .7, .7, .7, .75, .8, .8])

    def test_hybrid_inward_continues_through_a_wide_single_root(self):
        from itertools import islice
        from rice_root_atlas_assistant.center_flow import hybrid_steps
        from rice_root_atlas_assistant.core import trace_steps
        z,y,x = np.ogrid[:70,:42,:42]
        volume = (((z<65)&((y-21)**2+(x-21)**2<=144))*160).astype("B")
        seed,tiller = [8,21,21],[68,21,21]
        old = trace_steps(volume,seed,tiller,heading=[1,0,0],inward=True,inward_guess=True,ambiguity_grace=3)
        np.testing.assert_array_equal(next(old),seed)
        with self.assertRaisesRegex(StopIteration, "plateau large"):
            next(old)
        history = [[7,21,21],seed]
        with patch("rice_root_atlas_assistant.neural_tracker.score_plane", return_value=None):
            followed = list(islice(hybrid_steps({},volume,history,tiller,.7,inward=True), 8))
        np.testing.assert_array_equal(followed, [[z,21,21] for z in range(9,17)])

    def test_growth_profile_separates_neural_and_tracking_time(self):
        from rice_root_atlas_assistant.center_flow import GrowthProfile
        profile = GrowthProfile()
        def steps():
            yield profile.evaluate(lambda: "centre")
        stream = steps()
        before = profile.snapshot()
        with patch("rice_root_atlas_assistant.center_flow.perf_counter",
                   side_effect=[0, 1, 3, 5, 6, 8]):
            self.assertEqual(profile.advance(stream), "centre")
            with self.assertRaises(StopIteration):
                profile.advance(stream)
        self.assertEqual(profile.snapshot(), (7, 2, 1, 1))
        self.assertIn("geometry and ranking 5.000 s", profile.report_since(before))
        self.assertIn("network 2.000 s (1 evaluation(s))", profile.report_since(before))

    def test_hybrid_resume_uses_the_previous_hundred_points(self):
        from rice_root_atlas_assistant.center_flow import hybrid_steps
        from rice_root_atlas_assistant.core import beam_vote
        z,y,x = np.ogrid[:120,:21,:21]
        volume = np.uint8(np.broadcast_to((y-10)**2+(x-10)**2<=16,(120,21,21)))*150
        history = np.column_stack((np.arange(1,102),np.full(101,10),np.full(101,10)))
        seen = []
        def record(scores,dist,axis,index,origin,path,**kwargs):
            seen.append(len(path))
            return beam_vote(scores,dist,axis,index,origin,path,**kwargs)
        with patch("rice_root_atlas_assistant.core.beam_vote",side_effect=record), \
             patch("rice_root_atlas_assistant.neural_tracker.score_plane",return_value=None):
            points = list(hybrid_steps({},volume,history,[0,10,10],.6))
        self.assertTrue(points)
        self.assertTrue(seen)
        self.assertEqual(seen[0],101)
