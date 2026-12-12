from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rice_root_atlas_assistant import transition_mesh_store as store


class MeshStoreTests(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        project = Path(contexts.enter_context(TemporaryDirectory(dir=".")))
        # A small real CT crop on a non-unit native lattice.
        z, y, x = np.indices((41, 41, 45))
        volume = (10+.1*z+.2*x+.3*y).astype(np.float32)
        volume[19:22, 21:24, 21:24] = 0
        self.editor = SimpleNamespace(
            project=project, tillers=[[20, 20, 10]], junction_slot=1,
            fit_fields=[SimpleNamespace(value=lambda: 50.)], volume=volume,
            stakes=[dict(nodes=[[0, 20, 22], [40, 20, 22]], axes=np.eye(2), radii=[.6, .6])],
            background_noise=(0., .1))
        self.anchor = np.array([20., 20., 24.])
        self.v = np.array([[16, 16, 24], [16, 24, 24], [24, 24, 24], [24, 16, 24]], float)
        self.f = np.array([[0, 1, 2], [0, 2, 3]])
        contexts.enter_context(patch.object(store.model.joint, "PITCH_UM", 100.))
        contexts.enter_context(patch.object(store.model.joint, "OFFSETS", np.arange(-12, 13)*100.))
        contexts.enter_context(patch.object(store.model, "PITCH", 100.))
        contexts.enter_context(patch.object(store.model, "HALF", np.array([3, 3, 3])))
        contexts.enter_context(patch.object(store, "_BATCH", 23))

    def save(self, number=1, **kwargs):
        return store.save_mesh(self.editor, number, self.v, self.f, self.anchor, **kwargs)

    def test_validate_reopen_reassign_locally(self):
        with patch.object(store.transition_mesh, "classify_points",
                          wraps=store.transition_mesh.classify_points) as classify:
            status = self.save()
            self.assertGreater(classify.call_count, 1)
            self.assertTrue(all(len(c.args[-1]) <= 23 for c in classify.call_args_list))
        self.assertIn("junction", status)
        self.assertIn("leaf", status)
        reopened = SimpleNamespace(**vars(self.editor))
        for expected, actual in zip((self.v, self.f, self.anchor), store.load_mesh(reopened, 1)):
            np.testing.assert_array_equal(expected, actual)
        def at(point):
            i = np.rint((point-origin)/step).astype(int)
            return a[tuple(i)] if ((i >= 0) & (i < a.shape)).all() else 0
        a, origin, step = store.load_labels(reopened, 1)
        self.assertEqual(step, 2.)
        self.assertFalse(a.flags.writeable)
        self.assertLess(a.size, self.editor.volume.size)
        self.assertEqual(at([20, 20, 20]), 1)  # near T0
        self.assertEqual(at([20, 20, 26]), 2)  # outward
        self.assertEqual(at([20, 20, 22]), 0)  # stake
        self.assertEqual(at([20, 22, 22]), 0)  # background
        self.assertEqual(at([20, 20, 32]), 0)  # same ray but beyond depth support
        self.assertEqual(at([20, 26, 24]), 0)  # outside triangles
        self.v[:, 2] += 4
        self.save()
        a, origin, step = store.load_labels(reopened, 1)
        self.assertEqual(at([20, 20, 26]), 1)

    def test_inverse_patch_matches_shared_sampler(self):
        t0 = np.array(self.editor.tillers[0])
        for delta in ([9, 4, 8], [-3, 2, 8], [2, 3, 6], [8, 0, 0]):
            anchor = t0+delta
            half = store.model.HALF
            _, inside = store._support(anchor, t0, 50)
            grid, good = store.model.radial_grid(anchor, t0, 50, half+1)
            limits = np.array(grid.shape[:-1])-1
            index = np.moveaxis(np.indices(grid.shape[:-1]), 0, -1)
            expected = ((index > 0) & (index < limits)).all(-1)
            np.testing.assert_array_equal(inside(grid[good]), expected[good])

    def test_atomic_install_independence_and_cancel(self):
        sentinel = self.editor.project/"projet-racines.json"
        sentinel.write_text('{"junction_mask": "untouched"}')
        self.save(2)
        self.save()
        self.assertEqual(store.saved_ids(self.editor), (1, 2))
        contents = {p: p.read_bytes() for p in self.editor.project.iterdir()}
        self.v[:, 2] += 2
        with patch.object(store.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save()
        def cancel():
            raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.save(check=cancel)
        self.assertEqual(contents, {p: p.read_bytes() for p in self.editor.project.iterdir()})
        self.save()
        self.assertEqual(sentinel.read_bytes(), contents[sentinel])
        other = self.editor.project/"transition-mesh-tiller-2.npz"
        self.assertEqual(other.read_bytes(), contents[other])

    def test_unsaved_and_incompatible_projects(self):
        self.assertEqual(store.saved_ids(SimpleNamespace()), ())
        self.assertIsNone(store.load_mesh(self.editor, 1))
        self.assertIsNone(store.load_labels(self.editor, 1))
        self.assertEqual(list(self.editor.project.iterdir()), [])
        self.save()
        for key, value in (("tillers", [[20, 20, 9]]),
                           ("fit_fields", [SimpleNamespace(value=lambda: 51.)]),
                           ("volume", self.editor.volume[1:])):
            with patch.object(self.editor, key, value):
                for load in (store.load_mesh, store.load_labels):
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        load(self.editor, 1)
