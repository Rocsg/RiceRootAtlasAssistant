import unittest

import numpy as np

from rice_root_atlas_assistant.transition_mesh import (
    classify_points, edit_vertex_patch, make_mesh, slice_segments,
)


T0 = np.array([3.25, 4.5, 5.75])


def plane(uv):
    uv = np.asarray(uv)
    return T0 + np.column_stack((np.full(len(uv), 10.), uv))


def grid(n):
    return np.indices((n, n)).reshape(2, -1).T - n//2


class TransitionMeshTests(unittest.TestCase):
    def test_coarse_grid_and_all_native_slice_planes(self):
        uv = grid(51)
        order = np.random.default_rng(42).permutation(len(uv))
        v, f = make_mesh(plane(uv[order]), uv[order], T0)
        self.assertEqual(len(v), 100)
        self.assertEqual(f.shape, (162, 3))
        self.assertEqual(len(slice_segments(v, f, 0, T0[0]+10)), 36)  # rim, no diagonals
        self.assertEqual(slice_segments(v, f, 0, 0).shape, (0, 2, 3))
        for axis in (1, 2):
            value = T0[axis]+.75
            seg = slice_segments(v, f, axis, value)
            np.testing.assert_allclose(seg[:, :, axis], value)
            np.testing.assert_allclose(seg[:, :, 0], T0[0]+10)
            self.assertAlmostEqual(np.linalg.norm(seg[:, 0]-seg[:, 1], axis=1).sum(), 50.)

    def test_holes_cutouts_and_distant_islands(self):
        uv = grid(41)
        keep = ((uv != (3, 5)).any(axis=1) & (uv[:, 0] != -7)
                & ((uv[:, 0] < 6) | (uv[:, 1] < 6)))
        uv = np.concatenate((uv[keep], grid(3)+10_000))
        v, f = make_mesh(plane(uv), uv, T0)
        q = plane([[3,5], [-7,0], [10,10], [200,200], [2,5], [0,0], [10000,10000]])
        np.testing.assert_array_equal(classify_points(v, f, T0, q), [0,0,0,0,2,2,2])

    def test_sparse_three_corner_cell_and_no_faces(self):
        uv = np.array([[0,0], [1,0], [1,1]])
        v, f = make_mesh(plane(uv), uv, T0)
        self.assertEqual(f.shape, (1, 3))
        self.assertEqual(classify_points(v, f, T0, plane([[0,1]]))[0], 0)
        for invalid in (uv[:2], uv*10, np.tile(uv[0], (3, 1))):
            with self.assertRaises(ValueError):
                make_mesh(plane(invalid), invalid, T0)

    def test_labels_on_shared_edges_chunked_and_zero_rays(self):
        uv = grid(21)
        v, f = make_mesh(plane(uv), uv, T0)
        direction = np.array([10., 2., 2.])
        radii = np.linspace(.1, 3, 30000).reshape(100, 300)
        labels = classify_points(v, f, T0, T0+radii[..., None]*direction)
        self.assertEqual(labels.dtype, np.uint8)
        np.testing.assert_array_equal(labels, 1+(radii >= 1))
        with_zero = T0+np.array([[0,0,0], [-4,0,0], [2,100,0], direction])
        np.testing.assert_array_equal(classify_points(v, f, T0, with_zero), [0,0,0,2])

    def test_local_radial_edits_move_toward_click_on_both_sides(self):
        uv = grid(31)
        v, f = make_mesh(plane(uv), uv, T0)
        original = v.copy()
        for target in (.65, 1.35):
            direction = np.array([10., 1., 1.])
            edited = edit_vertex_patch(v, f, T0, T0+target*direction)
            np.testing.assert_array_equal(v, original)
            np.testing.assert_allclose(np.cross(v-T0, edited-T0), 0., atol=1e-10)
            self.assertTrue(np.all(edited == v, axis=1).any())
            near = T0+(target+np.array([-.01,.01]))[:, None]*direction
            np.testing.assert_array_equal(classify_points(edited, f, T0, near), [1, 2])
        with self.assertRaisesRegex(ValueError, "miss"):
            edit_vertex_patch(v, f, T0, T0+[2.,100.,1.])

    def test_horizontal_rays_hold_query_z_and_vertex_z(self):
        uv = grid(5)
        p = T0+np.column_stack((uv[:, 0]-2, uv[:, 1], np.full(len(uv), 5.)))
        v, f = make_mesh(p, uv, T0)
        q = T0 + np.array([[-3,0,3], [-3,0,7], [0,0,5], [-5,0,5], [-3,0,-7]])
        np.testing.assert_array_equal(classify_points(v, f, T0, q), [1,2,2,0,0])
        w = edit_vertex_patch(v, f, T0, T0+[-3,0,7])
        np.testing.assert_array_equal(w[:, 0], v[:, 0])
        np.testing.assert_array_equal(classify_points(w, f, T0, T0+[[-3,0,6.9], [-3,0,7.1]]), [1,2])

    def test_sloped_transition_spans_both_radial_regimes(self):
        uv = grid(13)
        p = T0 + np.column_stack((uv, 10.+.25*uv[:, 0]-.1*uv[:, 1]))
        v, f = make_mesh(p, uv, T0)
        center = np.broadcast_to(T0, p.shape).copy()
        center[:, 0] = np.minimum(center[:, 0], p[:, 0])
        for scale, label in ((.8, 1), (1.2, 2)):
            q = center+scale*(p-center)
            np.testing.assert_array_equal(classify_points(v, f, T0, q), np.full(len(q), label))

    def test_separate_radial_crossings_are_ambiguous(self):
        uv = grid(3)
        v, f = make_mesh(plane(uv), uv, T0)
        both_v = np.concatenate((v, T0+2*(v-T0)))
        both_f = np.concatenate((f, f+len(v)))
        q = T0 + np.array([15.,0.,0.])
        self.assertEqual(classify_points(both_v, both_f, T0, q), 0)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            edit_vertex_patch(both_v, both_f, T0, q)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            edit_vertex_patch(np.tile(v, (2, 1)), both_f, T0, q)
