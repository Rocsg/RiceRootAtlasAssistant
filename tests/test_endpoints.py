import unittest

import numpy as np

from rice_root_atlas_assistant.core import trace
from rice_root_atlas_assistant.endpoints import cut_outline, endpoint_mesh, endpoint_observation, resolve_endpoint


class EndpointTests(unittest.TestCase):
    def test_tracker_distinguishes_cut_tip_and_incomplete_path(self):
        z, y, x = np.ogrid[:48, :41, :41]
        tube = (y-20)**2 + (x-20)**2 <= 25
        for limit, max_points, kind in ((48, None, "cut"), (31, None, "probable_tip"),
                                        (48, 12, "unknown"), (47, None, "cut"), (46, None, "cut")):
            with self.subTest(limit=limit, max_points=max_points):
                volume = np.uint8(tube & (z < limit))*160
                stops = []
                path = trace(volume, [8, 20, 20], [2, 20, 20],
                             max_points=max_points, report_stop=stops.append)
                observation = endpoint_observation(stops[0], path, volume.shape, 50.)
                self.assertEqual(observation["kind"], kind)
                if kind == "cut":
                    self.assertEqual((observation["axis"], observation["side"]), (0, 1))

    def test_cut_is_half_mm_square_in_acquisition_plane(self):
        path = [[5, 6, 8], [5, 7, 0]]
        vertices, center = cut_outline(path, dict(kind="cut", axis=2, side=-1), (10, 10, 10), 20.)
        np.testing.assert_allclose(vertices[:, 2], -.5)
        np.testing.assert_allclose(vertices[[0, -1]], [vertices[0], vertices[0]])
        np.testing.assert_allclose(center, [5, 7, -.5])
        np.testing.assert_allclose(vertices[:-1].mean(axis=0), center)
        sides_um = np.linalg.norm(np.diff(vertices, axis=0), axis=1)*20.
        np.testing.assert_allclose(sides_um, 500)

    def test_cut_uses_only_the_distance_to_the_nearest_face(self):
        unknown = dict(kind="unknown", reason="uncertain center")
        shape = (100,)*3
        path = [[80, 50, 50], [88, 50, 50]]
        self.assertEqual(resolve_endpoint(unknown, path, shape, 40.)["kind"], "cut")  # 460 µm
        self.assertIs(resolve_endpoint(unknown, path, shape, 50.), unknown)  # 575 µm
        self.assertIs(resolve_endpoint(unknown, [[80, 50, 50], [87, 50, 50]], shape, 40.), unknown)  # 500 µm
        for path in ([[99, 40, 50], [99, 50, 50]], [[99, 50, 50], [98, 50, 50]]):
            self.assertEqual(resolve_endpoint(unknown, path, shape, 40.)["kind"], "cut")
        endpoint = resolve_endpoint(unknown, [[80, 5, 50], [95, 1, 50]], shape, 40.)
        self.assertEqual((endpoint["axis"], endpoint["side"]), (1, -1))

    def test_cone_has_requested_diameter_height_and_axis(self):
        path = np.array([[30, 50, 40], [33, 54, 40]])
        vertices, faces = endpoint_mesh(path, dict(kind="probable_tip"), 10.)
        tip, base = vertices[0], vertices[-1]
        np.testing.assert_allclose(tip, path[-1])
        np.testing.assert_allclose(tip-base, [48, 64, 0])
        ring = vertices[1:-1]-base
        np.testing.assert_allclose(ring @ (tip-base), 0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(ring, axis=1)*20, 650)
        self.assertEqual(faces.shape, (48, 3))
