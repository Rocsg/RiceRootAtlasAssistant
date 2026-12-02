"""Distal tracking observations and their 3D markers (coordinates in ZYX)."""
import numpy as np


EDGE_TOLERANCE_UM = 500.
CUT_SQUARE_SIDE_UM = 500.


class VolumeBoundary(str):
    def __new__(cls, axis, side):
        stop = super().__new__(cls, "volume boundary reached")
        stop.axis, stop.side = axis, side
        return stop


def endpoint_observation(stop, path, shape, voxel_um):
    if isinstance(stop, VolumeBoundary):
        return dict(kind="cut", reason=str(stop), axis=stop.axis, side=stop.side)
    cut = resolve_endpoint(None, path, shape, voxel_um)
    if cut is not None:
        return cut
    if stop and len(path) >= 2:
        end = np.asarray(path[-1])
        clearance = np.minimum(end, np.asarray(shape)-1-end).min()
        if clearance > 2 and stop.startswith(("window entirely dark", "no bright core wide enough")):
            return dict(kind="probable_tip", reason=str(stop))
    return dict(kind="unknown", reason=str(stop) if stop else "no observed tracking stop")


def resolve_endpoint(observation, path, shape, voxel_um):
    if (observation is not None and observation["kind"] == "cut") or len(path) < 2:
        return observation
    end = np.asarray(path[-1], dtype=float)
    high = np.asarray(shape)-.5
    distances = np.stack((end+.5, high-end))
    nearby = (distances >= 0) & (distances*voxel_um < EDGE_TOLERANCE_UM)
    if not nearby.any():
        return observation
    side, axis = np.unravel_index(np.argmin(np.where(nearby, distances, np.inf)), distances.shape)
    return dict(kind="cut", reason="distal path reaches the volume edge",
                axis=int(axis), side=1 if side else -1)


def cut_outline(path, observation, shape, voxel_um):
    center = np.array(path[-1], dtype=float)
    axis = observation["axis"]
    center[axis] = -.5 if observation["side"] < 0 else shape[axis]-.5
    u, v = np.delete(np.eye(3), axis, axis=0) * (CUT_SQUARE_SIDE_UM / (2 * voxel_um))
    return center + np.array([-u-v, u-v, u+v, -u+v, -u-v]), center


def endpoint_mesh(path, observation, voxel_um):
    """Make a cone ending at the fitted tip."""
    kind = observation["kind"]
    end = np.array(path[-1], dtype=float)
    if kind == "probable_tip":
        tail = np.asarray(path[-6:-1]) - end
        if len(tail) == 0:
            return None
        length = np.linalg.norm(tail, axis=1)
        if not np.any(length > 0):
            return None
        i = np.flatnonzero(length > 0)[0]
        direction = -tail[i] / length[i]
        center = end - direction * (800 / voxel_um)
        u = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        angles = np.arange(24) * (2*np.pi / 24)
        ring = center + (np.cos(angles)[:, None]*u + np.sin(angles)[:, None]*v) * (325 / voxel_um)
        vertices = np.vstack((end, ring, center))
        j = np.arange(1, 25)
        k = j % 24 + 1
        faces = np.vstack((np.column_stack((np.zeros_like(j), j, k)),
                           np.column_stack((np.full_like(j, 25), k, j))))
        return vertices, faces
    return None
