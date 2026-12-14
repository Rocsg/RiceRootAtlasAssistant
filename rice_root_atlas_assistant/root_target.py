"""Local root cylinder matching and directional draft repair in native ZYX."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .core import splice
from .stake import mask_grid


@dataclass
class RootTarget:
    center: np.ndarray
    direction: np.ndarray
    radius: float
    half_length: float

    def heading(self, sign):
        return self.direction*sign*(1 if self.direction[0] >= 0 else -1)

    def mesh(self):
        u, v = _basis(self.direction)
        angles = np.arange(32) * (2*np.pi/32)
        ring = self.radius * (np.cos(angles[:, None])*u + np.sin(angles[:, None])*v)
        offset = self.half_length*self.direction
        vertices = self.center + np.vstack((ring-offset, ring+offset))
        i = np.arange(len(ring))
        j = (i+1) % len(ring)
        faces = np.vstack((np.c_[i, j, i+32], np.c_[j, j+32, i+32]))
        return vertices[:, ::-1].astype("float32"), faces.astype("uint32")


def _basis(axis):
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _scores(box, centers, direction, radii, depths):
    """Require a wall with consistent contrast across opposing sectors and sections."""
    u, v = _basis(direction)
    angle = np.arange(8)*np.pi/4
    spokes = np.cos(angle[:, None])*u + np.sin(angle[:, None])*v
    sections = depths[:, None, None]*direction
    scores = []
    for radius in radii:
        def sample(scale):
            offsets = sections + scale*radius*spokes
            coords = centers[:, None, None, :] + offsets
            return map_coordinates(box, np.moveaxis(coords, -1, 0), order=1, cval=np.nan)

        contrast = sample(.82) - sample(1.18)
        pairs = np.minimum(contrast[..., :4], contrast[..., 4:])
        support = np.sort(pairs, axis=-1)[..., 1]
        score = .6*support.mean(axis=1) + .4*contrast.mean(axis=(1, 2))
        scores.append(np.where(np.isfinite(score), score, -np.inf))
    return np.stack(scores, axis=1)


def find_target(volume, point, t0, voxel_um, masks=()):
    point = np.asarray(point, dtype=float)
    direction = point - t0
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1 or not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("Pick a root away from T0 and check the voxel size.")
    direction /= length
    # Keep the read bounded even for very fine scans and lazy TIFF arrays.
    stride = max(1, round(25 / voxel_um))
    spacing = voxel_um*stride
    span = 1000/spacing
    bounds = [slice(max(0, int(p)-int(np.ceil(2600/voxel_um))),
                    min(n, int(p)+int(np.ceil(2600/voxel_um))+1), stride)
              for p, n in zip(point, volume.shape)]
    axes = [np.arange(s.start, s.stop, s.step) for s in bounds]
    box = np.array(volume[tuple(bounds)], dtype=np.float32, copy=True)
    mask_grid(box, masks, *axes)
    # A search over thousands of positions will also find a maximum in pure noise.
    noise = np.nanmedian(np.abs(np.diff(box[::2, ::2], axis=2))) / .954
    origin = np.array([s.start for s in bounds])
    click = (point-origin)/stride
    radii = np.arange(100, 401, 50)/spacing
    radii = radii[radii >= 1]
    if not len(radii):
        raise ValueError("Voxel size is too large to resolve a root wall.")

    def best(centers, axis, depths):
        scores = _scores(box, centers, axis, radii, depths)
        # Prefer the clicked section when several points along a tube match equally well.
        scores *= np.exp(-.12*np.sum(((centers-click)/span)**2, axis=1))[:, None]
        i, r = np.unravel_index(scores.argmax(), scores.shape)
        return scores[i, r], centers[i], radii[r]

    def grid(step, extent):
        values = np.arange(-extent, extent+1)*step/spacing
        return np.stack(np.meshgrid(values, values, values), axis=-1).reshape(-1, 3)

    depth = np.array([-.32, 0., .32])*span
    score, center, radius = best(click + grid(100, 10), direction, depth)
    if score <= 0:
        raise ValueError("No consistent root wall found within 1 mm. Try another point.")
    nearby = center + grid(25, 4)
    _, center, radius = best(nearby[np.all(abs(nearby-click) <= span, axis=1)], direction, depth)
    u, v = _basis(direction)
    winner = -np.inf
    angles = np.tan(np.deg2rad(np.linspace(-10, 10, 9)))
    for a in angles:
        for b in angles:
            axis = direction + a*u + b*v
            axis /= np.linalg.norm(axis)
            score, _, r = best(center[None], axis, np.linspace(-1, 1, 9)*span)
            if score > winner:
                winner, tangent, radius = score, axis, r
    if winner <= max(0, noise):
        raise ValueError("No 2 mm root segment found. Try a point farther from the edge.")
    native = np.rint(origin+stride*center).astype(int)
    limit = int(1000/voxel_um)
    native = np.clip(native, point.astype(int)-limit, point.astype(int)+limit)
    return RootTarget(native, tangent, radius*stride, 1000/voxel_um)


def repair_side(editor, target, inward):
    """Orient the edited end last and never trim past the original seed."""
    if editor.manual_preview is not None:
        raise ValueError("Finish the manual spline edit before restarting 3D tracking.")
    path = editor.proposal[::-1] if inward else editor.proposal
    seed = np.flatnonzero(np.all(path == editor.interior_click, axis=1))
    if len(seed) != 1:
        raise ValueError("Cannot identify the original root center in this draft.")
    start = seed[0]
    closest = start + np.linalg.norm(path[start:]-target, axis=1).argmin()
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[start:closest+1], axis=0), axis=1))]
    back = 1000 / editor.fit_fields[0].value()
    end = start + max(0, np.searchsorted(distance, distance[-1]-back, side="right")-1)
    new = splice(editor.volume, path[:end+1], target, follow=False, report=editor.journal)

    def oriented(index):
        return len(path)-1-index if inward else index

    anchors = {oriented(i) for i in editor.anchors if oriented(i) <= end}
    anchors.update((start, end, len(new)-1))
    corrections = [c for c in editor.center_corrections if oriented(c["index"]) <= end]
    origin = None
    if inward:
        new = new[::-1].copy()
        anchors = {len(new)-1-i for i in anchors}
        corrections = [dict(c, index=c["index"]+len(new)-len(path)) for c in corrections]
        origin = np.rint(new[0]).astype(int), editor.directional_guess(new[0])
    editor.replace(new, sorted(anchors), corrections=corrections, origin=origin)
