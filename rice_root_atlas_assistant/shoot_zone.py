"""Estimate the shoot direction and its boundary in native ZYX coordinates."""
from math import ceil

import numpy as np

from .ray_pick import section_masks
from .stake import inside

SLICES = 500
SAMPLES = 64
HALF_WIDTH_UM = 10_000
GRID_SIZE = 200


def estimate(volume, annotation, masks, limits, noise, *, cancelled):
    t0 = np.asarray(annotation["t0_zyx"], dtype=float)
    z0 = annotation["z"]
    voxel_um = annotation["voxel_um"]
    end = min(volume.shape[0] - 1, z0 + SLICES)
    if end - z0 < 8:
        raise ValueError("Fewer than 8 slices are available above the shoot boundary.")
    low, high = limits
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError("The image contrast limits do not define a usable tissue threshold.")
    threshold = low + .22 * (high - low)
    if noise is not None:
        threshold = max(threshold, noise[0] + 3 * noise[1])

    radius = HALF_WIDTH_UM / voxel_um
    starts = np.maximum(0, np.floor(t0[1:] - radius).astype(int))
    stops = np.minimum(volume.shape[1:], np.ceil(t0[1:] + radius + 1).astype(int))
    step = max(1, ceil(max(stops - starts) / GRID_SIZE))
    ys = np.arange(starts[0], stops[0], step)
    xs = np.arange(starts[1], stops[1], step)
    masks = section_masks(masks, volume.shape[0])
    zs = np.unique(np.linspace(z0 + 1, end, min(SAMPLES, end - z0)).round().astype(int))
    centers = []
    for z in zs:
        if cancelled.is_set():
            return None
        image = np.asarray(volume[z, starts[0]:stops[0]:step, starts[1]:stops[1]:step])
        tissue = np.isfinite(image) & (image > threshold)
        for mask in masks:
            tissue &= ~inside(mask, z, ys[:, None], xs[None, :])
        count = np.count_nonzero(tissue)
        if count < 4 or count > .8 * tissue.size:
            continue
        iy, ix = np.nonzero(tissue)
        centers.append((z, np.mean(ys[iy]), np.mean(xs[ix])))

    if len(centers) < max(4, ceil(len(zs) / 2)):
        raise ValueError("Too few slices contain identifiable shoot tissue.")
    centers = np.asarray(centers)
    z = centers[:, 0]
    keep = np.ones(len(z), dtype=bool)
    for _ in range(3):
        coeff = np.linalg.lstsq(np.c_[z[keep], np.ones(keep.sum())], centers[keep, 1:], rcond=None)[0]
        residual = np.linalg.norm(centers[:, 1:] - np.c_[z, np.ones(len(z))] @ coeff, axis=1)
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median))
        revised = residual <= max(2 * step, median + 3 * 1.4826 * mad)
        if revised.sum() < max(4, ceil(len(zs) / 2)):
            break
        keep = revised
    coeff = np.linalg.lstsq(np.c_[z[keep], np.ones(keep.sum())], centers[keep, 1:], rcond=None)[0]
    residual = np.linalg.norm(centers[:, 1:] - np.c_[z, np.ones(len(z))] @ coeff, axis=1)
    if np.ptp(z[keep]) < (end - z0) / 2:
        raise ValueError("Shoot tissue is not supported over enough of the sampled depth.")
    if np.median(residual[keep]) > max(3 * step, radius / 4):
        raise ValueError("Shoot tissue centers are too dispersed to estimate a reliable axis.")
    direction = np.array([1., *coeff[0]])
    direction /= np.linalg.norm(direction)
    point = t0 + (z0 - t0[0]) * direction / direction[0]
    return point, direction


def outline(point, direction, shape):
    """Intersection of the boundary plane with the volume box, and the axis segment."""
    bounds = np.asarray(shape, dtype=float) - 1
    vertices = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        if abs(direction[axis]) < 1e-12:
            continue
        for a in (0., bounds[other[0]]):
            for b in (0., bounds[other[1]]):
                p = np.zeros(3)
                p[other] = a, b
                p[axis] = -np.dot(p - point, direction) / direction[axis]
                if -1e-8 <= p[axis] <= bounds[axis] + 1e-8:
                    vertices.append(p)
    if len(vertices) < 3:
        return None, None
    vertices = np.unique(np.round(vertices, 8), axis=0)
    if len(vertices) < 3:
        return None, None
    center = vertices.mean(axis=0)
    basis = vertices[0] - center
    basis /= np.linalg.norm(basis)
    second = np.cross(direction, basis)
    angles = np.arctan2((vertices - center) @ second, (vertices - center) @ basis)
    vertices = vertices[np.argsort(angles)]
    lo, hi = -np.inf, np.inf
    for p, d, bound in zip(point, direction, bounds):
        if abs(d) < 1e-12:
            if not 0 <= p <= bound:
                return np.vstack((vertices, vertices[0])), None
        else:
            a, b = -p / d, (bound - p) / d
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    axis = np.array([point + lo * direction, point + hi * direction]) if lo <= hi else None
    return np.vstack((vertices, vertices[0])), axis
