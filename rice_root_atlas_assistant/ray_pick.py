"""Pick original TIFF voxels along a camera ray in ZYX coordinates."""
import numpy as np

from .stake import inside


def overview_masks(masks, nz, extend):
    """Extrapolate the locally measured direction without editing the stake."""
    if not extend:
        return masks
    result = []
    for mask in masks:
        if mask.get("origin") == "wizard":
            result.append(mask)
            continue
        nodes = list(mask["nodes"])
        def endpoint(z, points, anchor):
            samples = np.asarray(points, dtype=float)
            if len(samples) == 1:
                return [z, *anchor[1:]]
            dz = samples[:, 0] - samples[:, 0].mean()
            slope = dz @ (samples[:, 1:] - samples[:, 1:].mean(axis=0)) / (dz @ dz)
            center = np.asarray(anchor[1:]) + (z-anchor[0])*slope
            return [z, *center.tolist()]
        if nodes[0][0] > 0:
            nodes.insert(0, endpoint(0, nodes[:11], nodes[0]))
        if nodes[-1][0] < nz-1:
            # Use only measured nodes, not the extrapolated first endpoint.
            measured = mask["nodes"]
            nodes.append(endpoint(nz-1, measured[-11:], measured[-1]))
        result.append(dict(mask, nodes=nodes))
    return result


def section_masks(masks, nz):
    """Extend two-ellipse masks in slice views, preserving older tracked masks."""
    return [overview_masks([mask], nz, True)[0] if "ellipses" in mask else mask
            for mask in masks]


def brightest_voxel(volume, origin, direction, masks=()):
    """Return the frontmost finite positive maximum, or None on a miss."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if (origin.shape != (3,) or direction.shape != (3,) or
            not np.isfinite([origin, direction]).all() or not direction.any()):
        return None
    direction = direction / np.max(np.abs(direction))
    # Move from integer voxel centres to half-open cells [i, i+1).
    corner = origin + .5
    entry, exit_ = 0., np.inf
    for p, d, size in zip(corner, direction, volume.shape):
        if d == 0:
            if not 0 <= p < size:
                return None
        else:
            a, b = -p/d, (size-p)/d
            entry, exit_ = max(entry, min(a, b)), min(exit_, max(a, b))
    if exit_ <= entry:
        return None

    # Each pair of consecutive grid-plane crossings encloses one traversed
    # voxel, even if the ray only clips a small corner of that voxel.
    start = np.clip(corner + entry*direction, 0, volume.shape)
    length = exit_ - entry
    end = np.clip(start + length*direction, 0, volume.shape)
    crossings = [[0., length]]
    for a, b, d in zip(start, end, direction):
        if d != 0:
            planes = np.arange(np.floor(min(a, b))+1, np.ceil(max(a, b)))
            crossings.append((planes-a)/d)
    t = np.unique(np.clip(np.concatenate(crossings), 0, length))
    cells = np.floor(start + ((t[:-1]+t[1:])*.5)[:, None]*direction).astype(int)
    valid = ((cells >= 0) & (cells < volume.shape)).all(axis=1)
    for mask in masks:
        valid &= ~inside(mask, *cells.T)
    cells = cells[valid]
    if len(cells):
        values = volume[tuple(cells.T)]
        hits = np.flatnonzero(np.isfinite(values) & (values > 0))
        if len(hits):
            return cells[hits[np.argmax(values[hits])]]
    return None
