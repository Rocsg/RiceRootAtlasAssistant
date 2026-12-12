import numpy as np


def smooth_crossings(indices, component, tissue):
    """One transverse pass on radial depths; return fractional radial bins."""
    depth = indices.astype(float)
    delta = np.zeros_like(depth)
    weight = np.zeros_like(depth)
    for axis in (0, 1):
        d, keep = depth.swapaxes(0, axis), component.swapaxes(0, axis)
        left, mid, right = d[:-2], d[1:-1], d[2:]
        # Use pairs: a slope stays a slope, even at the edge of a tiller.
        valid = keep[:-2] & keep[1:-1] & keep[2:]
        valid &= (abs(left-mid) <= 2) & (abs(right-mid) <= 2)
        delta.swapaxes(0, axis)[1:-1] += valid*((left+right)/2-mid)
        weight.swapaxes(0, axis)[1:-1] += valid
    step = np.clip(.5*delta/np.maximum(weight, 1), -.5, .5)
    u, v = np.indices(depth.shape)
    toward = np.clip(indices + np.sign(step).astype(int), 0, tissue.shape[0]-1)
    return depth + np.where(tissue[toward, u, v] > 0, step, 0)
