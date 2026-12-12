"""Fit the automatic stake centerline with small, bounded changes of slope."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


MIN_RADIUS_UM = 150_000.


def stabilize(z, centers, voxel_um, weights=None):
    """Regularize XY only; preserve the Z stations and the fitted section shapes."""
    centers = np.asarray(centers, dtype=float)
    if len(centers) < 3:
        return centers
    z = np.asarray(z, dtype=float)
    step = np.median(np.diff(z))
    h = np.diff(z)/step
    left, right = 2/((h[:-1]+h[1:])*h[:-1]), 2/((h[:-1]+h[1:])*h[1:])
    i = np.arange(len(centers)-2)
    delta = coo_matrix((np.r_[left, -left-right, right],
                        (np.tile(i, 3), np.r_[i, i+1, i+2])),
                       shape=(len(i), len(centers))).tocsc()
    # For nearly vertical tracks, bounding |d²(XY)/dZ²| also bounds curvature.
    limit = voxel_um*step**2/MIN_RADIUS_UM
    weights = np.ones(len(z)) if weights is None else np.maximum(.25, weights)
    design = np.column_stack((np.ones(len(z)), (z-z.mean())/step))
    weighted = np.sqrt(weights[:, None])
    line = design @ np.linalg.lstsq(design*weighted, centers*weighted, rcond=None)[0]
    target = centers-line
    rho = 12.
    solve = factorized(diags(weights, format="csc")+rho*(delta.T @ delta))
    rhs = weights[:, None]*target
    aux = dual = np.zeros((len(i), 2))
    # Split the fit and acceleration penalty. Group shrinkage favors straight
    # spans, while projecting onto the disk bounds the combined XY acceleration.
    for _ in range(500):
        fit = solve(rhs+rho*delta.T @ (aux-dual))
        acceleration = delta @ fit
        v = acceleration+dual
        magnitude = np.linalg.norm(v, axis=1)
        next_aux = v * (np.clip(magnitude-limit/rho, 0, limit)
                        / np.maximum(magnitude, 1e-20))[:, None]
        dual = v-next_aux
        if max(np.max(np.abs(acceleration-next_aux)), np.max(np.abs(next_aux-aux))) <= limit*1e-3:
            break
        aux = next_aux
    # Remove any residual bound violation after a finite number of iterations.
    peak = np.max(np.linalg.norm(acceleration, axis=1))
    return line + fit*(min(1., limit/peak) if peak else 1.)
