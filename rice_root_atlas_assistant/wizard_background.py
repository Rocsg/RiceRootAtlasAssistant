"""Estimate native-voxel noise using a spatially distributed sample of whole cubes."""
import numpy as np

from .wizard_profile import phase


def estimate_background(volume, *, seed=42, progress=None, advance=lambda _: None):
    nz, ny, nx = (n // 5 for n in volume.shape)
    if not min(nz, ny, nx):
        raise ValueError("The volume must contain complete 5 × 5 × 5 cubes.")
    rng = np.random.default_rng(seed)
    means, indices = [], []
    # Sample full 5³ blocks on a sparse grid, not every block in the TIFF.
    planes = ([int(rng.integers(z, min(z+5, nz))) for z in range(0, nz, 5)]
              if nz >= 25 else range(nz))
    for plane_index, iz in enumerate(planes):
        yoff = int(rng.integers(min(2, ny)))
        xoff = int(rng.integers(min(2, nx)))
        sample_ny, sample_nx = len(range(yoff, ny, 2)), len(range(xoff, nx, 2))
        per_plane = max(1, min(sample_ny * sample_nx, 500_000 // len(planes)))
        with phase("background.sample_plane"):
            slab = np.asarray(volume[5*iz:5*iz+5, :5*ny, :5*nx])
            coarse = slab.reshape(5, ny, 5, nx, 5)[:, yoff::2, :, xoff::2, :].mean(
                axis=(0, 2, 4), dtype=np.float64).ravel()
        # Bound histogram storage on multi-gigavoxel acquisitions.
        ids = (np.arange(coarse.size) if per_plane == coarse.size else
               rng.choice(coarse.size, per_plane, replace=False))
        finite = ids[np.isfinite(coarse[ids])]
        iy, ix = np.unravel_index(finite, (sample_ny, sample_nx))
        indices.append(iz * ny * nx + (yoff+2*iy)*nx + xoff+2*ix)
        means.append(coarse[finite])
        done = plane_index+1
        advance(.9*done/len(planes))
        if progress and (done in (1, len(planes)) or done % max(1, len(planes)//10) == 0):
            progress(f"Background: sampled block plane {done}/{len(planes)}")
    means = np.concatenate(means)
    if not len(means):
        raise ValueError("No finite background candidates.")
    lo, hi = np.percentile(means, [30, 70])
    ids = np.concatenate(indices)[(means >= lo) & (means <= hi)]
    if len(ids) < 8:
        raise ValueError("Too few independent background cubes. Use manual calibration.")
    # One random draw per consecutive depth-ordered stratum, without duplicates.
    ids = [rng.choice(group) for group in np.array_split(ids, min(100, len(ids)))]
    coords = np.array(np.unravel_index(ids, (nz, ny, nx))).T * 5
    stats = []
    for z, y, x in coords:
        with phase("background.measure_cube"):
            cube = np.asarray(volume[z:z+5, y:y+5, x:x+5], dtype=np.float64)
            stats.append([cube.mean(), cube.std(ddof=1)])
        advance(.9+.09*len(stats)/len(coords))
    level, sigma = np.asarray(stats).T
    keep = np.ones(len(stats), dtype=bool)
    for values in (level, sigma):
        mid = np.median(values)
        mad = np.median(np.abs(values - mid))
        keep &= np.abs(values - mid) <= max(4.5 * mad, .25 * np.median(sigma), 1e-10)
    if keep.sum() < max(8, .65 * len(stats)):
        raise ValueError("Background cubes disagree. Inspect the raw image and use manual calibration.")
    mu = float(level[keep].mean())
    noise = float(np.sqrt(np.mean(sigma[keep]**2)))
    if np.percentile(level[keep], 90) - np.percentile(level[keep], 10) > max(2 * noise, 1e-9):
        raise ValueError("Several incompatible background levels. Use manual calibration.")
    return dict(noise=[mu, noise], centers=(coords[keep]+2).tolist(), sampled=len(stats))
