"""Sparse local heatmaps in original voxel coordinates."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from . import seed_net
from . import deep_seeds


@dataclass
class RadialTile:
    axes: tuple
    scores: np.ndarray
    tiller: np.ndarray

    def plane(self, z):
        zs, ys, xs = self.axes
        if not zs[0] <= z <= zs[-1]:
            return None
        # The clipped edge cells can be shorter than stride, so interpolate
        # on the actual TIFF positions, not on nominal regularly spaced knots.
        i = zs.searchsorted(z)
        values = self.scores[i]
        if zs[i] != z:
            t = (z-zs[i-1])/(zs[i]-zs[i-1])
            values = self.scores[i-1]*(1-t) + values*t
        indices = [np.interp(np.arange(a[0], a[-1]+1), a, np.arange(len(a))) for a in (ys,xs)]
        coords = np.meshgrid(*indices,indexing="ij")
        finite = np.isfinite(values)
        def interpolate(a):
            return map_coordinates(a, coords, order=1, mode="nearest", prefilter=False)
        if finite.all():
            plane = interpolate(values)
        else:
            # Don't bleed a NaN through a zero-weight corner at an adjacent knot.
            plane = interpolate(np.where(finite, values, 0))
            plane[interpolate((~finite).astype(np.float32)) > 0] = np.nan
        tz, ty, tx = self.tiller
        if tz == z and ys[0] <= ty <= ys[-1] and xs[0] <= tx <= xs[-1] and ty == int(ty) and tx == int(tx):
            plane[int(ty)-ys[0], int(tx)-xs[0]] = np.nan
        return ys[0], xs[0], plane


def build_radial_tile(volume, seed, tiller, model, cancel=None):
    """≤21×61×61 centres per validated start; read original TIFF, not a cropped frame."""
    axes = tuple(np.unique(np.clip(s + np.arange(-r, r+1, 10), 0, n-1))
                 for s,r,n in zip(np.rint(seed).astype(int), (100,300,300), volume.shape))
    zs, ys, xs = axes
    scores = np.empty(tuple(map(len,axes)), np.float32)
    yy, xx = np.meshgrid(ys,xs,indexing="ij")
    points = np.column_stack((np.zeros(yy.size,int), yy.ravel(), xx.ravel()))
    for i,z in enumerate(zs):
        points[:,0] = z
        for j in range(0,len(points),512):
            if cancel is not None and cancel.is_set():
                return None
            batch = slice(j,j+512)
            scores[i].reshape(-1)[batch] = seed_net.predict(volume, points[batch], tiller, model)
    return RadialTile(axes,scores,np.asarray(tiller))


def _half_region(volume,axes,cancel):
    # Halo covers every rotation of the trained 17³ patch, plus interpolation.
    lo = np.maximum([a[0]-16 for a in axes],0)
    hi = np.minimum([a[-1]+17 for a in axes],volume.shape)
    box = volume[tuple(slice(a,b) for a,b in zip(lo,hi))]
    reduced = np.empty(tuple((hi-lo+1)//2),np.float32)
    for i in range(len(reduced)):
        if cancel is not None and cancel.is_set():
            return None
        slab = np.asarray(box[2*i:2*i+2])
        if any(n%2 for n in slab.shape):
            slab = np.pad(slab,[(0,n%2) for n in slab.shape],mode="edge")
        reduced[i] = slab.reshape(2,reduced.shape[1],2,reduced.shape[2],2).mean(
            axis=(0,2,4),dtype=np.float32)
    return reduced,lo+.5


def build_progressive_tile(volume,seed,tiller,model,cancel=None):
    """Score every fifth half-resolution voxel; rescore peak neighbourhoods from the TIFF."""
    from scipy.ndimage import maximum_filter
    axes = tuple(np.unique(np.clip(s+np.arange(-r,r+1,10),0,n-1))
                 for s,r,n in zip(np.rint(seed).astype(int),(100,300,300),volume.shape))
    region = _half_region(volume,axes,cancel)
    if region is None:
        return None
    reduced,origin = region
    def evaluate(indices,coarse=False):
        values = []
        for first in range(0,len(indices),deep_seeds.BATCH):
            if cancel is not None and cancel.is_set():
                return None
            batch = indices[first:first+deep_seeds.BATCH]
            pts = np.column_stack([a[idx] for a,idx in zip(axes,batch.T)])
            if coarse:
                values.append(deep_seeds.predict(reduced,(pts-origin)/2,(tiller-origin)/2,
                                                 model,voxel_size=2))
            else:
                values.append(deep_seeds.predict(volume,pts,tiller,model))
        return np.concatenate(values)
    shape = tuple(map(len,axes))
    scores = evaluate(np.indices(shape).reshape(3,-1).T,coarse=True)
    if scores is None:
        return None
    scores = scores.reshape(shape)
    valid = np.isfinite(scores)
    ranked = np.where(valid,scores,-np.inf)
    peaks = np.argwhere(valid & (ranked==maximum_filter(ranked,size=3)))
    mask = np.zeros(scores.shape,bool)
    chosen = []
    for p in sorted(peaks,key=lambda i:-ranked[tuple(i)]):
        k = p
        if any(np.max(abs(k-j))<=4 for j in chosen):
            continue
        mask[tuple(slice(max(0,v-2),v+3) for v in k)] = True
        chosen.append(k)
        if len(chosen)==12:
            break
    fine = np.argwhere(mask)
    if len(fine):
        values = evaluate(fine)
        if values is None:
            return None
        scores[tuple(fine.T)] = values
    return RadialTile(axes,scores,np.asarray(tiller))


def build_tile(volume, seed, predict, parameters, cancel=None):
    z, y, x = np.rint(seed).astype(int)
    lo = np.maximum([y-300, x-300], 0)
    hi = np.minimum([y+300, x+300], volume.shape[1:])
    region = volume[:, lo[0]:hi[0], lo[1]:hi[1]]
    levels = np.unique(np.clip(z + np.arange(-100, 101, 10), 0, len(volume)-1))
    planes = []
    for level in levels:
        if cancel is not None and cancel.is_set():
            return None
        planes.append(np.rint(predict(region, int(level), parameters)*255).astype(np.uint8))
    planes = np.stack(planes)
    return lo, levels, planes


def compose(tiles, z, shape):
    result = None
    for tile in tiles:
        if isinstance(tile, RadialTile):
            patch = tile.plane(z)
            if patch is not None:
                y, x, values = patch
                if result is None:
                    result = np.full(shape, np.nan, np.float32)
                region = result[y:y+len(values),x:x+values.shape[1]]
                np.fmax(region, values, out=region)
            continue
        (y, x), levels, planes = tile
        if not levels[0] <= z <= levels[-1]:
            continue
        i = levels.searchsorted(z)
        values = planes[i].astype(np.float32)
        if levels[i] != z:
            weight = (levels[i]-z)/(levels[i]-levels[i-1])
            values += np.float32(weight)*(planes[i-1]-values)
        if result is None:
            result = np.zeros(shape, np.float32)
        h, w = values.shape
        result[y:y+h, x:x+w] = values/255
    return result
