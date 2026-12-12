"""Coarse saturation search and native-resolution stone masks."""
from math import ceil, isfinite, pi, sqrt

import numpy as np
from scipy import ndimage as ndi

from . import stake
from .grain_mask import display_mask as grain_display_mask

MIN_DIAMETER_UM = 100
MAX_DIAMETER_UM = 3000
MIN_CORE_WIDTH_UM = 50
EDGE_CONTRAST = .55
HALO_UM = 250


def _runs(mask, start):
    edges = np.diff(mask, axis=2, prepend=False, append=False)
    z, y, x = np.where(edges)
    return np.column_stack((z[::2]+start[0], y[::2]+start[1],
                            x[::2]+start[2], x[1::2]+start[2])).tolist()


class StoneRim:
    def __init__(self, seed, region, origin, voxel_um):
        bounds = ndi.find_objects(region, max_label=1)[0]
        self.origin = origin + np.array([s.start for s in bounds])
        distance = ndi.distance_transform_edt(~seed[bounds], sampling=voxel_um)
        distance[~region[bounds]] = np.inf
        self.distance_um = distance.astype(np.float32)
        self.core_size = int(seed.sum())
        self.voxel_um = voxel_um

    def measure(self, margin_um):
        region = self.distance_um <= margin_um
        count = int(region.sum())
        return dict(runs=_runs(region, self.origin),
                    diameter_um=self.voxel_um*(6*count/pi)**(1/3),
                    fraction=self.core_size/count)


def detect(volume, voxel_um, ceiling, stakes, grain, noise, *, progress, advance, check, cancelled,
           exhaustive=False, edge_contrast=EDGE_CONTRAST, adjustable=False):
    if not isfinite(voxel_um) or voxel_um <= 0 or not isfinite(ceiling):
        raise ValueError("A positive voxel size and a finite raw clipping value are required.")
    if np.issubdtype(volume.dtype, np.integer):
        bounds = np.iinfo(volume.dtype)
        if not bounds.min <= ceiling <= bounds.max or ceiling != int(ceiling):
            raise ValueError("The clipping value must be an integer representable in the TIFF.")
    if not 0 < edge_contrast <= 1:
        raise ValueError("The edge threshold must be between 0 and 100% of the clipping contrast.")
    if edge_contrast < 1 and (noise is None or not isfinite(noise[0]) or noise[0] >= ceiling):
        raise ValueError("Calibrate the background below the clipping value, or set the edge threshold to 100%.")
    # Keep the sample lattice finer than the inscribed sphere of an eligible core.
    sample = 1 if exhaustive else max(1, min(8, int(MIN_CORE_WIDTH_UM/(sqrt(3)*voxel_um))))
    step = sample*max(1, round(75/(sample*voxel_um)))
    shape = np.array(volume.shape)
    coarse_shape = (shape+step-1)//step
    occupied = np.empty(coarse_shape, dtype=bool)
    stakes = tuple(stakes)
    grain_grid = grain_display_mask(grain, volume.shape, cancelled=cancelled) if grain else None
    bright = ceiling if edge_contrast == 1 else noise[0]+edge_contrast*(ceiling-noise[0])
    has_plateau = False

    def excluded(z, yy, xx):
        hit = np.zeros(len(yy), dtype=bool)
        for model in stakes:
            hit |= stake.inside(model, z, yy, xx)
        if grain_grid is not None:
            grid, origin, pitch = grain_grid
            coords = np.rint((np.column_stack((np.full(len(yy), z), yy, xx))-origin)/pitch).astype(int)
            inside = ((coords >= 0) & (coords < grid.shape)).all(axis=1)
            hit[inside] |= grid[tuple(coords[inside].T)] != 0
        return hit

    def exclude(saturated, start):
        for iz, z in enumerate(range(start[0], start[0]+len(saturated))):
            y, x = np.nonzero(saturated[iz])
            if len(y):
                hit = excluded(z, y+start[1], x+start[2])
                saturated[iz, y[hit], x[hit]] = False

    progress(f"Searching for the raw plateau at {ceiling:g} (sampling every {sample} voxel(s) per axis)…")
    for iz in range(coarse_shape[0]):
        check()
        z = iz*step
        slab = occupied[iz]
        slab.fill(False)
        for zz in range(z, min(z+step, shape[0]), sample):
            y, x = np.nonzero(volume[zz, ::sample, ::sample] == ceiling)
            if len(y):
                has_plateau = True
                y, x = y*sample, x*sample
                if stakes or grain_grid is not None:
                    keep = ~excluded(zz, y, x)
                    y, x = y[keep], x[keep]
                slab[y//step, x//step] = True
        advance(.65*(iz+1)/len(occupied))
    if not has_plateau:
        return [], False

    coarse, _ = ndi.label(occupied, structure=np.ones((3, 3, 3), dtype=bool))
    boxes = ndi.find_objects(coarse)
    connection = ndi.generate_binary_structure(3, 1)
    results = []
    progress("Checking native plateau thickness and growing the unsaturated edges…")
    for i, box in enumerate(boxes, 1):
        check()
        advance(.65+.35*i/len(boxes))
        lo = np.array([s.start for s in box])*step
        hi = np.array([s.stop for s in box])*step
        if np.max(hi-lo)*voxel_um > MAX_DIAMETER_UM+2*step*voxel_um:
            continue
        # A core can extend beyond its last sampled block.
        start, stop = np.maximum(0, lo-sample+1), np.minimum(shape, hi+sample-1)
        core = volume[tuple(slice(a, b) for a, b in zip(start, stop))] == ceiling
        if stakes or grain_grid is not None:
            exclude(core, start)
        native, _ = ndi.label(core, structure=connection)
        seeds = np.ix_(*(np.arange(a, min(b, n), sample)-s for a, b, n, s in zip(lo, hi, shape, start)))
        coarse_seeds = np.ix_(*(np.arange(a, min(b, n), sample)//step
                                for a, b, n in zip(lo, hi, shape)))
        owned = np.unique(native[seeds][coarse[coarse_seeds] == i])
        halo = int(HALO_UM//voxel_um) if bright < ceiling else 0
        objects = ndi.find_objects(native)
        for j in owned[owned > 0]:
            check()
            bounds = objects[j-1]
            obj = native[bounds] == j
            if min(obj.shape) < 2:
                continue
            distances = ndi.distance_transform_edt(np.pad(obj, 1))[1:-1, 1:-1, 1:-1]
            center = np.unravel_index(distances.argmax(), obj.shape)
            width = (2*distances[center]-1)*voxel_um
            if width <= MIN_CORE_WIDTH_UM:
                continue
            lo = start+np.array([s.start for s in bounds])
            hi = lo+obj.shape
            a, b = np.maximum(0, lo-halo), np.minimum(shape, hi+halo)
            seed = np.pad(obj, list(zip(lo-a, b-hi)))
            region = seed
            if halo:
                raw = volume[tuple(slice(u, v) for u, v in zip(a, b))]
                allowed = ((raw >= bright) & (raw < ceiling)) | seed
                exclude(allowed, a)
                region = ndi.binary_dilation(seed, structure=connection, iterations=halo, mask=allowed)
            count = int(region.sum())
            diameter = voxel_um*(6*count/pi)**(1/3)
            fraction = float(obj.sum()/count)
            extent = np.array([s.stop-s.start for s in ndi.find_objects(region, max_label=1)[0]])
            if (not MIN_DIAMETER_UM <= diameter <= MAX_DIAMETER_UM
                    or extent.max()*voxel_um > MAX_DIAMETER_UM):
                continue
            item = dict(center=(lo+center).tolist(), width_um=float(width),
                        diameter_um=float(diameter), fraction=fraction, runs=_runs(region, a))
            if adjustable:
                item["rim"] = StoneRim(seed, region, a, voxel_um)
            results.append(item)
    return sorted(results, key=lambda item: item["center"]), True


def validate_annotation(record, shape):
    if not isinstance(record, dict) or type(record.get("hidden")) is not bool:
        raise ValueError("Invalid stone mask metadata.")
    if not isinstance(record.get("ceiling"), (int, float)) or not isfinite(record["ceiling"]):
        raise ValueError("Invalid stone clipping value.")
    margin = record.get("margin_um", HALO_UM)
    if type(margin) not in (int, float) or not 0 <= margin <= HALO_UM:
        raise ValueError("Invalid stone rim margin.")
    runs = record.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Invalid stone mask runs.")
    for run in runs:
        if not isinstance(run, list) or len(run) != 4 or any(type(v) is not int for v in run):
            raise ValueError("Invalid stone mask run.")
        z, y, x0, x1 = run
        if not (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x0 < x1 <= shape[2]):
            raise ValueError("Stone mask extends outside the image.")


class StoneMask:
    def __init__(self, runs):
        self.runs = np.asarray(sorted(runs), dtype=int).reshape(-1, 4)

    def slice_coverage(self, z, shape, stride, *, origin=(0, 0)):
        """Mark every display pixel whose native footprint touches a masked run."""
        hit = np.zeros(shape, dtype=bool)
        begin, end = self.runs[:, 0].searchsorted([z, z+1])
        oy, ox = origin
        for _, y, x0, x1 in self.runs[begin:end]:
            row = (y-oy)//stride
            start, end = max(0, (x0-ox)//stride), min(shape[1], (x1-1-ox)//stride+1)
            if 0 <= row < shape[0] and start < end:
                hit[row, start:end] = True
        return hit

    def apply(self, out, axes, noise):
        """Replace only the selected ZYX samples in a display block."""
        z, y, x = axes
        if not all(len(axis) for axis in axes):
            return out
        begin, end = self.runs[:, 0].searchsorted([z[0], z[-1]+1])
        for zz, yy, x0, x1 in self.runs[begin:end]:
            iz, iy = z.searchsorted(zz), y.searchsorted(yy)
            if iy == len(y) or y[iy] != yy or z[iz] != zz:
                continue
            i, j = x.searchsorted([x0, x1])
            if i != j:
                out[iz, iy, i:j] = fill(out.dtype, noise, zz, yy, x[i:j])
        return out

    def overview(self, base, volume, scale, noise, masks, *, averaged):
        if not averaged:
            axes = tuple(np.arange(n)*scale for n in base.shape)
            return self.apply(base.copy(), axes, noise)
        # Recompute only the centered 3³ boxes touched by the mask, not the full TIFF.
        shape = np.asarray(volume.shape)
        out = base.copy()
        coords = np.concatenate([np.column_stack((np.full(x1-x0, z), np.full(x1-x0, y),
                                                   np.arange(x0, x1)))
                                 for z, y, x0, x1 in self.runs])
        affected = np.unique((coords+1)//scale, axis=0)
        affected = affected[(affected < base.shape).all(axis=1)]
        keys = np.unique(np.ravel_multi_index(coords.T, volume.shape))
        for cells in np.array_split(affected, max(1, ceil(len(affected)/4096))):
            sums = np.zeros(len(cells))
            for offset in np.ndindex(3, 3, 3):
                z, y, x = np.clip(cells*scale+np.asarray(offset)-1, 0, shape-1).T
                values = volume[z, y, x].copy()
                samples = np.ravel_multi_index((z, y, x), volume.shape)
                hit = keys[np.minimum(keys.searchsorted(samples), len(keys)-1)] == samples
                for model in masks:
                    hit |= stake.inside(model, z, y, x)
                values[hit] = fill(values.dtype, noise, z[hit], y[hit], x[hit])
                sums += values
            result = sums/27
            if np.issubdtype(out.dtype, np.integer):
                result = np.rint(result)
            if noise is None:
                for model in masks:
                    result[stake.inside(model, *(cells*scale).T)] = 0
            out[tuple(cells.T)] = result
        return out


def fill(dtype, noise, z, y, x):
    return 0 if noise is None else stake.background_values(dtype, noise, z, y, x)
