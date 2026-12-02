"""Editable root-shoot junction mask, on a bounded grid in native ZYX."""
from math import ceil, isfinite

import numpy as np
from scipy import ndimage as ndi
from shapely import contains_xy
from shapely.geometry import Polygon

from .ray_pick import section_masks
from .stake import inside
from .stones import _runs

PROPOSAL_GRID_SIDE = 192
MAX_GRID_SIDE = 384
CORE_RADIUS_UM = 700
COLOR_MARGIN_UM = 150


def grid(shape, t0, voxel_um, shoot_z, *, max_side=MAX_GRID_SIDE):
    half = 10_000 / voxel_um
    z_high = max(t0[0] + 8_000 / voxel_um,
                 shoot_z + 2_000 / voxel_um if shoot_z is not None else t0[0])
    lo = np.maximum(0, np.floor(np.asarray(t0) - half)).astype(int)
    hi = np.minimum(np.asarray(shape)-1,
                    np.ceil([z_high, t0[1]+half, t0[2]+half])).astype(int)
    step = max(1, ceil(max(hi-lo) / (max_side-1)))
    size = ((hi-lo)//step + 1).tolist()
    return lo.tolist(), step, size


def axes(origin, step, size):
    return tuple(o + step*np.arange(n) for o, n in zip(origin, size))


def editing_grid(record):
    origin, step, size = (record[k] for k in ("origin_zyx", "step", "size_zyx"))
    span = [(n-1)*step for n in size]
    minimum = max(1, ceil(max(span)/(MAX_GRID_SIDE-1)))
    # Keep every saved plane at exactly its original native Z.
    pitch = next(p for p in range(minimum, step+1) if step % p == 0)
    return origin, pitch, [n//pitch+1 for n in span]


def resample_mask(mask, source_origin, source_step, origin, step, size):
    indices = [
        np.clip(np.floor((axis-o)/source_step+.5).astype(int), 0, n-1)
        for axis, o, n in zip(axes(origin, step, size), source_origin, mask.shape)
    ]
    return mask[np.ix_(*indices)]


def editing_proposal(volume, t0, voxel_um, shoot_z, origin, step, size, stakes, stones, limits, noise,
                     *, check, progress, advance):
    coarse_origin, coarse_step, coarse_size = grid(
        volume.shape, t0, voxel_um, shoot_z, max_side=PROPOSAL_GRID_SIDE)
    coarse = proposal(volume, t0, voxel_um, shoot_z, coarse_origin, coarse_step, coarse_size,
                      stakes, stones, limits, noise, check=check, progress=progress, advance=advance)
    check()
    mask = resample_mask(coarse, coarse_origin, coarse_step, origin, step, size)
    mask[axes(origin, step, size)[0] > shoot_z] = False
    return mask


def proposal(volume, t0, voxel_um, shoot_z, origin, step, size, stakes, stones, limits, noise,
             *, check, progress, advance):
    low, high = limits
    if not np.isfinite(limits).all() or high <= low:
        raise ValueError("The image contrast limits do not define a usable tissue threshold.")
    threshold = low + .22*(high-low)
    if noise is not None:
        threshold = max(threshold, noise[0] + 3*noise[1])
    spacing = step*voxel_um
    zs, ys, xs = axes(origin, step, size)
    masks = section_masks(stakes, volume.shape[0])
    tissue = np.zeros(size, dtype=bool)
    # Read a local plane at a time even for lazy TIFFs.
    ys_slice, xs_slice = (slice(a[0], a[-1]+1, step) for a in (ys, xs))
    progress("Finding tissue between T0 and the shoot boundary…")
    for iz, z in enumerate(zs):
        check()
        plane = np.asarray(volume[z, ys_slice, xs_slice])
        tissue[iz] = np.isfinite(plane) & (plane > threshold)
        for mask in masks:
            tissue[iz] &= ~inside(mask, z, ys[:, None], xs[None, :])
        advance(.65*(iz+1)/len(zs))
    for z, y, x0, x1 in stones:
        if (z-zs[0]) % step == (y-ys[0]) % step == 0:
            iz, iy = (z-zs[0])//step, (y-ys[0])//step
            if 0 <= iz < len(zs) and 0 <= iy < len(ys):
                a, b = xs.searchsorted([x0, x1])
                tissue[iz, iy, a:b] = False

    check()
    progress("Separating the thick junction from thin attached roots…")
    distance = ndi.distance_transform_edt(np.pad(tissue, 1))[1:-1, 1:-1, 1:-1]
    radius = max(2., CORE_RADIUS_UM/spacing)
    core = distance >= radius
    core[zs > shoot_z] = False
    labels, _ = ndi.label(core)
    shoot_band = (zs <= shoot_z) & (zs >= shoot_z-max(1500/voxel_um, step))
    supported = np.unique(labels[shoot_band])
    supported = supported[supported != 0]
    close_z = np.abs(zs-t0[0])*voxel_um <= max(1500, spacing)
    candidates = np.argwhere(np.isin(labels[close_z], supported))
    if not len(candidates):
        raise ValueError("No thick tissue path links the shoot boundary to the vicinity of T0.")
    candidates[:, 0] += np.flatnonzero(close_z)[0]
    distances = np.sum((np.asarray(origin) + step*candidates - t0)**2, axis=1)
    closest = int(np.argmin(distances))
    if distances[closest] > (3000/voxel_um)**2:
        raise ValueError("No thick tissue path links the shoot boundary to the vicinity of T0.")

    check()
    selected = labels == labels[tuple(candidates[closest])]
    tissue[zs > shoot_z] = False
    # Recover nearby tissue, without flooding the whole connected root system.
    near = ndi.distance_transform_edt(~selected) <= radius
    advance(.95)
    return ndi.binary_propagation(selected, mask=near & tissue)


def rasterize(points, size):
    if len(points) < 3:
        raise ValueError("Draw at least three contour vertices.")
    polygon = Polygon([(x, y) for y, x in points])
    if not polygon.is_valid or polygon.area == 0:
        raise ValueError("Draw a closed contour without self-intersections.")
    yy, xx = np.ogrid[:size[0], :size[1]]
    mask = contains_xy(polygon, xx, yy)
    if not mask.any():
        raise ValueError("The contour is smaller than the editing grid.")
    return mask


def interpolate(mask, anchors):
    def field(section):
        if not section.any():
            return np.full(section.shape, -.5)
        distance = ndi.distance_transform_edt(np.pad(section, 1))[1:-1, 1:-1]
        return distance - ndi.distance_transform_edt(~section)

    indices = sorted(anchors)
    if len(indices) < 2:
        raise ValueError("Apply contours or empty slices on at least two Z planes first.")
    previous = field(mask[indices[0]])
    for a, b in zip(indices, indices[1:]):
        current = field(mask[b])
        for k in range(a+1, b):
            alpha = (k-a)/(b-a)
            mask[k] = (1-alpha)*previous + alpha*current > 0
        previous = current


def annotation(mask, origin, step, t0, voxel_um, shoot_z, anchors):
    if len(anchors) >= 2:
        mask = mask.copy()
        interpolate(mask, anchors)
    if not mask.any():
        raise ValueError("Draw a contour or review a nonempty proposal before saving.")
    return dict(origin_zyx=list(origin), step=step, size_zyx=list(mask.shape),
                t0_zyx=list(t0), voxel_um=voxel_um, shoot_z=shoot_z,
                runs=[run for z in range(len(mask)) for run in _runs(mask[z:z+1], (z, 0, 0))],
                manual_slices=sorted(anchors), interpolated=True)


def validate_annotation(record, shape):
    if not isinstance(record, dict):
        raise ValueError("Invalid junction mask metadata.")
    t0, voxel_um, shoot_z = (record.get(k) for k in ("t0_zyx", "voxel_um", "shoot_z"))
    if (not isinstance(t0, list) or len(t0) != 3 or
            any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= n-1
                for v, n in zip(t0, shape)) or
            type(voxel_um) not in (int, float) or not isfinite(voxel_um) or voxel_um <= 0 or
            (shoot_z is not None and (type(shoot_z) is not int or not 0 <= shoot_z < shape[0]))):
        raise ValueError("Invalid junction mask anchor.")
    origin, step, size = (record.get(k) for k in ("origin_zyx", "step", "size_zyx"))
    if (type(step) is not int or step < 1 or
            any(not isinstance(a, list) or len(a) != 3 or any(type(v) is not int for v in a)
                for a in (origin, size)) or
            any(not 1 <= s <= MAX_GRID_SIDE or not 0 <= o <= o+(s-1)*step < n
                for o, s, n in zip(origin, size, shape))):
        raise ValueError("Invalid junction mask grid.")
    manual = record.get("manual_slices")
    if (not isinstance(manual, list) or
            any(type(z) is not int or not 0 <= z < size[0] for z in manual) or
            manual != sorted(set(manual))):
        raise ValueError("Invalid junction mask contour slices.")
    if type(record.get("interpolated", False)) is not bool:
        raise ValueError("Invalid junction mask interpolation flag.")
    runs = record.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("The junction mask is empty.")
    previous = (-1, -1, -1)
    for run in runs:
        if not isinstance(run, list) or len(run) != 4 or any(type(v) is not int for v in run):
            raise ValueError("Invalid junction mask run.")
        z, y, a, b = run
        if not (0 <= z < size[0] and 0 <= y < size[1] and 0 <= a < b <= size[2]
                and (z, y, a) >= previous):
            raise ValueError("Overlapping, unordered or out-of-bounds junction mask run.")
        previous = z, y, b


def needs_interpolation(record):
    return not record.get("interpolated", False) and len(record["manual_slices"]) >= 2


def decode(record):
    mask = np.zeros(record["size_zyx"], dtype=bool)
    for z, y, a, b in record["runs"]:
        mask[z, y, a:b] = True
    if needs_interpolation(record):
        interpolate(mask, record["manual_slices"])
    return mask


def color_mask(record):
    """Return a cropped binary color texture and its native ZYX origin."""
    runs = record["runs"]
    lo = [min(run[i] for run in runs) for i in range(3)]
    hi = [max(run[i] for run in runs)+1 for i in range(2)] + [max(run[3] for run in runs)]
    if needs_interpolation(record):
        decoded = decode(record)
        # A contour can taper toward an empty anchor beyond the last saved run.
        occupied = np.flatnonzero(decoded.any(axis=(1, 2)))
        if occupied.size:
            lo[0], hi[0] = int(occupied[0]), int(occupied[-1])+1
        crop = tuple(slice(a, b) for a, b in zip(lo, hi))
        mask = decoded[crop].astype(np.uint8)
        mask *= 255
    else:
        mask = np.zeros(tuple(b-a for a, b in zip(lo, hi)), dtype=np.uint8)
        z0, y0, x0 = lo
        for z, y, a, b in runs:
            mask[z-z0, y-y0, a-x0:b-x0] = 255
    step = record["step"]
    origin = [base+a*step for base, a in zip(record["origin_zyx"], lo)]
    return mask, origin


def color_fade(record):
    """Return a texture with full color at 1 and the margin cutoff at 0."""
    mask, origin = color_mask(record)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32), origin
    step = record["step"]
    spacing_um = step * record["voxel_um"]
    padding = ceil(COLOR_MARGIN_UM / spacing_um)
    outside = np.pad(mask == 0, padding, constant_values=True)
    distance = ndi.distance_transform_edt(outside, sampling=spacing_um)
    # Keep negative values so texture interpolation precedes the distance cutoff.
    fade = (1 - distance / COLOR_MARGIN_UM).astype(np.float32)
    return fade, [o-padding*step for o in origin]


def saved_annotation(state, t0, voxel_um, shoot_z):
    record = state.get("junction_mask")
    if (record and record["t0_zyx"] == list(t0) and record["voxel_um"] == voxel_um
            and record["shoot_z"] == shoot_z):
        return record
    return None
