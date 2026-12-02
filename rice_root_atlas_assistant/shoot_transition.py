"""Physical sampling and boundary selection for wizard step 4."""
from dataclasses import dataclass
from math import ceil, floor, log

import numpy as np
from scipy.ndimage import map_coordinates

from .ray_pick import section_masks
from .stake import display_block


WIDTH_UM = 20_000
HEIGHT_UM = 20_000
RAMP_UM = 1_000  # Distance from target 0.05 to target 0.95.
COARSE_UM = 500
IMAGE_SIZE = 160
CONTEXT_UM = 500


def target_score(offset_um):
    offset = np.asarray(offset_um)
    tail = .5 * np.exp(-np.abs(offset) * (2 * log(10) / RAMP_UM))
    return np.where(offset < 0, tail, 1 - tail)


def search_bounds(nz, t0_z, voxel_um):
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("A positive voxel size is required for the shoot search.")
    return ceil(t0_z), min(nz - 1, floor(t0_z + HEIGHT_UM / voxel_um + 1e-9))


def saved_annotation(state, t0, voxel_um):
    annotation = state.get("shoot_transition")
    if annotation and annotation["t0_zyx"] == list(t0) and annotation["voxel_um"] == voxel_um:
        return annotation
    return None


def validate_annotation(annotation, shape):
    t0 = np.asarray(annotation["t0_zyx"], dtype=float)
    if t0.shape != (3,) or not np.isfinite(t0).all() or np.any(t0 < 0) or np.any(t0 > np.asarray(shape)-1):
        raise ValueError("Invalid shoot transition anchor.")
    lo, hi = search_bounds(shape[0], t0[0], annotation["voxel_um"])
    z = annotation["z"]
    if z is not None and (type(z) is not int or not lo <= z <= hi):
        raise ValueError("Shoot transition Z outside the search window.")


class ShootCrop:
    def __init__(self, volume, t0, voxel_um, masks, noise, *, check=lambda: None):
        self.volume, self.t0, self.voxel_um = volume, t0, voxel_um
        self.lo, self.hi = search_bounds(volume.shape[0], t0[0], voxel_um)
        self.masks = section_masks(masks, volume.shape[0])
        self.noise = noise
        offsets = ((np.arange(IMAGE_SIZE)+.5)/IMAGE_SIZE-.5)*WIDTH_UM/voxel_um
        axes = [t0[i]+offsets for i in (1, 2)]
        self.start = [max(0, floor(a[0])) for a in axes]
        self.stop = [min(n, ceil(a[-1])+1) for a, n in zip(axes, volume.shape[1:])]
        self.coords = np.stack(np.meshgrid(*(a-s for a, s in zip(axes, self.start)), indexing="ij"))
        self.valid = ((self.coords[0] >= 0) & (self.coords[0] <= self.stop[0]-self.start[0]-1)
                      & (self.coords[1] >= 0) & (self.coords[1] <= self.stop[1]-self.start[1]-1))
        if not self.valid.any():
            raise ValueError("The scan has no usable samples in the shoot crop.")
        values = []
        for z in np.unique(np.linspace(self.lo, self.hi, 12).round().astype(int)):
            check()
            plane = self.plane(z)[self.valid]
            values.append(plane[np.isfinite(plane)])
        values = np.concatenate(values)
        if not values.size:
            raise ValueError("No finite intensities in the shoot crop.")
        self.low, self.high = np.percentile(values, [5, 99.8])
        if self.noise is not None:
            self.low = self.noise[0]
        if self.high <= self.low:
            self.high = values.max()
        if self.high <= self.low:
            raise ValueError("No usable intensity contrast in the shoot crop.")

    def plane(self, z):
        block = display_block(self.volume, self.masks, [z, *self.start],
                              [z+1, *self.stop], noise=self.noise)
        return map_coordinates(block[0].astype(np.float32), self.coords, order=1, mode="constant")

    def image(self, z, context=False):
        delta = max(1, round(CONTEXT_UM/self.voxel_um))
        indices = np.clip([z-delta, z, z+delta], 0, self.volume.shape[0]-1) if context else [z]
        planes = np.stack([self.plane(i) for i in indices])
        planes = np.clip((planes-self.low)/(self.high-self.low), 0, 1)
        planes[:, ~self.valid] = 0
        planes[~np.isfinite(planes)] = 0
        return planes if context else np.repeat(planes, 3, axis=0)


@dataclass(frozen=True)
class Proposal:
    z: int | None
    scores: dict[int, float]


def crossing(zs, scores, voxel_um):
    """First upward crossing with 1 mm of observed support and no later sustained reversal."""
    for i in range(1, len(zs)):
        if scores[i-1] >= .5 or scores[i] < .5:
            continue
        end = np.searchsorted(zs, zs[i]+RAMP_UM/voxel_um)
        if end >= len(zs) or np.any(scores[i:end+1] < .5):
            continue
        low_start = None
        for z, score in zip(zs[end+1:], scores[end+1:]):
            low_start = (z if low_start is None else low_start) if score < .5 else None
            if low_start is not None and (z-low_start)*voxel_um >= RAMP_UM:
                return None
        return i
    return None


def locate(crop, predict, *, context=False, check=lambda: None, advance=lambda _: None):
    scores = {}

    def evaluate(indices, base, span):
        for i in range(0, len(indices), 8):
            check()
            batch = [int(z) for z in indices[i:i+8] if z not in scores]
            if batch:
                values = np.asarray(predict(np.stack([crop.image(z, context) for z in batch])))
                if values.shape != (len(batch),) or not np.isfinite(values).all():
                    raise ValueError("Invalid scores from the shoot transition model.")
                scores.update(zip(batch, map(float, values)))
            advance(base+span*min(1, (i+8)/len(indices)))
        return np.array([scores[z] for z in indices])

    step = max(1, round(COARSE_UM/crop.voxel_um))
    coarse = np.unique(np.r_[np.arange(crop.lo, crop.hi+1, step), crop.hi])
    index = crossing(coarse, evaluate(coarse, 0, .55), crop.voxel_um)
    if index is None:
        return Proposal(None, scores)
    pad = ceil(RAMP_UM/crop.voxel_um)
    start = max(crop.lo, coarse[index-1]-pad)
    end = min(crop.hi, coarse[index]+pad+step)
    fine = np.arange(start, end+1)
    values = evaluate(fine, .55, .45)
    index = crossing(fine, values, crop.voxel_um)
    return Proposal(int(fine[index]) if index is not None else None, scores)
