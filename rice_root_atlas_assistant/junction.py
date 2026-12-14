"""Coarse root-shoot junction localization, in ZYX voxel-centre coordinates."""
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.spatial.transform import Rotation

from . import neural_tracker as net, stake
from .ray_pick import section_masks
from .shared_model import library_folder
from .model_selection import inference_file
from .wizard_profile import phase, timed


GRID_UM = 150.
PATCH = 96
GRID = 4
SIGMA_UM = 2000.
ARCH = "junction-s1-tail-heatmap-96-150um-v1"
FEATURES = 123
HEAD_SHAPES = {"hidden.weight": (32, FEATURES, 1, 1, 1), "hidden.bias": (32,),
               "out.weight": (1, 32, 3, 3, 3), "out.bias": (1,)}


@dataclass(frozen=True)
class JunctionHeatmap:
    scores: np.ndarray
    origin: tuple[float, float, float]  # Native ZYX of score voxel [0, 0, 0].
    step: float  # Native voxels per score voxel.


@dataclass(frozen=True)
class JunctionDetection:
    point: list[int]
    heatmap: JunctionHeatmap


def model_path(library=None):
    if library is not None:
        return library / "junction" / "head.json"
    return inference_file(library_folder(), "junction/head.json", _validate_head)


def _validate_head(path):
    predictor({}, json.loads(path.read_text(encoding="utf-8")))


def grid_step(voxel_um):
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("Invalid isotropic voxel size for junction detection.")
    return GRID_UM/voxel_um


def grid_count(n, step):
    return int(np.floor(np.nextafter((n-1)/step, np.inf)))+1


def sample_offsets(step):
    return (-step/4, step/4) if step >= 2 else (0.,)


def trusted_z_grid(nz, masks, voxel_um):
    """Keep the native sampling footprint inside the interior and observed stake spans."""
    lo, hi = 0, nz-1
    for mask in masks:
        if mask.get("ellipses"):
            lo = max(lo, mask["nodes"][0][0])
            hi = min(hi, mask["nodes"][-1][0])
    step = grid_step(voxel_um)
    halo = max(sample_offsets(step))
    start = int(np.ceil((np.ceil(lo)+halo)/step))
    stop = grid_count(np.floor(hi)-halo+1, step)
    return slice(start, stop), (lo, hi)


def linear_samples(coords, n, offsets):
    samples = []
    for offset in offsets:
        pos = np.clip(coords+offset, 0, n-1)
        lower = np.floor(pos).astype(int)
        fraction = (pos-lower).astype(np.float32)
        for indices, weight in ((lower, 1-fraction), (np.minimum(lower+1, n-1), fraction)):
            if np.any(weight):
                samples.append((indices, weight/len(offsets)))
    return samples


def compact_samples(samples):
    indices = np.unique(np.concatenate([i for i, _ in samples]))
    return indices, [(indices.searchsorted(i), w) for i, w in samples]


def resample_axis(block, axis, samples):
    shape = [1]*block.ndim
    shape[axis] = len(samples[0][0])
    out = None
    for indices, weights in samples:
        term = np.take(block, indices, axis=axis)*weights.reshape(shape)
        if out is None:
            out = term
        else:
            out += term
    return out


@timed("center.grid")
def coarse_volume(volume, voxel_um, masks, noise, progress, *, z_grid=None, advance=lambda _: None):
    step = grid_step(voxel_um)
    axes = [np.arange(grid_count(n, step)) * step for n in volume.shape]
    if z_grid is not None:
        axes[0] = axes[0][z_grid]
    out = np.empty(tuple(map(len, axes)), np.float32)
    models = section_masks(masks, volume.shape[0])
    # Mask each contributing native voxel once, then apply separable quadrature.
    offsets = sample_offsets(step)
    (iy, ys), (ix, xs) = [compact_samples(linear_samples(a, n, offsets))
                         for a, n in zip(axes[1:], volume.shape[1:])]
    block_size = max(1, min(32, 4_000_000//(2*len(offsets)*len(iy)*len(ix))))
    for start in range(0, len(out), block_size):
        done = min(start+block_size, len(out))
        iz, zs = compact_samples(linear_samples(axes[0][start:done], volume.shape[0], offsets))
        with phase("center.read"):
            samples = volume[np.ix_(iz, iy, ix)]
        with phase("center.mask"):
            stake.mask_grid(samples, models, iz, iy, ix, noise=noise)
        with phase("center.resample"):
            reduced = resample_axis(samples, 2, xs)
            reduced = resample_axis(reduced, 1, ys)
            out[start:done] = resample_axis(reduced, 0, zs)
        advance(done/len(out))
        if done == len(out) or start//32 != done//32:
            progress(f"{GRID_UM:g} um grid: Z {done}/{len(out)}")
    sample = out.ravel()[::max(1, out.size//500000)]
    lo, hi = np.percentile(sample, (5, 99.8))
    if hi <= lo:
        hi = out.max()
    if not np.isfinite(lo+hi) or hi <= lo:
        raise ValueError("No intensity contrast on the junction grid.")
    out -= lo
    out /= hi-lo
    return np.clip(out, -1, 3, out=out)


def dense_features(encoder, inputs):
    t = net._torch()
    f = t.nn.functional
    x = net._stage(encoder, inputs)
    scales = [x, *(f.avg_pool3d(x, k, 1, k//2, count_include_pad=False) for k in (5, 11))]
    # Pool density on the same grid as the encoder and retain directional context.
    density = f.avg_pool3d(inputs[:, None], 9, GRID, 4, count_include_pad=False)
    density = f.avg_pool3d(density, 5, 1, 2, count_include_pad=False)
    halo = f.pad(density, (5,)*6, mode="replicate")
    n = PATCH//GRID
    scales.extend(halo[:, :, z:z+n, y:y+n, x:x+n]
                  for z, y, x in product((0, 5, 10), repeat=3))
    return t.cat(scales, 1)


def heatmap(encoder, head, inputs):
    f = net._torch().nn.functional
    features = dense_features(encoder, inputs)
    hidden = f.gelu(f.conv3d(features, head["hidden.weight"], head["hidden.bias"]))
    return f.conv3d(hidden, head["out.weight"], head["out.bias"], padding=1)[:, 0].sigmoid()


def augment_patch(volume, origin, point, rng):
    mid = (PATCH-1)/2
    # In array (Z,Y,X) coordinates the first rotation axis is native Z.
    rotation = Rotation.from_euler("XYZ", [rng.uniform(-180, 180), *rng.uniform(-8, 8, 2)],
                                   degrees=True).as_matrix()
    mirror = np.diag([1., 1., -1. if rng.random() < .5 else 1.])
    zoom = rng.uniform(.9, 1.1)
    matrix = rotation @ mirror / zoom
    offset = origin + mid - matrix@np.full(3, mid)
    gain, bias = rng.uniform(.70, 1.40), rng.uniform(-.12, .12)
    # Sample real context beyond the nominal patch, but keep out-of-volume fill at zero.
    patch = affine_transform(volume, matrix, offset=offset, output_shape=(PATCH,)*3,
                             output=np.float32, order=1, mode="constant", cval=-bias/gain)
    patch *= gain
    patch += bias
    target = np.linalg.solve(matrix, point-mid) + mid
    axis = np.arange(0, PATCH, GRID)
    coords = np.ix_(axis, axis, axis)
    valid = np.ones((len(axis),)*3, dtype=bool)
    for row, shift, n in zip(matrix, offset, volume.shape):
        source = sum(a*c for a, c in zip(row, coords))+shift
        valid &= (source >= 0) & (source <= n-1)
    patch[::GRID, ::GRID, ::GRID][~valid] = 0.
    return patch, target, valid


def gaussian(point, grid_um):
    axis = np.arange(0, PATCH, GRID, dtype=np.float32)
    z, y, x = np.ix_(axis, axis, axis)
    return np.exp(-sum((a-p)**2 for a, p in zip((z, y, x), point)) / (2*(SIGMA_UM/grid_um)**2))


def tile_origins(shape, stride=PATCH//2):
    if not 0 < stride <= PATCH or stride % GRID:
        raise ValueError(f"Tile stride must be a multiple of {GRID} up to {PATCH}.")
    grid_shape = (np.array(shape)+GRID-1)//GRID
    starts = []
    for n in grid_shape:
        last = max(0, int(n)*GRID-PATCH)
        starts.append(sorted({*range(0, last, stride), last}))
    return list(product(*starts))


def tile_at(volume, origin):
    tile = volume[tuple(slice(s, s+PATCH) for s in origin)]
    return np.pad(tile, [(0, PATCH-n) for n in tile.shape])


def tile_valid(shape, origin):
    axis = np.arange(0, PATCH, GRID)
    z, y, x = ((coords+s < n) for coords, s, n in zip(np.ix_(axis, axis, axis), origin, shape))
    return z & y & x


@timed("center.tiles")
def tiled_heatmap(volume, predict, progress, grid_um, stride=PATCH//2, *, check=lambda: None,
                  advance=lambda _: None):
    heat = np.zeros((np.array(volume.shape)+GRID-1)//GRID, np.float32)
    mass = np.zeros_like(heat)
    edge = np.hanning(PATCH//GRID+2)[1:-1].astype(np.float32)
    weight = edge[:, None, None]*edge[None, :, None]*edge[None, None, :]
    origins = tile_origins(volume.shape, stride)
    total = len(origins)
    progress(f"Junction heatmap: scanning {total} tiles.")
    for i, origin in enumerate(origins, 1):
        check()
        with phase("center.network"):
            pred = predict(tile_at(volume, origin))
        dst = tuple(slice(s//GRID, s//GRID+PATCH//GRID) for s in origin)
        src = tuple(slice(0, n) for n in heat[dst].shape)
        heat[dst] += pred[src]*weight[src]
        mass[dst] += weight[src]
        advance(i/total)
        if i % 500 == 0 or i == total:
            progress(f"Junction heatmap: {i}/{total} tiles processed.")
    heat /= mass
    # Suppress isolated hot voxels before picking the centre of a broad response.
    with phase("center.smooth"):
        heat = gaussian_filter(heat, SIGMA_UM/(2*grid_um*GRID), mode="nearest")
    if not np.isfinite(heat).all() or heat.max() == heat.min():
        raise ValueError("No distinct finite peak in the junction heatmap.")
    return heat


def heatmap_peak(heat):
    return np.array(np.unravel_index(heat.argmax(), heat.shape))*GRID


def peak(volume, predict, progress, grid_um, stride=PATCH//2, *, check=lambda: None,
         advance=lambda _: None):
    return heatmap_peak(tiled_heatmap(volume, predict, progress, grid_um, stride,
                                     check=check, advance=advance))


def model_tensors(model, name, shapes):
    values = model.get(name)
    if not isinstance(values, dict) or values.keys() != shapes.keys():
        raise ValueError(f"Invalid junction model {name}; retrain the junction model.")
    tensors = {}
    for key, shape in shapes.items():
        array = np.asarray(values[key], dtype=np.float32)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid junction model tensor {key}; retrain the junction model.")
        tensors[key] = net._torch().from_numpy(array)
    return tensors


def check_model(model):
    if (not isinstance(model, dict) or model.get("architecture") != ARCH
            or model.get("encoder_sha256") != net.SHA256):
        raise ValueError("Incompatible junction model. Run Train T0 center detector "
                         "to retrain with 96³ patches on the 150 um grid.")


def predictor(encoder, model):
    check_model(model)
    weights = {**encoder, **model_tensors(model, "tail", net._TAIL)}
    head = model_tensors(model, "head", HEAD_SHAPES)
    cuda_head = None

    def forward(w, x):
        nonlocal cuda_head
        if x.is_cuda and cuda_head is None:
            cuda_head = {k: v.to(x.device) for k, v in head.items()}
        return heatmap(w, cuda_head if x.is_cuda else head, x)[0].cpu().numpy()

    return lambda patch: net.encode_blocks(weights, np.ascontiguousarray(patch[None]), forward)


def detect(volume, voxel_um, masks, noise, *, progress, check=lambda: None,
           advance=lambda _: None) -> JunctionDetection:
    path = model_path()
    if not path.is_file():
        raise ValueError("No trained junction head. Open Shared model… and click "
                         "Train T0 center detector.")
    model = json.loads(path.read_text(encoding="utf-8"))
    check_model(model)
    region, (lo, hi) = trusted_z_grid(volume.shape[0], masks, voxel_um)
    if region.stop <= region.start:
        raise ValueError(f"Trusted Z interval [{lo}, {hi}] is empty on the junction grid.")
    with phase("center.model_load"):
        encoder, _ = net.initial_ranker()
        predict = predictor(encoder, model)
    progress(f"Searching for the junction in native Z={lo}–{hi}.")
    grid = coarse_volume(volume, voxel_um, masks, noise, progress, z_grid=region,
                         advance=lambda fraction: advance(.4*fraction))
    scores = tiled_heatmap(grid, predict, progress, GRID_UM, check=check,
                           advance=lambda fraction: advance(.4+.59*fraction))
    step = grid_step(voxel_um)
    native = (heatmap_peak(scores) + [region.start, 0, 0]) * step
    return JunctionDetection(np.rint(native).astype(int).tolist(),
                             JunctionHeatmap(scores, (region.start*step, 0., 0.), step*GRID))
