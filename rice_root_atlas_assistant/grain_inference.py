"""Scan around T0 with the shared grain heatmap model."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from . import neural_tracker as net
from .grain import EDITOR_ABOVE_T0_MM, bounds, ellipsoid, outside_crop, sphere, validate_annotation
from .grain_training import ARCH, PATCH, PITCH_UM, predict, sample_patch
from .junction import grid_count
from .ray_pick import section_masks
from .shared_model import library_folder
from .model_selection import inference_file


THRESHOLD = .5
MIN_PEAK = .65
MIN_VOLUME_MM3 = 2.
MAX_VOLUME_MM3 = 250.
EXPECTED_DEPTH_MM = 5.
DEPTH_SPREAD_MM = 4.
LATERAL_SPREAD_MM = 6.
MIN_RANK = .35


def model_path():
    return inference_file(library_folder(), "grain/model.pt", _load_head)


def _load_head(path):
    t = net._torch()
    payload = t.load(path, weights_only=True, map_location="cpu")
    if not isinstance(payload, dict) or (payload.get("architecture"), payload.get("encoder_sha256"), payload.get("patch"),
            payload.get("pitch_um")) != (ARCH, net.SHA256, PATCH, PITCH_UM):
        raise ValueError(f"Incompatible grain checkpoint. Use Train grain model to train at {PITCH_UM} µm.")
    if not isinstance(payload.get("tail"), dict) or payload["tail"].keys() != net._TAIL.keys():
        raise ValueError("Incomplete grain encoder checkpoint.")
    head = t.nn.ModuleList([t.nn.Conv3d(32, 32, 1), t.nn.Conv3d(32, 1, 3, padding=1)])
    head.load_state_dict(payload["head"])
    return payload["tail"], head


def load_predictor(path):
    t = net._torch()
    tail, head = _load_head(path)
    device = net._backend()[0]
    encoder, _ = net.initial_ranker()
    encoder = {k: tail.get(k, v).to(device) for k, v in encoder.items()}
    head.to(device).eval()

    def run(patch):
        with t.inference_mode(), t.autocast(device, enabled=device == "cuda"):
            return predict(encoder, head, t.from_numpy(patch[None]).to(device))[0].cpu().numpy()

    return run


def tile_starts(size):
    end = max(0, size-PATCH)
    return sorted(set(range(0, end+1, PATCH//2)) | {end})


def scan(volume, t0, voxel_um, masks, noise, scorer, *, check, advance, progress):
    scores, lo, hi = scan_heatmap(volume, t0, voxel_um, masks, noise, scorer,
                                  check=check, advance=advance, progress=progress)
    return surface_proposal(scores, lo, hi, volume.shape, t0, voxel_um)


def scan_heatmap(volume, t0, voxel_um, masks, noise, scorer, *, check, advance, progress):
    lo, hi = bounds(volume.shape, t0, voxel_um, above_t0_mm=EDITOR_ABOVE_T0_MM)
    step = PITCH_UM/voxel_um
    shape = tuple(grid_count(n+1, step) for n in hi-lo)
    tiles = list(product(*(tile_starts(n) for n in shape)))
    scores = np.zeros(shape, np.float32)
    weights = np.zeros_like(scores)
    edge = np.maximum(.1, np.hanning(PATCH).astype(np.float32))
    window = edge[:, None, None]*edge[None, :, None]*edge[None, None, :]
    masks = section_masks(masks, volume.shape[0])
    progress(f"Scanning {len(tiles)} overlapping grain patches around T0…")
    for i, start in enumerate(tiles):
        check()
        start = np.asarray(start)
        length = np.minimum(PATCH, np.asarray(shape)-start)
        # Center short image axes in the padded patch, as during training.
        pad = (PATCH-length)//2
        axes = lo[:, None]+step*(start-pad)[:, None]+step*np.arange(PATCH)
        valid = (axes >= 0) & (axes <= (np.asarray(volume.shape)-1)[:, None])
        a, b, c = valid
        valid = a[:, None, None] & b[None, :, None] & c[None, None, :]
        try:
            patch = sample_patch(volume, axes, step, masks, noise, valid, check)
        except ValueError as exc:
            if str(exc) != "Grain patch has no intensity contrast.":
                raise
        else:
            dst = tuple(slice(a, a+n) for a, n in zip(start, length))
            src = tuple(slice(a, a+n) for a, n in zip(pad, length))
            heat = scorer(patch)
            if heat.shape != (PATCH,)*3 or not np.isfinite(heat).all():
                raise ValueError("Invalid heatmap from the grain model.")
            scores[dst] += heat[src]*window[src]
            weights[dst] += window[src]
        advance((i+1)/len(tiles))
    np.divide(scores, weights, out=scores, where=weights > 0)
    return scores, lo, hi


def surface_proposal(heat, lo, hi, shape, t0, voxel_um):
    labels, count = ndi.label(heat >= THRESHOLD)
    if not count:
        return None
    counts = np.bincount(labels.ravel())
    volume = counts*(PITCH_UM/1000)**3
    candidates = np.flatnonzero((volume >= MIN_VOLUME_MM3) & (volume <= MAX_VOLUME_MM3))
    candidates = candidates[candidates != 0]
    if not len(candidates):
        return None
    peaks = np.asarray(ndi.maximum(heat, labels, candidates))
    centers = np.asarray(ndi.center_of_mass(heat, labels, candidates))
    relative_mm = (lo-np.asarray(t0))*voxel_um/1000+centers*PITCH_UM/1000
    depth = -relative_mm[:, 0]
    lateral2 = np.sum((relative_mm[:, 1:]/LATERAL_SPREAD_MM)**2, axis=1)
    ranks = peaks*np.exp(-.5*(lateral2+((depth-EXPECTED_DEPTH_MM)/DEPTH_SPREAD_MM)**2))
    for i in np.argsort(ranks)[::-1]:
        if depth[i] < 0 or ranks[i] < MIN_RANK or peaks[i] < MIN_PEAK:
            continue
        record = component_surface(labels, candidates[i], lo, hi, shape, t0, voxel_um)
        if record is not None:
            return record, float(peaks[i])

    z_native = lo[0]+np.arange(heat.shape[0])*PITCH_UM/voxel_um
    upper_labels = np.unique(labels[z_native > t0[0]])
    fallback = np.isin(candidates, upper_labels) & (peaks >= MIN_PEAK)
    upper_ranks = peaks*np.exp(-.5*(lateral2+(np.maximum(-depth, 0)/EDITOR_ABOVE_T0_MM)**2))
    for i in np.argsort(upper_ranks)[::-1]:
        if not fallback[i] or upper_ranks[i] < MIN_RANK:
            continue
        record = component_surface(labels, candidates[i], lo, hi, shape, t0, voxel_um)
        if record is not None:
            return record, float(peaks[i])
    return None


def component_surface(labels, index, lo, hi, shape, t0, voxel_um):
    component = labels == index
    points = np.column_stack(np.nonzero(component))
    center_grid = points.mean(axis=0)
    if not component[tuple(np.rint(center_grid).astype(int))]:
        return None
    values, axes = np.linalg.eigh(np.cov(points.T, bias=True))
    if np.min(values) < 1:
        return None
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    step = PITCH_UM/voxel_um
    center = np.round(lo+center_grid*step, 4)
    radii = np.round(np.sqrt(5*values)*step, 4)
    angles = np.round(Rotation.from_matrix(axes).as_euler("xyz", degrees=True), 4)
    base, _ = ellipsoid(center, radii, angles)
    missing = outside_crop(base, lo, hi)
    fractions = np.linspace(0, 2.5, 151)
    rays = ((center-lo)/step + (base-center)[:, None, :]/step*fractions[None, :, None])
    valid = np.all((rays >= 0) & (rays <= np.asarray(labels.shape)-1), axis=-1)
    values = ndi.map_coordinates(component, rays.transpose(2, 0, 1), order=1, output=np.float32)
    hits = (values[:, :-1] >= .5) & (values[:, 1:] < .5) & valid[:, 1:]
    support = hits.any(axis=1) & ~missing
    if support.sum() < 30:
        return None
    vertex = np.arange(len(base))
    j = hits.argmax(axis=1)
    before, after = values[vertex, j], values[vertex, j+1]
    fraction = fractions[j] + (fractions[1]-fractions[0])*np.divide(
        before-.5, before-after, out=np.zeros_like(before), where=before != after)
    vertices = base.copy()
    vertices[support] = center+(base[support]-center)*fraction[support, None]
    record = dict(status="confirmed", t0_zyx=list(t0), voxel_um=voxel_um,
                  center_zyx=center.tolist(), radii=radii.tolist(), angles=angles.tolist(),
                  vertices_zyx=vertices.tolist(), faces=sphere()[1].tolist(),
                  supported=support.tolist(), truncated=bool(missing.any()))
    if hi[0] > t0[0]:
        record["crop_above_t0_mm"] = EDITOR_ABOVE_T0_MM
    validate_annotation(record, shape)
    return record


def detect(volume, t0, voxel_um, masks, noise, *, path, check, advance, progress):
    progress("Loading shared SegFormer3D grain model…")
    scorer = load_predictor(path)
    return scan(volume, t0, voxel_um, masks, noise, scorer, check=check,
                advance=advance, progress=progress)
