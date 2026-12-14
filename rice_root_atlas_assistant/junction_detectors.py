"""Volume and label preparation for the T0-centered detectors."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
import tifffile

from . import junction, junction_mask, shoot_brush, stake
from .population import source_allowed, training_population
from .project import _write_json, read_project
from .ray_pick import section_masks
from .shared_model import catalogue, library_folder
from .model_selection import inference_file
from .shoot_transition import saved_annotation as saved_shoot
from .training_events import specimen, validation_names

PITCH_UM = 400
ROOT_LABEL_RADIUS_UM = 150
HALF_WIDTH_UM = 20_000
OFFSETS = np.arange(-HALF_WIDTH_UM, HALF_WIDTH_UM+1, PITCH_UM)
SIZE = len(OFFSETS)
KINDS = ("root_axes", "junction_tissue")
FEATURE_COUNTS = {"root_axes": 8, "junction_tissue": 10}
MIN_SPECIMENS = {"root_axes": 1, "junction_tissue": 2}
HOLDOUT_MIN = 10
VALIDATION_AZIMUTH_DEG = 90
VALIDATION_AZIMUTH_MARGIN_DEG = 15
AUGMENTATIONS = 8
BRIGHTNESS_GAIN = (.85, 1.15)


def checkpoint(kind, library=None):
    name = f"junction-detectors/{kind}.json"
    if library is None and kind == "joint_tissue":
        from .joint_tissue import load_weights
        return inference_file(library_folder(), name, load_weights)
    return (library if library is not None else library_folder()) / name


def crop_axes(t0, voxel_um, offsets=OFFSETS):
    return tuple(c + offsets/voxel_um for c in t0)


def image_crop(volume, axes, step, stakes, noise, check, *, with_background=False, with_tissue=False):
    """Same anti-aliased sampling for training and review."""
    opts = junction.sample_offsets(step)

    def samples(axis, n):
        return junction.compact_samples(junction.linear_samples(axis, n, opts))

    (iy, wy), (ix, wx) = (samples(a, n) for a, n in zip(axes[1:], volume.shape[1:]))
    valid_axes = [((a >= 0) & (a <= n-1)) for a, n in zip(axes, volume.shape)]
    valid = valid_axes[0][:, None, None] & valid_axes[1][None, :, None] & valid_axes[2][None, None, :]
    image = np.empty(tuple(map(len, axes)), dtype=np.float32)
    masks = section_masks(stakes, volume.shape[0])
    for z in range(0, len(axes[0]), 4):
        check()
        iz, wz = samples(axes[0][z:z+4], volume.shape[0])
        block = np.asarray(volume[np.ix_(iz, iy, ix)]).copy()
        block = stake.mask_grid(block, masks, iz, iy, ix, noise=noise)
        image[z:z+4] = junction.resample_axis(junction.resample_axis(
            junction.resample_axis(block, 2, wx), 1, wy), 0, wz)
    valid &= np.isfinite(image)
    for mask in masks:
        for i, z in enumerate(axes[0]):
            valid[i] &= ~stake.inside(mask, z, axes[1][:, None], axes[2][None, :])
    sample = image[::3, ::3, ::3][valid[::3, ::3, ::3]]
    if not sample.size or (limits := np.percentile(sample, (5, 99.8)))[1] <= limits[0]:
        raise ValueError("The T0 crop has no usable image contrast.")
    low, high = limits
    if with_tissue:
        threshold = noise[0]+2*noise[1] if noise is not None else low+.02*(high-low)
        tissue = valid & (image > threshold)
    if with_background:
        background = np.zeros_like(valid)
        if noise is not None:
            mean, sd = noise
            background = (image <= mean+sd) & (ndi.maximum_filter(image, size=3) <= mean+2*sd)
            background &= ndi.binary_erosion(valid, structure=np.ones((3, 3, 3)))
    np.subtract(image, low, out=image)
    np.divide(image, high-low, out=image)
    np.clip(image, 0, 3, out=image)
    image[~valid] = 0
    if with_tissue:
        return image, valid, tissue
    return (image, valid, background) if with_background else (image, valid)


def features(image, kind, check):
    channels = [np.ones_like(image), image]
    for scale in (.8, 2., 4.):
        check()
        smooth = ndi.gaussian_filter(image, scale)
        channels.extend((smooth, -scale**2 * ndi.gaussian_laplace(image, scale)))
    if kind == "junction_tissue":
        z, y, x = np.ogrid[-1:1:SIZE*1j, -1:1:SIZE*1j, -1:1:SIZE*1j]
        channels.extend((np.broadcast_to(z, image.shape), np.broadcast_to(y*y+x*x, image.shape)))
    return np.stack(channels, axis=-1).astype(np.float32)


def axis_cells(path, shape, *, pitch_um=PITCH_UM):
    """Find cells whose boxes intersect the tube around the path, in grid units."""
    radius = ROOT_LABEL_RADIUS_UM/pitch_um
    starts, ends = path[:-1], path[1:]
    displacements = ends-starts
    parts = np.maximum(1, np.ceil(np.max(abs(displacements), axis=1))).astype(int)
    segments = np.repeat(np.arange(len(parts)), parts)
    piece = np.arange(len(segments))-np.repeat(np.cumsum(parts)-parts, parts)
    delta = displacements[segments]/parts[segments, None]
    start = starts[segments]+delta*piece[:, None]
    middle_cell = np.floor(start+.5*delta+.5).astype(int)
    reach = int(np.ceil(radius+.5))
    neighbors = np.indices((2*reach+1,)*3).reshape(3, -1).T-reach
    cells = middle_cell[:, None, :]+neighbors
    valid = ((cells >= 0) & (cells < shape)).all(axis=2)
    source, neighbor = np.nonzero(valid)
    cells = cells[source, neighbor]
    a, d = start[source]-cells, delta[source]

    # Between face crossings, squared distance to the box is quadratic in t.
    with np.errstate(divide="ignore", invalid="ignore"):
        faces = np.concatenate(((-.5-a)/d, (.5-a)/d), axis=1)
    faces = np.sort(np.clip(np.nan_to_num(faces, nan=0.), 0, 1), axis=1)
    knots = np.column_stack((np.zeros(len(a)), faces, np.ones(len(a))))
    hit = np.zeros(len(a), dtype=bool)
    for lo, hi in zip(knots.T, knots.T[1:]):
        mid = a+d*((lo+hi)*.5)[:, None]
        active = abs(mid) > .5
        edge = np.clip(mid, -.5, .5)
        speed = d*active
        denominator = np.sum(speed*speed, axis=1)
        t = np.divide(-np.sum((a-edge)*speed, axis=1), denominator,
                      out=lo.copy(), where=denominator > 0)
        point = a+d*np.clip(t, lo, hi)[:, None]
        offset = np.maximum(abs(point)-.5, 0)
        hit |= np.sum(offset*offset, axis=1) <= radius**2+1e-12
    return cells[hit].T


def root_labels(state, axes, step, image, *, pitch_um=PITCH_UM, junction_tissue=None):
    center = np.zeros(image.shape, dtype=bool)
    origin = np.asarray([a[0] for a in axes])
    for root in state["racines"]:
        if not (root.get("review") or {}).get("path"):
            continue
        path = (np.asarray(root["path"])-origin)/step
        center[tuple(axis_cells(path, center.shape, pitch_um=pitch_um))] = True
    if not center.any():
        return center, center.copy()
    distance = ndi.distance_transform_edt(~center)
    # Untraced tissue is unknown, not background.
    background = (image <= .06) & (ndi.maximum_filter(image, size=3) <= .15) & (distance*pitch_um > 800)
    if junction_tissue is not None:
        background |= junction_tissue & ~center
    return center, center | background


def tissue_labels(record, axes, step):
    target = np.zeros(tuple(map(len, axes)), dtype=bool)
    supervised = target.copy()
    manual = record["manual_slices"]
    if not manual:
        return target, supervised
    mask = junction_mask.decode(record)
    origin, pitch = record["origin_zyx"], record["step"]
    z, rows, cols = (np.floor((a-o)/pitch+.5).astype(int) for a, o in zip(axes, origin))
    # Outside the first and last anchors, the saved mask can still contain unreviewed predictions.
    iz = np.flatnonzero((z >= manual[0]) & (z <= manual[-1]))
    if len(manual) == 1:
        iz = np.flatnonzero(abs(axes[0]-(origin[0]+pitch*manual[0])) <= step/2)
        z[iz] = manual[0]
    iy = np.flatnonzero((rows >= 0) & (rows < mask.shape[1]))
    ix = np.flatnonzero((cols >= 0) & (cols < mask.shape[2]))
    grid = np.ix_(iz, iy, ix)
    target[grid] = mask[np.ix_(z[iz], rows[iy], cols[ix])]
    supervised[grid] = True
    return target, supervised


def specimens(library, selected, kind, progress, check, *, pitch_um=PITCH_UM, offsets=OFFSETS,
              include_brush=False):
    seen_sources = set()
    populations = catalogue(library)
    for key in selected:
        folder = Path(populations[key]["folder"])
        pop = training_population(folder)
        for plant in pop["plants"]:
            group = str(folder), specimen(plant["id"])
            for rel in (plant["project"], *plant.get("associated", {}).values()):
                check()
                project = folder/rel
                state = read_project(project)
                slot = state.get("junction_slot")
                voxel_um = (state.get("spline_settings_um") or [None])[0]
                if slot is None or voxel_um is None:
                    continue
                t0 = state["talles"][slot-1]
                scan_axes = crop_axes(t0, voxel_um, offsets)
                step = pitch_um/voxel_um
                shoot = saved_shoot(state, t0, voxel_um)
                record = junction_mask.saved_annotation(state, t0, voxel_um, shoot["z"] if shoot else None)
                unified = include_brush and kind == "joint_tissue"
                grain = state.get("grain_surface") or {}
                partial = unified and (any(state.get(field) for field in (
                    shoot_brush.JOINT_FIELD, shoot_brush.FIELD, shoot_brush.SEGMENTATION)) or
                    (grain.get("status") == "confirmed" and grain["t0_zyx"] == t0 and grain["voxel_um"] == voxel_um) or
                    (record and record["manual_slices"]) or any((root.get("review") or {}).get("path") for root in state["racines"]))
                if not partial:
                    if kind in ("junction_tissue", "joint_tissue") and not (record and record["manual_slices"]):
                        continue
                    if kind != "junction_tissue" and not any((r.get("review") or {}).get("path") for r in state["racines"]):
                        continue
                elif record and not record["manual_slices"]:
                    record = None
                source = (project/state["source"]).resolve()
                if source in seen_sources:
                    continue
                if not source_allowed(folder, pop, source):
                    raise ValueError(f"TIFF outside population: {source}")
                try:
                    volume = tifffile.memmap(source, mode="r")
                except ValueError:
                    volume = tifffile.imread(source, out="memmap")
                if tuple(volume.shape) != tuple(state["shape"]):
                    raise ValueError(f"{source.name}: TIFF dimensions differ from the annotation.")
                crop = image_crop(volume, scan_axes, step, state.get("tuteurs", ()),
                                  state.get("background_noise"), check, **(
                                      {"with_background": True} if kind == "joint_tissue" else {}))
                if kind == "joint_tissue":
                    from .joint_tissue import joint_labels
                    image, valid, background = crop
                    y = joint_labels(state, record, scan_axes, step, pitch_um, valid, background, unified=unified)
                    if partial and not (y >= 0).any():
                        progress(f"Skipped {project.name}: no usable annotations in the T0 cube.")
                        continue
                    if not partial and (not (y == 1).any() or not (y == 2).any()):
                        progress(f"Skipped {project.name}: no distinct root and junction labels near T0.")
                        continue
                    seen_sources.add(source)
                    yield group, image, y, y >= 0
                    continue
                image, valid = crop
                if kind == "junction_tissue":
                    y, known = tissue_labels(record, scan_axes, step)
                    support = f" in {np.count_nonzero((known & valid).any(axis=(1, 2)))} labelled Z planes"
                else:
                    tissue = tissue_labels(record, scan_axes, step)[0] if record is not None else None
                    y, known = root_labels(state, scan_axes, step, image, pitch_um=pitch_um,
                                           junction_tissue=tissue)
                    junction_negatives = np.count_nonzero(tissue & ~y & valid) if tissue is not None else 0
                    support = f"; {junction_negatives} junction negatives"
                known &= valid
                if not (y & known).any() or not (~y & known).any():
                    progress(f"Skipped {project.name}: no usable positive and negative samples near T0.")
                    continue
                seen_sources.add(source)
                positive_count = np.count_nonzero(y & known)
                labelled_count = np.count_nonzero(known)
                progress(f"Loaded {plant['id']} / {project.name}: {positive_count} positive voxels "
                         f"({positive_count/labelled_count:.2%} of labelled voxels) at {pitch_um:g} µm{support}.")
                yield group, image, y, known


def validation_split(groups):
    ordered = sorted(set(groups))
    return ordered[-1] if len(ordered) >= HOLDOUT_MIN else None


def sample_rows(x, y, known, rng, kind, limit=4000):
    flat = x.reshape(-1, x.shape[-1])
    subsets = []
    for positive in (False, True):
        ids = np.flatnonzero(known & (y == positive))
        if not positive and kind == "junction_tissue" and len(ids) > limit:
            near = ndi.binary_dilation(y, iterations=5)
            close = ids[near.ravel()[ids]]
            first = rng.choice(close, min(limit//2, len(close)), replace=False)
            rest = np.setdiff1d(ids, first)
            ids = np.concatenate((first, rng.choice(rest, limit-len(first), replace=False)))
        else:
            ids = rng.choice(ids, min(limit, len(ids)), replace=False)
        subsets.append(flat[ids])
    return subsets


def augmentation_parameters(rng, *, count=AUGMENTATIONS):
    low = VALIDATION_AZIMUTH_DEG-VALIDATION_AZIMUTH_MARGIN_DEG
    gap = 2*VALIDATION_AZIMUTH_MARGIN_DEG
    azimuths = rng.uniform(-180, 180-gap, count)
    azimuths[azimuths >= low] += gap
    tilted = count//4
    tilts = np.zeros((count, 2))
    tilts[rng.choice(count, tilted, replace=False)] = rng.uniform(-12, 12, (tilted, 2))
    lengths = rng.uniform(50, 500, count)
    long_shifts = count//8
    large = rng.choice(count, long_shifts, replace=False)
    lengths[large] = rng.uniform(500, 2000, long_shifts)
    directions = rng.normal(size=(count, 3))
    translations = directions*(lengths/np.linalg.norm(directions, axis=1))[:, None]
    return zip(azimuths, tilts, translations)


def augment(image, target, known, azimuth, tilt, translation_um, gain, *, pitch_um=PITCH_UM):
    # Array axes are ZYX: tilt around the two horizontal axes before the azimuth.
    inverse = Rotation.from_euler("zyx", [*tilt[::-1], azimuth], degrees=True).as_matrix().T
    pivot = (np.asarray(image.shape)-1)/2
    offset = pivot-inverse@(pivot+translation_um/pitch_um)
    warped = ndi.affine_transform(image, inverse, offset, order=1, prefilter=False)
    warped *= gain
    # Move foreground, background and unknown together without blending the labels.
    labels = np.where(known, 1+target.astype(np.uint8), 0).astype(np.uint8)
    labels = ndi.affine_transform(labels, inverse, offset, order=0, prefilter=False)
    return warped, labels == 2, labels != 0


def acquisition_rows(image, target, known, rng, validation_rng, kind, check, progress):
    native = sample_rows(features(image, kind, check), target, known, validation_rng, kind)
    rotated_image, rotated_target, rotated_known = (
        np.rot90(a, VALIDATION_AZIMUTH_DEG//90, axes=(1, 2)) for a in (image, target, known))
    rotated = sample_rows(features(rotated_image, kind, check), rotated_target, rotated_known,
                          validation_rng, kind)
    augmented = [native]
    for angle, tilt, shift in augmentation_parameters(rng):
        check()
        moved, y, keep = augment(image, target, known, angle, tilt, shift, rng.uniform(*BRIGHTNESS_GAIN))
        if (y & keep).any() and (~y & keep).any():
            augmented.append(sample_rows(features(moved, kind, check), y, keep, rng, kind, limit=1000))
    if len(augmented)-1 < AUGMENTATIONS:
        progress(f"Kept {len(augmented)-1}/{AUGMENTATIONS} augmentations; "
                 "discarded transformed crops without both label classes.")
    training = tuple(np.concatenate(rows) for rows in zip(*augmented))
    return training, native, rotated


def fit(negative, positive, check):
    x, y = np.concatenate((negative, positive)), np.repeat([0., 1.], [len(negative), len(positive)])
    w = np.repeat([.5/len(negative), .5/len(positive)], [len(negative), len(positive)])

    def loss(beta):
        check()
        score = x@beta
        cost = w @ (np.logaddexp(0., score)-y*score) + .001*(beta[1:] @ beta[1:])
        gradient = x.T@(w*(expit(score)-y))
        gradient[1:] += .002*beta[1:]
        return cost, gradient

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Detector training failed: {result.message}")
    return result.x


def train_and_activate(library, selected, *, kind, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Detector training cancelled; active checkpoint unchanged.")

    rng, validation_rng = (np.random.default_rng(seed) for seed in (42, 43))
    progress(f"{AUGMENTATIONS} augmentations per scan: azimuth, two tilted views (up to 12° per axis), "
             "translations of 50–500 µm and one of 500–2000 µm, brightness gain of 0.85–1.15.")
    data = [(group, acquisition_rows(image, y, known, rng, validation_rng, kind, check, progress))
            for group, image, y, known in
            specimens(library, selected, kind, progress, check)]
    groups = {g for g, _ in data}
    minimum = MIN_SPECIMENS[kind]
    if len(groups) < minimum:
        raise ValueError(f"Need {minimum} annotated plant(s); found {len(groups)} with usable labels.")
    held_out = validation_split(groups)
    validation_names([f"{Path(held_out[0]).name}/{held_out[1]}"] if held_out else [], progress)
    if held_out is None:
        progress("Exploratory checkpoint: no independent validation before 10 annotated plants.")
    negative, positive = (np.concatenate([rows[0][i] for g, rows in data if g != held_out]) for i in (0, 1))
    beta = fit(negative, positive, check)

    def report_scores(label, index, groups):
        neg, pos = (np.concatenate([rows[index][i] for g, rows in data if g in groups]) for i in (0, 1))
        progress(f"{label}: sensitivity {(pos@beta >= 0).mean():.1%}; specificity {(neg@beta < 0).mean():.1%}.")

    if held_out is not None:
        report_scores("Held-out plant, native orientation", 1, {held_out})
    scope = "held-out plant" if held_out is not None else "same plants as training"
    report_scores(f"Reserved azimuth +{VALIDATION_AZIMUTH_DEG}° ({scope})", 2,
                  {held_out} if held_out is not None else groups)
    check()
    path = checkpoint(kind, library)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, dict(version=1, pitch_um=PITCH_UM, kind=kind, weights=beta.tolist(),
                           plants=len(groups), held_out=held_out,
                           validation_azimuth_deg=VALIDATION_AZIMUTH_DEG))
    progress(f"Activated {kind.replace('_', ' ')} detector from {len(groups)} plant(s).")


def predict(volume, t0, voxel_um, stakes, noise, origin, step, size, kinds, *,
            check, progress, advance, keep_joint_cube=False):
    from . import t0_segmentation

    result = {}
    for i, kind in enumerate(kinds):
        check()
        if kind in ("joint_tissue", "joint_segformer3d"):
            if kind == "joint_segformer3d":
                from .joint_segformer3d import predict as joint_predict
            else:
                from .joint_tissue import predict as joint_predict
            if keep_joint_cube and kind=="joint_segformer3d":
                from . import brush_map
                revision = brush_map.version(brush_map.JOINT)
                result[kind],grid = joint_predict(volume,t0,voxel_um,stakes,noise,origin,step,size,
                                                  check=check,progress=progress,with_cube=True)
                result["_atlas_joint"] = grid,revision
            else:
                result[kind] = joint_predict(volume, t0, voxel_um, stakes, noise, origin, step, size,
                                             check=check, progress=progress)
        else:
            result[kind] = t0_segmentation.predict(volume, t0, voxel_um, stakes, noise, origin, step, size,
                                                   kind=kind, check=check, progress=progress)
        advance((i+1)/len(kinds))
    return result


def tissue_proposal(score, t0, voxel_um, shoot_z, origin, step, size):
    zs, ys, xs = junction_mask.axes(origin, step, size)
    tissue = score >= .5
    if shoot_z is not None:
        tissue[zs > shoot_z] = False
    labels, _ = ndi.label(tissue)
    near = tuple(np.flatnonzero(abs(axis-c)*voxel_um <= 3000) for axis, c in zip((zs, ys, xs), t0))
    candidates = np.argwhere(labels[np.ix_(*near)])
    if not len(candidates):
        raise ValueError("The learned detector found no junction tissue near T0.")
    indices = tuple(axis[j] for axis, j in zip(near, candidates.T))
    dist = sum(((a[j]-c)*voxel_um)**2 for a, j, c in zip((zs, ys, xs), indices, t0))
    label = labels[tuple(j[np.argmin(dist)] for j in indices)]
    return labels == label
