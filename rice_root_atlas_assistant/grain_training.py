"""Fit a grain surface heatmap from reviewed wizard meshes."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt
from scipy.spatial.transform import Rotation
import tifffile

from . import junction, neural_tracker as net, stake
from .grain import annotation_bounds, bounds
from .grain_mask import exclude_near_triangle, mesh_mask
from .population import source_allowed, training_population as read_population
from .project import read_project
from .ray_pick import section_masks
from .shared_model import catalogue
from .training_events import logged_training, scalars, validation_names


PATCH = 64
PITCH_UM = 320
RAMP_UM = 500  # Distance from target .05 to .95.
OUTER_BAND_UM = 5000
OUTER_BAND_SCORE = .5*np.exp(-OUTER_BAND_UM*(2*np.log(10)/RAMP_UM))
OVERLAP_WEIGHT = .25
FALSE_POSITIVE_WEIGHT = .7
FALSE_NEGATIVE_WEIGHT = .3
EPOCHS = 20
WARMUP = 2
PLANT_VALIDATION_MIN = 10
VALIDATION_ROTATION_DEG = 90
VALIDATION_ROTATION_MARGIN_DEG = 15
PATCHES = 16
NEGATIVES = 8
AUGMENTATIONS = 10
JITTER_UM = 3840
NEGATIVE_GAP_UM = 750
NEGATIVE_BAND_UM = 4000
MIN_NEGATIVE_VOLUME_UM3 = 1000**3
ARCH = "segformer3d-stage1-grain-laplace-v1"


class InsufficientGrainSupervision(ValueError):
    pass


@dataclass(frozen=True)
class BackgroundPatch:
    origin: np.ndarray
    low: np.ndarray
    high: np.ndarray


def acquisitions(folders, report, check):
    seen = set()
    for folder in folders:
        pop = read_population(folder)
        for plant in pop["plants"]:
            group = str(folder), plant["id"].split("/", 1)[0]
            for rel in (plant["project"], *plant.get("associated", {}).values()):
                check()
                project = folder/rel
                state = read_project(project)
                grain = state.get("grain_surface") or {}
                if grain.get("status") != "confirmed":
                    continue
                source = (project/state["source"]).resolve()
                if source in seen:
                    continue
                if not source_allowed(folder, pop, source):
                    raise ValueError(f"TIFF outside population: {source}")
                slot = state.get("junction_slot")
                if (slot is None or list(state["talles"][slot-1]) != grain["t0_zyx"]
                        or (state.get("spline_settings_um") or [None])[0] != grain["voxel_um"]):
                    report(f"Skipped {project.name}: grain annotation no longer matches T0 or calibration.")
                    continue
                if np.any(np.ptp(grain["vertices_zyx"], axis=0)*grain["voxel_um"] >= (PATCH-1)*PITCH_UM):
                    report(f"Skipped {project.name}: the complete mesh does not fit the training patch.")
                    continue
                seen.add(source)
                yield group, source, state


def patch_origin(vertices, step, patch, rng=None):
    lo, hi = np.min(vertices, axis=0), np.max(vertices, axis=0)
    origin = (lo+hi-(patch-1)*step)/2
    if rng is not None:
        jitter = np.clip(((patch-1)*step-(hi-lo))/2-step, 0, JITTER_UM*step/PITCH_UM)
        origin += rng.uniform(-jitter, jitter)
    return origin


def background_patches(state, count, rng):
    grain = state["grain_surface"]
    voxel = grain["voxel_um"]
    lo, hi = bounds(state["shape"], grain["t0_zyx"], voxel)
    span = (PATCH-1)*PITCH_UM/voxel
    mesh_lo = np.min(grain["vertices_zyx"], axis=0)
    mesh_hi = np.max(grain["vertices_zyx"], axis=0)
    gap = NEGATIVE_GAP_UM/voxel
    band = NEGATIVE_BAND_UM/voxel
    slabs = []
    for axis, side in ((0, 1), (1, -1), (1, 1), (2, -1), (2, 1), (0, -1)):
        low, high = np.maximum(lo, mesh_lo-band), np.minimum(hi, mesh_hi+band)
        if side < 0:
            high[axis] = min(hi[axis], mesh_lo[axis]-gap)
            low[axis] = max(lo[axis], mesh_lo[axis]-gap-band)
        else:
            low[axis] = max(lo[axis], mesh_hi[axis]+gap)
            high[axis] = min(hi[axis], mesh_hi[axis]+gap+band)
        if np.prod(np.clip((high-low)*voxel, 0, (PATCH-1)*PITCH_UM)) >= MIN_NEGATIVE_VOLUME_UM3:
            slabs.append((low, high))
    for i in range(count) if slabs else ():
        low, high = slabs[i % len(slabs)]
        center = (low+high)/2
        jitter = rng.uniform(-1, 1, 3)*np.minimum((high-low)/4, 1500/voxel)
        yield BackgroundPatch(center+jitter-span/2, low, high)


def surface_target(vertices, faces, supported, valid, size, *, exclude_end_caps=False):
    mask = mesh_mask(vertices, faces, size)
    distance = distance_transform_edt(mask).astype(np.float32)
    distance -= distance_transform_edt(~mask).astype(np.float32)
    distance -= .5*np.sign(distance)
    distance *= PITCH_UM
    tail = .5*np.exp(-abs(distance)*(2*np.log(10)/RAMP_UM))
    target = np.where(mask, 1-tail, tail)
    # Faces with no image support are not trustworthy boundary labels.
    halo = RAMP_UM/PITCH_UM
    unsupported = ~supported[faces].all(axis=1)
    if exclude_end_caps:
        z = vertices[faces, 0]
        unsupported |= (z == vertices[:, 0].min()).all(axis=1) | (z == vertices[:, 0].max()).all(axis=1)
    for triangle in vertices[faces[unsupported]]:
        exclude_near_triangle(valid, triangle, halo)
    return target, valid


def sample_patch(volume, axes, step, masks, noise, valid, check):
    offsets = junction.sample_offsets(step)
    (iy, ys), (ix, xs) = [junction.compact_samples(junction.linear_samples(a, n, offsets))
                          for a, n in zip(axes[1:], volume.shape[1:])]
    size = len(axes[0])
    out = np.empty((size,)*3, dtype=np.float32)
    chunk = max(1, min(16, 2_000_000//(2*len(offsets)*len(iy)*len(ix))))
    for start in range(0, size, chunk):
        check()
        end = min(start+chunk, size)
        iz, zs = junction.compact_samples(junction.linear_samples(axes[0][start:end], volume.shape[0], offsets))
        samples = stake.mask_grid(volume[np.ix_(iz, iy, ix)], masks, iz, iy, ix, noise=noise)
        out[start:end] = junction.resample_axis(junction.resample_axis(
            junction.resample_axis(samples, 2, xs), 1, ys), 0, zs)
    sample = out[::4, ::4, ::4][valid[::4, ::4, ::4]]
    if not sample.size or not np.isfinite(sample).all():
        raise ValueError("Grain patch has no usable image samples.")
    lo, hi = np.percentile(sample, (5, 99.8))
    if hi <= lo:
        hi = sample.max()
    if hi <= lo:
        raise ValueError("Grain patch has no intensity contrast.")
    out -= lo
    out /= hi-lo
    np.clip(out, -1, 3, out=out)
    out[~valid] = 0
    return out


def prepare(source, state, rng, check, *, background=None):
    try:
        volume = tifffile.memmap(source, mode="r")
    except ValueError:
        volume = tifffile.imread(source, out="memmap")
    if tuple(volume.shape) != tuple(state["shape"]):
        raise ValueError(f"{source.name}: TIFF dimensions differ from the annotation.")
    try:
        return prepare_volume(volume, state, rng, check, background=background)
    except InsufficientGrainSupervision as exc:
        raise InsufficientGrainSupervision(f"{source.name}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{source.name}: {exc}") from exc


def prepare_volume(volume, state, rng, check, *, background=None, require_supervision=True):
    grain = state["grain_surface"]
    vertices = np.asarray(grain["vertices_zyx"])
    step = PITCH_UM/grain["voxel_um"]
    origin = patch_origin(vertices, step, PATCH, rng) if background is None else background.origin
    axes = origin[:, None]+step*np.arange(PATCH)
    lo, hi = annotation_bounds(state["shape"], grain)
    def valid_in(low, high):
        z, y, x = (axes >= np.asarray(low)[..., None]) & (axes <= np.asarray(high)[..., None])
        return z[:, None, None] & y[None, :, None] & x[None, None, :]

    annotation_valid = valid_in(lo, hi)
    if background is not None:
        annotation_valid &= valid_in(background.low, background.high)
        if np.count_nonzero(annotation_valid)*PITCH_UM**3 < MIN_NEGATIVE_VOLUME_UM3:
            raise InsufficientGrainSupervision("Background patch has less than 1 mm³ of supervised voxels.")
    image_valid = valid_in(0, np.asarray(state["shape"])-1)
    masks = section_masks(state.get("tuteurs", []), volume.shape[0])
    image = sample_patch(volume, axes, step, masks, state.get("background_noise"), image_valid, check)
    if background is not None:
        return image, np.zeros_like(image), annotation_valid, np.empty((0, 3))
    vertices = (vertices-origin)/step
    target, valid = surface_target(vertices, np.asarray(grain["faces"]),
                                   np.asarray(grain["supported"]), annotation_valid, PATCH,
                                   exclude_end_caps="contours_yx" in grain)
    if require_supervision:
        grain_count = np.count_nonzero(valid & (target >= .5))
        background_count = np.count_nonzero(valid & (target < .5))
        if not grain_count or not background_count:
            raise InsufficientGrainSupervision(
                f"Patch needs both classes; {grain_count} supervised grain voxels and "
                f"{background_count} supervised background voxels.")
    return image, target, valid, vertices


def augmentation_matrix(vertices, shape, rng, *, reserve_rotation=False):
    pivot = ((vertices.min(axis=0)+vertices.max(axis=0))/2
             if len(vertices) else (np.asarray(shape)-1)/2)
    for _ in range(12):
        # Array axes are Z, Y, X; apply the tilt before the full Z rotation.
        if reserve_rotation:
            z = rng.uniform(-180, 180-2*VALIDATION_ROTATION_MARGIN_DEG)
            if z >= VALIDATION_ROTATION_DEG-VALIDATION_ROTATION_MARGIN_DEG:
                z += 2*VALIDATION_ROTATION_MARGIN_DEG
        else:
            z = rng.uniform(-180, 180)
        angles = [z, *rng.uniform(-12, 12, 2)]
        forward = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()*rng.uniform(.95, 1.05)
        moved = (vertices-pivot) @ forward.T+pivot
        if np.all((moved >= 0) & (moved <= np.asarray(shape)-1)):
            inverse = np.linalg.inv(forward)
            return inverse, pivot-inverse@pivot
    return None


def augment(image, target, valid, vertices, rng, *, reserve_rotation=False):
    transform = augmentation_matrix(vertices, image.shape, rng, reserve_rotation=reserve_rotation)
    if transform is not None:
        matrix, offset = transform
        warped_valid = affine_transform(valid.astype(np.float32), matrix, offset,
                                        order=1, mode="constant", cval=0, prefilter=False) >= 1-1e-6
        warped_target = affine_transform(target, matrix, offset, order=1, mode="constant",
                                         cval=0, prefilter=False)
        if np.any(warped_valid & (warped_target < .5)) and (
                not len(vertices) or np.any(warped_valid & (warped_target >= .5))):
            image = affine_transform(image, matrix, offset, order=1, mode="constant",
                                     cval=0, prefilter=False)
            target, valid = warped_target, warped_valid
    return image*rng.uniform(.85, 1.15), target, valid


def rotated_validation(image, target, valid, vertices):
    turns = VALIDATION_ROTATION_DEG//90
    z, y, x = vertices.T
    rotated = np.column_stack((z, image.shape[2]-1-x, y))
    return (*[np.rot90(array, turns, axes=(1, 2)) for array in (image, target, valid)], rotated)


def predict(encoder, head, inputs):
    f = net._torch().nn.functional
    features = net._stage(encoder, inputs)
    hidden = f.gelu(head[0](features))
    logits = head[1](hidden).float()
    # Stage-1 grid points are at native patch indices 0, 4, …; extend the high end.
    size = tuple(4*(n-1)+1 for n in logits.shape[-3:])
    logits = f.interpolate(logits, size=size, mode="trilinear", align_corners=True)
    return f.pad(logits, (0, 3, 0, 3, 0, 3), mode="replicate")[:, 0].sigmoid()


def loss_regions(target, keep):
    foreground = keep & (target >= .5)
    # The exterior half of the Laplace target is monotonic in distance.
    near = keep & ~foreground & (target >= OUTER_BAND_SCORE)
    return foreground, near, keep & ~(foreground | near)


def region_loss(scores, target, regions):
    error = (scores-target).square()
    loss, weight = scores.new_zeros(()), scores.new_zeros(())
    for region, factor in zip(regions, (2., 2., 1.)):
        count = region.sum()
        loss = loss + factor*(error*region).sum()/count.clamp_min(1)
        weight = weight + factor*(count > 0)
    return loss/weight.clamp_min(1)


def grain_loss(scores, target, regions):
    mse = region_loss(scores, target, regions)
    foreground, near, far = regions
    tp = (scores*foreground).sum()
    fp = (scores*(near | far)).sum()
    fn = ((1-scores)*foreground).sum()
    overlap_error = FALSE_POSITIVE_WEIGHT*fp + FALSE_NEGATIVE_WEIGHT*fn
    tversky_loss = overlap_error/(tp+overlap_error).clamp_min(1e-6)
    weight = OVERLAP_WEIGHT*foreground.any()
    return (1-weight)*mse + weight*tversky_loss


def train(train_patches, val_patches, report, check, *, epochs=EPOCHS, reserve_rotation=False):
    t = net._torch()
    device, description = net._backend()
    report(f"Loading SegFormer3D · {description} · batch 1.")
    encoder, _ = net.initial_ranker()
    encoder = {k: v.detach().to(device) for k, v in encoder.items()}
    tail = [encoder[k] for k in net._TAIL]
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(42)
        head = t.nn.ModuleList([t.nn.Conv3d(32, 32, 1), t.nn.Conv3d(32, 1, 3, padding=1)])
    head.to(device)
    opt = t.optim.AdamW([{"params": tail, "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-3}])
    scaler = t.amp.GradScaler("cuda", enabled=device == "cuda")
    rng = np.random.default_rng(42)

    def run(sample, update):
        image, target, valid, vertices = [np.load(path, allow_pickle=False) for path in sample]
        if update:
            image, target, valid = augment(image, target, valid, vertices, rng,
                                           reserve_rotation=reserve_rotation)
            opt.zero_grad(set_to_none=True)
        x, y, keep = (t.from_numpy(a[None]).to(device) for a in (image, target, valid))
        with t.set_grad_enabled(update):
            with t.autocast(device, enabled=device == "cuda"):
                score = predict(encoder, head, x)
            regions = loss_regions(y, keep)
            loss = grain_loss(score, y, regions)
            if update:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            metrics = None
            if not update and len(vertices):
                foreground, near, _ = regions
                detected = score >= .5
                metrics = (
                    (detected & keep).sum()/foreground.sum().clamp_min(1),
                    (detected & foreground).sum()/foreground.sum().clamp_min(1),
                    (detected & near).sum()/near.sum() if near.any() else None,
                )
                metrics = tuple(float(value) if value is not None else None for value in metrics)
        return loss.item(), bool(len(vertices)), metrics

    best_loss, best, best_epoch = np.inf, None, None
    for epoch in range(1, epochs+1):
        check()
        for weight in tail:
            weight.requires_grad_(epoch > WARMUP)
        report(f"Epoch {epoch}/{epochs}: {'heatmap head only' if epoch <= WARMUP else 'heatmap head + last block'} "
               f"· {len(train_patches)} base patches × {AUGMENTATIONS} augmentations "
               f"= {len(train_patches)*AUGMENTATIONS} training samples.")
        losses = []
        for _ in range(AUGMENTATIONS):
            for i in rng.permutation(len(train_patches)):
                check()
                losses.append(run(train_patches[i], True)[0])
        held = []
        for example in val_patches:
            check()
            held.append(run(example, False))
        train_loss = float(np.mean(losses))
        val_loss = float(np.mean([loss for loss, _, _ in held])) if held else None
        val_grain = [loss for loss, positive, _ in held if positive]
        val_background = [loss for loss, positive, _ in held if not positive]
        val_grain = float(np.mean(val_grain)) if val_grain else None
        val_background = float(np.mean(val_background)) if val_background else None
        metric = train_loss if val_loss is None else val_loss
        if not np.isfinite(train_loss) or not np.isfinite(metric):
            raise ValueError("Non-finite grain heatmap training loss.")
        if metric < best_loss:
            best_loss, best_epoch = metric, epoch
            best = dict(tail={k: encoder[k].detach().cpu().clone() for k in net._TAIL},
                        head={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        status = "no validation" if val_loss is None else f"validation loss {val_loss:.5f}"
        if val_background is not None:
            status += f" (grain {val_grain:.5f}, background {val_background:.5f})"
        details = [m for _, _, m in held if m is not None]
        def average_metric(index):
            values = [m[index] for m in details if m[index] is not None]
            return float(np.mean(values)) if values else None

        volume_ratio, recall, near_fp = map(average_metric, range(3))
        if volume_ratio is not None:
            status += f" · volume ratio {volume_ratio:.2f}× · grain recall {recall:.1%}"
        if near_fp is not None:
            status += f" · near-background false positives {near_fp:.1%}"
        report(f"Epoch {epoch}/{epochs} · training loss {train_loss:.5f} · {status}")
        scalars(epoch, training_loss=train_loss, validation_loss=val_loss,
                validation_grain_loss=val_grain, validation_background_loss=val_background,
                validation_volume_ratio=volume_ratio, validation_recall=recall,
                validation_near_false_positive_rate=near_fp)
    return dict(architecture=ARCH, encoder_sha256=net.SHA256, patch=PATCH, pitch_um=PITCH_UM,
                ramp_um=RAMP_UM, outer_band_um=OUTER_BAND_UM, overlap_weight=OVERLAP_WEIGHT,
                false_positive_weight=FALSE_POSITIVE_WEIGHT, false_negative_weight=FALSE_NEGATIVE_WEIGHT,
                epoch=best_epoch, **best)


@logged_training("grain")
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Grain training cancelled; saved model unchanged.")

    known = catalogue(library)
    folders = []
    for key in selected:
        check()
        if key not in known:
            raise ValueError(f"Unknown contributing population: {key}")
        folder = Path(known[key]["folder"]).resolve()
        if read_population(folder).get("population_id") != key:
            raise ValueError(f"Population identity has changed: {folder}")
        folders.append(folder)
    records = list(acquisitions(folders, progress, check))
    groups = sorted({group for group, _, _ in records})
    if not groups:
        raise ValueError("No eligible grain mesh. Fit and save a reviewed surface in wizard step 5.")
    rng = np.random.default_rng(42)
    reserve_rotation = len(groups) < PLANT_VALIDATION_MIN
    held = None if reserve_rotation else groups[rng.integers(len(groups))]
    progress(f"{len(groups)} eligible plants · {PATCH}³ at {PITCH_UM} µm · {EPOCHS} epochs.")
    try:
        with TemporaryDirectory(prefix="rice-grain-") as directory:
            training, validation = [], []
            train_neg = val_neg = 0
            for index, (group, source, state) in enumerate(records):
                check()
                progress(f"Preparing {'validation' if group == held else 'training'} patches: {source.name}")
                positive_count = 1 if group == held else PATCHES
                negatives = list(background_patches(state, 1 if group == held else NEGATIVES, rng))
                if not negatives:
                    progress(f"{source.name}: no sufficiently large negative region in the annotated window.")
                for i, background in enumerate([None]*positive_count + negatives):
                    try:
                        arrays = prepare(source, state, rng if i else None, check, background=background)
                    except InsufficientGrainSupervision as exc:
                        if i == 0:
                            progress(f"Skipped acquisition: {exc}")
                            break
                        kind = "background" if background is not None else "jittered"
                        progress(f"Skipped {kind} patch: {exc}")
                        continue
                    paths = tuple(Path(directory)/f"{index}-{i}-{k}.npy" for k in range(len(arrays)))
                    for path, array in zip(paths, arrays):
                        np.save(path, array, allow_pickle=False)
                    (validation if group == held else training).append(paths)
                    if reserve_rotation and i == 0:
                        rotated = rotated_validation(*arrays)
                        rotated_paths = tuple(Path(directory)/f"{index}-rotated-{k}.npy" for k in range(len(rotated)))
                        for path, array in zip(rotated_paths, rotated):
                            np.save(path, array, allow_pickle=False)
                        validation.append(rotated_paths)
                    if background is not None:
                        if group == held:
                            val_neg += 1
                        else:
                            train_neg += 1
            if not training:
                raise ValueError("No training grain patch with both supervised classes. "
                                 "Review the skipped acquisitions in the training log.")
            if held and not validation:
                progress("No usable patches for the held-out plant; training without validation.")
                held = None
            if reserve_rotation:
                progress(f"All usable plants contribute to training. Validation uses a fixed +{VALIDATION_ROTATION_DEG}° "
                         f"Z rotation (±{VALIDATION_ROTATION_MARGIN_DEG}° excluded from training); "
                         "not independent plant validation.")
            else:
                validation_names([f"{Path(held[0]).name}/{held[1]}"] if held else [], progress)
            progress(f"Per epoch: {len(training)-train_neg} grain + {train_neg} background patches; "
                     f"validation: {len(validation)-val_neg} grain + {val_neg} background patches.")
            model = train(training, validation, progress, check, reserve_rotation=reserve_rotation)
    except net._torch().OutOfMemoryError as exc:
        raise ValueError(f"Not enough device memory for {PATCH}³ grain training. "
                         "Close other GPU applications and retry.") from exc
    dest = library/"grain"/"model.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = dest.with_name(f".{uuid4().hex}.partial")
    try:
        net._torch().save(dict(model, validation_plant=held,
                              validation_rotation_deg=VALIDATION_ROTATION_DEG if reserve_rotation else None), staged)
        check()
        staged.replace(dest)
    finally:
        staged.unlink(missing_ok=True)
    progress(f"Shared grain model saved (epoch {model['epoch']}): {dest}")
