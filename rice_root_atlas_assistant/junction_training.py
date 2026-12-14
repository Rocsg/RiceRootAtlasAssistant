"""Fit the junction heatmap head from contributor populations (no project writes)."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import tifffile

from . import junction as j
from .population import source_allowed, training_population as read_population
from .project import _write_json, read_project
from .shared_model import catalogue, library_folder
from .stake_examples import accepted
from .tiff_properties import prepare_calibration, voxel_size_um
from .training_events import (TrainingDetail, draw_three, events, logged_training, scalars,
                              second_exp, validation_names)


DEFAULT_PATCHES = 6000
VALIDATION_THRESHOLD = 10
DEFAULT_EPOCHS = 10
VALIDATION_PATCHES = 64
NEAR_RADIUS = .75*j.PATCH


def origin_axes(shape):
    ends = [max(0, n-j.PATCH) for n in shape]
    return [np.unique(np.r_[np.arange(0, end+1, j.GRID), end]) for end in ends]


def annotated_junction(state):
    slot = state.get("junction_slot")
    if slot is not None:
        return state["talles"][slot-1]
    return state["talles"][0] if len(state["talles"]) == 1 else None


def native_voxel_um(state):
    masks = state.get("tuteurs", [])
    return (masks[-1].get("voxel_um") if masks else None) or state["spline_settings_um"][0]


def training_region(state):
    """Return a coarse Z slice whose native sampling footprint stays in bounds."""
    masks = state.get("tuteurs", [])
    if not masks:
        raise ValueError("no saved stake mask")
    nz, ny, nx = state["shape"]
    for mask in masks:
        if not accepted(mask):
            raise ValueError("stake mask is neither a validated wizard mask nor an accepted ellipse pair")
        if mask.get("origin") != "wizard" and len(mask["ellipses"]) != 2:
            raise ValueError("manual stake mask does not have exactly two ellipses")
    voxel = native_voxel_um(state)
    step = j.grid_step(voxel)
    region, (lo, hi) = j.trusted_z_grid(nz, masks, voxel)
    start, stop = region.start, region.stop
    shape = (stop-start, j.grid_count(ny, step), j.grid_count(nx, step))
    if min(shape) <= 0:
        raise ValueError(f"trusted Z interval [{lo}, {hi}] or image width is empty on the junction grid")
    annotation = annotated_junction(state)
    if annotation is None:
        raise ValueError("no unambiguous root-shoot junction annotation")
    z = annotation[0]
    if not start*step <= z <= (stop-1)*step:
        raise ValueError(f"annotated centre Z={z} lies outside the usable masked interval "
                         f"[{start*step}, {(stop-1)*step}]")
    point = np.asarray(annotation)/step - [start, 0, 0]
    axes = origin_axes(shape)
    distances = [(a+(j.PATCH-1)/2-p)**2 for a, p in zip(axes, point)]
    if sum(d.min() for d in distances) > NEAR_RADIUS**2 or sum(d.max() for d in distances) <= NEAR_RADIUS**2:
        raise ValueError("trusted region does not provide both nearby and distant patches")
    return region


def acquisitions(folders, *, report=lambda _: None):
    seen = set()
    skipped = {}
    for folder in folders:
        folder = Path(folder).resolve()
        pop = read_population(folder)
        for plant in pop["plants"]:
            for rel in (plant["project"], *plant.get("associated", {}).values()):
                project = folder/rel
                state = read_project(project)
                if annotated_junction(state) is None:
                    continue
                source = (project/state["source"]).resolve()
                if source in seen:
                    continue
                if not source_allowed(folder, pop, source):
                    raise ValueError(f"TIFF outside population: {source}")
                if not state.get("physical_settings_v1"):
                    state = prepare_calibration(state, voxel_size_um(source))
                try:
                    training_region(state)
                except ValueError as exc:
                    skipped[source] = str(exc)
                    continue
                seen.add(source)
                skipped.pop(source, None)
                # Legacy specimen IDs include the acquisition after a slash.
                group = (str(folder), plant["id"].split("/")[0])
                yield group, source, state
    for source, reason in skipped.items():
        report(f"Skipped {source.name}: {reason}.")


def load_grid(source, state, check=lambda: None, *, z_grid=None):
    try:
        vol = tifffile.memmap(source, mode="r")
    except ValueError:
        vol = tifffile.imread(source, out="memmap")
    if list(vol.shape) != state["shape"]:
        raise ValueError(f"Volume dimensions differ from annotation: {source}")
    masks = state.get("tuteurs", [])
    voxel = native_voxel_um(state)
    grid = j.coarse_volume(vol, voxel, masks, state.get("background_noise"), lambda _: check(),
                           z_grid=z_grid)
    point = np.asarray(annotated_junction(state), dtype=float)/j.grid_step(voxel)
    if z_grid is not None:
        point[0] -= z_grid.start
    return grid, point, j.GRID_UM


def sample_origins(shape, point, patches, rng):
    mid = (j.PATCH-1)/2
    axes = origin_axes(shape)
    dz, dy, dx = np.ix_(*(a+mid-p for a, p in zip(axes, point)))
    near = dz**2+dy**2+dx**2 <= NEAR_RADIUS**2
    distances = np.maximum(np.maximum(abs(dz), abs(dy)), abs(dx))
    contains = distances <= mid

    def pick(mask, count):
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError("not enough spatial coverage to sample both nearby and distant patches")
        unique = rng.choice(indices, min(count, len(indices)), replace=False)
        if count > len(unique):
            unique = np.r_[unique, rng.choice(indices, count-len(unique))]
        return np.column_stack([a[i] for a, i in zip(axes, np.unravel_index(unique, mask.shape))])

    close, far = patches//2, patches-patches//2
    if np.any(near & contains) and np.any(near & ~contains):
        close_origins = np.concatenate((pick(near & contains, (close+1)//2),
                                        pick(near & ~contains, close//2)))
        rng.shuffle(close_origins)
    else:
        close_origins = pick(near, close)
    return close_origins, pick(~near, far)


def validation_plant(groups, rng):
    return groups[rng.integers(len(groups))] if len(groups) > VALIDATION_THRESHOLD else None


def patch_quotas(patches, count):
    if patches % 2 or patches < 2*count:
        raise ValueError(f"The global patch budget must be even and at least {2*count} "
                         f"(two patches per training acquisition for {count} acquisitions).")
    pairs, extra = divmod(patches//2, count)
    return [2*(pairs+(i < extra)) for i in range(count)]


def heatmap_error(scores, targets, valid):
    importance = (1+8*targets)*valid
    return (importance*(scores-targets).square()).sum(), importance.sum()


def training_patch(volume, origin, point, grid_um, rng=None):
    point = point-origin
    if rng is None:
        image, valid = j.tile_at(volume, origin), j.tile_valid(volume.shape, origin)
    else:
        image, point, valid = j.augment_patch(volume, origin, point, rng)
    return image, j.gaussian(point, grid_um), valid


def patch_batch(t, examples, device):
    inputs, targets, valid = zip(*examples)
    return (t.from_numpy(np.stack(inputs)).to(device),
            t.from_numpy(np.stack(targets).astype(np.float32, copy=False)).to(device),
            t.from_numpy(np.stack(valid)).to(device))


def validation_loss(t, weights, head, grids, device, batch_size, check):
    if not grids:
        return None
    total = mass = 0.
    with t.inference_mode():
        for volume, point, grid_um, origins in grids:
            for start in range(0, len(origins), batch_size):
                check()
                batch = origins[start:start+batch_size]
                inputs, targets, valid = patch_batch(
                    t, (training_patch(volume, o, point, grid_um) for o in batch), device)
                error, weight = heatmap_error(j.heatmap(weights, head, inputs), targets, valid)
                total += error.item()
                mass += weight.item()
    return total/mass


def fine_tune(encoder, acquisitions, epochs, seed, rng, report, check, *, validation=()):
    t = j.net._torch()
    device = j.net._backend()[0]
    weights = {k: v.detach().to(device) for k, v in encoder.items()}
    tail = {k: weights[k].clone().requires_grad_() for k in j.net._TAIL}
    weights.update(tail)
    generator = t.Generator().manual_seed(seed)
    head = {}
    for k, shape in j.HEAD_SHAPES.items():
        value = t.zeros(shape)
        if k.endswith(".weight"):
            bound = 1 / np.sqrt(np.prod(shape[1:]))
            value.uniform_(-bound, bound, generator=generator)
        head[k] = value.to(device).requires_grad_()
    optimizer = t.optim.AdamW([{"params": list(tail.values()), "lr": 1e-4},
                               {"params": list(head.values()), "lr": 1e-3}])
    batch_size = 1
    examples = [(a, origin) for a, (_, _, _, origins) in enumerate(acquisitions) for origin in origins]
    count = len(examples)
    for epoch in range(1, epochs+1):
        order = rng.permutation(count)
        total_loss = 0.
        report(TrainingDetail(f"Epoch {epoch}/{epochs}: training on {count} patches."))
        next_report = 250
        for start in range(0, count, batch_size):
            check()
            patches = []
            batch = order[start:start+batch_size]
            for idx in batch:
                a, origin = examples[idx]
                volume, point, grid_um, _ = acquisitions[a]
                augmented = training_patch(volume, origin, point, grid_um, rng if rng.random() < .7 else None)
                if not augmented[2].any():
                    augmented = training_patch(volume, origin, point, grid_um)
                patches.append(augmented)
            inputs, targets, valid = patch_batch(t, patches, device)
            optimizer.zero_grad(set_to_none=True)
            scores = j.heatmap(weights, head, inputs)
            error, weight = heatmap_error(scores, targets, valid)
            loss = error/weight
            loss.backward()
            t.nn.utils.clip_grad_norm_([*tail.values(), *head.values()], 1., error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach().item()*len(batch)
            done = start+len(batch)
            if done >= next_report and done < count:
                report(TrainingDetail(
                    f"  {done}/{count} patches · running training loss: {total_loss/done:.5f}"))
                next_report += 250
        val = validation_loss(t, weights, head, validation, device, batch_size, check)
        status = "validation unavailable" if val is None else f"validation loss: {val:.5f}"
        report(f"Epoch {epoch}/{epochs} · training loss: {total_loss/count:.5f} · {status}")
        scalars(epoch, training_loss=total_loss/count, training_patches=count, validation_loss=val)
    return {name: {k: v.detach().cpu().tolist() for k, v in tensors.items()}
            for name, tensors in (("tail", tail), ("head", head))}


def fit(records, patches, seed, report, *, epochs=DEFAULT_EPOCHS, check=lambda: None):
    if epochs < 1:
        raise ValueError("Junction training requires at least one epoch.")
    rng = np.random.default_rng(seed)
    groups = sorted({group for group, _, _ in records})
    if not groups:
        raise ValueError("No eligible acquisition. Confirm a stake mask covering the annotated centre in Plant wizard.")
    held = draw_three(g for g in groups if second_exp(g[0]))
    if not held:
        legacy = validation_plant(groups, rng)
        if legacy is not None:
            held = {legacy}
    if not held:
        report(f"Validation disabled: {len(groups)} eligible plants (requires more than {VALIDATION_THRESHOLD}).")
    validation_names((f"{Path(folder).parent.name}/{plant}" for folder, plant in held), report)
    train = [(group, source, state) for group, source, state in records if group not in held]
    quotas = patch_quotas(patches, len(train))
    report(f"Loading SegFormer3D ({j.net.device_status()}).")
    report(f"Training on {len(groups)-len(held)} plants · "
           f"{patches} patches per epoch across {len(train)} training acquisitions "
           f"({min(quotas)}–{max(quotas)} each; half nearby, half distant). "
           f"{j.PATCH}³ patches at {j.GRID_UM:g} um isotropic. "
           f"{epochs} epochs, last SegFormer3D block + two-layer 3D heatmap head. "
           "Earlier encoder weights remain frozen.")
    encoder, _ = j.net.initial_ranker()
    errors = []
    with TemporaryDirectory(prefix="rice-junction-") as cache:
        def prepare(source, state, quota, key, fold, sampler):
            check()
            report(f"Preparing {fold} grid ({input_description(state)}): {source}")
            volume, point, grid_um = load_grid(source, state, check, z_grid=training_region(state))
            try:
                nearby, distant = sample_origins(volume.shape, point, quota, sampler)
            except ValueError as exc:
                raise ValueError(f"{source.name}: {exc}") from exc
            path = Path(cache)/f"{key}.npy"
            np.save(path, volume, allow_pickle=False)
            return (np.load(path, mmap_mode="r", allow_pickle=False),
                    point, grid_um, np.concatenate((nearby, distant)))

        grids = [prepare(source, state, quota, f"train-{i}", "training", rng)
                 for i, ((_, source, state), quota) in enumerate(zip(train, quotas))]
        evaluation = [(group, source, state) for group, source, state in records if group in held]
        validation_rng = np.random.default_rng(seed)
        validation = [prepare(source, state, VALIDATION_PATCHES, f"val-{i}", "validation", validation_rng)
                      for i, (_, source, state) in enumerate(evaluation)]
        if validation:
            report(f"Validation loss each epoch on {len(validation)*VALIDATION_PATCHES} fixed, unaugmented patches.")
        tensors = fine_tune(encoder, grids, epochs, seed, rng, report, check, validation=validation)
        grids.clear()
        model = dict(architecture=j.ARCH, encoder_sha256=j.net.SHA256, **tensors)
        if validation:
            predict = j.predictor(encoder, model)
            for (group, source, _), (volume, point, grid_um, _) in zip(evaluation, validation):
                report(f"Validating trusted masked region: {source}")
                peak = j.peak(volume, predict, report, grid_um, check=check)
                error = float(np.linalg.norm(peak-point)*grid_um/1000)
                errors.append(error)
                scalars(epochs, **{f"validation_distance_mm/{group[1]}/{source.parent.name}": error})
                report(f"Peak-to-annotation distance: {error:.2f} mm "
                       f"(local ZYX at {grid_um:g} um: peak={peak.tolist()}, label={point.round(1).tolist()})")
            scalars(epochs, validation_mean_distance_mm=float(np.mean(errors)))
    return dict(model, seed=seed, epochs=epochs, patches_per_epoch=patches, validation_plants=sorted(held),
                validation_errors_mm=errors)


def input_description(state):
    count = len(state.get("tuteurs", []))
    return f"{count} saved stake mask(s) applied before resampling" if count else "unmasked input"


@logged_training("junction")
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Junction training cancelled; active model unchanged.")

    def report(message):
        check()
        progress(message)

    known = catalogue(library)
    folders = []
    for key in selected:
        if key not in known:
            raise ValueError(f"Unknown contributing population: {key}")
        folder = Path(known[key]["folder"])
        if read_population(folder).get("population_id") != key:
            raise ValueError(f"Population identity has changed: {folder}")
        folders.append(folder)
    records = list(acquisitions(folders, report=report))
    report(f"{len(records)} eligible masked acquisitions.")
    model = fit(records, patches=DEFAULT_PATCHES, seed=42, report=report, check=check)
    dest = j.model_path(library)
    dest.parent.mkdir(parents=True, exist_ok=True)
    check()
    _write_json(dest, model)
    progress(f"Shared junction model activated: {dest}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", action="append", type=Path, help="Repeatable; default: registered populations")
    parser.add_argument("--list", action="store_true", help="Show eligible annotations without opening the image volumes")
    parser.add_argument("--patches", type=int, default=DEFAULT_PATCHES,
                        help="Total training patches per epoch across all training acquisitions (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=j.model_path(library_folder()), help="Default: active junction head in the library")
    args = parser.parse_args(argv)
    if args.patches < 2 or args.patches % 2:
        parser.error("--patches must be an even number of at least 2")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    start = monotonic()
    def report(text):
        print(f"[{monotonic()-start:6.1f}s] {text}", flush=True)
    try:
        folders = args.population or [p["folder"] for p in catalogue(library_folder()).values()]
        records = list(acquisitions(folders, report=report))
        for group, source, state in records:
            report(f"{group[1]} | {source} | ZYX={annotated_junction(state)} | masks={len(state.get('tuteurs', []))}")
        report(f"{len(records)} acquisitions, {len({r[0] for r in records})} distinct plants.")
        if not args.list:
            with events(library_folder(), "junction", report):
                model = fit(records, args.patches, args.seed, report, epochs=args.epochs)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            _write_json(args.output, model)
            report(f"Junction head saved: {args.output}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Junction training: {exc}\n")


if __name__ == "__main__":
    main()
