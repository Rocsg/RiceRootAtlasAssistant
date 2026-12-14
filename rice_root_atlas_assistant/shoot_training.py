"""Fit the wizard's shoot scorer from manually annotated population projects."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi
import tifffile

from . import shoot_model as net
from .population import source_allowed, training_population as read_population
from .project import read_project
from .shoot_transition import CONTEXT_UM, ShootCrop, locate, saved_annotation, target_score
from .shared_model import catalogue
from .tiff_properties import DEFAULT_SETTINGS_UM
from .training_events import logged_training, scalars, validation_names

PLANT_VALIDATION_MIN = 10
PATCHES_PER_EPOCH = 1024
DEFAULT_EPOCHS = 20


def acquisitions(populations):
    seen = set()
    for folder in populations:
        folder = Path(folder).resolve()
        pop = read_population(folder)
        for plant in pop["plants"]:
            group = folder, plant["id"].split("/")[0]
            for rel in (plant["project"], *plant.get("associated", {}).values()):
                project = folder/rel
                state = read_project(project)
                slot = state.get("junction_slot")
                if slot is None:
                    continue
                t0 = state["talles"][slot-1]
                voxel = state.get("spline_settings_um", DEFAULT_SETTINGS_UM)[0]
                annotation = saved_annotation(state, t0, voxel)
                if annotation is None or annotation["z"] is None:
                    continue
                source = (project/state["source"]).resolve()
                if not source_allowed(folder, pop, source):
                    raise ValueError(f"TIFF outside population: {source}")
                if source not in seen:
                    seen.add(source)
                    yield group, source, state, annotation


def open_crop(source, state, annotation):
    try:
        volume = tifffile.memmap(source, mode="r")
    except ValueError:
        volume = tifffile.imread(source, out="memmap")
    if list(volume.shape) != state["shape"]:
        raise ValueError(f"Volume dimensions differ from annotation: {source}")
    return ShootCrop(volume, annotation["t0_zyx"], annotation["voxel_um"],
                     state.get("tuteurs", []), state.get("background_noise"))


def example_slices(crop, z):
    near = z+np.rint(np.linspace(-1000, 1000, 31)/crop.voxel_um).astype(int)
    wide = np.r_[np.linspace(crop.lo, z, 65), np.linspace(z, crop.hi, 65)].round().astype(int)
    return np.unique(np.clip(np.r_[near, wide], crop.lo, crop.hi))


def split_slices(zs, crop, *, context):
    """Reserve spaced physical bands; keep overlapping context out of training."""
    period = max(1, round(10_000/crop.voxel_um))
    width = max(1, round(2_000/crop.voxel_um))
    chosen = zs[((zs-crop.lo) % period >= period//2)
                & ((zs-crop.lo) % period < period//2+width)]
    if not len(chosen):
        chosen = zs[[len(zs)//2]]
    separation = 2*max(1, round(CONTEXT_UM/crop.voxel_um)) if context else 0
    available = zs[np.min(abs(zs[:, None]-chosen[None, :]), axis=1) > separation]
    if not len(available):
        raise ValueError("Too few distinct shoot slices for separate training and validation.")
    return available, chosen


def augment(image, rng):
    angle = np.deg2rad(rng.uniform(-180, 180))
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]])/rng.uniform(.95, 1.05)
    center = (np.asarray(image.shape[-2:])-1)/2
    offset = center-matrix@(center+rng.uniform(-8, 8, 2))
    transformed = np.stack([ndi.affine_transform(channel, matrix, offset, order=1,
                                                  mode="constant", cval=0, prefilter=False)
                            for channel in image])
    return np.clip(transformed*rng.uniform(.8, 1.2)+rng.uniform(-.08, .08), 0, 1)


def train(rows, output, *, epochs, warmup, tail, context, batch_size,
          report=print, check=lambda: None, replace=False, patches_per_epoch=PATCHES_PER_EPOCH):
    rng = np.random.default_rng(42)
    groups = sorted({row[0] for row in rows})
    if not groups:
        raise ValueError("No annotated shoot boundaries available for training.")
    if patches_per_epoch < 1:
        raise ValueError("Shoot training requires at least one patch per epoch.")
    indices = rng.permutation(len(groups))[:max(1, len(groups)//5)] if len(groups) >= PLANT_VALIDATION_MIN else []
    held = {groups[i] for i in indices}
    validation_names((f"{p.name}/{name}" for p, name in held), report)
    report("Validation: held-out plants." if held else
           "Validation: held-out slice bands within training plants (not independent plants).")
    training, validation = [], []
    for group, source, state, annotation in rows:
        check()
        crop = open_crop(source, state, annotation)
        zs = example_slices(crop, annotation["z"])
        if group in held:
            train_z, val_z = np.array([], dtype=int), zs
        elif held:
            train_z, val_z = zs, np.array([], dtype=int)
        else:
            train_z, val_z = split_slices(zs, crop, context=context)
        def examples(indices):
            items = []
            for z in indices:
                check()
                offset = (z-annotation["z"])*crop.voxel_um
                category = 0 if offset < -1000 else 2 if offset > 1000 else 1
                items.append((crop.image(int(z), context), float(target_score(offset)), category))
            return items
        if len(train_z):
            training.append(examples(train_z))
        validation.extend(examples(val_z))
        report(f"{source.name}: {len(train_z)} training slices, {len(val_z)} validation slices, "
               f"window {(crop.lo-annotation['z'])*crop.voxel_um/1000:+.1f} to "
               f"{(crop.hi-annotation['z'])*crop.voxel_um/1000:+.1f} mm relative to boundary.")
    if not training or not validation:
        raise ValueError("Could not build separate shoot training and validation slices.")
    pools = [[np.flatnonzero([entry[2] == category for entry in acquisition])
              for category in range(3)] for acquisition in training]
    report(f"Each epoch: {patches_per_epoch} augmented slices, balanced across acquisitions "
           "and available below/near/above categories; validation is unaugmented.")
    torch, _, _ = net.backend()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report(f"Loading pretrained MiT-B1 ({device}).")
    check()
    model = net.pretrained().to(device)
    optimizer = torch.optim.AdamW([
        {"params": [*model.projections.parameters(), *model.head.parameters()], "lr": 3e-4},
        {"params": model.encoder.parameters(), "lr": 3e-5},
    ])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(epochs):
        model.train()
        count = min(tail, max(0, epoch-warmup+1))
        net.unfreeze(model, count)
        loss_sum = 0.
        for start in range(0, patches_per_epoch, batch_size):
            check()
            batch = []
            for _ in range(min(batch_size, patches_per_epoch-start)):
                a = int(rng.integers(len(training)))
                categories = [pool for pool in pools[a] if len(pool)]
                index = int(rng.choice(categories[int(rng.integers(len(categories)))]))
                batch.append(training[a][index])
            x = torch.as_tensor(np.stack([augment(image, rng) for image, _, _ in batch]),
                                device=device, dtype=torch.float32)
            y = torch.as_tensor([target for _, target, _ in batch], device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(batch)
        model.eval()
        val_sum = 0.
        with torch.inference_mode():
            for start in range(0, len(validation), batch_size):
                check()
                batch = validation[start:start+batch_size]
                x = torch.as_tensor(np.stack([image for image, _, _ in batch]),
                                    device=device, dtype=torch.float32)
                y = torch.as_tensor([target for _, target, _ in batch], device=device, dtype=torch.float32)
                val_sum += float(loss_fn(model(x), y))*len(batch)
        val_loss = val_sum/len(validation)
        if not np.isfinite(val_loss):
            raise ValueError("Non-finite shoot validation loss; saved model unchanged.")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch+1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        report(f"Epoch {epoch+1}/{epochs}: {count} encoder stages unfrozen, "
               f"loss={loss_sum/patches_per_epoch:.4f}, validation loss={val_loss:.4f}")
        scalars(epoch+1, training_loss=loss_sum/patches_per_epoch, validation_loss=val_loss)
    model.load_state_dict(best_state)
    model.eval()
    report(f"Selected epoch {best_epoch} (validation loss {best_loss:.4f}).")

    def predict(images):
        with torch.inference_mode():
            return model(torch.as_tensor(images, device=device, dtype=torch.float32)).sigmoid().cpu().numpy()

    errors, missed = [], 0
    for group, source, state, annotation in rows:
        if group in held:
            crop = open_crop(source, state, annotation)
            result = locate(crop, predict, context=context, check=check)
            if result.z is None:
                missed += 1
                report(f"{source.name}: no stable crossing")
            else:
                error = (result.z-annotation["z"])*crop.voxel_um/1000
                errors.append(abs(error))
                report(f"{source.name}: signed Z error {error:+.3f} mm")
    if held:
        report(f"Validation: {missed} abstentions out of {len(errors)+missed}; "
              + (f"mean absolute Z error {np.mean(errors):.3f} mm" if errors else "no Z errors measurable"))
        scalars(epochs, validation_abstentions=missed,
                validation_mean_error_mm=float(np.mean(errors)) if errors else None)
    else:
        report("Validation: reserved slices only; no independent plant-level localization metric.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"checkpoint"
        stage.mkdir()
        net.save(model, stage, context=context, packed=replace)
        check()
        if replace:
            output.mkdir(exist_ok=True)
            (stage/net.CHECKPOINT).replace(output/net.CHECKPOINT)
        else:
            stage.rename(output)
    report(f"Saved scorer to {output}")


@logged_training("shoot")
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Shoot boundary training cancelled; saved model unchanged.")

    known = catalogue(library)
    folders = []
    for key in selected:
        check()
        if key not in known:
            raise ValueError(f"Unknown contributing population: {key}")
        folder = Path(known[key]["folder"])
        if read_population(folder).get("population_id") != key:
            raise ValueError(f"Population identity has changed: {folder}")
        folders.append(folder)
    rows = list(acquisitions(folders))
    progress(f"{len(rows)} annotated shoot acquisitions from {len({row[0] for row in rows})} plants.")
    train(rows, net.checkpoint_folder(), epochs=DEFAULT_EPOCHS, warmup=2, tail=2, context=False,
          batch_size=8, report=progress, check=check, replace=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("populations", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=net.checkpoint_folder())
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--tail", type=int, choices=range(5), default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", action="store_true", help="Use three adjacent XY planes.")
    args = parser.parse_args()
    if args.epochs < 1 or args.warmup < 0 or args.batch_size < 1:
        parser.error("Use positive epochs and batch size and a nonnegative warmup.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output folder.")
    try:
        train(list(acquisitions(args.populations)), args.output, epochs=args.epochs,
              warmup=args.warmup, tail=args.tail, context=args.context, batch_size=args.batch_size)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
