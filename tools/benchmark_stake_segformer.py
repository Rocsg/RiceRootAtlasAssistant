"""Compare straight-line extrapolation with local SegFormer rescue on held-out plants."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from rice_root_atlas_assistant import shared_model, stake, stake_examples


SIZE = 96
PLANTS = ("Specimen_01", "Specimen_02", "Specimen_03", "Specimen_04", "K28", "T377")
HELD = {"Specimen_02", "T377"}
OFFSETS = np.stack(np.meshgrid(*[(np.arange(SIZE)-(SIZE-1)/2)*3.6/SIZE]*2,
                               indexing="ij"), axis=-1)


def acquisitions():
    lib = shared_model.library_folder()
    for folder, pop, group, rel, state, models in stake_examples._projects(
            lib, shared_model.catalogue(lib), lambda: None):
        plant = group[1].split("/")[0]
        if plant not in PLANTS:
            continue
        path = (folder/rel/state["source"]).resolve()
        if not stake_examples.source_allowed(folder, pop, path):
            raise ValueError(f"TIFF outside population: {path}")
        for _, model in models:
            yield plant, path, state, model


def crop(volume, z, center, radius):
    coords = center + OFFSETS*radius
    valid = np.all((coords >= 0) & (coords <= np.asarray(volume.shape[1:])-1), axis=-1)
    if not valid.any():
        return np.zeros(valid.shape, np.float32), valid, coords
    raw = ndi.map_coordinates(volume[z], coords.transpose(2, 0, 1),
                              order=1, output=np.float32, mode="nearest")
    lo, hi = np.percentile(raw[valid], (2, 98))
    return np.clip((raw-lo)/max(1e-6, hi-lo), 0, 1), valid, coords


def mask(coords, center, radii, axes):
    return np.square(((coords-center) @ axes)/radii).sum(-1) <= 1


def geometry(model, z, margin):
    c, r, a = stake.geometry_at(model, z)
    return c, r-margin, a


def prepare(records, rng):
    training, test = [], []
    for plant, path, state, model in records:
        pitch = model.get("voxel_um") or state["spline_settings_um"][0]
        margin = model.get("margin_um", 0.)/pitch
        volume = tifffile.memmap(path, mode="r")
        lo, hi = model["nodes"][0][0], model["nodes"][-1][0]
        print(f"{plant}/{path.name}: Z {lo}..{hi}; {pitch:g} um; "
              f"{'held out' if plant in HELD else 'training'}", flush=True)
        if plant not in HELD:
            zs = np.unique(np.linspace(lo, hi, min(160, hi-lo+1)).round().astype(int))
            for z in zs:
                c, r, a = geometry(model, z, margin)
                radius = np.sqrt(np.prod(r))
                for shift in rng.uniform(-.75, .75, (2, 2)):
                    image, valid, coords = crop(volume, z, c+shift*radius, radius)
                    training.append((image, mask(coords, c, r, a), valid))
            continue
        seed_delta = max(1, round(2000/pitch))
        pair_delta = max(1, round(500/pitch))
        seeds = np.linspace(lo+seed_delta, hi-seed_delta, 16).round().astype(int)
        for i, seed in enumerate(seeds):
            sign = 1 if i % 2 == 0 else -1
            c, r, a = geometry(model, seed, margin)
            prev = geometry(model, seed-sign*seed_delta, margin)[0]
            velocity = (c-prev)/(sign*seed_delta)
            radius = np.sqrt(np.prod(r))
            for distance in (2, 5, 10, 20, 40):
                z = seed+sign*round(1000*distance/pitch)
                next_z = z+sign*pair_delta
                if not (lo <= z <= hi and lo <= next_z <= hi):
                    continue
                pair = []
                for target in (z, next_z):
                    pred = c + velocity*(target-seed)
                    image, valid, coords = crop(volume, target, pred, radius)
                    true_c, true_r, true_axes = geometry(model, target, margin)
                    pair.append((image, valid, mask(coords, pred, r, a),
                                 mask(coords, true_c, true_r, true_axes)))
                test.append((plant, distance, pair))
    return training, test


def train_predict(training, test, checkpoint, epochs, rng):
    import torch
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint, num_labels=1, ignore_mismatched_sizes=True, local_files_only=True).to(device)
    model.segformer.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.decode_head.parameters(), lr=5e-4)

    def tensors(images):
        x = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32)
        return ((x[:, None]-.5)/.25).expand(-1, 3, -1, -1)

    def logits(images):
        return F.interpolate(model(tensors(images)).logits, (SIZE, SIZE),
                             mode="bilinear", align_corners=False)[:, 0]

    model.train()
    model.segformer.eval()
    for epoch in range(epochs):
        losses = []
        for ids in np.array_split(rng.permutation(len(training)), (len(training)+15)//16):
            x, y, valid = zip(*(training[i] for i in ids))
            x = [np.clip(p*rng.uniform(.8, 1.2)+rng.uniform(-.12, .12), 0, 1) for p in x]
            target = torch.from_numpy(np.stack(y)).to(device).float()
            weight = torch.from_numpy(np.stack(valid)).to(device)
            optimizer.zero_grad(set_to_none=True)
            score = logits(x)
            loss = (F.binary_cross_entropy_with_logits(score, target, reduction="none")
                    *weight*(1+3*target)).sum()/weight.sum().clamp_min(1)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{epochs}: {np.mean(losses):.4f}", flush=True)
    model.eval()
    images = [item[0] for _, _, pair in test for item in pair]
    with torch.inference_mode():
        return np.concatenate([logits(images[i:i+16]).sigmoid().cpu().numpy()
                               for i in range(0, len(images), 16)]).reshape(-1, 2, SIZE, SIZE)


def candidate(prob, valid, straight):
    components, n = ndi.label((prob >= .6) & valid)
    if not n:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    result = components == sizes.argmax()
    if not .6*straight.sum() <= result.sum() <= 1.4*straight.sum():
        return None
    center = OFFSETS[result].mean(axis=0)
    return (center, result) if np.linalg.norm(center) <= .85 else None


def evaluate(test, probabilities):
    rows = []
    for (plant, distance, pair), results in zip(test, probabilities):
        proposals = [candidate(p, item[1], item[2]) for p, item in zip(results, pair)]
        use = (all(p is not None for p in proposals)
               and np.linalg.norm(proposals[0][0]-proposals[1][0]) <= .25)
        _, valid, straight, target = pair[0]
        target = target & valid
        if not target.any():
            rows.append((plant, distance, False, 0., 0., np.nan, np.nan))
            continue
        metrics = []
        for pred in (straight & valid, proposals[0][1] if use else straight & valid):
            metrics.append(((pred & target).sum()/(pred | target).sum(),
                            (pred & ~target).sum()/target.sum()))
        rows.append((plant, distance, use, metrics[0][0], metrics[1][0],
                     metrics[0][1], metrics[1][1]))
    print("plant / distance | n | accepted 2D | mean IoU straight -> hybrid | spill vs reference")
    for name in sorted(HELD):
        for distance in (0, 2, 5, 10, 20, 40):
            values = np.asarray([r[2:] for r in rows if r[0] == name and distance in (0, r[1])])
            if len(values):
                _, a, b, sa, sb = np.nanmean(values, axis=0)
                print(f"{name} / {distance or 'all'} | {len(values)} | {int(values[:, 0].sum())}"
                      f" | {a:.3f} -> {b:.3f} | {sa:.3f} -> {sb:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local pretrained SegFormer-B0 checkpoint directory")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    records = list(acquisitions())
    if {r[0] for r in records} != set(PLANTS):
        raise ValueError("Missing annotated plants in registered populations.")
    training, test = prepare(records, rng)
    print(f"{len(training)} training crops; {len(test)} paired holdout queries", flush=True)
    evaluate(test, train_predict(training, test, args.checkpoint, args.epochs, rng))


if __name__ == "__main__":
    main()
