"""Local volumetric stake contour predictor, independent of the 2D checkpoint."""
import os
from dataclasses import replace
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import ndimage as ndi

from . import neural_tracker as net, shared_model, stake_examples, stake_training
from .model_selection import inference_file
from .training_events import logged_training, scalars, second_exp, specimen, validation_names


ARCH = "stake-segformer3d-brats-center-v1"
EPOCHS = 24
WARMUP = 3
MAX_PATCHES_PER_EPOCH = 512


def checkpoint(library=None):
    name = "stake-models/segformer3d.pt"
    return library/name if library is not None else inference_file(shared_model.library_folder(), name, _load_model)


def model_for(torch, encoder):
    nn = torch.nn
    resize = nn.functional.interpolate

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ParameterList(
                nn.Parameter(v, requires_grad=False) for v in encoder.values())
            self.keys = tuple(encoder)
            self.project = nn.ModuleList(nn.Conv3d(c, 12, 1) for c in (32, 64, 160, 256))
            self.fuse = nn.Sequential(nn.Conv3d(48, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.GELU())
            self.refine = nn.Sequential(nn.Conv2d(25, 16, 3, padding=1), nn.GroupNorm(4, 16),
                                        nn.GELU(), nn.Conv2d(16, 1, 1))

        def unfreeze_tail(self):
            for key, tensor in zip(self.keys, self.encoder):
                if key.startswith(("embed_4.", "tf_block4.", "norm4.")) and not key.endswith(
                        ("running_mean", "running_var", "num_batches_tracked")):
                    tensor.requires_grad_(True)

        def forward(self, blocks):
            weights = dict(zip(self.keys, self.encoder))
            features = []
            x = blocks
            for i, project in enumerate(self.project, start=1):
                x = net._stage(weights, x, stage=i)
                y = project(x)
                features.append(resize(y, size=features[0].shape[-3:], mode="trilinear",
                                       align_corners=True) if features else y)
            fused = self.fuse(torch.cat(features, dim=1))
            center = fused[:, :, fused.shape[2]//2]
            center = resize(center, size=blocks.shape[-2:], mode="bilinear", align_corners=True)
            raw = blocks[:, None, blocks.shape[1]//2]
            return self.refine(torch.cat((center, raw), dim=1))[:, 0]

    return Model()


def normalized(block, valid):
    lo, hi = np.percentile(block[:, valid], (2, 98))
    return np.clip((block-lo)/max(float(hi-lo), 1e-6), 0, 1).astype(np.float32)


def prepare(example, rng=None):
    block = normalized(example.context, example.valid)
    target, valid = example.mask, example.valid
    if rng is not None:
        angle = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(angle), np.sin(angle)
        xy = np.array([[c, -s], [s, c]]) @ np.diag(rng.choice((-1, 1), size=2))
        xy /= rng.uniform(.92, 1.08)
        middle = (np.array(target.shape)-1)/2
        offset = middle - xy @ (middle + rng.uniform(-3, 3, size=2))
        affine = np.eye(3)
        affine[1:, 1:] = xy
        block = ndi.affine_transform(block, affine, offset=np.r_[0., offset], order=1, mode="reflect")
        target = ndi.affine_transform(target, xy, offset=offset, order=0)
        valid = ndi.affine_transform(valid, xy, offset=offset, order=0)
        block = block**rng.uniform(.8, 1.2) * rng.uniform(.82, 1.18) + rng.uniform(-.08, .08)
        block += rng.normal(0, rng.uniform(0, .025), size=block.shape).astype(np.float32)
        np.clip(block, 0, 1, out=block)
    return tuple(np.ascontiguousarray(a) for a in (block, target, valid))


@logged_training("stake-segformer3d")
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        stake_training._check_cancelled(cancelled)

    torch = net._torch()
    device, description = net._backend()
    source = torch.load(net._verified_source(), map_location="cpu", weights_only=True)
    prefix = "segformer_encoder."
    encoder = {k.removeprefix(prefix): v for k, v in source.items()
               if k.startswith(prefix) and v.is_floating_point()}
    examples = stake_examples.extract(library, selected, progress, check, context=True)
    examples = [replace(e, plant=(e.plant[0], specimen(e.plant[1]))) for e in examples]
    records = shared_model.catalogue(library)
    second_keys = [key for key in selected if second_exp(records[key]["folder"])]
    train, held = stake_training.split_by_plant(examples, second_keys=second_keys)
    validation_names({f"{records[key]['folder']} / {plant}" for key, plant in {e.plant for e in held}}, progress)
    model = model_for(torch, encoder).to(device)
    heads = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(heads, lr=1e-3)
    rng = np.random.default_rng(42)
    best = None
    data = {}
    for e in train:
        data.setdefault(e.plant, []).append(e)
    groups = list(data.values())
    patches_per_epoch = min(MAX_PATCHES_PER_EPOCH, max(32, len(train)))
    progress(f"SegFormer3D stake · {description} · {len(train)} training / {len(held)} measured validation patches "
             f"· {EPOCHS} epochs of {patches_per_epoch} augmented draws.")

    for epoch in range(EPOCHS):
        if epoch == WARMUP:
            model.unfreeze_tail()
            optimizer.add_param_group(dict(params=[p for p in model.encoder if p.requires_grad], lr=1e-4))
        model.train()
        for _ in range(patches_per_epoch):
            check()
            group = groups[int(rng.integers(len(groups)))]
            x, y, valid = prepare(group[int(rng.integers(len(group)))], rng)
            x, y, valid = (torch.as_tensor(a, device=device) for a in (x, y, valid))
            logits = model(x[None])[0][valid]
            y = y[valid].float()
            p = logits.sigmoid()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss += 1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        scores = {}
        with torch.inference_mode():
            for e in held:
                check()
                x, y, valid = prepare(e)
                p = model(torch.as_tensor(x[None], device=device))[0].cpu().numpy() >= 0
                scores.setdefault(e.plant, []).append(stake_training._dice(p[valid], y[valid]))
        dice = float(np.mean([np.mean(values) for values in scores.values()]))
        scalars(epoch+1, validation_dice=dice)
        progress(f"SegFormer3D stake epoch {epoch+1}/{EPOCHS} · held-out Dice {dice:.3f}.")
        if epoch >= WARMUP and (best is None or dice > best["dice"]):
            best = dict(architecture=ARCH, encoder_keys=list(model.keys), dice=dice,
                        train_plants=sorted(data), validation_plants=sorted(scores),
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    target = checkpoint(library)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".pt", delete=False) as tmp:
        path = tmp.name
    try:
        torch.save(best, path)
        check()
        os.replace(path, target)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    progress(f"SegFormer3D stake activated · held-out Dice {best['dice']:.3f}; 2D model unchanged.")
    return best["dice"]


def _load_model(path):
    torch = net._torch()
    record = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(record, dict) or record.get("architecture") != ARCH:
        raise ValueError("Incompatible SegFormer3D stake checkpoint. Retrain it in Shared models.")
    model = model_for(torch, {k: record["state"][f"encoder.{i}"]
                             for i, k in enumerate(record["encoder_keys"])})
    model.load_state_dict(record["state"])
    return model


def predictor(library=None):
    path = checkpoint(library)
    if not path.is_file():
        raise ValueError("No SegFormer3D stake model. Train it in Shared models first.")
    torch = net._torch()
    device, _ = net._backend()
    model = _load_model(path).to(device).eval()

    @torch.inference_mode()
    def predict(volume, z, center, radius, valid):
        step = 3*radius/stake_examples.SIZE
        block = stake_examples.context_patch(volume.__getitem__, volume.shape, z, center, (step, step), step)
        x = torch.as_tensor(normalized(block, valid)[None], device=device)
        return model(x)[0].sigmoid().cpu().numpy()

    return predict
