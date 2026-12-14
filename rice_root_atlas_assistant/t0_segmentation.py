"""T0-centered 3D semantic segmentation from the pretrained SegFormer3D encoder."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi

from . import junction_detectors as jd, junction_mask, neural_tracker as net, stake
from .ray_pick import section_masks
from .shared_model import library_folder
from .model_selection import inference_file
from .training_events import logged_training, scalars, validation_names

SIZE = 256
PITCH_UM = 40_000 / SIZE
OFFSETS = (np.arange(SIZE)-(SIZE-1)/2)*PITCH_UM
TILE = 64
STRIDE = 48
WARMUP = 2
ARCH = "t0-segformer3d-stage1-v1"
ROOT_ARCH = "root-axes-segformer3d-stage1-v1"
AUGMENTED_PASSES = {"junction_tissue": 24, "root_axes": jd.AUGMENTATIONS}


def checkpoint(library=None, *, kind="junction_tissue"):
    name = "junction-detectors/" + ("root-axes-segformer3d.pt" if kind == "root_axes" else "t0-segformer3d.pt")
    return library/name if library is not None else inference_file(library_folder(), name, _load_decoder)


def tiles(shape, tile=TILE, stride=STRIDE):
    starts = [sorted({*range(0, n-tile+1, stride), n-tile}) for n in shape]
    for origin in product(*starts):
        yield origin, tuple(slice(a, a+tile) for a in origin)


def blend(image, scorer, check, *, tile=TILE, stride=STRIDE):
    window = np.hanning(tile+2)[1:-1].astype(np.float32)
    window = np.maximum(window, .05)
    weight = window[:, None, None]*window[None, :, None]*window[None, None, :]
    out = np.zeros_like(image, dtype=np.float32)
    norm = np.zeros_like(out)
    for origin, block in tiles(image.shape, tile, stride):
        check()
        out[block] += weight*scorer(image[block], origin)
        norm[block] += weight
    out /= norm
    return out


def head(t, *, kind="junction_tissue"):
    coarse = t.nn.Sequential(t.nn.Conv3d(35, 32, 3, padding=1), t.nn.GELU(),
                             t.nn.Conv3d(32, 1, 1))
    if kind == "root_axes":
        refine = t.nn.Sequential(t.nn.Conv3d(2, 8, 3, padding=1), t.nn.GELU(), t.nn.Conv3d(8, 1, 1))
        return t.nn.ModuleDict({"coarse": coarse, "refine": refine})
    return coarse


def logits(t, encoder, decoder, image, origin):
    features = net._stage(encoder, image.float())
    span = features.shape[-3:]
    coords = [(t.arange(n, device=image.device)*4+a-(SIZE-1)/2)/(SIZE/2)
              for n, a in zip(span, origin)]
    coords = t.stack(t.meshgrid(*coords, indexing="ij"))[None].to(features.dtype)
    refine = isinstance(decoder, t.nn.ModuleDict)
    coarse = decoder["coarse"] if refine else decoder
    score = coarse(t.cat((features, coords), dim=1)).float()
    extent = tuple(4*(n-1)+1 for n in span)
    f = t.nn.functional
    score = f.interpolate(score, size=extent, mode="trilinear", align_corners=True)
    score = f.pad(score, (0, 3, 0, 3, 0, 3), mode="replicate")
    if refine:
        # Restore fine root detail with the original CT, bypassing the encoder's stride.
        score = score + decoder["refine"](t.cat((score, image[:, None].float()), dim=1)).float()
    return score[0, 0]


def masked_loss(t, score, y, known):
    s, target = score[known], y[known].float()
    loss = t.nn.functional.binary_cross_entropy_with_logits(s, target, reduction="none")
    positive = target.bool()
    if positive.any() and (~positive).any():
        loss = .5*(loss[positive].mean()+loss[~positive].mean())
    else:
        loss = loss.mean()
    prob = s.sigmoid()
    return loss + 1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)


def predictor(t, encoder, decoder, device):
    def run(image, origin):
        with t.inference_mode(), t.autocast(device, enabled=device == "cuda"):
            batch = t.from_numpy(np.ascontiguousarray(image)[None]).to(device)
            return logits(t, encoder, decoder, batch, origin).sigmoid().cpu().numpy()

    return run


def supervised_tiles(target, known, kind, rng):
    positive, background = [], []
    for origin, block in tiles(known.shape):
        labels = known[block]
        if labels.any():
            bucket = positive if (target[block] & labels).any() else background
            bucket.append((origin, block))
    if kind == "root_axes" and len(background) > len(positive):
        background = [background[i] for i in rng.choice(len(background), len(positive), replace=False)]
    return positive + background


@logged_training("t0-segmentation")
def train_and_activate(library, selected, *, cancelled, progress, kind="junction_tissue"):
    def check():
        if cancelled.is_set():
            raise ValueError("T0 segmentation training cancelled; active checkpoint unchanged.")

    t = net._torch()
    device, description = net._backend()
    path = checkpoint(library, kind=kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    variants_per_scan = AUGMENTED_PASSES[kind]
    epochs = 2*variants_per_scan
    progress(f"{kind.replace('_', ' ')} SegFormer3D · 256³ at {PITCH_UM:g} µm · "
             f"overlapping {TILE}³ tiles · {description}.")
    progress(f"{epochs} epochs · per training scan: {variants_per_scan} centered passes + "
             f"{variants_per_scan} azimuth/translation/brightness variants "
             f"({variants_per_scan//4} tilted; {variants_per_scan//8} with larger translations).")
    if kind == "root_axes":
        progress(f"Root labels: {jd.ROOT_LABEL_RADIUS_UM} µm radius; balanced BCE + Dice; "
                 "at most one background-only tile per tile with labelled axes.")
    with TemporaryDirectory(prefix="t0-training-", dir=path.parent) as tmp:
        data = []
        for i, (group, image, target, known) in enumerate(jd.specimens(
                library, selected, kind, progress, check, pitch_um=PITCH_UM, offsets=OFFSETS)):
            files = tuple(Path(tmp)/f"{i}-{j}.npy" for j in range(3))
            for file, array in zip(files, (image, target, known)):
                np.save(file, array, allow_pickle=False)
            data.append((group, files))
        groups = {g for g, _ in data}
        minimum = jd.MIN_SPECIMENS[kind]
        if len(groups) < minimum:
            raise ValueError(f"Need {minimum} annotated plant(s); found {len(groups)} with usable labels.")
        held = jd.validation_split(groups)
        validation_names([f"{Path(held[0]).name}/{held[1]}"] if held else [], progress)
        training = [(files, list(jd.augmentation_parameters(rng, count=variants_per_scan)))
                    for g, files in data if g != held]
        validation = [files for g, files in data if held is None or g == held]
        if held is None:
            progress("Exploratory checkpoint: +90° tests rotation on the same plants, not generalization.")

        encoder, _ = net.initial_ranker()
        encoder = {k: v.detach().to(device) for k, v in encoder.items()}
        with t.random.fork_rng(devices=[]):
            t.random.default_generator.manual_seed(42)
            decoder = head(t, kind=kind).to(device)
        tail = [encoder[k] for k in net._TAIL]
        opt = t.optim.AdamW([{"params": tail, "lr": 1e-4}, {"params": decoder.parameters(), "lr": 1e-3}])
        scaler = t.amp.GradScaler("cuda", enabled=device == "cuda")

        def load(files):
            return tuple(np.load(f, mmap_mode="r", allow_pickle=False) for f in files)

        for epoch in range(epochs):
            for param in tail:
                param.requires_grad_(epoch >= WARMUP)
            loss_sum, count = 0., 0
            for i in rng.permutation(len(training)):
                check()
                files, variants = training[i]
                image, target, known = load(files)
                if epoch % 2:
                    angle, tilt, shift = variants[epoch//2]
                    image, target, known = jd.augment(image, target, known, angle, tilt, shift,
                                                      rng.uniform(*jd.BRIGHTNESS_GAIN), pitch_um=PITCH_UM)
                blocks = supervised_tiles(target, known, kind, rng)
                for j in rng.permutation(len(blocks)):
                    check()
                    origin, block = blocks[j]
                    x, y, keep = (t.from_numpy(a[block].copy()).to(device) for a in (image, target, known))
                    opt.zero_grad(set_to_none=True)
                    with t.autocast(device, enabled=device == "cuda"):
                        loss = masked_loss(t, logits(t, encoder, decoder, x[None], origin), y, keep)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    loss_sum += float(loss.detach())
                    count += 1
            if not count or not np.isfinite(loss_sum):
                raise ValueError("T0 segmentation training produced no usable finite loss.")
            scalars(epoch+1, train_loss=loss_sum/count)
            phase = "head only" if epoch < WARMUP else "head + last encoder block"
            view = "augmented" if epoch % 2 else "centered"
            progress(f"Epoch {epoch+1}/{epochs} · {view} · {phase} · "
                     f"{count} supervised tiles · loss {loss_sum/count:.5f}.")

        decoder.eval()
        run = predictor(t, encoder, decoder, device)
        for angle in ((0, jd.VALIDATION_AZIMUTH_DEG) if held else (jd.VALIDATION_AZIMUTH_DEG,)):
            counts = np.zeros(3, dtype=np.int64)
            unlabelled = 0
            for files in validation:
                check()
                image, target, known = (np.rot90(a, angle//90, axes=(1, 2)) for a in load(files))
                score = blend(image, run, check)
                hits = score >= .5
                detected = hits & known
                if kind == "root_axes":
                    unlabelled += np.count_nonzero(hits & ~known)
                foreground = target & known
                counts += [np.count_nonzero(detected & foreground), np.count_nonzero(detected),
                           np.count_nonzero(foreground)]
            tp, predicted, expected = counts
            if not expected:
                raise ValueError(f"No usable labelled foreground or prediction for validation at {angle:+d}°.")
            score = 2*tp/(predicted+expected)
            scalars(epochs, **{f"validation_dice_{angle}": score})
            details = ""
            if kind == "root_axes":
                precision = f"{tp/predicted:.1%}" if predicted else "n/a (no positive predictions)"
                details = f" · recall {tp/expected:.1%} · precision {precision}"
                if predicted+unlabelled:
                    details += f" · {unlabelled/(predicted+unlabelled):.1%} of predictions outside labelled voxels"
            progress(f"Validation {angle:+d}° · Dice on labelled voxels: {score:.1%}{details}.")
        staged = Path(tmp)/"checkpoint.pt"
        t.save(dict(architecture=ROOT_ARCH if kind == "root_axes" else ARCH, encoder_sha256=net.SHA256,
                    pitch_um=PITCH_UM, size=SIZE, tile=TILE,
                    head={k: v.cpu() for k, v in decoder.state_dict().items()},
                    tail={k: encoder[k].detach().cpu() for k in net._TAIL},
                    held_out=held, plants=len(groups)), staged)
        check()
        staged.replace(path)
    progress(f"Activated {kind.replace('_', ' ')} SegFormer3D from {len(groups)} plants.")


def _load_decoder(path):
    t = net._torch()
    kind = "root_axes" if path.name == "root-axes-segformer3d.pt" else "junction_tissue"
    model = t.load(path, weights_only=True, map_location="cpu")
    architecture = ROOT_ARCH if kind == "root_axes" else ARCH
    if not isinstance(model, dict) or (
            model.get("architecture"), model.get("encoder_sha256"), model.get("pitch_um"),
            model.get("size"), model.get("tile")) != (architecture, net.SHA256, PITCH_UM, SIZE, TILE):
        button = "Train root-axis detector" if kind == "root_axes" else "Train junction tissue detector"
        raise ValueError(f"Incompatible checkpoint. Run {button} again.")
    if not isinstance(model.get("tail"), dict) or model["tail"].keys() != net._TAIL.keys():
        raise ValueError("Incomplete pretrained encoder checkpoint.")
    decoder = head(t, kind=kind)
    decoder.load_state_dict(model["head"])
    return model["tail"], decoder


def predict(volume, t0, voxel_um, stakes, noise, origin, step, size, *, check, progress, kind="junction_tissue"):
    t = net._torch()
    device, description = net._backend()
    tail, decoder = _load_decoder(checkpoint(kind=kind))
    encoder, _ = net.initial_ranker()
    encoder = {k: tail.get(k, v).to(device) for k, v in encoder.items()}
    decoder.to(device).eval()
    axes = jd.crop_axes(t0, voxel_um, OFFSETS)
    pitch = PITCH_UM/voxel_um
    progress(f"Scoring {kind.replace('_', ' ')} in a 40 mm T0-centered cube with SegFormer3D · {description}…")
    image, valid = jd.image_crop(volume, axes, pitch, stakes, noise, check)
    score = blend(image, predictor(t, encoder, decoder, device), check)
    score[~valid] = 0
    offset = (np.asarray(origin)-[a[0] for a in axes])/pitch
    result = ndi.affine_transform(score, np.eye(3)*(step/pitch), offset=offset,
                                  output_shape=tuple(size), order=1, mode="constant", cval=0)
    zs, ys, xs = junction_mask.axes(origin, step, size)
    for mask in section_masks(stakes, volume.shape[0]):
        for i, z in enumerate(zs):
            check()
            result[i][stake.inside(mask, z, ys[:, None], xs[None, :])] = 0
    return result
