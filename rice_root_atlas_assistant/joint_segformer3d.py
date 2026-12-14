"""One 40 mm T0 block: pooled global SegFormer and native CT refinement."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi

from . import junction_detectors as jd, junction_mask, neural_tracker as net, stake
from .joint_tissue import CLASSES as LEGACY_CLASSES
from .ray_pick import section_masks
from .shared_model import library_folder
from .model_selection import inference_file
from .training_events import logged_training, scalars, validation_names

KIND = "joint_segformer3d"
CLASSES = LEGACY_CLASSES + ("tiller",)
SIZE = 372
PITCH_UM = 40_000 / SIZE
OFFSETS = (np.arange(SIZE)-(SIZE-1)/2)*PITCH_UM
ARCH = f"joint-brats-4stage-t0-whole{SIZE}-v2"
EPOCHS, WARMUP, VIEWS_PER_SCAN = 40, 3, 4
POOL = 2
SUPERVISED_PER_CLASS = 32_000


def checkpoint(library=None):
    name = f"junction-detectors/joint-segformer3d-whole{SIZE}-v2.pt"
    return library/name if library is not None else inference_file(library_folder(), name, _load_model)


def global_features(t, image, weights, projections):
    """Whole T0 cube → pooled multiscale features and T0-relative ZYX channels."""
    if tuple(image.shape) != (1, SIZE, SIZE, SIZE):
        raise ValueError(f"Expected one whole {SIZE}³ T0 cube.")
    f = t.nn.functional
    x = f.avg_pool3d(image[:, None], POOL)[:, 0]
    features = []
    for i, project in enumerate(projections, 1):
        x = net._stage(weights, x, stage=i)
        y = project(x)
        features.append(f.interpolate(y, size=features[0].shape[-3:], mode="trilinear",
                                      align_corners=True) if features else y)
    coords = [(t.arange(n, device=x.device)*4*POOL+(POOL-1)/2-(SIZE-1)/2)/(SIZE/2)
              for n in features[0].shape[-3:]]
    features.append(t.stack(t.meshgrid(*coords, indexing="ij"))[None])
    return t.cat(features, dim=1)


def model_for(t, weights, n_classes=len(CLASSES)):
    nn = t.nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = tuple(weights)
            self.encoder = nn.ParameterList(nn.Parameter(v.clone(), requires_grad=False) for v in weights.values())
            self.projections = nn.ModuleList(nn.Conv3d(c, 12, 1) for c in (32, 64, 160, 256))
            self.decode = nn.Sequential(nn.Conv3d(51, 24, 3, padding=1), nn.GroupNorm(4, 24),
                                        nn.GELU(), nn.Conv3d(24, n_classes, 1))
            # A local CT filter per class, without a wide native-resolution feature volume.
            self.refine = nn.Conv3d(1, n_classes, 3, padding=1)

        def unfreeze_tail(self):
            for name, p in zip(self.names, self.encoder):
                if name.startswith(("embed_4.", "tf_block4.", "norm4.")) and not name.endswith(
                        ("running_mean", "running_var")):
                    p.requires_grad_(True)

        def forward(self, image):
            w = dict(zip(self.names, self.encoder))
            native = image[:, None]
            coarse = self.decode(global_features(t, image, w, self.projections))
            coarse = nn.functional.interpolate(coarse, size=image.shape[1:], mode="trilinear", align_corners=False)
            return (coarse + self.refine(native))[0]

    return Model()


def orientation(angle, mirror):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[1., 0, 0], [0, c, -s], [0, s, c]]) @ np.diag([1, 1, -1 if mirror else 1])


def draw_angle(rng):
    # Reserve both +/-90 so reflecting a training view cannot recover the held azimuth.
    while True:
        angle = rng.uniform(-180, 180)
        if abs(abs(angle)-90) > jd.VALIDATION_AZIMUTH_MARGIN_DEG:
            return angle


def bounded_delta(rng, limit):
    while True:
        delta = rng.normal(0., limit/3)
        if abs(delta) <= limit:
            return delta


def augmentation(rng):
    mat = orientation(draw_angle(rng), rng.random() < .5)
    if rng.random() < .25:
        angle = np.deg2rad(bounded_delta(rng, 4.))
        c, s = np.cos(angle), np.sin(angle)
        # ZYX: rotating Z/Y tilts about X; rotating Z/X tilts about Y.
        pair = [0, int(rng.integers(1, 3))]
        tilt = np.eye(3)
        tilt[np.ix_(pair, pair)] = [[c, -s], [s, c]]
        mat = tilt @ mat
    gain = 1 + bounded_delta(rng, .30)
    zoom = 1 + bounded_delta(rng, .10) if rng.random() < .5 else 1.
    shift = np.zeros(3)
    if rng.random() < .5:
        # Native model voxels; keep T0 within 0.5 mm of the cube centre.
        while True:
            shift = rng.normal(0., 1., size=3)
            if np.linalg.norm(shift)*PITCH_UM <= 500:
                break
    return mat.T/zoom, shift, gain


def sample(scan, rng, *, validation=False):
    image, labels, _ = scan
    if validation:
        # Exact reserved +90° about Z, without interpolating or losing boundary labels.
        return tuple(np.rot90(a, axes=(1, 2)).copy() for a in (image, labels))
    inverse, shift, gain = augmentation(rng)
    mid = (np.array(labels.shape)-1)/2
    args = dict(matrix=inverse, offset=mid-inverse @ (mid+shift), prefilter=False)
    x = ndi.affine_transform(image, order=1, **args)
    y = ndi.affine_transform(labels, order=0, cval=-1, **args)
    x *= gain
    return x, y


def supervised_indices(y, rng):
    """Sample reviewed sites AFTER rotating; never build a dense GPU target or softmax."""
    groups = []
    for k in range(len(CLASSES)):
        ids = np.flatnonzero(y.ravel() == k)
        if len(ids) > SUPERVISED_PER_CLASS:
            ids = rng.choice(ids, SUPERVISED_PER_CLASS, replace=False)
        groups.append(ids)
    return np.concatenate(groups)


def loss(t, scores, labels, indices):
    ids = t.as_tensor(indices, device=scores.device)
    target = t.as_tensor(labels.ravel()[indices], device=scores.device).long()
    counts = t.bincount(target, minlength=scores.shape[0])
    logits = scores.flatten(1).index_select(1, ids).T
    return t.nn.functional.cross_entropy(logits, target, weight=1/counts.clamp(min=1).float())


def matrix(y, pred):
    keep = y >= 0
    count = len(CLASSES)
    return np.bincount((count*y[keep]+pred[keep]).astype(int), minlength=count**2).reshape(count, count)


def epoch_scans(scans, rng):
    for _ in range(VIEWS_PER_SCAN):
        for i in rng.permutation(len(scans)):
            yield scans[i]


def validation_metrics(cm):
    def ratio(a, b):
        return a/b if b else float("nan")

    metrics = {}
    for i, name in enumerate(CLASSES[:len(cm)]):
        tp, actual, predicted = cm[i, i], cm[i].sum(), cm[:, i].sum()
        metrics[f"{name}_recall"] = ratio(tp, actual)
        metrics[f"{name}_precision"] = ratio(tp, predicted)
        metrics[f"{name}_dice"] = ratio(2*tp, actual+predicted)
    metrics["junction_as_root"] = ratio(cm[2, 1], cm[2].sum())
    return metrics


def metric_text(metrics):
    def pct(key):
        value = metrics[key]
        return f"{value:.1%}" if np.isfinite(value) else "n/a"
    parts = []
    for name in CLASSES:
        if f"{name}_dice" not in metrics:
            continue
        values = "/".join(pct(f"{name}_{stat}") for stat in ("dice", "precision", "recall"))
        parts.append(f"{name} {values}")
    return "Dice/precision/recall: " + " · ".join(parts) + f" · junction→root {pct('junction_as_root')}"


def dense(t, model, image, device, check):
    check()
    with t.inference_mode():
        x = t.tensor(image, device=device)
        pred = model(x[None]).argmax(0).to(t.int8).cpu().numpy()
    check()
    return pred


def activate(t, record, staged, path, check):
    # Staging on the destination filesystem keeps the previous checkpoint intact on failure.
    check()
    t.save(record, staged)
    check()
    staged.replace(path)


def fit(t, weights, scans, device, check, report, fold):
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(42)
        model = model_for(t, weights).to(device)
    opt = t.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad], lr=.001),
                         dict(params=model.encoder.parameters(), lr=.0001)])
    best, best_score = None, -np.inf
    rng = np.random.default_rng(42)
    if not np.all(np.sum([scan[2] for scan in scans], axis=0) > 0):
        raise ValueError(f"{fold}: training plants lack one or more of background / root / junction / grain / tillers and leaves.")
    for epoch in range(1, EPOCHS+1):
        check()
        if epoch == WARMUP+1:
            model.unfreeze_tail()
            report(f"{fold}: unfreezing pretrained stage 4 (lr 0.0001); stages 1–3 stay frozen.")
        model.train()
        total, count = 0., 0
        for scan in epoch_scans(scans, rng):
            check()
            x, y = sample(scan, rng)
            ids = supervised_indices(y, rng)
            if not len(ids):
                continue
            opt.zero_grad(set_to_none=True)
            value = loss(t, model(t.from_numpy(x)[None].to(device)), y, ids)
            if not t.isfinite(value):
                raise ValueError("Non-finite joint segmentation loss; active model unchanged.")
            value.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10., error_if_nonfinite=True)
            opt.step()
            count += 1
            total += value.item()
        if not count:
            raise ValueError("No supervised cubes in this epoch.")
        message = f"{fold} · Epoch {epoch}/{EPOCHS} · {count} augmented cubes · loss {total/count:.4f}"
        if epoch % 4 == 0 or epoch == EPOCHS:
            model.eval()
            cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
            for scan in scans:
                check()
                x, y = sample(scan, rng, validation=True)
                cm += matrix(y, dense(t, model, x, device, check))
            metrics = validation_metrics(cm)
            quality = np.nanmean([metrics[f"{k}_dice"] for k in CLASSES[1:]])
            message += f" · training plants at reserved +90°: {metric_text(metrics)}"
            scalars(epoch, **{f"{fold}/{k}": v for k, v in metrics.items()})
            if quality > best_score:
                best_score = quality
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        report(message)
    model.load_state_dict(best)
    return model.eval(), best


@logged_training(KIND)
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Joint SegFormer3D cancelled; active checkpoint unchanged.")

    t = net._torch()
    device, description = net._backend()
    path = checkpoint(library)
    path.parent.mkdir(parents=True, exist_ok=True)
    progress(f"Joint SegFormer3D · {description} · {VIEWS_PER_SCAN} augmented {SIZE}³ cubes per scan/epoch · "
             f"{EPOCHS} epochs per fit.")
    prefix = "segformer_encoder."
    raw = t.load(net._verified_source(), map_location="cpu", weights_only=True)
    weights = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix) and v.is_floating_point()}
    with TemporaryDirectory(dir=path.parent) as tmp:
        scans = []
        for i, (g, image, labels, _) in enumerate(jd.specimens(
                library, selected, "joint_tissue", progress, check, pitch_um=PITCH_UM, offsets=OFFSETS,
                include_brush=True)):
            counts = [np.count_nonzero(labels == k) for k in range(len(CLASSES))]
            files = [Path(tmp)/f"{i}-{j}.npy" for j in range(2)]
            for file, a in zip(files, (image, labels)):
                np.save(file, a)
            scans.append((g, (*[np.load(f, mmap_mode="r") for f in files], counts)))
            progress(f"Loaded {g[1]}: {dict(zip(CLASSES, counts))}")
        groups = sorted({g for g, _ in scans})
        if not groups:
            raise ValueError("Select a population with joint brush annotations or reviewed axes and a manual junction.")
        reports = []
        held = jd.validation_split(groups)
        if held is None:
            progress(f"{len(groups)} plant(s): single fit, no held-out plant before {jd.HOLDOUT_MIN}; "
                     "validation uses only the reserved +90° view of each training plant.")
        else:
            validation_names([held[1]], progress)
            progress(f"Independent validation fit: train on {', '.join(g[1] for g in groups if g != held)}; "
                     f"test only on {held[1]}. This model is not activated.")
            model, _state = fit(t, weights, [s for g, s in scans if g != held], device, check, progress,
                                f"holdout {held[1]}")
            cm = sum(matrix(scan[1], dense(t, model, scan[0], device, check)) for g, scan in scans if g == held)
            metrics = validation_metrics(cm)
            reports.append(dict(plant=held, confusion=cm.tolist()))
            progress(f"Unseen plant {held[1]} (whole native-orientation cube): {metric_text(metrics)}.")
            scalars(EPOCHS, **{f"unseen {held[1]}/{k}": v for k, v in metrics.items()})
            del model, _state
        progress(f"Wizard model: train from pretrained weights on {', '.join(g[1] for g in groups)} "
                 "together every epoch.")
        _, state = fit(t, weights, [s for g, s in scans], device, check, progress, "final")
        activate(t, dict(architecture=ARCH, classes=CLASSES, encoder_sha256=net.SHA256, names=list(weights),
                         state=state, validation=reports), Path(tmp)/"candidate.pt", path, check)
    progress("Activated joint SegFormer3D; pilot and binary checkpoints unchanged.")


def _load_model(path):
    t = net._torch()
    record = t.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(record, dict) or record.get("classes") not in (CLASSES, LEGACY_CLASSES)
            or (record.get("architecture"), record.get("encoder_sha256")) != (ARCH, net.SHA256)):
        raise ValueError("Incompatible joint SegFormer3D; retrain it.")
    model = model_for(t, {k: record["state"][f"encoder.{i}"] for i, k in enumerate(record["names"])},
                      len(record["classes"]))
    model.load_state_dict(record["state"])
    return model


def predict_cube(volume, t0, voxel_um, stakes, noise, *, check, progress):
    t = net._torch()
    device, name = net._backend()
    model = _load_model(checkpoint()).to(device).eval()
    progress(f"Joint SegFormer3D · classifying the T0 cube · {name}")
    axes = jd.crop_axes(t0, voxel_um, OFFSETS)
    pitch = PITCH_UM/voxel_um
    image, valid = jd.image_crop(volume, axes, pitch, stakes, noise, check)
    labels = dense(t, model, image, device, check)
    labels[~valid] = -1
    return labels, np.asarray([a[0] for a in axes]), pitch


def predict(volume, t0, voxel_um, stakes, noise, origin, step, size, *, check, progress, with_cube=False):
    cube = predict_cube(volume,t0,voxel_um,stakes,noise,check=check,progress=progress)
    labels, start, pitch = cube
    offset = (np.asarray(origin)-start)/pitch
    out = ndi.affine_transform(labels, np.eye(3)*(step/pitch), offset=offset,
                               output_shape=tuple(size), order=0, cval=-1)
    zs, ys, xs = junction_mask.axes(origin, step, size)
    for mask in section_masks(stakes, volume.shape[0]):
        for i, z in enumerate(zs):
            check()
            out[i][stake.inside(mask, z, ys[:, None], xs[None, :])] = -1
    return (out,cube) if with_cube else out
