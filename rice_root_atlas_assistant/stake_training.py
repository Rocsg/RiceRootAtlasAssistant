"""Application-owned stake model library, independent of centerline weights.

``load_active_templates()`` returns dictionaries with ``patch`` (49 × 49 float32,
grayscale, field of view spans three radii), ``radius_um`` (equal-area
radius) and ``material``. No active version returns []. A trained segmenter is
optional: ``predict = load_active_segmenter(); prob = predict(raw_square_xy)``
scores a square grayscale field spanning three radii, returning a same-shape
foreground probability map. It is not a full-volume detector.
"""
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from uuid import UUID, uuid4

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, map_coordinates
from scipy.optimize import minimize
from scipy.special import expit

from . import shared_model
from . import model_selection
from .project import _write_json
from .stake_examples import SIZE, extract
from .training_events import draw_three, logged_training, scalars, second_exp, specimen, validation_names


def _root(library):
    return (shared_model.library_folder() if library is None else Path(library))/"stake-models"


def _version(library, key):
    if not isinstance(key, str) or UUID(key).hex != key:
        raise ValueError("Invalid stake version.")
    return _root(library)/"versions"/key


def versions(library=None):
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in (_root(library)/"versions").glob("*/version.json")]
    return sorted(records, key=lambda record: record["created"], reverse=True)


def active_id(library=None):
    try:
        return json.loads((_root(library)/"active.json").read_text(encoding="utf-8"))["id"]
    except FileNotFoundError:
        return None


def active_geometry_id(library=None):
    try:
        record = json.loads((_root(library)/"active.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return record.get("geometry_id", record["id"])


def _templates(path):
    with np.load(path/"templates.npz", allow_pickle=False) as data:
        patches, radii, materials = (data[key] for key in ("patches", "radii", "materials"))
    if (patches.shape != (len(radii), SIZE, SIZE) or radii.shape != materials.shape
            or radii.ndim != 1 or not len(radii) or not np.isfinite(patches).all()
            or not np.isfinite(radii).all() or np.any(radii <= 0)):
        raise ValueError("Invalid stake template archive.")
    return [dict(patch=p, radius_um=float(r), material=str(m))
            for p, r, m in zip(patches, radii, materials)]


def _inference_version(library, geometry_only):
    official = model_selection.official_library()
    if library is None and official is not None:
        def active(folder):
            try:
                key = active_geometry_id(folder) if geometry_only else active_id(folder)
                return _version(folder, key)/"templates.npz" if key else None
            except (OSError, ValueError, KeyError) as exc:
                model_selection.log.warning("Cannot resolve stake version in %s: %s", folder, exc)
                return None

        path = model_selection.newest(active(shared_model.library_folder()), active(official),
                                      _check_version)
        return path.parent if path else None
    key = active_geometry_id(library) if geometry_only else active_id(library)
    return _version(library, key) if key is not None else None


def _check_version(path):
    _templates(path.parent)
    if (path.parent/"segmenter.npy").is_file():
        _predictor(path.parent)


def load_active_templates(library=None, *, geometry_only=False):
    path = _inference_version(library, geometry_only)
    return [] if path is None else _templates(path)


def _scale(image, valid=None):
    observed = image if valid is None else image[valid]
    lo, hi = np.percentile(observed, (1, 99))
    if hi <= lo:
        lo, hi = observed.min(), observed.max()
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image-lo)/(hi-lo), 0, 1).astype(np.float32)


def _resize(image, size):
    if image.shape == (size, size):
        return image
    axis = np.linspace(0, image.shape[0]-1, size)
    return map_coordinates(image, np.meshgrid(axis, axis, indexing="ij"), order=1)


def _features(patch):
    small = gaussian_filter(patch, 1.)
    large = gaussian_filter(patch, 4.)
    spread = np.sqrt(np.maximum(gaussian_filter(patch**2, 4.)-large**2, 0))
    edge = gaussian_gradient_magnitude(patch, 1.)
    return np.stack((np.ones_like(patch), patch, small, large, large**2, small-large,
                     spread, edge), axis=-1)


def _predictor(path):
    weights = np.load(path/"segmenter.npy", allow_pickle=False)
    if weights.shape != (8,) or not np.isfinite(weights).all():
        raise ValueError("Invalid stake segmenter weights.")

    def predict(patch):
        image = np.asarray(patch)
        if (image.ndim != 2 or image.shape[0] != image.shape[1] or image.shape[0] < 2
                or not np.isfinite(image).all()):
            raise ValueError("Expected a finite square grayscale patch spanning three stake radii.")
        values = _scale(_resize(image.astype(np.float32), SIZE))
        return _resize(expit(_features(values) @ weights).astype(np.float32), len(image))
    return predict


def load_active_segmenter(library=None, *, geometry_only=False):
    path = _inference_version(library, geometry_only)
    if path is not None:
        if (path/"segmenter.npy").is_file():
            return _predictor(path)
    return None


def load_active_segformer(library=None):
    path = _inference_version(library, False)
    if path is not None:
        folder = path/"segformer"
        if folder.is_dir():
            from .stake_segformer import predictor
            return predictor(folder, _scale)
    return None


def activate(library, key, *, cancelled=None):
    """Validate and atomically select a version, retaining previous versions."""
    path = _version(library, key)
    record = json.loads((path/"version.json").read_text(encoding="utf-8"))
    _templates(path)
    if record["learned"]:
        _predictor(path)
    if record.get("segformer"):
        from .stake_segformer import predictor
        predictor(path/"segformer", _scale)
    active = {"id": key}
    if record.get("segformer"):
        active["geometry_id"] = active_geometry_id(library)
    _check_cancelled(cancelled)
    _write_json(_root(library)/"active.json", active)


def deactivate(library=None):
    """Return to the no-active-model state without deleting any candidate."""
    (_root(library)/"active.json").unlink(missing_ok=True)


def split_by_plant(examples, *, second_keys=()):
    # Associated acquisitions and interpolated/augmented siblings cannot cross folds.
    plants = sorted({e.plant for e in examples if e.measured})
    if len(plants) < 2:
        raise ValueError("Need usable accepted stake ellipses on at least two distinct plants.")
    held = draw_three(p for p in plants if p[0] in second_keys)
    if not held:
        rng = np.random.default_rng(42)
        held = {plants[i] for i in rng.permutation(len(plants))[:max(1, len(plants)//5)]}
    eligible = set(plants)
    return ([e for e in examples if e.plant in eligible-held],
            [e for e in examples if e.plant in held and e.measured])


def augment(patch, mask):
    # Grayscale "saturation" is detector/intensity clipping, not RGB chroma.
    for k, gain, bias in ((0, 1., 0.), (1, 1.15, .06), (2, .88, -.04), (3, 1.35, -.08)):
        yield np.clip(np.rot90(patch, k)*gain+bias, 0, 1), np.rot90(mask, k)


def _fit(train, learned, check):
    groups = defaultdict(list)
    features, targets = [], []
    rng = np.random.default_rng(3)
    # Bounded uniform-per-example sampling for the optional pixel classifier.
    take = min(96, max(1, 50000//(4*len(train))))
    for e in train:
        check()
        valid = np.ones(e.mask.shape, dtype=bool) if e.valid is None else e.valid
        patch = _scale(e.patch, valid)
        bright = patch[e.mask & valid].mean() >= patch[~e.mask & valid].mean()
        for k, (p, m) in enumerate(augment(patch, e.mask)):
            groups[(e.material, bool(bright), k)].append((p, m, e.radius_um))
            if learned:
                available = np.flatnonzero(np.rot90(valid, k))
                indices = rng.choice(available, min(take, len(available)), replace=False)
                features.append(_features(p).reshape(-1, 8)[indices])
                targets.append(m.ravel()[indices])
    templates = []
    for (material, _, _), items in sorted(groups.items()):
        patches, masks, radii = zip(*items)
        templates.append((np.mean(patches, axis=0), np.mean(masks, axis=0) >= .5,
                          float(np.median(radii)), material))
    weights = None
    if learned:
        x, y = np.concatenate(features).astype(float), np.concatenate(targets).astype(float)

        def loss(w):
            check()
            logits = np.einsum("ij,j->i", x, w)
            err = expit(logits)-y
            return (np.mean(np.logaddexp(0, logits)-y*logits)+.0005*np.sum(w[1:]**2),
                    np.einsum("ij,i->j", x, err)/len(y)+.001*np.r_[0., w[1:]])

        result = minimize(loss, np.zeros(8), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ValueError(f"Stake segmenter fit failed: {result.message}")
        weights = result.x
    return templates, weights


def _unit(p):
    a = p-p.mean()
    return a/max(float(np.linalg.norm(a)), 1.e-8)


def _dice(a, b):
    return float(2*(a & b).sum()/(a.sum()+b.sum()))


def _evaluate(held, templates, weights, check):
    normalized = np.stack([_unit(p) for p, *_ in templates])
    by_plant = defaultdict(list)
    for e in held:
        check()
        valid = np.ones(e.mask.shape, dtype=bool) if e.valid is None else e.valid
        patch = _scale(e.patch, valid)
        best = np.argmax(np.einsum("ijk,jk->i", normalized, _unit(patch)))
        scores = [_dice(templates[best][1] & valid, e.mask & valid)]
        if weights is not None:
            scores.append(_dice((_features(patch) @ weights >= 0) & valid, e.mask & valid))
        by_plant[e.plant].append(scores)
    means = np.mean([np.mean(v, axis=0) for v in by_plant.values()], axis=0)
    return dict(measured_planes=len(held), template_dice=float(means[0]),
                segmenter_dice=float(means[1]) if weights is not None else None)


def balanced_measured(examples, limit):
    groups = defaultdict(list)
    for e in examples:
        if e.measured:
            groups[e.plant].append(e)
    return [items[i] for items in groups.values()
            for i in np.linspace(0, len(items)-1, min(len(items), limit)).round().astype(int)]


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise ValueError("Stake training cancelled; active model unchanged.")


@logged_training("stake")
def train_candidate(library, selected, *, learned=False, segformer=False, cancelled=None, progress=None):
    """Train and evaluate a new immutable candidate; never changes the active ID."""
    report = progress or (lambda _: None)

    def check():
        _check_cancelled(cancelled)

    if segformer:
        from . import stake_segformer
        stake_segformer.backend()
    examples = extract(library, selected, report, check)
    examples = [replace(e, plant=(e.plant[0], specimen(e.plant[1]))) for e in examples]
    known = shared_model.catalogue(library)
    second_keys = {key for key, entry in known.items() if second_exp(entry["folder"])}
    train, held = split_by_plant(examples, second_keys=second_keys)
    validation_names({f"{Path(known[key]['folder']).parent.name}/{plant}" for key, plant in
                      {e.plant for e in held}}, report)
    if segformer:
        train = balanced_measured(train, 2048)
        held = balanced_measured(held, 256)
    report(f"Fitting on {len(train)} planes; {len(held)} measured planes held out by plant.")
    templates, weights = _fit(train, learned, check)
    scores = _evaluate(held, templates, weights, check)
    if segformer:
        model, dice = stake_segformer.train(train, held, _scale, check, report)
        scores["segformer_dice"] = dice
        report(f"SegFormer2D held-out centered patch Dice (mean by plant): {dice:.1%}")
    scalars(stake_segformer.EPOCHS if segformer else 0,
            **{f"validation_{key}": score for key, score in scores.items()})
    check()
    key = uuid4().hex
    path = _version(library, key)
    record = dict(id=key, schema=1, created=datetime.now(timezone.utc).isoformat(),
                  learned=learned, segformer=segformer, scores=scores, train_plants=sorted({e.plant for e in train}),
                  validation_plants=sorted({e.plant for e in held}),
                  train_planes=len(train), materials=sorted({e.material for e in train}))
    path.mkdir(parents=True)
    try:
        patches, _, radii, materials = zip(*templates)
        np.savez_compressed(path/"templates.npz", patches=patches, radii=radii, materials=materials)
        if learned:
            np.save(path/"segmenter.npy", weights)
        if segformer:
            stake_segformer.save(model, path/"segformer")
        # Retain exact raw sampled patches, measured/interpolated masks and provenance
        # independently of material, without editing any plant or its original annotations.
        used = train+held
        np.savez_compressed(path/"examples.npz", patches=[e.patch for e in used],
                            masks=[e.mask for e in used])
        _write_json(path/"examples.json", [dict(plant=e.plant, project=e.project,
                    annotation=e.annotation, z=e.z, measured=e.measured, radius_um=e.radius_um,
                    material=e.material, fold="train" if i < len(train) else "validation")
                    for i, e in enumerate(used)])
        check()
        _write_json(path/"version.json", record, create=True)
    except BaseException:
        shutil.rmtree(path)
        raise
    return record


def train_and_activate(library, selected, *, cancelled, progress):
    record = train_candidate(library, selected, segformer=True,
                             cancelled=cancelled, progress=progress)
    _check_cancelled(cancelled)
    activate(library, record["id"], cancelled=cancelled)
    progress(f"Shared SegFormer2D stake model activated: {record['id'][:8]}.")
