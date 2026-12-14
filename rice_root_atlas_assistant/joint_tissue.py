"""Exclusive T0 tissue pilot: balanced multinomial loss on reviewed voxels only."""
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import junction_detectors as jd, junction_mask, stake
from .grain_mask import mesh_mask
from .project import _write_json
from .ray_pick import section_masks
from .training_events import validation_names


KIND = "joint_tissue"
CLASSES = ("background", "root", "junction", "grain")
ROOT_NEGATIVE_MARGIN_UM = 200


def exclusive(valid, masks):
    labels = np.full(valid.shape, -1, dtype=np.int8)
    unique = valid & (np.sum(masks, axis=0, dtype=np.uint8) == 1)
    for k, mask in enumerate(masks):
        labels[unique & mask] = k
    return labels


def reviewed_masks(state, record, axes, step, pitch, shape, t0, voxel):
    root = np.zeros(shape, bool)
    origin = np.array([a[0] for a in axes])
    for r in state["racines"]:
        if (r.get("review") or {}).get("path"):
            cells = jd.axis_cells((np.asarray(r["path"])-origin)/step, shape, pitch_um=pitch)
            root[tuple(cells)] = True
    if record is not None:
        tissue, reviewed = jd.tissue_labels(record, axes, step)
    else:
        tissue = reviewed = np.zeros(shape, bool)
    grain = np.zeros(shape, bool)
    g = state.get("grain_surface")
    if (g and g["status"] == "confirmed" and g["t0_zyx"] == t0 and g["voxel_um"] == voxel):
        grain = mesh_mask((np.asarray(g["vertices_zyx"])-origin)/step,
                          np.asarray(g["faces"]), shape)
    else:
        reviewed = None
    return root, tissue, grain, reviewed


def reviewed_grid(editor, record):
    from . import joint_segformer3d as net

    state = editor.loaded_state
    if not (record or state.get("grain_surface") or any((root.get("review") or {}).get("path")
                                                       for root in state["racines"])):
        return None
    t0 = list(editor.tillers[editor.junction_slot-1])
    voxel = editor.fit_fields[0].value()
    step = net.PITCH_UM/voxel
    axes = tuple(axis[(axis >= 0) & (axis < limit)] for axis, limit in
                 zip(jd.crop_axes(t0, voxel, net.OFFSETS), editor.volume.shape))
    shape = tuple(map(len, axes))
    if not all(shape):
        return None
    root, tissue, grain, _ = reviewed_masks(state, record, axes, step, net.PITCH_UM, shape, t0, voxel)
    labels = exclusive(np.ones(shape, bool), (np.zeros(shape, bool), root, tissue, grain))
    labels[labels < 0] = 0
    return labels, np.array([axis[0] for axis in axes]), step


def joint_labels(state, record, axes, step, pitch, valid, background, *, stamps=(), unified=False):
    origin = np.array([axis[0] for axis in axes])
    t0 = record["t0_zyx"] if record is not None else state["talles"][state["junction_slot"]-1]
    voxel = record["voxel_um"] if record is not None else state["spline_settings_um"][0]
    root, tissue, grain, reviewed = reviewed_masks(state, record, axes, step, pitch, valid.shape, t0, voxel)
    if reviewed is not None:
        background = background | reviewed
    if stamps or unified:
        from . import shoot_brush
        from .brush_segmentation import apply_joint_brush
        labels = exclusive(valid, (np.zeros_like(valid), root, tissue, grain))
        if unified:
            apply_joint_brush(labels, state.get(shoot_brush.JOINT_FIELD, []), origin, step, valid,
                              shoot=state.get(shoot_brush.FIELD, []), edits=state.get(shoot_brush.SEGMENTATION, []),
                              examples=True)
        else:
            apply_joint_brush(labels, stamps, origin, step, valid)
        return labels
    r = int(np.ceil(ROOT_NEGATIVE_MARGIN_UM/pitch))
    dz, dy, dx = np.ogrid[-r:r+1, -r:r+1, -r:r+1]
    guard = (dz*dz+dy*dy+dx*dx)*pitch**2 < ROOT_NEGATIVE_MARGIN_UM**2
    near_root = ndi.binary_dilation(root, structure=guard)
    background = background & ~(near_root | tissue | grain)
    return exclusive(valid, (background, root, tissue, grain))


def features(image, check):
    x = jd.features(image, "junction_tissue", check)
    # Nonlinear intensity and position terms; invariant to XY mirroring.
    return np.concatenate((x, x[..., 1:]**2, x[..., 1:2]*x[..., 8:]), axis=-1)


def fit(rows, check, *, binary=False):
    x = np.concatenate([a for group in rows for a in group]).astype(np.float64)
    y = np.concatenate([np.full(len(a), k, dtype=int) for group in rows for k, a in enumerate(group)])
    if binary:
        y = (y == 1).astype(int)
    classes = 2 if binary else len(CLASSES)
    counts = np.bincount(y, minlength=classes)
    if not counts.all():
        raise ValueError(f"Training fold lacks labels for: {', '.join(np.asarray(CLASSES)[np.flatnonzero(counts == 0)])}.")
    weights = 1/(classes*counts[y])

    def objective(flat):
        check()
        beta = flat.reshape(-1, classes)
        s = x @ beta
        logp = s-logsumexp(s, axis=1, keepdims=True)
        cost = -weights @ logp[np.arange(len(y)), y] + .0005*np.sum(beta[1:]**2)
        delta = np.exp(logp)
        delta[np.arange(len(y)), y] -= 1
        grad = x.T @ (weights[:, None]*delta)
        grad[1:] += .001*beta[1:]
        return cost, grad.ravel()

    result = minimize(objective, np.zeros(x.shape[1]*classes), jac=True, method="L-BFGS-B",
                      options={"maxiter": 400})
    if not result.success:
        raise ValueError(f"Joint tissue fit failed: {result.message}")
    return result.x.reshape(-1, classes).astype(np.float32)


def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Joint tissue training cancelled; checkpoint unchanged.")

    rng = np.random.default_rng(42)
    rows, evaluation = {}, {}
    for group, image, y, known in jd.specimens(library, selected, KIND, progress, check):
        x = features(image, check).reshape(y.size, -1)
        ids = [np.flatnonzero(known.ravel() & (y.ravel() == k)) for k in range(len(CLASSES))]
        progress(f"{group[1]} · labelled voxels {dict(zip(CLASSES, map(len, ids)))}")
        rows.setdefault(group, []).append([x[rng.choice(a, min(len(a), 4000), replace=False)] for a in ids])
        evaluation.setdefault(group, []).append((x[ids[1]], x[ids[2]]))
    if len(rows) < 2:
        raise ValueError("Select at least two plants with both reviewed axes and a compatible manual junction mask.")
    reports = []
    for held in sorted(rows):
        check()
        validation_names([held[1]], progress)
        train = [scan for group in rows if group != held for scan in rows[group]]
        joint, binary = fit(train, check), fit(train, check, binary=True)
        roots, tissues = map(np.concatenate, zip(*evaluation[held]))
        metrics = {}
        for name, beta in (("joint", joint), ("matched binary", binary)):
            recall, leakage = [float(((a @ beta).argmax(axis=1) == 1).mean()) for a in (roots, tissues)]
            metrics[name] = dict(root_recall=recall, junction_as_root=leakage)
            progress(f"Held out {held[1]} · {name}: checked axis recall {recall:.1%}; junction called root {leakage:.1%}.")
        reports.append(dict(held_out=held, metrics=metrics))
    beta = fit([scan for scans in rows.values() for scan in scans], check)
    path = jd.checkpoint(KIND, library)
    path.parent.mkdir(parents=True, exist_ok=True)
    check()
    _write_json(path, dict(version=1, classes=list(CLASSES), pitch_um=jd.PITCH_UM,
                           weights=beta.tolist(), validation=reports))
    progress("Activated joint tissue pilot fitted on all contributing plants; binary models unchanged.")


def load_weights(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or (model.get("version"), model.get("classes"), model.get("pitch_um")) != (1, list(CLASSES), jd.PITCH_UM):
        raise ValueError("Incompatible joint tissue checkpoint. Retrain the joint tissue model.")
    weights = np.asarray(model["weights"], dtype=np.float32)
    if weights.ndim != 2 or weights.shape[1] != len(CLASSES) or not np.isfinite(weights).all():
        raise ValueError("Invalid joint tissue weights. Retrain the joint tissue model.")
    return weights


def predict(volume, t0, voxel_um, stakes, noise, origin, step, size, *, check, progress):
    weights = load_weights(jd.checkpoint(KIND))
    progress("Classifying root, junction, grain and background around T0…")
    axes = jd.crop_axes(t0, voxel_um)
    pitch = jd.PITCH_UM/voxel_um
    image, valid = jd.image_crop(volume, axes, pitch, stakes, noise, check)
    x = features(image, check)
    if weights.shape[0] != x.shape[-1]:
        raise ValueError("Invalid joint tissue weights. Retrain the joint tissue model.")
    labels = (x @ weights).argmax(axis=-1).astype(np.int8)
    labels[~valid] = -1
    offset = (np.asarray(origin)-[a[0] for a in axes])/pitch
    result = ndi.affine_transform(labels, np.eye(3)*(step/pitch), offset=offset,
                                  output_shape=tuple(size), order=0, cval=-1)
    zs, ys, xs = junction_mask.axes(origin, step, size)
    for mask in section_masks(stakes, volume.shape[0]):
        for i, z in enumerate(zs):
            check()
            result[i][stake.inside(mask, z, ys[:, None], xs[None, :])] = -1
    return result
