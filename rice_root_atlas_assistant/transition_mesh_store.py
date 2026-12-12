"""Validated per-tiller surfaces and tissue maps; all coordinates are native ZYX.

One atomically replaced sidecar per tiller keeps geometry, prediction anchor and
its tissue assignment together, independently of manual points and global masks.
Only save_mesh writes. Incompatible records raise ValueError rather than being
silently treated as absent.
"""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from . import tiller_surface as model
from . import transition_mesh


_PREFIX = "transition-mesh-tiller-"
_BATCH = 4096


def saved_ids(editor):
    """Discover saved tillers, also when the project has no manual points."""
    project = getattr(editor, "project", None)
    if not project:
        return ()
    ids = []
    for path in Path(project).glob(f"{_PREFIX}*.npz"):
        suffix = path.stem[len(_PREFIX):]
        if suffix.isascii() and suffix.isdigit() and not suffix.startswith("0") and path.is_file():
            ids.append(int(suffix))
    return tuple(sorted(ids))


def _path(editor, tiller_id):
    if (isinstance(tiller_id, bool) or not isinstance(tiller_id, (int, np.integer))
            or tiller_id < 1):
        raise ValueError("Invalid tiller number.")
    project = getattr(editor, "project", None)
    return Path(project)/f"{_PREFIX}{tiller_id}.npz" if project else None


def _frame(editor):
    slot = editor.junction_slot
    if not slot or not 1 <= slot <= len(editor.tillers):
        raise ValueError("Confirm T0 before using a transition mesh.")
    shape = np.asarray(editor.volume.shape)
    t0 = _point(editor.tillers[slot-1], shape, "T0")
    voxel = float(editor.fit_fields[0].value())
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Confirm the voxel calibration before using a transition mesh.")
    return shape, t0, voxel


def _point(value, shape, name):
    p = np.asarray(value, float)
    if p.shape != (3,) or not np.isfinite(p).all() or ((p < 0) | (p > shape-1)).any():
        raise ValueError(f"Invalid native {name} location.")
    return p


def _geometry(vertices, faces, shape):
    v, f = np.asarray(vertices, float), np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all()
            or ((v < 0) | (v > shape-1)).any() or f.ndim != 2 or f.shape[1] != 3
            or not len(f) or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Invalid transition mesh geometry.")
    return v, f


def _load(editor, tiller_id, *, labels):
    path = _path(editor, tiller_id)
    if path is None or not path.is_file():
        return None
    shape, t0, voxel = _frame(editor)
    try:
        with np.load(path, allow_pickle=False) as rec:
            if rec["version"].item() != 1 or rec["tiller_id"].item() != tiller_id:
                raise ValueError("Invalid transition mesh record.")
            if (not np.array_equal(rec["shape"], shape) or not np.array_equal(rec["t0_zyx"], t0)
                    or rec["voxel_um"].item() != voxel):
                raise ValueError("Saved transition mesh does not match the scan shape, T0 or voxel size.")
            if not labels:
                return (*_geometry(rec["vertices"], rec["faces"], shape),
                        _point(rec["anchor"], shape, "prediction anchor"))
            a, origin, step = rec["labels"], _point(rec["origin_zyx"], shape, "origin"), rec["step"].item()
            if (a.ndim != 3 or not a.size or a.dtype != np.uint8 or a.max() > 2
                    or not np.isfinite(step) or step <= 0
                    or np.any(origin+(np.array(a.shape)-1)*step > shape-1+1e-8)):
                raise ValueError("Invalid transition label map.")
            a.flags.writeable = False
            origin.flags.writeable = False
            return a, origin, step
    except (BadZipFile, KeyError, EOFError) as exc:
        raise ValueError(f"Unreadable saved transition mesh for tiller {tiller_id}.") from exc


def load_mesh(editor, tiller_id):
    """Return (vertices, triangular faces, native prediction anchor), or None."""
    return _load(editor, tiller_id, labels=False)


def load_labels(editor, tiller_id):
    """Return (read-only uint8 labels, native ZYX centre of cell 0, scalar step), or None."""
    return _load(editor, tiller_id, labels=True)


def _support(anchor, t0, voxel):
    # Take the unshifted tangent plane directly from the prediction sampler so
    # its orientation (including the horizontal fallback) cannot drift.
    t0 = np.asarray(t0, dtype=float)
    half = model.HALF
    grid, _ = model.radial_grid(anchor, t0, voxel, half)
    plane = grid[half[0]]
    pitch = model.PITCH/voxel
    u = (plane[-1, 0]-plane[0, 0])/(2*half[1]*pitch)
    v = (plane[0, -1]-plane[0, 0])/(2*half[2]*pitch)
    normal = np.cross(u, v)
    depth = half[0]*pitch
    bounds = plane.min(axis=(0, 1))-depth, plane.max(axis=(0, 1))+depth

    def contains(points):
        # Invert radial_grid: intersect the sample's outward ray with the
        # original tangent plane, then bound both lateral and depth indices.
        origins = np.broadcast_to(t0, points.shape).copy()
        origins[:, 0] = np.minimum(origins[:, 0], points[:, 0])
        ray = points-origins
        denom = ray @ normal
        scale = np.divide((anchor-origins) @ normal, denom,
                          out=np.zeros(len(ray)), where=np.abs(denom) > 1e-10)
        base = origins+scale[:, None]*ray
        offset = base-anchor
        return ((scale > 0) & (np.abs(offset @ u) <= half[1]*pitch+1e-8)
                & (np.abs(offset @ v) <= half[2]*pitch+1e-8)
                & (np.linalg.norm(points-base, axis=1) <= depth+1e-8))
    return bounds, contains


def _assign(editor, vertices, faces, anchor, t0, voxel, check):
    (low, high), supported = _support(anchor, t0, voxel)
    axes = model.jd.crop_axes(t0, voxel, model.joint.OFFSETS)
    indices = [np.flatnonzero((a >= max(0, lo)) & (a <= min(n-1, hi)))
               for a, lo, hi, n in zip(axes, low, high, editor.volume.shape)]
    if not all(map(len, indices)):
        raise ValueError("No part of the predicted tiller patch is in the T0 cube.")
    # Use the same anti-aliasing, stake exclusions, noise/contrast threshold
    # and cube lattice as training/inference, not a crop-specific threshold.
    _, valid, tissue = model.sample_cube(editor.volume, t0, voxel, editor.stakes,
                                         editor.background_noise, check)
    region = tuple(slice(i[0], i[-1]+1) for i in indices)
    eligible = valid[region] & tissue[region]
    del _, valid, tissue
    local_axes = [a[s] for a, s in zip(axes, region)]
    labels = np.zeros(eligible.shape, np.uint8)
    for start in range(0, labels.size, _BATCH):
        check()
        flat = np.flatnonzero(eligible.flat[start:start+_BATCH])+start
        if not len(flat):
            continue
        points = np.column_stack([a[i] for a, i in zip(local_axes, np.unravel_index(flat, labels.shape))])
        keep = supported(points)
        if keep.any():
            labels.flat[flat[keep]] = transition_mesh.classify_points(vertices, faces, t0, points[keep])
    if not labels.any():
        raise ValueError("No supported tissue cells intersect this transition mesh.")
    return labels, np.array([a[0] for a in local_axes]), model.joint.PITCH_UM/voxel


def save_mesh(editor, tiller_id, vertices, faces, anchor, *, check=lambda: None):
    """Validate/reassign just this tiller. Optional check() may raise to cancel."""
    path = _path(editor, tiller_id)
    if path is None or not path.parent.is_dir():
        raise ValueError("Open a saved project before validating a transition mesh.")
    check()
    shape, t0, voxel = _frame(editor)
    vertices, faces = _geometry(vertices, faces, shape)
    anchor = _point(anchor, shape, "prediction anchor")
    labels, origin, step = _assign(editor, vertices, faces, anchor, t0, voxel, check)
    counts = np.bincount(labels.ravel(), minlength=3)
    check()
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            np.savez_compressed(out, version=1, tiller_id=tiller_id, shape=shape, t0_zyx=t0,
                                voxel_um=voxel, vertices=vertices, faces=faces, anchor=anchor,
                                labels=labels, origin_zyx=origin, step=step)
            out.flush()
            os.fsync(out.fileno())
        check()
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return f"Tiller {tiller_id} validated · {counts[1]} junction and {counts[2]} leaf tissue cells."
