"""Persist a prediction separately from its human supervision."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import brush_segmentation as model, shoot_brush

FIELD = "junction_tiller_map"
JOINT = "joint_region_map"


def version(field):
    path = (model if field == FIELD else model.joint).checkpoint()
    return path.stat().st_mtime_ns if path.is_file() else None


def save(editor, grid, stamps, *, revision=None, joint=False):
    base,origin,step = grid
    field = JOINT if joint else FIELD
    payload = dict(origin=origin,step=step)
    updates = {}
    if joint:
        payload["labels"] = base
    else:
        labels = model.raster(stamps,base.shape,origin,step)
        payload.update(base=base,labels=np.where((base!=0)&(labels!=0),labels,base))
        updates[shoot_brush.FIELD] = stamps
    with NamedTemporaryFile(dir=editor.project,prefix="shoot-brush-",suffix=".npz",delete=False) as out:
        path = Path(out.name)
    try:
        np.savez_compressed(path,**payload)
        record = dict(file=path.name,t0=list(map(float,editor.tillers[editor.junction_slot-1])),
                      voxel=float(editor.fit_fields[0].value()),shape=list(editor.volume.shape))
        record["model_revision"] = revision
        editor.save_wizard_state(**{field:record,**updates})
    except (ValueError,OSError):
        path.unlink(missing_ok=True)
        raise


def load(editor, *, corrected=False, field=FIELD, legacy_shoot=None):
    record = editor.loaded_state.get(field)
    if record is None:
        return None
    if (record["shape"]!=list(editor.volume.shape) or record["voxel"]!=editor.fit_fields[0].value()
            or not np.array_equal(record["t0"],editor.tillers[editor.junction_slot-1])):
        raise ValueError("Saved map uses a different T0, calibration or acquisition. Generate a new map.")
    name = record["file"]
    if Path(name).name != name or not name.startswith("shoot-brush-") or not name.endswith(".npz"):
        raise ValueError("Invalid tissue map filename.")
    with np.load(Path(editor.project)/name,allow_pickle=False) as f:
        labels = f["labels" if corrected or field==JOINT else "base"]
        origin, step = f["origin"], float(f["step"])
    if corrected and field == JOINT:
        if legacy_shoot is not None and not (labels == 4).any():
            combined, _, _ = fuse((labels, origin, step), legacy_shoot)
            labels[combined == 2] = 4
        state = editor.loaded_state
        stamps = state.get(shoot_brush.JOINT_FIELD, [])
        shoot = state.get(shoot_brush.FIELD, [])
        edits = state.get(shoot_brush.SEGMENTATION, [])
        if stamps or shoot or edits:
            model.apply_joint_brush(labels, stamps, origin, step, labels >= 0, shoot=shoot, edits=edits)
    return labels, origin, step


def fuse(joint, shoot):
    if joint is None:
        return None
    regions,origin,step = joint
    # Render codes: 1/2 junction/tiller, 3 grain, 4 background, 5 root (native Atlas).
    labels = np.where(regions==2,1,np.where(regions==3,3,4)).astype(np.uint8)
    labels[regions==1] = 5
    labels[regions==4] = 2
    labels[regions<0] = 0
    if shoot is not None:
        sub,other,pitch = shoot
        if sub.shape!=labels.shape or not np.allclose(origin,other) or not np.isclose(step,pitch):
            raise ValueError("Joint and Shoot prediction grids are not aligned.")
        labels[(regions==2)&(sub==2)] = 2
    return labels,origin,step


def root_edge_weight(labels):
    """Display-only fade over four joint-grid steps on the non-root side."""
    from scipy import ndimage as ndi

    roots = labels == 5
    if not roots.any():
        return None
    # Only small distances matter; avoid a full float64 distance volume.
    weight = np.full(labels.shape,255,np.uint8)
    reached = roots
    for level in (0,40,128,215):
        grown = ndi.binary_dilation(reached)
        weight[grown & ~reached] = level
        reached = grown
    weight[roots] = 0
    return weight


def transition_weight(labels):
    """Local diffusion on connected junction/tiller voxels; no votes through air or roots."""
    from scipy import ndimage as ndi

    tissue = (labels==1)|(labels==2)
    if not (labels==1).any() or not (labels==2).any():
        return None
    bounds = ndi.find_objects(tissue,max_label=1)[0]
    keep = tissue[bounds]
    kernel = ndi.generate_binary_structure(3,1).astype(np.float32)
    degree = ndi.convolve(keep.astype(np.float32),kernel,mode="constant").clip(1)
    u = (labels[bounds]==2).astype(np.float32)
    for _ in range(12):
        u = np.where(keep,ndi.convolve(u,kernel,mode="constant")/degree,0)
    # Extend by one texel for linear sampling at the outer surface only.
    halo = ndi.convolve(u,kernel,mode="constant")/degree
    return np.rint(255*np.where(keep,u,halo)).astype(np.uint8),np.array([s.start for s in bounds])


def plane(grid, axis, level, start, shape):
    base,origin,step = grid
    k = int(np.floor((level-origin[axis])/step+.5))
    if not 0 <= k < base.shape[axis]:
        return np.zeros(shape,np.uint8)
    dims = [i for i in range(3) if i!=axis]
    indices = [np.floor((start[d]+np.arange(n)-origin[d])/step+.5).astype(int) for d,n in zip(dims,shape)]
    y,x = indices
    h,w = [base.shape[d] for d in dims]
    return (np.take(base,k,axis=axis)[np.ix_(y.clip(0,h-1),x.clip(0,w-1))] *
            ((y>=0)&(y<h))[:,None] * ((x>=0)&(x<w)))
