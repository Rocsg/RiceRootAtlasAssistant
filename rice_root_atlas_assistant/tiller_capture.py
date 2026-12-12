"""Export an aligned radial query, sparse supervision and leaf probabilities."""
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from scipy.spatial import cKDTree
import tifffile


def sparse_target(coords, tissue, valid, points, max_distance):
    target = np.full(tissue.shape, np.nan, np.float32)
    if not len(points) or not valid.any():
        return target
    sites = np.argwhere(valid)
    dist, nearest = cKDTree(coords[valid]).query(points)
    rays = {}
    for d, (z,u,v) in zip(dist, sites[nearest]):
        if d <= max_distance:
            rays.setdefault((u,v), set()).add(z)
    for (u,v), crossings in rays.items():
        if len(crossings) == 1:
            z, = crossings
            column = target[:,u,v]
            bins = np.arange(len(column))
            column[tissue[:,u,v]] = (bins[tissue[:,u,v]] > z)
            column[z] = .5
    return target


def export_patch(image, coords, scores, *, points, voxel, pitch, source, tiller, anchor,
                 t0, checkpoint, root=None):
    tissue = image[1] > 0
    target = sparse_target(coords, tissue, image[2] > 0, points, .75*pitch/voxel)
    root = Path.home()/"Data"/"Tests"/"Trash" if root is None else Path(root)
    root.mkdir(exist_ok=True, parents=True)
    folder = Path(mkdtemp(prefix=f"transition-talle-{tiller}-", dir=root))
    for name, a in (("01_CT",image[0]), ("02_cible",target),
                    ("03_prediction",np.where(tissue,scores,np.nan)), ("04_tissu",tissue)):
        tifffile.imwrite(folder/f"{name}.tif", np.asarray(a,np.float32), imagej=True,
                         photometric="minisblack", metadata={"axes":"ZYX"})
    info = dict(source=str(source), tiller=int(tiller), checkpoint=str(checkpoint),
                anchor_zyx=np.asarray(anchor).tolist(), t0_zyx=np.asarray(t0).tolist(),
                native_voxel_um=float(voxel), nominal_radial_pitch_um=float(pitch),
                axes="outward depth from T0, transverse u, transverse v (not native ZYX)",
                target="Active tiller's manual clicks projected to nearest valid radial sample within "
                       "0.75 nominal steps. Conflicting rays ignored. 0=junction, 0.5=click, "
                       "1=leaf, NaN=unknown. The preview anchor is not an annotation.",
                annotated_rays=int(np.count_nonzero(target==.5)),
                prediction="Network leaf score before surface smoothing; NaN outside tissue.")
    (folder/"info.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    return folder
