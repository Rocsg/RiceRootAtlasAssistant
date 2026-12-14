"""Sparse native ZYX brush supervision. Later stamps override earlier ones."""
import numpy as np

FIELD = "junction_tiller_brush"
JOINT_FIELD = "joint_region_brush"
SEGMENTATION = "segmentation_brush"


def merge_labels(joint, shoot, edits):
    """Merge independently erased legacy layers, then apply edits (-1 untouched)."""
    labels = joint.copy()
    labels[(joint == 0) & (shoot == 1)] = 2
    labels[((joint == 0) | (joint == 2)) & (shoot == 2)] = 5
    changed = edits >= 0
    labels[changed] = edits[changed]
    return labels


def validate(stamps, shape, *, joint=False, segmentation=False):
    if not isinstance(stamps, list):
        raise ValueError("Invalid tissue brush annotations.")
    for s in stamps:
        if not isinstance(s, dict) or set(s) != {"center", "axis", "radius", "label"}:
            raise ValueError("Invalid tissue brush stamp.")
        if (type(s["axis"]) is not int or s["axis"] not in (-1,0,1,2)
                or type(s["radius"]) is not int or not 1 <= s["radius"] <= 256
                or type(s["label"]) is not int or not 0 <= s["label"] <= (5 if segmentation else 4 if joint else 2)
                or not isinstance(s["center"],list) or len(s["center"]) != 3
                or any(type(v) is not int or not 0 <= v < n for v,n in zip(s["center"],shape))):
            raise ValueError("Invalid tissue brush geometry or class.")


def plane_labels(stamps, axis, level, origin, shape, *, edits=False):
    """Zero means unknown for both palettes. Rasterize only the requested viewport."""
    out = np.full(shape,-1,np.int8) if edits else np.zeros(shape,np.uint8)
    dims = [i for i in range(3) if i != axis]
    for s in stamps:
        c = np.asarray(s["center"])
        delta, r = level-c[axis], s["radius"]
        disk = s["axis"]
        if abs(delta)>r or (disk == axis and delta != 0):
            continue
        y,x = c[dims]-np.asarray(origin)
        i,j = max(0,y-r),max(0,x-r)
        h,w = min(shape[0],y+r+1),min(shape[1],x+r+1)
        if h<=i or w<=j:
            continue
        dy,dx = np.ogrid[i-y:h-y,j-x:w-x]
        mask = dy*dy+dx*dx+delta*delta <= r*r
        if disk == dims[0]:
            mask &= dy == 0
        if disk == dims[1]:
            mask &= dx == 0
        out[i:h,j:w][mask] = s["label"]
    return out
