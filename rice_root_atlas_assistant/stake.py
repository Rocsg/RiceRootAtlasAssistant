"""Display-only stake masks, in full-resolution ZYX voxel coordinates."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import ndtri

TRACK_STEP = 5
COLOR_MARGIN_UM = 500.


def fit(points, shape):
    p = np.asarray(points, dtype=float)
    if (p.shape != (6,3) or not np.isfinite(p).all() or np.any(p < 0)
            or np.any(p > np.array(shape)-1) or np.ptp(np.rint(p[:,0])) != 0):
        raise ValueError("Place exactly six points around the stake on the same XY slice.")
    xy = p[:,1:]
    origin = xy.mean(axis=0)
    scale = np.max(np.ptp(xy, axis=0))
    if scale < 4:
        raise ValueError("Points are too close together to estimate an ellipse.")
    u,v = ((xy-origin)/scale).T
    coef, _, rank, _ = np.linalg.lstsq(np.c_[u*u,2*u*v,v*v,u,v], np.ones(6), rcond=None)
    q = np.array([[coef[0],coef[1]], [coef[1],coef[2]]])
    vals, axes = np.linalg.eigh(q)
    if rank < 5 or min(vals) <= 0:
        raise ValueError("Poorly defined ellipse: distribute the six points around the entire edge.")
    c = -.5*np.linalg.solve(q, coef[3:])
    radii = scale*np.sqrt((1+c@q@c)/vals)
    center = origin+scale*c
    unit = ((xy-center)@axes)/radii
    angles = np.sort(np.arctan2(unit[:,1],unit[:,0]))
    if (min(radii) < 2 or max(radii) > max(shape[1:]) or
            max(np.diff(np.r_[angles, angles[0]+2*np.pi])) >= np.pi or
            max(abs(np.linalg.norm(unit,axis=1)-1)) > .30):
        raise ValueError("Uncertain contour: distribute the points more evenly or correct a distant point.")
    return dict(radii=radii.tolist(), axes=axes.tolist(), nodes=[[int(round(p[0,0])), *center]])


def offsets(model, angles):
    return (np.c_[np.cos(angles), np.sin(angles)]*model["radii"]) @ np.asarray(model["axes"]).T


def geometry_at(model, z):
    """Interpolate the same ellipse as inside(), without ambiguous angle interpolation."""
    nodes = np.asarray(model["nodes"])
    if not nodes[0, 0] <= z <= nodes[-1, 0]:
        raise ValueError("This slice is outside the supported stake interval.")
    if len(nodes) == 1:
        ellipse = model["ellipses"][0]
        return nodes[0, 1:], np.asarray(ellipse["radii"]), np.asarray(ellipse["axes"])
    i = int(np.clip(np.searchsorted(nodes[:, 0], z), 1, len(nodes)-1))
    fraction = (z - nodes[i-1, 0]) / (nodes[i, 0] - nodes[i-1, 0])
    center = (1-fraction)*nodes[i-1, 1:] + fraction*nodes[i, 1:]
    matrices = []
    for ellipse in model["ellipses"][i-1:i+1]:
        axes = np.asarray(ellipse["axes"])
        matrices.append((axes * np.square(ellipse["radii"])) @ axes.T)
    values, axes = np.linalg.eigh((1-fraction)*matrices[0] + fraction*matrices[1])
    return center, np.sqrt(values), axes


def correct_node(model, z, center, radii, axes):
    nodes = {n[0]: n for n in model["nodes"]}
    ellipses = {e["z"]: e for e in model["ellipses"]}
    nodes[z] = [z, *center]
    ellipses[z] = dict(z=z, radii=radii, axes=axes)
    order = sorted(nodes)
    return dict(model, nodes=[nodes[k] for k in order], ellipses=[ellipses[k] for k in order],
                radii=ellipses[order[0]]["radii"], axes=ellipses[order[0]]["axes"])


def interpolate_corrections(model, corrections):
    """Keep automatic knots outside the edited span and interpolate between manual anchors."""
    if not corrections:
        return model
    anchors = sorted(corrections)
    if len(anchors) == 1:
        z = anchors[0]
        return correct_node(model, z, *corrections[z])
    # The existing geometry and mask readers interpolate centres and ellipse
    # matrices linearly between knots. Drop only the superseded automatic knots.
    knots = [(n, e) for n, e in zip(model["nodes"], model["ellipses"])
             if n[0] < anchors[0] or n[0] > anchors[-1]]
    for z in anchors:
        center, radii, axes = corrections[z]
        knots.append(([z, *center], dict(z=z, radii=radii, axes=axes)))
    nodes, ellipses = map(list, zip(*sorted(knots, key=lambda pair: pair[0][0])))
    return dict(model, nodes=nodes, ellipses=ellipses,
                radii=ellipses[0]["radii"], axes=ellipses[0]["axes"])


def anchored_mask(model, corrections, depth):
    if not corrections:
        return model
    anchors = dict(corrections)
    anchors[0] = corrections[min(corrections)]
    anchors[depth-1] = corrections[max(corrections)]
    return interpolate_corrections(model or dict(nodes=[], ellipses=[]), anchors)


def fit_pair(points, shape):
    p = np.asarray(points, dtype=float)
    if p.shape != (12, 3) or not np.isfinite(p).all():
        raise ValueError("Place six points on each of two different XY slices.")
    slices = np.unique(np.rint(p[:, 0]))
    if len(slices) != 2 or any(np.count_nonzero(np.rint(p[:, 0]) == z) != 6 for z in slices):
        raise ValueError("Place exactly six points on each of two different XY slices.")
    ellipses = [fit(p[np.rint(p[:, 0]) == z], shape) for z in slices]
    return dict(ellipses[0],
                nodes=[ellipse["nodes"][0] for ellipse in ellipses],
                ellipses=[dict(z=ellipse["nodes"][0][0], axes=ellipse["axes"], radii=ellipse["radii"])
                          for ellipse in ellipses])


def track(volume, model):
    z0, *center = model["nodes"][0]
    d = offsets(model, np.linspace(0, 2*np.pi, 96, endpoint=False))
    # Sample both sides of the real edge, which is usually just inside the clicks.
    ring = np.unique(np.rint(np.concatenate([d*s for s in np.linspace(.65,1.10,10)])).astype(int),axis=0)
    step = np.arange(-8,9)
    moves = np.stack(np.meshgrid(step,step,indexing="ij"),axis=-1).reshape(-1,2)
    def values(z, pos, shifts):
        pts = np.rint(pos).astype(int) + shifts[:,None,:] + ring
        return volume[z, np.clip(pts[:,:,0],0,volume.shape[1]-1),
                      np.clip(pts[:,:,1],0,volume.shape[2]-1)].astype(np.float32)
    ref = values(z0,center,np.zeros((1,2),int))[0]
    ref -= ref.mean()
    norm = np.linalg.norm(ref)
    if norm < 1e-6:
        raise ValueError("No contrast near the edge. Choose a slice where the stake is visible.")
    ref /= norm
    nodes = [model["nodes"][0]]
    notes = []
    for sign in (-1,1):
        pos, z = np.array(center), z0
        slope = np.zeros(2)
        while 0 <= z+sign < len(volume):
            next_z = int(np.clip(z+TRACK_STEP*sign, 0, len(volume)-1))
            dz = next_z-z
            predicted = pos + np.rint(slope*dz)
            candidates = values(next_z,predicted,moves)
            candidates -= candidates.mean(axis=1,keepdims=True)
            score = np.einsum("ij,j->i",candidates,ref)/np.maximum(np.linalg.norm(candidates,axis=1),1e-8)
            i = score.argmax()
            others = np.linalg.norm(moves-moves[i],axis=1) >= 4
            if score[i] < .62 or score[i]-score[others].max() < .035 or max(abs(moves[i])) == 8:
                notes.append(f"Stopped at Z={next_z}: edge missing, ambiguous, or displacement too large.")
                break
            next_pos = predicted + moves[i]
            slope = (next_pos-pos)/dz
            pos, z = next_pos, next_z
            nodes.append([z,*pos])
    return dict(model, nodes=sorted(nodes)), notes


def absent_at(ranges, z):
    absent = False
    for lo, hi in ranges:
        absent = absent | ((z >= lo-.5) & (z < hi+.5))
    return absent


def update_absent_ranges(ranges, lo, hi, *, absent):
    if not absent:
        return [part for a, b in ranges for part in ([a, min(b, lo-1)], [max(a, hi+1), b])
                if part[0] <= part[1]]
    merged = []
    for a, b in sorted([*ranges, [lo, hi]]):
        if merged and a <= merged[-1][1]+1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def absence_from_marks(nz, missing, present, fixed=()):
    boundaries = [-1, *sorted(present), nz]
    marked = set(missing)
    ranges = list(fixed)
    for lo, hi in zip(boundaries, boundaries[1:]):
        if any(lo < z < hi for z in marked):
            ranges = update_absent_ranges(ranges, lo+1, hi-1, absent=True)
    for z in present:
        ranges = update_absent_ranges(ranges, z, z, absent=False)
    return ranges


def inside(model, z, y, x):
    nodes = np.asarray(model["nodes"])
    cz = nodes[:,0]
    dy = y-np.interp(z,cz,nodes[:,1])
    dx = x-np.interp(z,cz,nodes[:,2])
    ellipses = model.get("ellipses")
    if ellipses:
        if np.ndim(z) == 0 and len(ellipses) == len(cz) and len(cz) > 2:
            i = np.clip(np.searchsorted(cz, z), 1, len(cz)-1)
            ellipses = ellipses[i-1:i+1]
        matrices = []
        for ellipse in ellipses:
            axes = np.asarray(ellipse["axes"])
            matrices.append((axes * np.square(ellipse["radii"])) @ axes.T)
        zs = [ellipse["z"] for ellipse in ellipses]
        yy = np.interp(z, zs, [matrix[0, 0] for matrix in matrices])
        yx = np.interp(z, zs, [matrix[0, 1] for matrix in matrices])
        xx = np.interp(z, zs, [matrix[1, 1] for matrix in matrices])
        distance = (xx*dy*dy - 2*yx*dy*dx + yy*dx*dx)/(yy*xx-yx*yx)
    else:
        a,b = np.asarray(model["axes"])
        r,s = model["radii"]
        distance = ((dy*a[0]+dx*b[0])/r)**2 + ((dy*a[1]+dx*b[1])/s)**2
    return ((z >= cz[0]) & (z <= cz[-1]) &
            (distance <= 1) & np.logical_not(absent_at(model.get("absent_z", ()), z)))


def background_values(dtype, noise, z, y, x):
    mean, std = noise
    z, y, x = [np.asarray(c, dtype=np.uint64) for c in (z, y, x)]
    # Hash voxel coordinates, so the same voxel has the same value in every slice.
    h = (z << np.uint64(42)) | (y << np.uint64(21)) | x
    h = np.multiply(h ^ (h >> np.uint64(30)), np.uint64(0xBF58476D1CE4E5B9))
    h = np.multiply(h ^ (h >> np.uint64(27)), np.uint64(0x94D049BB133111EB))
    u = ((h >> np.uint64(12)).astype(float) + .5) / 2**52
    values = mean + std*ndtri(u)
    if np.issubdtype(dtype, np.integer):
        bounds = np.iinfo(dtype)
        values = np.clip(np.rint(values), bounds.min, bounds.max)
    return values.astype(dtype)


def display_block(volume, models, start, stop, stride=1, *, noise=None):
    slices = tuple(slice(int(a),int(b),stride) for a,b in zip(start,stop))
    out = volume[slices].copy()
    zs, ys, xs = [np.arange(s.start,s.stop,stride) for s in slices]
    return mask_grid(out, models, zs, ys, xs, noise=noise)


def mask_grid(out, models, zs, ys, xs, *, noise=None):
    for model in models:
        nodes = np.asarray(model["nodes"])
        rad = max(max(ellipse["radii"]) for ellipse in model.get("ellipses", [model]))
        for iz in np.flatnonzero((zs >= nodes[0,0]) & (zs <= nodes[-1,0])):
            z = zs[iz]
            cy,cx = [np.interp(z,nodes[:,0],col) for col in nodes[:,1:].T]
            y0,y1 = ys.searchsorted([cy-rad,cy+rad+1])
            x0,x1 = xs.searchsorted([cx-rad,cx+rad+1])
            cut = out[iz,y0:y1,x0:x1]
            hit = inside(model,z,ys[y0:y1,None],xs[None,x0:x1])
            if noise is None:
                cut[hit] = 0
            else:
                row, col = np.nonzero(hit)
                cut[row, col] = background_values(out.dtype, noise, z, ys[y0+row], xs[x0+col])
    return out


def color_mask(models, shape, voxel_um, *, margin_um=COLOR_MARGIN_UM):
    """Atlas-only lateral dilation; never extend through an absent slice."""
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("A positive voxel size is required for stake coloring.")
    margin = margin_um / voxel_um
    bounds = []
    for model in models:
        nodes = np.asarray(model["nodes"])
        radius = max(max(e["radii"]) for e in model.get("ellipses", [model]))
        pad = np.array([0, radius+margin, radius+margin])
        bounds.append((nodes.min(axis=0)-pad, nodes.max(axis=0)+pad))
    lo = np.maximum(0, np.floor(np.min([a for a, _ in bounds], axis=0)).astype(int))
    hi = np.minimum(shape, np.ceil(np.max([b for _, b in bounds], axis=0)).astype(int)+1)
    if np.any(hi <= lo):
        return None
    # A long stack must not force its coarse Z stride onto the narrow XY contour.
    dz = (int(hi[0]-lo[0])+511)//512
    lateral = int(max(hi[1:]-lo[1:]))
    step = max(1,(lateral+511)//512,min((lateral+127)//128,max(1,int(margin/4))))
    strides = (dz,step,step)
    axes = [np.arange(a,b,s) for a,b,s in zip(lo,hi,strides)]
    texture = np.full(tuple(len(axis) for axis in axes), 255, dtype=np.uint8)
    mask_grid(texture, models, *axes)
    np.subtract(255, texture, out=texture)
    if margin >= step:
        for plane in texture:
            if plane.any():
                plane[:] = (distance_transform_edt(plane == 0) <= margin/step) * 255
    return texture, lo, step if dz==step else strides


def lazy_display(volume, models, *, noise=None, stones=None):
    import dask.array as da
    # A shape-only array avoids copying or hashing the 11 GB source memmap.
    grid = da.empty(volume.shape, chunks=(1,*volume.shape[1:]), dtype=volume.dtype)
    def block(_, block_info=None):
        start,stop = zip(*block_info[None]["array-location"])
        out = display_block(volume, models, start, stop, noise=noise)
        if stones is not None:
            stones.apply(out, tuple(np.arange(a, b) for a, b in zip(start, stop)), noise)
        return out
    from uuid import uuid4
    return grid.map_blocks(block, name=f"masked-{uuid4().hex}", dtype=volume.dtype,
                           meta=np.empty((0,0,0),volume.dtype))
