"""Geometry in native ZYX voxel coordinates for the grain annotation."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .stake import inside


EDITOR_ABOVE_T0_MM = 10


def bounds(shape, t0, voxel_um, *, above_t0_mm=0):
    p = np.asarray(t0, float)
    if (p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0)
            or np.any(p > np.asarray(shape)-1) or not np.isfinite(voxel_um) or voxel_um <= 0):
        raise ValueError("Invalid grain anchor or calibration.")
    half = 10000 / voxel_um
    lo = np.maximum(0, np.ceil(p - [2*half, half, half])).astype(int)
    hi = np.minimum(np.asarray(shape)-1, np.floor(p + [above_t0_mm*1000/voxel_um, half, half])).astype(int)
    return lo, hi


def annotation_bounds(shape, record):
    above = record.get("crop_above_t0_mm", 0)
    if type(above) not in (int, float) or above not in (0, EDITOR_ABOVE_T0_MM):
        raise ValueError("Invalid grain annotation window.")
    return bounds(shape, record["t0_zyx"], record["voxel_um"], above_t0_mm=above)


@lru_cache(maxsize=1)
def sphere():
    i = np.arange(300)
    z = 1 - 2*(i+.5)/len(i)
    angle = i*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    unit = np.column_stack((z, r*np.cos(angle), r*np.sin(angle)))
    faces = ConvexHull(unit).simplices.copy()
    a, b, c = unit[faces].transpose(1, 0, 2)
    flip = np.sum(np.cross(b-a, c-a)*a, axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return unit, faces


def ellipsoid(center, radii, angles):
    unit, _ = sphere()
    # Rotation axes 0, 1, 2 correspond to native Z, Y, X.
    rotation = Rotation.from_euler("xyz", angles, degrees=True)
    vertices = center + rotation.apply(unit*radii)
    normals = rotation.apply(unit/radii)
    return vertices, normals / np.linalg.norm(normals, axis=1)[:, None]


def outside_crop(vertices, lo, hi):
    """Check the ZYX bounds of one point or an array of points."""
    return np.any((vertices < lo) | (vertices > hi), axis=-1)


def edge_candidates(volume, coords, directions, offsets, lo, hi, reach, voxel_um, masks):
    """Score signed 3D gradient peaks along each exterior-to-interior profile."""
    gradient = []
    valid = offsets[:, 0]-offsets[:, -1] >= 2
    for mask in masks:
        valid &= ~inside(mask, *coords).any(axis=1)
    for axis in range(3):
        minus, plus = coords.copy(), coords.copy()
        minus[axis] = np.maximum(minus[axis]-1, lo[axis])
        plus[axis] = np.minimum(plus[axis]+1, hi[axis])
        a = map_coordinates(volume, minus, order=1, prefilter=False, output=np.float32)
        b = map_coordinates(volume, plus, order=1, prefilter=False, output=np.float32)
        distance = plus[axis]-minus[axis]
        gradient.append(np.divide(b-a, distance, out=np.zeros_like(distance), where=distance > 0))
        for mask in masks:
            valid &= ~(inside(mask, *minus) | inside(mask, *plus)).any(axis=1)
    gradient = gaussian_filter1d(np.asarray(gradient), 1.2, axis=2, mode="nearest")
    signed = -np.einsum("ijk,ji->jk", gradient, directions)
    strength = abs(signed)
    magnitude = np.linalg.norm(gradient, axis=0)
    alignment = np.divide(strength, magnitude, out=np.zeros_like(strength), where=magnitude > 0)
    valid &= np.isfinite(strength).all(axis=1)
    reference = np.percentile(strength[valid].max(axis=1), 65) if valid.any() else 0
    candidates = []
    for i, profile in enumerate(strength):
        if not valid[i]:
            candidates.append(np.empty((0, 2)))
            continue
        floor = max(1e-6, .07*reference, 3*np.percentile(profile, 25))
        peaks = np.flatnonzero((profile[1:-1] >= profile[:-2]) & (profile[1:-1] > profile[2:])
                               & (profile[1:-1] > floor) & (alignment[i, 1:-1] >= .6))+1
        left, mid, right = profile[peaks-1], profile[peaks], profile[peaks+1]
        subpixel = np.clip(.5*(right-left)/(2*mid-left-right), -.5, .5)
        positions = offsets[i, peaks]+subpixel*(offsets[i, 1]-offsets[i, 0])
        scores = mid/(mid+.35*reference)*alignment[i, peaks]**2 - .40*abs(positions)/reach
        # A nearby rise followed by a fall favours the outer flank of a bright envelope.
        for j in range(len(peaks)-1):
            width = positions[j]-positions[j+1]
            if (signed[i, peaks[j]] > 0 > signed[i, peaks[j+1]]
                    and 1 <= width <= max(3, 250/voxel_um)
                    and min(mid[j:j+2]) >= .35*max(mid[j:j+2])):
                scores[j] += .22
                scores[j+1] -= .32
        candidates.append(np.column_stack((positions, scores)))
    return candidates


def choose_displacements(candidates, neighbours, reach):
    target = np.zeros(len(candidates))
    available = np.flatnonzero([len(row) for row in candidates])
    has_edge = np.zeros_like(target, dtype=bool)
    has_edge[available] = True
    for i in available:
        row = candidates[i]
        target[i] = row[row[:, 1].argmax(), 0]
    tolerance = max(1.5, .12*reach)

    def scores(i):
        positions, local = candidates[i].T
        nearby = neighbours[i][has_edge[neighbours[i]]]
        if not len(nearby):
            return local, np.zeros(len(positions), dtype=int)
        gap = abs(positions[:, None]-target[nearby])
        agreement = np.maximum(0, 1-gap/(2*tolerance))
        return local + .65*agreement.mean(axis=1), (gap <= 2*tolerance).sum(axis=1)

    for sweep in range(8):
        for i in (available if sweep % 2 == 0 else available[::-1]):
            score, _ = scores(i)
            target[i] = candidates[i][score.argmax(), 0]
    supported = has_edge.copy()
    for i in available:
        score, agreement = scores(i)
        best = score.argmax()
        competing = abs(candidates[i][:, 0]-target[i]) >= 1
        supported[i] = (candidates[i][best, 0] == target[i] and agreement[best] >= 2
                        and not np.any(score[competing] >= score[best]-.075))
    return np.where(supported, target, 0), supported


def refine(volume, lo, hi, center, radii, angles, reach, smoothness, *, masks=(), voxel_um=100):
    """Fit locally coherent gradient edges without moving unsupported vertices."""
    vertices, normals = ellipsoid(center, radii, angles)
    _, faces = sphere()
    observed = ~outside_crop(vertices, lo, hi)
    if not observed.any():
        raise ValueError("No ellipsoid vertices inside the search window. Reposition the ellipsoid.")
    # Keep inward offsets shallow even at the sharp tip of a long ellipsoid.
    reach = min(reach, .8*min(radii))
    local, directions = vertices[observed], normals[observed]
    forward = np.where(directions > 0, hi-local, local-lo)
    backward = np.where(directions > 0, local-lo, hi-local)
    speed = abs(directions)
    low, high = [np.minimum(reach, np.min(np.divide(
        room, speed, out=np.full_like(speed, np.inf), where=speed > 0), axis=1))
        for room in (backward, forward)]
    n = max(4, int(np.ceil(reach*2)))
    fraction = np.linspace(0, 1, 2*n+1)
    offsets = high[:, None]*(1-fraction)-low[:, None]*fraction
    coords = local[:, None, :] + directions[:, None, :]*offsets[:, :, None]
    coords = np.clip(coords, lo, hi).transpose(2, 0, 1)
    local_candidates = iter(edge_candidates(volume, coords, directions, offsets, lo, hi, reach, voxel_um, masks))
    candidates = [next(local_candidates) if visible else np.empty((0, 2)) for visible in observed]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    a, b = np.unique(edges, axis=0).T
    src, dst = np.r_[a, b], np.r_[b, a]
    neighbours = [dst[src == i] for i in range(len(vertices))]
    target, supported = choose_displacements(candidates, neighbours, reach)
    if not supported.any():
        raise ValueError("No supported boundary in the search band. Adjust the ellipsoid or range.")
    lower, upper = np.zeros(len(vertices)), np.zeros(len(vertices))
    lower[observed], upper[observed] = low, high
    keep = supported[src] & supported[dst]
    src, dst = src[keep], dst[keep]
    degree = np.bincount(src, minlength=len(vertices))
    displ = target.copy()
    for _ in range(24):
        total = np.bincount(src, weights=displ[dst], minlength=len(vertices))
        mean = np.divide(total, degree, out=target.copy(), where=degree > 0)
        displ = np.clip((target + smoothness*mean)/(1+smoothness), -lower, upper)
    # Back off if a face would fold. The search intervals already bound the mesh.
    for attempt in range(12):
        result = vertices.copy()
        result[observed] = np.clip(local + displ[observed, None]*directions, lo, hi)
        a, b, c = result[faces].transpose(1, 0, 2)
        if np.all(np.sum(np.cross(b-a, c-a)*(a-center), axis=1) > 0):
            if attempt and np.max(abs(displ)) < .5:
                break
            return result, supported
        displ *= .5
    raise ValueError("Boundary shifts would fold the mesh. Tighten the initial fit or search range.")


def xy_intersections(triangles, z):
    """Return intersected face indices and segment endpoints in native YX."""
    end = np.roll(triangles, -1, axis=1)
    if len(triangles) and z == triangles[..., 0].max():
        crossings = (triangles[..., 0] >= z) != (end[..., 0] >= z)
    else:
        crossings = (triangles[..., 0] > z) != (end[..., 0] > z)
    ids = np.flatnonzero(crossings.sum(axis=1) == 2)
    a = triangles[ids][crossings[ids]]
    b = end[ids][crossings[ids]]
    fraction = (z-a[:, 0])/(b[:, 0]-a[:, 0])
    segments = (a[:, 1:]+fraction[:, None]*(b[:, 1:]-a[:, 1:])).reshape(-1, 2, 2)
    nonzero = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1e-8
    return ids[nonzero], segments[nonzero]


def validate_annotation(record, shape):
    from .grain_redraw import check_loop, closed_mesh

    lo, hi = annotation_bounds(shape, record)
    if record["status"] == "not_identifiable":
        return
    if record["status"] != "confirmed":
        raise ValueError("Unknown grain annotation status.")
    center, radii, angles = (np.asarray(record[k], float) for k in ("center_zyx", "radii", "angles"))
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (center, radii, angles))
            or np.any(radii <= 0)):
        raise ValueError("Invalid grain ellipsoid.")
    base, _ = ellipsoid(center, radii, angles)
    vertices = np.asarray(record["vertices_zyx"], float)
    faces = np.asarray(record["faces"])
    redraws = record.get("redrawn_slices", [])
    if not isinstance(redraws, list) or any(type(z) is not int or not lo[0] <= z <= hi[0] for z in redraws):
        raise ValueError("Invalid redrawn grain slices.")
    if redraws:
        if not closed_mesh(vertices, faces) or any(not np.any(vertices[:, 0] == z) for z in redraws):
            raise ValueError("Invalid remeshed grain surface.")
    elif (vertices.shape != (300, 3) or not np.isfinite(vertices).all()
          or faces.shape != (596, 3) or faces.dtype.kind not in "iu"
          or {tuple(f) for f in np.sort(faces, axis=1)} != {tuple(f) for f in np.sort(sphere()[1], axis=1)}):
        raise ValueError("Invalid grain surface.")
    support = np.asarray(record["supported"])
    if support.shape != (len(vertices),) or support.dtype != bool:
        raise ValueError("Invalid grain boundary support.")
    missing = outside_crop(base, lo, hi)
    outside = outside_crop(vertices, lo, hi)
    if "contours_yx" in record:
        contours = record["contours_yx"]
        if (len(redraws) < 2 or redraws != sorted(set(redraws)) or not isinstance(contours, list)
                or len(contours) != len(redraws) or outside.any() or record.get("truncated", False) is not False
                or not support.all() or record.get("brush_strokes") or record.get("pending_brush_strokes")):
            raise ValueError("Invalid contour-only grain surface.")
        expected = []
        for z, trace in zip(redraws, contours):
            trace = np.asarray(trace, dtype=float)
            if trace.ndim != 2 or trace.shape[1] != 2 or not np.isfinite(trace).all():
                raise ValueError("Invalid grain section coordinates.")
            check_loop(trace)
            expected.extend((z, *point) for point in trace)
        if len(expected) != len(vertices) or set(expected) != {tuple(v) for v in vertices}:
            raise ValueError("The grain mesh does not match the saved sections.")
    elif record.get("truncated", False) is not bool(missing.any()) or support[outside].any():
        raise ValueError("Invalid grain surface or truncated region.")
    elif redraws:
        # Seam cuts may replace the original outside vertices, but only within
        # the envelope of the visible window and the original extrapolation.
        if outside_crop(vertices, np.minimum(lo, base.min(axis=0)), np.maximum(hi, base.max(axis=0))).any():
            raise ValueError("Invalid grain surface or truncated region.")
    elif outside[~missing].any() or not np.array_equal(vertices[missing], base[missing]):
        raise ValueError("Invalid grain surface or truncated region.")
    strokes = record.get("brush_strokes", [])
    pending = record.get("pending_brush_strokes", [])
    if not isinstance(strokes, list) or not isinstance(pending, list):
        raise ValueError("Invalid grain brush strokes.")
    if redraws and pending:
        raise ValueError("A remeshed grain cannot have pending IN/OUT strokes.")
    for stroke in strokes + pending:
        if not isinstance(stroke, dict) or stroke.get("mode") not in ("in", "out"):
            raise ValueError("Invalid grain brush stroke.")
        if "diameter_mm" in stroke:
            diameter = stroke["diameter_mm"]
            if type(diameter) not in (int, float) or not .10 <= diameter <= 1.0:
                raise ValueError("Invalid grain brush diameter.")
        points = np.asarray(stroke.get("points_zyx"), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all() or outside_crop(points, lo, hi).any()
                or not np.all(points[:, 0] == points[0, 0])):
            raise ValueError("Invalid grain brush coordinates.")
