"""Local IN/OUT constraints on the grain's closed radial mesh."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def brush_points(stroke, voxel_um, lo, hi):
    points = np.asarray(stroke["points_zyx"])
    radius = stroke.get("diameter_mm", 0)*500/voxel_um
    if not radius:
        return points
    angle = np.arange(8)*np.pi/4
    offsets = radius*np.column_stack((np.zeros(8), np.sin(angle), np.cos(angle)))
    rim = (points[:, None, :]+offsets).reshape(-1, 3)
    return np.concatenate((points, rim[((rim >= lo) & (rim <= hi)).all(axis=1)]))


def correct_surface(vertices, faces, center, lo, hi, locked, strokes, voxel_um):
    rays = vertices-center
    triangles = rays[faces].transpose(0, 2, 1)
    if np.any(np.linalg.det(triangles) <= 0):
        raise ValueError("This surface cannot be edited radially. Fit the surface again.")
    inverse = np.linalg.inv(triangles)
    rows, limits, signs, local_seeds, out_seeds = [], [], [], set(), set()
    for i, stroke in enumerate(strokes):
        points = brush_points(stroke, voxel_um, lo, hi)
        sign = 1 if stroke["mode"] == "in" else -1
        for start in range(0, len(points), 64):
            relative = points[start:start+64]-center
            coefficients = np.einsum("fij,pj->pfi", inverse, relative)
            face_ids = coefficients.min(axis=2).argmax(axis=1)
            for vec, face_id, weights in zip(relative, face_ids, coefficients[np.arange(len(relative)), face_ids]):
                length = np.linalg.norm(vec)
                margin = min(.25, 30/voxel_um/max(length, 1e-12))
                if sign < 0 and length < 1e-9:
                    raise ValueError("OUT cannot exclude the center of this mesh.")
                face = faces[face_id]
                row = np.zeros(len(vertices))
                row[face] = weights
                rows.append(row)
                limits.append(1-sign*margin)
                signs.append(sign)
                if i == len(strokes)-1 and sign*(weights.sum()-limits[-1]) > 1e-8:
                    local_seeds.update(face)
                    if sign < 0:
                        out_seeds.update(face)
    if not local_seeds:
        return vertices.copy()

    active = np.zeros(len(vertices), bool)
    active[list(local_seeds)] = True
    for _ in range(2):
        active[faces[active[faces].any(axis=1)].ravel()] = True
    active &= ~locked
    a = np.asarray(rows)
    sign = np.asarray(signs)
    rhs = sign*(np.asarray(limits)-a.sum(axis=1))
    a = sign[:, None]*a[:, active]
    relevant = np.any(abs(a) > 1e-12, axis=1)
    if np.any(rhs[~relevant] < -1e-7):
        raise ValueError("This stroke cannot be satisfied within the editable surface.")
    a, rhs = a[relevant], rhs[relevant]

    # Inverse radial scales make ray/triangle containment linear and preserve the face cones.
    direction = rays[active]
    distance = np.linalg.norm(direction, axis=1)
    room = np.where(direction > 0, hi-center, center-lo)
    max_scale = np.min(np.divide(room, abs(direction), out=np.full_like(direction, np.inf),
                                where=direction != 0), axis=1)
    max_delta = 1000/voxel_um/distance
    lower = 1/np.minimum(max_scale, 1+max_delta)-1
    min_scale = np.maximum(.3, 1-max_delta)
    # Only faces directly crossed by the new OUT stroke may retract beyond 1 mm.
    min_scale[np.isin(np.flatnonzero(active), list(out_seeds))] = .3
    upper = 1/min_scale-1
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    lap = np.eye(len(vertices))[edges[:, 0]]-np.eye(len(vertices))[edges[:, 1]]
    lap = lap[:, active]
    penalty = np.eye(active.sum()) + 2*lap.T@lap

    def objective(delta):
        gradient = penalty@delta
        return .5*(delta@gradient), gradient

    result = minimize(objective, np.zeros(active.sum()), jac=True, method="SLSQP",
                      bounds=Bounds(lower, upper), constraints=LinearConstraint(a, -np.inf, rhs),
                      options={"ftol": 1e-10, "maxiter": 60})
    if not result.success or np.any(a@result.x > rhs+1e-7):
        raise ValueError("Conflicting strokes or correction too large. Try a smaller stroke closer to the edge.")
    corrected = vertices.copy()
    corrected[active] = np.clip(center+direction/(1+result.x[:, None]), lo, hi)
    return corrected
