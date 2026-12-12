"""Editable per-tiller transition surfaces. All spatial coordinates are native ZYX."""
import numpy as np


_EPS = 1.e-9


def _point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a finite native ZYX point.")
    return p


def _mesh(vertices, faces):
    v, f = np.asarray(vertices, float), np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected finite N×3 vertices.")
    if (f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or np.any(f < 0) or np.any(f >= len(v))):
        raise ValueError("Expected M×3 triangle indices.")
    return v, f


def _grid_lines(uv, index, axis, count):
    # Keep both sides of *every* support transition. Between consecutive
    # retained lines occupancy is then constant, even at holes and thin arms.
    coords = np.unique(uv[:, axis])
    lines = set(coords[np.linspace(0, len(coords)-1, min(len(coords), count)).round().astype(int)])
    for pair in index:
        for step in (-1, 1):
            neighbor = list(pair)
            neighbor[axis] += step
            if tuple(neighbor) not in index:
                lines.update((pair[axis], neighbor[axis]))
    return sorted(lines)


def make_mesh(points, uv, t0):
    """Triangulate supported original integer grid sites, not their convex hull.

    A dense square patch uses about 10×10 vertices. Support boundaries take
    priority over this target. Isolated sites/lines do not make a surface.
    """
    t0 = _point(t0)
    p, uv = np.asarray(points, float), np.asarray(uv)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or uv.shape != (len(p), 2) or uv.dtype.kind not in "iu"):
        raise ValueError("Expected N×3 points and matching integer N×2 UV indices.")
    if not len(p):
        raise ValueError("No supported triangles.")
    index = {tuple(map(int, pair)): i for i, pair in enumerate(uv)}
    if len(index) != len(p):
        raise ValueError("Duplicate UV grid site.")
    nu, nv = (len(np.unique(uv[:, i])) for i in (0, 1))
    stride = max(1., np.sqrt(nu*nv/100.))
    row_count = max(2, min(50, round(nu/stride)))
    col_count = max(2, min(nv, round(100/row_count)))
    rows = _grid_lines(uv, index, 0, row_count)
    cols = _grid_lines(uv, index, 1, col_count)
    ri, ci = {r: i for i, r in enumerate(rows)}, {c: i for i, c in enumerate(cols)}
    # Enumerate occupied neighborhoods, not the bounding rectangle of
    # potentially very distant islands.
    cells = {(ri[r]+dr, ci[c]+dc) for r, c in index if r in ri and c in ci
             for dr in (-1, 0) for dc in (-1, 0)}
    faces = []
    for i, j in sorted(cells):
        a, b = rows[i:i+2]
        c, d = cols[j:j+2]
        corners = [index[k] for k in ((a,c), (b,c), (b,d), (a,d)) if k in index]
        if len(corners) == 4:
            faces.extend((corners[:3], [corners[0], *corners[2:]]))
        elif len(corners) == 3 and b-a == d-c == 1:
            faces.append(corners)
    f = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    tri = p[f]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    good = np.linalg.norm(normal, axis=1) > _EPS**2
    if not good.any():
        raise ValueError("No supported nondegenerate triangles.")
    f, normal = f[good], normal[good]
    radial = p[f].mean(axis=1)-t0
    radial[:, 0] = np.maximum(0., radial[:, 0])
    flip = np.einsum("ij,ij->i", normal, radial) < 0
    f[flip] = f[flip, ::-1]
    ids, inverse = np.unique(f, return_inverse=True)
    return p[ids], inverse.reshape(f.shape)


def _rays(points, t0):
    origins = np.broadcast_to(t0, points.shape).copy()
    origins[:, 0] = np.minimum(origins[:, 0], points[:, 0])
    delta = points-origins
    radius = np.linalg.norm(delta, axis=1)
    return origins, delta/np.maximum(radius[:, None], _EPS), radius


def _hits(tri, origins, dirs):
    """Positive ray depths or NaN, for a small block of rays × triangles."""
    a = tri[:, 0]
    e1, e2 = tri[:, 1]-a, tri[:, 2]-a
    n = np.cross(e1, e2)
    area = np.linalg.norm(n, axis=1)
    unit = n/np.where(area > 0, area, 1)[:, None]
    # Dual edge vectors give barycentric coordinates without materializing a
    # rays × faces × 3 array of intersection positions.
    dual1 = np.cross(e2, unit)
    dual2 = np.cross(unit, e1)

    def dots(points, vec):
        return np.einsum("ik,jk->ij", points, vec)

    def offsets(vec):
        return dots(origins, vec)-np.einsum("ij,ij->i", a, vec)

    denom = dots(dirs, unit)
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = -offsets(unit)/denom
        u = offsets(dual1)+depth*dots(dirs, dual1)
        v = offsets(dual2)+depth*dots(dirs, dual2)
    tol = area*_EPS
    ok = ((np.abs(denom) > _EPS) & (depth > _EPS) & (u >= -tol)
          & (v >= -tol) & (u+v <= area+tol))
    return np.where(ok, depth, np.nan)


def _crossing(vertices, faces, origin, direction):
    depths = _hits(vertices[faces], origin, direction)[0]
    hit = np.isfinite(depths)
    if not hit.any():
        raise ValueError("Correction ray missed the supported surface.")
    if np.ptp(depths[hit]) > _EPS*max(1., depths[hit].max()):
        raise ValueError("Ambiguous correction: multiple radial crossings.")
    hit_faces = faces[hit]
    # A hit at one depth may still lie on two spatially coincident but
    # disconnected sheets. Shared mesh edges/vertices are not ambiguous.
    if len(hit_faces) > 1 and not set.intersection(*(set(face) for face in hit_faces)):
        raise ValueError("Ambiguous correction: overlapping patches.")
    return depths[hit].mean(), np.unique(hit_faces)


def edit_vertex_patch(vertices, faces, t0, click):
    """Pull a hit patch toward click in five steps, tapering to a fixed exterior.

    Inward and outward edits scale vertex distances along their own rays.
    Neighbor rings follow the mesh edges, never jumping across a support gap.
    """
    vertices, faces = _mesh(vertices, faces)
    t0, click = _point(t0), _point(click)
    origin, direction, radius = _rays(click[None], t0)
    v = vertices.copy()
    depth, patch = _crossing(v, faces, origin, direction)
    weights = np.zeros(len(v))
    weights[patch] = 1.
    for weight in (.5, .2):
        touched = np.isin(faces, patch).any(axis=1)
        patch = np.unique(faces[touched])
        weights[patch] = np.maximum(weights[patch], weight)
    centers, _, _ = _rays(v, t0)
    for rate in (.8, .7, .6, .5, .4):
        v += (rate*(radius[0]/depth-1.)*weights[:, None])*(v-centers)
        depth, _ = _crossing(v, faces, origin, direction)
    return v


def slice_segments(vertices, faces, axis, value):
    """Intersect triangles with one native plane. Coplanar patches emit their rim."""
    v, f = _mesh(vertices, faces)
    if axis not in (0, 1, 2) or not np.isfinite(value):
        raise ValueError("Expected a native ZYX axis index and finite slice value.")
    dist = v[:, axis]-value
    signs = np.sign(np.where(np.abs(dist) <= _EPS, 0., dist))
    coords, segments, coplanar = {}, set(), {}
    for face in f:
        side = signs[face]
        if side.min() > 0 or side.max() < 0:
            continue
        hits = []
        for i, j in zip(face, np.roll(face, -1)):
            if signs[i] == 0:
                key = (i, i)
                coords[key] = v[i]
                hits.append(key)
            elif signs[i]*signs[j] < 0:
                key = tuple(sorted((i, j)))
                coords[key] = v[i]+(dist[i]/(dist[i]-dist[j]))*(v[j]-v[i])
                hits.append(key)
        if len(hits) == 2:
            segments.add(tuple(sorted(hits)))
        elif len(hits) == 3:
            for i in range(3):
                edge = tuple(sorted((hits[i], hits[i-1])))
                coplanar[edge] = coplanar.get(edge, 0)+1
    segments.update(edge for edge, count in coplanar.items() if count == 1)
    out = np.array([[coords[a], coords[b]] for a, b in sorted(segments)]).reshape(-1, 2, 3)
    out[:, :, axis] = value
    return out


def _box_mask(origins, dirs, low, high):
    # Ray/slab test, including rays parallel to (or lying on) slab boundaries.
    entry, exit_ = np.zeros(len(dirs)), np.full(len(dirs), np.inf)
    for axis in range(3):
        o, d = origins[:, axis], dirs[:, axis]
        parallel = d == 0
        divisor = np.where(parallel, 1., d)
        near, far = (low[axis]-o)/divisor, (high[axis]-o)/divisor
        entry = np.maximum(entry, np.where(parallel, 0., np.minimum(near, far)))
        inside = (o >= low[axis]) & (o <= high[axis])
        exit_ = np.minimum(exit_, np.where(parallel, np.where(inside, np.inf, -1.), np.maximum(near, far)))
    return exit_ >= entry


def classify_points(vertices, faces, t0, points):
    """Return uint8 labels with the query's leading shape.

    A unique ray crossing labels its junction side 1 and its leaf side
    (including the boundary) 2. Misses, undefined rays and folds are 0.
    Caller controls the volume/valid tissue domain; rays have no depth cap.
    """
    vertices, faces = _mesh(vertices, faces)
    t0, p = _point(t0), np.asarray(points, float)
    if p.ndim == 0 or p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite query points with trailing ZYX dimension.")
    labels = np.zeros(p.shape[:-1], np.uint8)
    if not labels.size or not len(faces):
        return labels
    flat = p.reshape(-1, 3)
    tri = vertices[faces]
    centers = tri.mean(axis=1)

    def tree(ids):
        block = tri[ids]
        lo, hi = block.min(axis=(0, 1)), block.max(axis=(0, 1))
        pad = _EPS*np.maximum(1., hi-lo)*4
        children = ()
        if len(ids) > 8:
            axis = np.ptp(centers[ids], axis=0).argmax()
            halves = np.array_split(ids[np.argsort(centers[ids, axis])], 2)
            children = tuple(tree(half) for half in halves)
        return lo-pad, hi+pad, ids, children

    root = tree(np.arange(len(faces)))
    for start in range(0, len(flat), 16384):
        origins, dirs, radii = _rays(flat[start:start+16384], t0)
        first, last = np.full(len(dirs), np.inf), np.full(len(dirs), -np.inf)

        def visit(node, q):
            low, high, ids, children = node
            q = q[_box_mask(origins[q], dirs[q], low, high)]
            if not len(q):
                return
            if children:
                for child in children:
                    visit(child, q)
            else:
                depths = _hits(tri[ids], origins[q], dirs[q])
                first[q] = np.minimum(first[q], np.fmin.reduce(depths, axis=1, initial=np.inf))
                last[q] = np.maximum(last[q], np.fmax.reduce(depths, axis=1, initial=-np.inf))

        visit(root, np.flatnonzero(radii > _EPS))
        tol = _EPS*np.maximum(1., last)
        unique = np.isfinite(first) & (last-first <= tol)
        labels.reshape(-1)[start:start+len(dirs)] = np.where(unique, 1+(radii >= last-tol), 0)
    return labels
