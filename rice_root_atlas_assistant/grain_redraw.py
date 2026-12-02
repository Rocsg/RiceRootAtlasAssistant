"""Replace a local XY band of a closed grain mesh with a drawn section."""
from collections import Counter

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.errors import GEOSException
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union


def signed_area(points):
    a = points - points[0]
    b = np.roll(a, -1, axis=0)
    return np.sum(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2


def check_loop(points):
    if len(points) < 3 or abs(signed_area(points)) < 1e-8:
        raise ValueError("Draw a closed outline with a nonzero area.")
    nxt = np.roll(points, -1, axis=0)
    edges = nxt-points
    if np.any(np.linalg.norm(edges, axis=1) < 1e-8):
        raise ValueError("The outline has a repeated point.")
    i, j = np.triu_indices(len(points), 2)
    keep = (j != i+1) & ~((i == 0) & (j == len(points)-1))
    i, j = i[keep], j[keep]

    def cross(a, b):
        return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]

    def straddles(a, b):
        p = cross(edges[a], points[b]-points[a])
        q = cross(edges[a], nxt[b]-points[a])
        return (np.minimum(p, q) <= 1e-8) & (np.maximum(p, q) >= -1e-8)

    low, high = np.minimum(points, nxt), np.maximum(points, nxt)
    overlap = (np.maximum(low[i], low[j]) <= np.minimum(high[i], high[j])+1e-8).all(axis=1)
    if np.any(overlap & straddles(i, j) & straddles(j, i)):
        raise ValueError("The outline crosses itself. Redraw it as one simple loop.")


def close_drawn_outline(points, tolerance):
    """Keep a valid trace intact; trim only a short overshoot at its closure."""
    if len(points) > 3 and np.linalg.norm(points[-1]-points[0]) < 1e-8:
        points = points[:-1]
    try:
        check_loop(points)
    except ValueError:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        travelled = np.r_[0., steps.cumsum()]
        near_start = np.linalg.norm(points-points[0], axis=1) <= tolerance
        # A true crossing elsewhere must still be rejected. Only try closing
        # within a small neighbourhood of the start, near the end of the drag.
        candidates = np.flatnonzero(near_start & (travelled >= 8*tolerance)
                                    & (travelled[-1]-travelled <= 4*tolerance))
        for i in candidates[::-1]:
            keep = i if np.linalg.norm(points[i]-points[0]) < 1e-8 else i+1
            if keep == len(points):
                continue
            candidate = points[:keep]
            try:
                check_loop(candidate)
            except ValueError:
                continue
            return candidate
    return points


def exterior_outline(points):
    """Keep the original simple contour or the exterior of its enclosed regions."""
    try:
        check_loop(points)
    except ValueError:
        pass
    else:
        return points

    try:
        closed = LineString(np.vstack((points, points[0])))
        # Node the line at every crossing before extracting all bounded regions.
        enclosed = unary_union(list(polygonize(unary_union(closed))))
    except GEOSException as exc:
        raise ValueError("Could not extract an outer contour. Redraw it as one loop.") from exc
    if enclosed.is_empty:
        raise ValueError("The trace encloses no area. Draw one complete loop.")
    if not isinstance(enclosed, Polygon) or not enclosed.is_valid:
        raise ValueError("The trace forms separate lobes or lobes touching at a single point. "
                         "Draw one outer loop around the grain.")
    outline = np.asarray(enclosed.exterior.coords)[:-1]
    check_loop(outline)
    return outline


def closed_mesh(vertices, faces):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or faces.dtype.kind not in "iu" or not len(faces)
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        return False
    a, b, c = vertices[faces].transpose(1, 0, 2)
    if np.any(np.linalg.norm(np.cross(b-a, c-a), axis=1) < 1e-10):
        return False
    edges = Counter(zip(faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    return all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())


def redraw_surface(vertices, faces, supported, z, outline, reach, anchors, lo, hi):
    """Keep the original triangles outside the band, cutting only across its seams."""
    outline = np.asarray(outline, dtype=float)
    if (not lo[0] <= z <= hi[0] or outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 3
            or not np.isfinite(outline).all() or np.any(outline < lo[1:]) or np.any(outline > hi[1:])):
        raise ValueError("Draw a full outline within the visible slice.")
    if np.linalg.norm(outline[0]-outline[-1]) < 1e-8:
        outline = outline[:-1]
    check_loop(outline)
    if signed_area(outline) < 0:
        outline = outline[::-1]
    bottom, top = vertices[:, 0].min(), vertices[:, 0].max()
    if not bottom < z < top:
        raise ValueError("Choose a slice between the ends of the existing mesh.")
    low = max([z-reach if z-reach > bottom else (z+bottom)/2]
              + [plane for plane in anchors if plane < z])
    high = min([z+reach if z+reach < top else (z+top)/2]
               + [plane for plane in anchors if plane > z])
    out = list(vertices)
    support = list(supported)

    def clip(plane, sign):
        kept, edge_ids = [], {}

        def cross(a, b):
            if vertices[a, 0] == plane:
                return a
            if vertices[b, 0] == plane:
                return b
            key = tuple(sorted((a, b)))
            if key not in edge_ids:
                p, q = vertices[list(key)]
                fraction = (plane-p[0])/(q[0]-p[0])
                v = np.clip(p+(q-p)*fraction, np.minimum(p, q), np.maximum(p, q))
                v[0] = plane
                edge_ids[key] = len(out)
                out.append(v)
                support.append(bool(supported[a] and supported[b]))
            return edge_ids[key]

        for face in faces:
            polygon = []
            for a, b in zip(face, np.roll(face, -1)):
                a_in = sign*(vertices[a, 0]-plane) >= 0
                b_in = sign*(vertices[b, 0]-plane) >= 0
                if a_in:
                    polygon.append(a)
                if a_in != b_in:
                    polygon.append(cross(a, b))
            polygon = list(dict.fromkeys(polygon))
            kept.extend((polygon[0], polygon[i], polygon[i+1]) for i in range(1, len(polygon)-1))
        edges = Counter(tuple(sorted((a, b))) for face in kept
                        for a, b in zip(face, (face[1], face[2], face[0])))
        links = {}
        for (a, b), count in edges.items():
            if count == 1:
                links.setdefault(a, []).append(b)
                links.setdefault(b, []).append(a)
        if not links or any(len(neighbours) != 2 for neighbours in links.values()):
            raise ValueError("The existing mesh has no single closed contour at the edge of the remesh band.")
        ring = [min(links)]
        next_id = links[ring[0]][0]
        while next_id != ring[0] and len(ring) < len(links):
            prev = ring[-1]
            ring.append(next_id)
            next_id = next(v for v in links[next_id] if v != prev)
        if next_id != ring[0] or len(ring) != len(links):
            raise ValueError("The remesh band intersects several contours. Reduce the reach.")
        pts = np.asarray([out[i] for i in ring])
        check_loop(pts[:, 1:])
        return kept, ring if signed_area(pts[:, 1:]) > 0 else ring[::-1]

    kept_low, ring_low = clip(low, -1)
    kept_high, ring_high = clip(high, 1)
    drawn = list(range(len(out), len(out)+len(outline)))
    out.extend(np.column_stack((np.full(len(outline), z), outline)))
    support.extend([True]*len(outline))

    rebuilt = np.asarray(kept_low+kept_high+stitch(out, ring_low, drawn)+stitch(out, drawn, ring_high), dtype=int)
    used, mapped = np.unique(rebuilt, return_inverse=True)
    result = np.asarray(out)[used]
    rebuilt = mapped.reshape(rebuilt.shape)
    if not closed_mesh(result, rebuilt):
        raise ValueError("The contour could not be joined to a closed mesh.")
    visible = ((result >= lo) & (result <= hi)).all(axis=1)
    return result, rebuilt, np.asarray(support, dtype=bool)[used] & visible


def stitch(vertices, a, b):
    # Match phases by normalized arclength without dropping any seam vertices.
    def profile(ring):
        p = np.asarray([vertices[i][1:] for i in ring])
        p = np.vstack((p, p[0]))
        t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return p, t/t[-1]

    p, t = profile(a)
    samples = np.linspace(0, 1, 64, endpoint=False)
    ref = np.column_stack([np.interp(samples, t, p[:, d]) for d in range(2)])
    q, u = profile(b)
    query = (u[:-1, None]+samples) % 1
    compared = np.stack([np.interp(query, u, q[:, d]) for d in range(2)], axis=-1)
    phase = np.sum((compared-ref)**2, axis=(1, 2)).argmin()
    b = b[phase:]+b[:phase]
    _, u = profile(b)
    strip, sections = [], []
    i = j = 0
    while i < len(a) or j < len(b):
        sections.append((a[i % len(a)], b[j % len(b)]))
        if j == len(b) or (i < len(a) and t[i+1] <= u[j+1]):
            strip.append((a[i], a[(i+1) % len(a)], b[j % len(b)]))
            i += 1
        else:
            strip.append((a[i % len(a)], b[(j+1) % len(b)], b[j]))
            j += 1
    points = np.asarray(vertices)[sections][:, :, 1:]
    for fraction in (.1, .25, .5, .75, .9):
        try:
            check_loop((1-fraction)*points[:, 0]+fraction*points[:, 1])
        except ValueError as exc:
            raise ValueError("The transition between contours crosses or collapses.") from exc
    return strip

def contour_surface(contours):
    """Loft exact native XY rings and cap both ends on the outermost slices."""
    if len(contours) < 2:
        raise ValueError("Apply contours on at least two different slices.")
    vertices, rings, faces = [], [], []
    for z, trace in sorted(contours.items()):
        check_loop(trace)
        if signed_area(trace) < 0:
            trace = trace[::-1]
        rings.append(list(range(len(vertices), len(vertices)+len(trace))))
        vertices.extend(np.column_stack((np.full(len(trace), z), trace)))
    for a, b in zip(rings, rings[1:]):
        faces.extend(stitch(vertices, a, b))
    for ring, positive in ((rings[0], False), (rings[-1], True)):
        lookup = {tuple(vertices[i][1:]): i for i in ring}
        try:
            triangles = constrained_delaunay_triangles(Polygon(list(lookup)))
        except GEOSException as exc:
            raise ValueError("Could not close the mesh at an end contour.") from exc
        for polygon in triangles.geoms:
            coords = np.asarray(polygon.exterior.coords)[:3]
            face = [lookup[tuple(point)] for point in coords]
            faces.append(face if (signed_area(coords) > 0) == positive else face[::-1])
    vertices, faces = np.asarray(vertices), np.asarray(faces, dtype=int)
    if not closed_mesh(vertices, faces):
        raise ValueError("The drawn contours could not be joined into a closed mesh.")
    return vertices, faces, np.ones(len(vertices), dtype=bool)
