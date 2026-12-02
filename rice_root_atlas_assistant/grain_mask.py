"""Rasterized grain geometry shared by training and volume rendering."""
import numpy as np

GRAIN_COLOR_MARGIN_UM = 500


def mesh_mask(vertices, faces, size):
    """Scan Z rays through the closed mesh using crossing parity."""
    shape = (size,)*3 if np.isscalar(size) else size
    mask = np.zeros(shape, dtype=bool)
    z = np.arange(shape[0])
    for a, b, c in vertices[faces]:
        low = np.maximum(0, np.floor(np.min([a[1:], b[1:], c[1:]], axis=0)).astype(int))
        high = np.minimum(shape[1:], np.ceil(np.max([a[1:], b[1:], c[1:]], axis=0)).astype(int)+1)
        if np.any(low >= high):
            continue
        u, v = b-a, c-a
        det = u[1]*v[2]-u[2]*v[1]
        if abs(det) < 1e-12:
            continue
        # A tiny offset avoids counting shared triangle edges twice.
        y, x = np.ogrid[low[0]:high[0], low[1]:high[1]]
        y, x = y+1.23e-6-a[1], x+2.17e-6-a[2]
        s, t = (y*v[2]-x*v[1])/det, (x*u[1]-y*u[2])/det
        i, j = np.nonzero((s >= 0) & (t >= 0) & (s+t < 1))
        crossing = a[0]+s[i, j]*u[0]+t[i, j]*v[0]
        mask[:, i+low[0], j+low[1]] ^= z[:, None] > crossing
    return mask


def exclude_near_triangle(valid, triangle, radius, *, inclusive=True):
    lo = np.maximum(0, np.ceil(triangle.min(axis=0)-radius).astype(int))
    hi = np.minimum(valid.shape, np.floor(triangle.max(axis=0)+radius).astype(int)+1)
    if np.any(hi <= lo):
        return
    slices = tuple(slice(a, b) for a, b in zip(lo, hi))
    region = valid[slices]
    if not region.any():
        return
    grid = np.ogrid[slices]
    a, b, c = triangle
    u, v = b-a, c-a
    normal = np.cross(u, v)
    area2 = normal @ normal
    radius2 = radius**2
    compare = np.less_equal if inclusive else np.less

    def dot(grid, vector):
        return sum(axis*value for axis, value in zip(grid, vector))

    if area2 > 0:
        rel = [axis-value for axis, value in zip(grid, a)]
        uu, uv, vv = u @ u, u @ v, v @ v
        pu, pv = dot(rel, u), dot(rel, v)
        s, t = vv*pu-uv*pv, uu*pv-uv*pu
        plane = dot(rel, normal)
        region[(s >= 0) & (t >= 0) & (s+t <= area2) & compare(plane**2, radius2*area2)] = False
    # Outside the projected triangle the closest point lies on one of its edges.
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end-start
        rel = [axis-value for axis, value in zip(grid, start)]
        length2 = edge @ edge
        fraction = np.clip(dot(rel, edge)/length2, 0, 1) if length2 else 0
        region[compare(sum((axis-fraction*value)**2 for axis, value in zip(rel, edge)), radius2)] = False


def display_mask(record, shape, *, cancelled):
    vertices = np.asarray(record["vertices_zyx"], dtype=float)
    faces = np.asarray(record["faces"], dtype=int)
    radius = GRAIN_COLOR_MARGIN_UM / record["voxel_um"]
    lo = np.maximum(0, np.floor(vertices.min(axis=0) - radius))
    hi = np.minimum(np.asarray(shape)-1, np.ceil(vertices.max(axis=0) + radius))
    if np.any(lo > hi):
        raise ValueError("The grain and its coloring margin are outside the volume.")
    # Keep the display grid near 0.1 mm without oversampling the scan.
    step = max(1, round(100 / record["voxel_um"]), int(np.ceil(np.max(hi-lo) / 255)))
    size = tuple(np.ceil((hi-lo)/step).astype(int) + 1)
    local = (vertices-lo)/step
    if cancelled.is_set():
        return None
    outside = ~mesh_mask(local, faces, size)
    for triangle in local[faces]:
        if cancelled.is_set():
            return None
        exclude_near_triangle(outside, triangle, radius/step, inclusive=False)
    return (~outside).astype(np.uint8)*255, lo, step
