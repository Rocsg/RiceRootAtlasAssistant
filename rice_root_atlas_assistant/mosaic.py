"""Co-registered, physically sampled Fiji mosaics of reviewed root paths."""
from contextlib import ExitStack
from pathlib import Path
from shutil import disk_usage
from tempfile import mkdtemp

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile

from .anatomy import SECTION_HALF, RootContours, calibration_midpoint, inner_rim
from .core import sample_frames, straight_frames


def fire_lut():
    # ImageJ LutLoader's Fire control points (one every eight palette entries).
    rgb = bytes.fromhex("000000 00003d 010060 190082 3100a5 4900c0 6200dc 7a00e3 "
                        "9200d2 a200b5 ad0097 b8007a c3005d cf0e40 d92323 e53905 "
                        "f04f00 fc6500 ff7500 ff8500 ff9300 ffa100 ffaf00 ffbe00 "
                        "ffcd00 ffdb00 ffea00 fff823 ffff62 ffffa0 ffffdf ffffff")
    return np.array([np.interp(np.arange(256), np.arange(32)*8, c)
                     for c in np.frombuffer(rgb, np.uint8).reshape(-1, 3).T], np.uint8)


def section_labels(plane, valid, geometry, threshold, record):
    sy, sx, sr, ry, rx, rr = geometry
    y, x = np.indices(plane.shape)
    root = np.hypot(y-ry, x-rx)
    core = np.hypot(y-sy, x-sx) <= sr
    rim = record.get("inner_rim")
    fraction = rim["percent"]/100 if rim else inner_rim(plane, valid, geometry)[0]
    labels = np.zeros(plane.shape, np.uint8)
    cortex = (root <= rr*fraction) & ~core
    labels[cortex] = np.where(plane[cortex] <= threshold, 1, 5)
    for key, indices in record.get("annotations", {}).items():
        ids = np.asarray(indices, dtype=int)
        labels.flat[ids[cortex.flat[ids]]] = {"1": 1, "2": 5, "3": 0}[key]
    labels[(root <= rr) & (root > rr*fraction)] = 4
    labels[core & (root <= rr)] = 2
    # No separate endodermis is currently saved by the editor.
    labels[~valid] = 0
    return labels


def _distance(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _positions(length, pitch, reverse):
    positions = np.arange(int(np.floor(length/pitch+1e-8))+1)*pitch
    return np.maximum(0., length-positions) if reverse else positions


def _write_root(volume, root, scale, positions, raw, labels, threshold, references, tick):
    path, rows, cols = straight_frames(root["path"], sampled=True)
    frames = path, rows, cols
    h = SECTION_HALF
    stack = sample_frames(volume, frames, h)
    records = root.get("anatomy", {})
    model = RootContours(stack, h, calibration_midpoint(references) if references else None)
    while model.cursor < len(path):
        tick()
        model.scan(32)
    model.refit(records)
    dist = _distance(path)
    metric = path*scale
    arc = _distance(metric)
    index = np.interp(positions, arc, np.arange(len(path)))
    # Transport the transverse axes in physical space. Project back into the
    # editor's pixel frame for labels and paint, not into a reversed frame.
    tangents = np.gradient(metric, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    has_geometry = np.isfinite(model.raw).any() or any(r["dark_px"] is not None for r in records.values())
    y, x = np.mgrid[-h:h, -h:h]
    previous = None
    for z, location in enumerate(index):
        if z % 32 == 0:
            tick()
        i = int(np.rint(location))
        if previous != i:
            record = records.get(str(i), {})
            geometry = record["geometry"] if record else model.proposal(records, dist, i)[0]
            grid = path[i,:,None,None]+rows[i,:,None,None]*y+cols[i,:,None,None]*x
            valid = ((grid >= 0) & (grid <= (np.array(volume.shape)-1)[:,None,None])).all(axis=0)
            mask = (section_labels(stack[i], valid, geometry, record.get("threshold", threshold), record)
                    if record or has_geometry else np.zeros(valid.shape, np.uint8))
            previous = i
        lo = int(location)
        hi = min(lo+1, len(path)-1)
        t = location-lo
        center = (1-t)*path[lo] + t*path[hi]
        # Use the same transported basis as the annotations even for
        # anisotropic inputs (the two parallel transports may differ).
        normal = tangents[i]
        axis = cols[i]*scale
        axis -= normal*(axis @ normal)
        axis /= np.linalg.norm(axis)
        row = np.cross(normal, axis)
        offset = (row[:, None, None]*y*scale[1] + axis[:, None, None]*x*scale[2])/scale[:,None,None]
        grid = center[:,None,None]+offset
        raw[z] = map_coordinates(volume, grid, order=1, mode="constant")
        # Project along the physical tangent onto the saved section plane.
        n = np.cross(rows[i], cols[i])
        tangent = normal/scale
        projected = offset - tangent[:,None,None]*np.einsum("i,ijk->jk", n, offset)/(tangent @ n)
        uv = np.einsum("ai,ijk->ajk", [rows[i], cols[i]], projected)+h
        layer = map_coordinates(mask, np.round(uv, 8), order=0, mode="constant")
        layer[((grid < 0) | (grid > (np.array(volume.shape)-1)[:,None,None])).any(axis=0)] = 0
        labels[z] = layer


def export_mosaic(parent, volume, named_roots, sizes, threshold, references=None, *,
                  tip_first=False, progress=lambda name: None):
    selected = [(name, r) for name, r in named_roots if r.get("review", {}).get("path")]
    if not selected:
        raise ValueError("Check at least one root path before exporting.")
    if sizes and not all(sizes.get(k, 0) > 0 and np.isfinite(sizes[k]) for k in "zyx"):
        raise ValueError("Incomplete source voxel calibration: X, Y and Z are required.")
    scale = np.array([sizes[k] if sizes else 1. for k in "zyx"])
    positions = [_positions(_distance(np.asarray(r["path"])*scale)[-1], scale[0], tip_first)
                 for _, r in selected]
    side = 2*SECTION_HALF
    shape = (max(map(len, positions)), side, side*len(selected))
    dtype = volume.dtype
    if dtype not in (np.uint8, np.uint16, np.int16, np.float32):
        if not np.can_cast(dtype, np.float32, casting="safe"):
            raise ValueError(f"{dtype} cannot be exported to Fiji without losing intensity precision.")
        dtype = np.dtype(np.float32)
    if disk_usage(parent).free <= np.prod(shape)*(dtype.itemsize+1)+1024**2:
        raise ValueError("Not enough disk space for the two uncompressed mosaics.")
    info = ("Section 0: " + ("distal tip" if tip_first else "proximal end") +
            f"\nDefault anatomy threshold: {threshold:g}\nX tiles, left to right:\n" +
            "\n".join(f"{i*side}..{(i+1)*side-1}: {name} ({len(p)} sections)"
                      for i, ((name, _), p) in enumerate(zip(selected, positions))))
    meta = dict(axes="ZYX", unit="um" if sizes else "pixel", spacing=scale[0], Info=info)
    options = dict(imagej=True, resolution=(1/scale[2], 1/scale[1]), photometric="minisblack")
    lut = fire_lut()
    # Single-channel ImageJ reads the TIFF palette; IJMetadata also records
    # the original LUT and channel range for other readers.
    seg_meta = dict(meta, min=0., max=5., Ranges=(0., 5.), LUTs=[lut],
                    Info=info+"\nFire: 0 background/unreadable, 1 aerenchyma, 2 stele (central contour), "
                              "3 endodermis if resolved, 4 peripheral tissue, 5 cortical tissue.")
    with ExitStack() as cleanup:
        folder = Path(mkdtemp(prefix="verified-roots-", dir=parent))
        cleanup.callback(folder.rmdir)
        a, b = folder/"unrolled.tif", folder/"anatomy.tif"
        for file in (a, b):
            cleanup.callback(file.unlink, missing_ok=True)
        raw = tifffile.memmap(a, shape=shape, dtype=dtype, metadata=meta, **options)
        labels = tifffile.memmap(b, shape=shape, dtype=np.uint8, metadata=seg_meta,
                                 colormap=lut.astype(np.uint16)*257,
                                 **dict(options, photometric="palette"))
        for i, ((name, root), pos) in enumerate(zip(selected, positions)):
            region = np.s_[:len(pos), :, i*side:(i+1)*side]
            _write_root(volume, root, scale, pos, raw[region], labels[region], threshold,
                        references, lambda: progress(name))
        raw.flush()
        labels.flush()
        cleanup.pop_all()
    return folder
