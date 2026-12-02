"""Local diagnostic snapshots of a grain annotation at confirmation."""
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from .grain import xy_intersections
from .grain_diagnostic import write_target_review
from .grain_training import PATCH, PITCH_UM, mesh_mask, patch_origin, prepare_volume


def capture_root():
    return Path.home()/"Data"/"Tests"/"Trash"


def native_frames(volume, lo, hi, triangles, supported, limits):
    low, high = limits
    for z in range(lo[0], hi[0]):
        data = volume[z, lo[1]:hi[1], lo[2]:hi[2]]
        levels = np.clip((data.astype(np.float32)-low)/max(high-low, 1e-12), 0, 1)
        gray = np.rint(255*levels).astype(np.uint8)
        rgb = Image.fromarray(gray).convert("RGB")
        contour = rgb.copy()
        draw = ImageDraw.Draw(contour)
        ids, segments = xy_intersections(triangles, z)
        pixels = np.rint(segments-lo[1:]).astype(int)
        face_support = supported[ids]
        # Draw excluded faces first, so an adjacent supported segment stays visible.
        for i in np.argsort(face_support, kind="stable"):
            draw.line([tuple(p[::-1]) for p in pixels[i]],
                      fill=(0, 255, 255) if face_support[i] else (255, 190, 0))
        yield np.concatenate((np.asarray(rgb), np.asarray(contour)), axis=1)


def export_capture(volume, record, *, source, masks, noise, limits, screenshot, log, root=None):
    root = capture_root() if root is None else root
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="grain-validation-", dir=root))
    log(f"Grain validation diagnostic: {folder}")
    vertices = np.asarray(record["vertices_zyx"])
    faces = np.asarray(record["faces"])
    supported = np.asarray(record["supported"])
    pitch = record["voxel_um"]
    margin = 1000/pitch
    lo = np.maximum(0, np.floor(vertices.min(axis=0)-margin).astype(int))
    hi = np.minimum(volume.shape, np.ceil(vertices.max(axis=0)+margin).astype(int)+1)
    origin = patch_origin(vertices, PITCH_UM/pitch, PATCH)
    metadata = dict(captured_at=datetime.now(timezone.utc).isoformat(),
                    source=str(source), source_shape_zyx=list(volume.shape), native_origin_zyx=lo.tolist(),
                    native_stop_zyx=hi.tolist(), network_origin_native_zyx=origin.tolist(),
                    network_pitch_um=PITCH_UM, contrast_limits=list(map(float, limits)), annotation=record)
    (folder/"annotation.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    slices = tuple(slice(a, b) for a, b in zip(lo, hi))
    resolution = (1/pitch, 1/pitch)
    tifffile.imwrite(folder/"CT_natif.tif", volume[slices],
                     imagej=volume.dtype.name in {"uint8", "uint16", "int16", "float32"},
                     photometric="minisblack", resolution=resolution,
                     metadata={"axes": "ZYX", "spacing": pitch, "unit": "um"})
    z, y, x = hi-lo
    tifffile.imwrite(folder/"contour_natif_XY.tif",
                     native_frames(volume, lo, hi, vertices[faces], supported[faces].all(axis=1), limits),
                     shape=(int(z), int(y), int(2*x), 3), dtype=np.uint8,
                     imagej=True, photometric="rgb", resolution=resolution,
                     metadata={"axes": "ZYXS", "spacing": pitch, "unit": "um"})
    screenshot(folder/"vue_3D.png")
    state = dict(shape=volume.shape, grain_surface=record, tuteurs=masks, background_noise=noise)
    image, target, valid, patch_vertices = prepare_volume(volume, state, None, lambda: None,
                                                          require_supervision=False)
    tifffile.imwrite(folder/"patch_reseau.tif", np.stack((image, target, valid), axis=1, dtype=np.float32),
                     imagej=True, photometric="minisblack", resolution=(1/PITCH_UM, 1/PITCH_UM),
                     metadata={"axes": "ZCYX", "spacing": PITCH_UM, "unit": "um",
                               "Labels": ["Network CT", "Target", "Valid supervision"]*PATCH})
    write_target_review(folder/"contour_reseau_XY.tif", image, target, mesh_mask(patch_vertices, faces, PATCH), valid)
    extent_mm = np.round(np.ptp(vertices, axis=0)*pitch/1000, 3).tolist()
    log(f"Grain validation diagnostic complete: {folder}; mesh ZYX extents {extent_mm} mm; "
        f"native crop {lo.tolist()} to {hi.tolist()} (exclusive)")
    return folder
