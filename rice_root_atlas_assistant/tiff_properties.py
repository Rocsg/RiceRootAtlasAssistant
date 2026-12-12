"""Physical sampling recorded in TIFF/ImageJ headers, without loading pixels."""
import math
import logging
import struct
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree

import tifffile


_UM = {"nm": .001, "um": 1., "micron": 1., "microns": 1., "micrometer": 1.,
       "micrometers": 1., "mm": 1000., "cm": 10000., "m": 1e6, "inch": 25400.}
DEFAULT_SETTINGS_UM = (10., 1000., 35.)
UNCALIBRATED_VOXEL_UM = 13.


def _unit(value):
    unit = str(value).strip().lower()
    for prefix in ("µ", "μ", "\\u00b5", "\\u03bc"):
        unit = unit.replace(prefix, "u")
    return _UM.get(unit)


def _positive(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if number > 0 and math.isfinite(number) else None


def _reconstruction_sizes(path, shape):
    named = path.stem + "_unireconstruction.xml"
    candidates = [p for p in (path.with_name(named), path.parent / "Z_Metadata" / named,
                               path.parent.parent / "Z_Metadata" / named) if p.is_file()]
    if not candidates:
        generic = path.with_name("unireconstruction.xml")
        if not generic.is_file():
            return {}
        if any(p != path and p.suffix.lower() in (".tif", ".tiff") for p in path.parent.iterdir()):
            raise ValueError(f"Ambiguous {generic}: multiple TIFFs. Use an acquisition-named XML.")
        candidates = [generic]
    if len(candidates) != 1:
        raise ValueError(f"Multiple reconstruction XML files match {path.name}.")
    root = ElementTree.parse(candidates[0]).getroot()
    volume = root.find("./conebeam/volume")
    node = volume.find("voxelSize") if volume is not None else None
    if root.tag != "unireconstruction" or node is None:
        raise ValueError(f"Missing reconstructed volume voxelSize in {candidates[0]}.")
    scale = _unit(node.get("unit", "mm"))
    sizes = {axis: _positive(node.get(axis.upper())) for axis in "xyz"}
    if scale is None or any(v is None or _positive(v * scale) is None for v in sizes.values()):
        raise ValueError(f"Invalid reconstruction voxel size in {candidates[0]}.")
    if len(set(sizes.values())) != 1:
        dims = volume.find("size")
        if dims is None or tuple(dims.get(axis) for axis in "ZYX") != tuple(map(str, shape)):
            raise ValueError(f"Cannot map anisotropic reconstruction axes to {path.name}.")
    return {axis: v * scale for axis, v in sizes.items()}


@contextmanager
def open_tiff(path):
    try:
        with tifffile.TiffFile(path) as tif:
            yield tif
    except (tifffile.TiffFileError, struct.error, EOFError) as exc:
        # Older tifffile versions do not derive TiffFileError from ValueError.
        raise ValueError(f"Invalid TIFF: {exc}") from exc


def voxel_size_um(path):
    with open_tiff(path) as tif:
        ij = tif.imagej_metadata or {}
        ij_scale = _unit(ij.get("unit", ""))
        tags = tif.pages[0].tags
        res_unit = tags.get("ResolutionUnit")
        xy_scale = {2: 25400., 3: 10000.}.get(res_unit.value if res_unit else None, ij_scale)
        sizes = {}
        for axis in ("X", "Y"):
            tag = tags.get(axis + "Resolution")
            if tag and xy_scale:
                num, den = tag.value
                size = _positive(xy_scale * den / num) if num else None
                if size is not None:
                    sizes[axis.lower()] = size
        spacing = _positive(ij.get("spacing"))
        if spacing and ij_scale and (z := _positive(spacing * ij_scale)):
            sizes["z"] = z
        if tif.ome_metadata:
            try:
                root = ElementTree.fromstring(tif.ome_metadata)
            except ElementTree.ParseError as exc:
                raise ValueError(f"Invalid OME-TIFF metadata: {exc}") from exc
            pixels = root.find("./{*}Image/{*}Pixels")
            if pixels is not None:
                for axis in "XYZ":
                    scale = _unit(pixels.get(f"PhysicalSize{axis}Unit", "um"))
                    size = _positive(pixels.get(f"PhysicalSize{axis}"))
                    if size is not None and scale is not None:
                        sizes[axis.lower()] = size*scale
        if len(sizes) < 3 and tif.series[0].axes in ("ZYX", "QYX", "IYX"):
            try:
                extra = _reconstruction_sizes(Path(path), tif.series[0].shape)
                if extra and any(not math.isclose(extra[k], v, rel_tol=.001) for k, v in sizes.items()):
                    raise ValueError("Reconstruction and TIFF voxel sizes disagree.")
                sizes = {**extra, **sizes}
            except (OSError, ValueError, ElementTree.ParseError) as exc:
                logging.getLogger(__name__).warning("Ignoring reconstruction metadata for %s: %s", path, exc)
        return sizes


def isotropic_voxel_um(sizes):
    values = [_positive(sizes.get(axis)) for axis in "xyz"]
    if any(value is None for value in values):
        return None
    mean = sum(values)/3
    rounded = round(mean, 6)
    if (not 1e-6 <= rounded <= 10000 or not math.isclose(mean, rounded, rel_tol=.001)
            or not math.isclose(min(values), max(values), rel_tol=.001)):
        return None
    return rounded


def prepare_calibration(state, sizes):
    """Migrate once; later manual spline settings remain authoritative."""
    updated = dict(state)
    if sizes:
        updated["voxel_size_um"] = sizes
    else:
        updated.pop("voxel_size_um", None)
    if not updated.get("physical_settings_v1"):
        settings = list(updated.get("spline_settings_um",
                                    (UNCALIBRATED_VOXEL_UM, *DEFAULT_SETTINGS_UM[1:])))
        value = isotropic_voxel_um(sizes)
        if value is not None:
            settings[0] = value
        settings[1] = DEFAULT_SETTINGS_UM[1]
        updated["spline_settings_um"] = settings
        updated["physical_settings_v1"] = True
    return updated
