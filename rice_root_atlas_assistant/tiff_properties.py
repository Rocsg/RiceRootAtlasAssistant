"""Physical sampling recorded in TIFF/ImageJ headers, without loading pixels."""
import math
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


def voxel_size_um(path):
    with tifffile.TiffFile(path) as tif:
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
