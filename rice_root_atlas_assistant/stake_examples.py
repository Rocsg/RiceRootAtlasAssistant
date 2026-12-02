"""Read-only extraction of calibrated, unmasked XY stake examples."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile

from . import shared_model
from .population import read_population, source_allowed
from .project import read_project
from .tiff_properties import DEFAULT_SETTINGS_UM, prepare_calibration, voxel_size_um


SIZE = 49
GRID = (np.arange(SIZE)-(SIZE-1)/2)*3/SIZE


@dataclass
class Example:
    plant: tuple
    project: str
    annotation: int
    z: int
    measured: bool
    material: str
    radius_um: float
    patch: np.ndarray
    mask: np.ndarray
    valid: np.ndarray | None = None


def accepted(model):
    """Legacy paired manual ellipses were saved only on acceptance. Never use tracks."""
    ellipses = model.get("ellipses")
    if model.get("uncertain") or not ellipses or any(
            e.get("uncertain") or e.get("validated", True) is not True for e in ellipses):
        return False
    return (model.get("validated") is True or
            ("origin" not in model and "validated" not in model and len(model["ellipses"]) == 2))


def sections(model, voxel_um=1.):
    """Measured knots plus at most three interior planes per consecutive pair."""
    nodes = np.asarray(model["nodes"], dtype=float)
    ellipses = model["ellipses"]
    if (len(ellipses) != len(nodes) or
            not np.array_equal(nodes[:, 0], [e["z"] for e in ellipses]) or
            not np.array_equal(nodes[:, 0], nodes[:, 0].astype(int))):
        raise ValueError("Stake ellipses must correspond to annotated integer Z planes.")
    matrices = []
    pad = model.get("margin_um", 0.)/model.get("voxel_um", voxel_um) if model.get("origin") == "wizard" else 0.
    for e in ellipses:
        axes = np.asarray(e["axes"])
        radii = np.asarray(e["radii"])-pad
        if not np.isfinite(radii).all() or min(radii) <= 0 or pad < 0:
            raise ValueError("Invalid physical stake margin or radii.")
        matrices.append((axes * np.square(radii)) @ axes.T)
    for i, (z, y, x) in enumerate(nodes):
        yield int(z), np.array([y, x]), matrices[i], True
        if i+1 == len(nodes):
            continue
        end = nodes[i+1, 0]
        for plane in np.unique(np.rint(np.linspace(z, end, 5)).astype(int)):
            if z < plane < end:
                w = (plane-z)/(end-z)
                yield int(plane), (1-w)*nodes[i, 1:]+w*nodes[i+1, 1:], (
                    (1-w)*matrices[i]+w*matrices[i+1]), False


def sample(image, center, matrix, spacing, *, include_valid=False):
    # Equal-area physical radius; sample a physically square field even for non-square pixels.
    radius = float(np.linalg.det(matrix)**.25 * np.sqrt(np.prod(spacing)))
    dy, dx = np.meshgrid(GRID*radius/spacing[0], GRID*radius/spacing[1], indexing="ij")
    coords = np.stack((dy+center[0], dx+center[1]))
    inv = np.linalg.inv(matrix)
    mask = inv[0, 0]*dy**2 + 2*inv[0, 1]*dy*dx + inv[1, 1]*dx**2 <= 1
    if mask.all() or not mask.any():
        return None
    valid = np.ones(mask.shape, dtype=bool)
    for i in range(2):
        valid &= (coords[i] >= 0) & (coords[i] <= image.shape[i]-1)
    if (np.count_nonzero(mask & valid) < .6*np.count_nonzero(mask)
            or not np.any(~mask & valid)):
        return None
    # Mirror missing context about the annotated center for template matching.
    # The reflected pixels are never treated as measured classifier targets.
    reflected = coords.copy()
    for i in range(2):
        outside = (coords[i] < 0) | (coords[i] > image.shape[i]-1)
        reflected[i, outside] = 2*center[i] - coords[i, outside]
        reflected[i] = np.clip(reflected[i], 0, image.shape[i]-1)
    patch = map_coordinates(image, reflected, order=1, output=np.float32, prefilter=False)
    if not np.isfinite(patch).all() or patch[valid].max() <= patch[valid].min():
        return None
    return (patch, mask, radius, valid) if include_valid else (patch, mask, radius)


def _projects(library, selected, check):
    records = shared_model.catalogue(library)
    for key in sorted(set(selected)):
        folder = Path(records[key]["folder"]).resolve()
        pop = read_population(folder)
        if pop.get("population_id") != key:
            raise ValueError(f"Population identity changed: {folder}")
        for plant in pop["plants"]:
            group = (key, plant["id"])
            for rel in [plant["project"], *plant.get("associated", {}).values()]:
                check()
                project = folder/rel
                state = read_project(project)
                models = [(i, m) for i, m in enumerate(state.get("tuteurs", [])) if accepted(m)]
                if models:
                    yield folder, pop, group, rel, state, models


def _annotation_key(group, rel, state, model):
    value = [group, rel, state["source"], model["nodes"], model["ellipses"], model.get("margin_um")]
    if "voxel_um" in model:
        value.append(model["voxel_um"])
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _overrides(library):
    path = library/"stake-models"/"materials.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _label(overrides, key, model):
    return (overrides.get(key, model.get("material")) or "unknown").strip().casefold() or "unknown"


def material_labels(library, selected):
    """Scan accepted annotations without opening TIFFs. Retagging never edits geometry."""
    overrides = _overrides(library)
    rows = []
    for folder, _, group, rel, state, models in _projects(library, selected, lambda: None):
        for i, model in models:
            key = _annotation_key(group, rel, state, model)
            rows.append((key, f"{folder.name} · {group[1]} · {rel} · stake {i+1}",
                         _label(overrides, key, model)))
    return rows


def save_material_labels(library, changes):
    from .project import _write_json
    labels = _overrides(library)
    labels.update({key: value.strip().casefold() or "unknown" for key, value in changes.items()})
    folder = library/"stake-models"
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder/"materials.json", labels)


def extract(library, selected, report, check):
    examples = []
    sources = {}
    overrides = _overrides(library)
    for folder, pop, group, rel, state, models in _projects(library, selected, check):
        source = (folder/rel/state["source"]).resolve()
        if not source_allowed(folder, pop, source):
            raise ValueError(f"TIFF outside the population: {source}")
        stat = source.stat()
        if sources.setdefault((stat.st_dev, stat.st_ino), group) != group:
            raise ValueError(f"Same raw TIFF registered under different plants: {source}")
        sizes = voxel_size_um(source)
        calibrated = prepare_calibration(state, sizes)
        fallback = calibrated.get("spline_settings_um", DEFAULT_SETTINGS_UM)[0]
        # A manual scalar calibration supersedes isotropic headers in the editor;
        # if the native pixels are rectangular, preserve their known physical aspect.
        xy = [sizes.get(axis) for axis in "yx"]
        if fallback <= 0 or not np.isfinite(fallback):
            raise ValueError(f"Invalid XY sampling: {source}")
        start = len(examples)
        skipped = partial = 0
        with tifffile.TiffFile(source) as tif:
            series = tif.series[0]
            if (list(series.shape) != state["shape"] or series.dtype.kind not in "uif"
                    or series.is_multifile or "S" in series.axes):
                raise ValueError(f"Raw grayscale stack does not match project: {source}")
            volume = None
            if len(series.pages) != series.shape[0] or series.pages[0].shape != series.shape[1:]:
                try:
                    volume = tifffile.memmap(source, series=0, mode="r")
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot read individual XY slices from TIFF: {source}. "
                        "The stack is neither directly memory-mappable nor stored as separate XY pages."
                    ) from exc
                if volume.shape != series.shape or volume.dtype != series.dtype:
                    raise ValueError(f"Memory-mapped TIFF does not match its series: {source}")
            for i, model in models:
                pitch = model.get("voxel_um", fallback) if model.get("origin") == "wizard" else fallback
                spacing = xy if all(xy) and not np.isclose(*xy, rtol=.001) else [pitch]*2
                if pitch <= 0 or not np.isfinite(pitch) or min(spacing) <= 0 or not np.isfinite(spacing).all():
                    raise ValueError(f"Invalid XY sampling: {source}")
                material = _label(overrides, _annotation_key(group, rel, state, model), model)
                for z, center, matrix, measured in sections(model, pitch):
                    check()
                    plane = volume[z] if volume is not None else series.pages[z].asarray()
                    data = sample(plane, center, matrix, spacing, include_valid=True)
                    if data is None:
                        skipped += 1
                        continue
                    patch, mask, radius, valid = data
                    partial += int(not valid.all())
                    examples.append(Example(group, rel, i, z, measured, material, radius, patch, mask, valid))
        report(f"{group[1]} · {rel}: {len(examples)-start} patches, "
               f"{partial} with reflected edge context; {skipped} skipped (edge, flat or invalid).")
    return examples
