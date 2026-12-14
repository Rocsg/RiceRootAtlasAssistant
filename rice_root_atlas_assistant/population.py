"""Portable population indexes. Plant source paths are relative to the plant folder."""
import json
import math
import os
import shutil
from contextlib import ExitStack
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .project import MANIFEST, _write_json, read_project, write_project
from .protocols import protocol_entries
from .tiff_properties import open_tiff, voxel_size_um


POPULATION = "population.json"
FIELDS = ("genotype", "condition", "replicate", "stage", "protocol")


def create_population(folder, *, images=None, excluded_folders=()):
    """Create (never overwrite) an index, and return it."""
    if images is not None:
        images, root = sibling_atlas_paths(images, folder)
        data = dict(type="population", version=2, image_folder=images.name, plants=[])
        if excluded_folders:
            data["import_excluded_folders"] = sorted(excluded_folders)
        with ExitStack() as undo:
            root.mkdir()
            undo.callback(root.rmdir)
            _write_json(root / POPULATION, data, create=True)
            undo.pop_all()
        return data
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    if (root / MANIFEST).exists():
        raise ValueError("A plant project already exists in this folder.")
    data = {"type": "population", "version": 1, "plants": []}
    _write_json(root / POPULATION, data, create=True)
    return data


def sibling_atlas_paths(images, destination):
    images, destination = Path(images).resolve(strict=True), Path(destination).absolute()
    if (not images.is_dir() or destination.parent.resolve() != images.parent
            or destination.name == images.name):
        raise ValueError("Choose a new folder alongside the images.")
    return images, images.parent / destination.name


def _project_path(root, relative):
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or PureWindowsPath(relative).drive or Path(relative).is_absolute()
            or ".." in Path(relative).parts):
        raise ValueError("Invalid plant project path.")
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("The plant project must be inside the population.")
    return path


def read_population(folder):
    """Read the index without loading plant projects or image volumes."""
    root = Path(folder).resolve()
    data = json.loads((root / POPULATION).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("type") != "population"
            or type(data.get("version")) is not int or data["version"] not in (1, 2)
            or not isinstance(data.get("plants"), list)):
        raise ValueError("Unknown population format or version.")
    if data["version"] == 2:
        name = data.get("image_folder")
        if not isinstance(name, str) or name in ("", ".", "..", root.name) or Path(name).name != name:
            raise ValueError("Invalid sibling folder name for images.")
    if "reference_threshold" in data:
        _threshold(data["reference_threshold"])
    ids, projects = set(), set()
    for plant in data["plants"]:
        if (not isinstance(plant, dict) or not isinstance(plant.get("id"), str)
                or not plant["id"].strip() or not isinstance(plant.get("metadata"), dict)):
            raise ValueError("Invalid plant record.")
        project = _project_path(root, plant.get("project"))
        if plant["id"] in ids or project in projects:
            raise ValueError("Duplicate plant identifier or plant project.")
        ids.add(plant["id"])
        projects.add(project)
        if data["version"] == 2:
            associated = plant.get("associated", {})
            if not isinstance(associated, dict):
                raise ValueError("Invalid associated acquisition list.")
            for role, relative in associated.items():
                extra = _project_path(root, relative)
                if role not in ("Junction_HR", "Lowarea_HR") or extra in projects:
                    raise ValueError("Invalid or duplicate associated acquisition.")
                projects.add(extra)
    return data


def plant_protocol(project):
    """Use the owning plant's protocol, including for associated HR acquisitions."""
    if project is None:
        return ""
    project = Path(project).resolve()
    for folder in project.parents:
        if (folder / POPULATION).is_file():
            relative = project.relative_to(folder).as_posix()
            for plant in read_population(folder)["plants"]:
                if relative in (plant["project"], *plant.get("associated", {}).values()):
                    return plant["metadata"].get("protocol") or ""
    return ""


def iodine_protocol(project):
    return any(entry["iodine"] is True for entry in protocol_entries(plant_protocol(project)))


def _threshold(value):
    if type(value) in (float, int):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError("The reference threshold must be a finite number.")


def set_reference_threshold(folder, value: float | None):
    """Set the population reference threshold, or remove it with None. Return the index."""
    root = Path(folder).resolve()
    data = read_population(root)
    if value is None:
        data.pop("reference_threshold", None)
    else:
        data["reference_threshold"] = _threshold(value)
    _write_json(root / POPULATION, data)
    return data


class SingleSlice(ValueError):
    """A plane is not an acquisition volume."""


def _shape(source, expected=None, *, header_only=False):
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Choose a TIFF file.")
    with open_tiff(source) as tif:
        if not tif.series:
            raise ValueError("TIFF file contains no image.")
        series = tif.series[0]
        shape = list(series.shape)
        if ("Y" in series.axes and "X" in series.axes
                and all(n == 1 for axis, n in zip(series.axes, shape) if axis not in "YXSC")):
            raise SingleSlice("Choose a grayscale TIFF stack, not a single slice.")
        if (len(shape) != 3 or min(shape) < 3 or series.dtype.kind not in "uif"
                or "S" in series.axes or (header_only and series.axes not in ("ZYX", "QYX", "IYX"))):
            raise ValueError("Choose a grayscale TIFF stack (Z, Y, X).")
        if expected is not None and shape != expected:
            raise ValueError("TIFF dimensions differ from the project.")
        # A readable header alone doesn't prove the pixel data are present.
        if series.is_multifile:
            raise ValueError("Choose a TIFF stack contained in a single file.")
        if header_only:
            return shape
        if series.dataoffset is None:
            for page in series.pages:
                if page is None:
                    raise ValueError("Missing TIFF data.")
                page.asarray()
        elif series.dataoffset + series.nbytes > source.stat().st_size:
            raise ValueError("Truncated TIFF data.")
    return shape


def indexed_folder(folder):
    from .disk_inventory import PROJECTS
    from .disk_projects import INDEX

    folder = Path(folder)
    return (folder.name == "projets" and folder.parent.parent.name == PROJECTS
            and (folder.parent / INDEX).is_file() and not (folder / POPULATION).exists())


def training_population(folder):
    if not indexed_folder(folder):
        return read_population(folder)
    from .disk_inventory import CampaignRef
    from .disk_projects import indexed_population

    campaign = Path(folder).parent
    disk = campaign.parent.parent
    return indexed_population(disk.parent, CampaignRef(disk.name, campaign.name))


def source_allowed(root, data, source):
    source = source.resolve()
    if data.get("disk_campaign"):
        from .disk_inventory import CampaignRef, PROJECTS
        if indexed_folder(root) and data["disk_campaign"] == root.parent.name:
            root = root.parent
        if root.parent.name != PROJECTS:
            raise ValueError("Attached population is outside its disk project folder.")
        disk = root.parent.parent
        return source.is_relative_to(CampaignRef(disk.name, data["disk_campaign"]).resolve(disk.parent))
    return (source.is_relative_to(root) or
            (data["version"] == 2 and source.is_relative_to(root.parent / data["image_folder"])))


def _portable_source(root, project, source, undo, data):
    """Reuse an internal TIFF or copy an external TIFF without overwriting."""
    if not source_allowed(root, data, source):
        if data.get("disk_campaign"):
            raise ValueError("Choose a TIFF inside the attached campaign.")
        dest = project / source.name
        if dest.exists() or dest.is_symlink():
            dest = project / f"{source.stem}-{uuid4().hex}{source.suffix}"
        with dest.open("xb") as out:
            undo.callback(dest.unlink, missing_ok=True)
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, out)
        source = dest
    return Path(os.path.relpath(source, project)).as_posix()


def _set_source(project, state, relative, undo, sizes):
    updated = dict(state, version=2, source=relative)
    if sizes:
        updated["voxel_size_um"] = sizes
    else:
        updated.pop("voxel_size_um", None)
    if updated == state:
        return
    manifest = project / MANIFEST
    backup = project / f"{manifest.stem}.avant-population-{uuid4().hex}.json"
    # write_project replaces the manifest atomically; this retains its exact bytes.
    with backup.open("xb") as out:
        undo.callback(backup.unlink, missing_ok=True)
        with manifest.open("rb") as stream:
            shutil.copyfileobj(stream, out)
    write_project(project, updated)
    undo.callback(os.replace, backup, manifest)


def _reject_links(directory, entries, *, omit=None):
    if any((Path(directory) / entry).is_symlink() for entry in entries):
        raise ValueError("The project to copy contains a symbolic link.")
    return [entry for entry in entries if Path(directory) / entry == omit]


def add_plant(folder, source, plant_id, metadata, *, replacement=None):
    """Import a TIFF or MANIFEST, optionally supplying a lost TIFF. Return the new record."""
    root = Path(folder).resolve()
    data = read_population(root)
    if not isinstance(plant_id, str) or not plant_id.strip() or not isinstance(metadata, dict):
        raise ValueError("Invalid identifier or descriptors.")
    plants = data["plants"]
    if any(p["id"] == plant_id for p in plants):
        raise ValueError("Plant identifier is already in use.")
    source = Path(source).resolve(strict=True)
    state = None
    old = None
    if source.name == MANIFEST:
        old = source.parent
        if root.is_relative_to(old):
            raise ValueError("Cannot import a project that contains the population.")
        state = read_project(old, preserve_legacy=True)
        image = ((old / state["source"]) if replacement is None else Path(replacement)).resolve()
    else:
        if replacement is not None:
            raise ValueError("A replacement TIFF requires a plant project.")
        image = source
    shape = _shape(image, None if state is None else state["shape"])
    sizes = voxel_size_um(image)

    with ExitStack() as undo:
        if old is not None and old.is_relative_to(root):
            project = old
            if any(_project_path(root, p["project"]) == old for p in plants):
                raise ValueError("Plant project is already registered.")
        else:
            project = root / f"plante-{uuid4().hex}"
            project.mkdir()
            undo.callback(shutil.rmtree, project)
            if old is not None:
                linked = data["version"] == 2 and source_allowed(root, data, image)
                shutil.copytree(old, project, dirs_exist_ok=True,
                                ignore=lambda directory, entries:
                                _reject_links(directory, entries, omit=image if linked else None))
                if image.is_relative_to(old) and not linked:
                    image = project / image.relative_to(old)
        relative = _portable_source(root, project, image, undo, data)
        if state is None:
            write_project(project, dict(version=2, source=relative, shape=shape, axes="ZYX",
                                        **({"voxel_size_um": sizes} if sizes else {}),
                                        talles=[], racines=[], brouillon=None), create=True)
        else:
            _set_source(project, state, relative, undo, sizes)
        plant = dict(id=plant_id, project=project.relative_to(root).as_posix(), metadata=metadata)
        plants.append(plant)
        _write_json(root / POPULATION, data)
        undo.pop_all()
    return plant


def update_metadata(folder, plant_id, metadata):
    """Merge descriptors without dropping unrecognized fields; return the updated record."""
    root = Path(folder).resolve()
    data = read_population(root)
    if not isinstance(metadata, dict):
        raise ValueError("Invalid descriptors.")
    for plant in data["plants"]:
        if plant["id"] == plant_id:
            plant["metadata"].update(metadata)
            _write_json(root / POPULATION, data)
            return plant
    raise KeyError(plant_id)


def relocate_tiff(folder, project_folder, source):
    """Repair a registered project's TIFF link. Return the absolute internal TIFF Path."""
    root = Path(folder).resolve()
    data = read_population(root)
    project = (root / project_folder).resolve()
    if not any(_project_path(root, path) == project for p in data["plants"]
               for path in [p["project"], *p.get("associated", {}).values()]):
        raise ValueError("Plant project is not registered in this population.")
    state = read_project(project, preserve_legacy=True)
    image = Path(source).resolve()
    _shape(image, state["shape"])
    with ExitStack() as undo:
        relative = _portable_source(root, project, image, undo, data)
        _set_source(project, state, relative, undo, voxel_size_um(image))
        undo.pop_all()
    return (project / relative).resolve()
