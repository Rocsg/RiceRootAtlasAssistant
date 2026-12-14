"""Portable volume indexes and explicit in-place attachment of copied populations."""
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from . import admin
from .disk_inventory import CampaignRef, PROJECTS, _relative, scan_disks
from .population import POPULATION, _shape, read_population
from .project import ANNOTATION_FIELDS, MANIFEST, _write_json, write_project


INDEX = "volume-index.json"


def mounted_disk(disk):
    if disk.is_symlink() or not disk.is_mount():
        raise OSError(f"Disk is not mounted: {disk}")
    st = disk.stat()
    return st.st_dev, st.st_ino


def directory(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {path}")
    try:
        path.mkdir()
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        path.chmod(0o2770)
    return path


def read_index(folder):
    file = folder / INDEX
    if file.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {file}")
    if not file.exists():
        return []
    data = json.loads(file.read_bytes())
    if (not isinstance(data, dict) or data.get("version") != 1
            or not isinstance(data.get("volumes"), list)):
        raise ValueError(f"Invalid volume index: {file}")
    for path in data["volumes"]:
        if not isinstance(path, str):
            raise ValueError(f"Invalid volume path: {path}")
        _relative(path)
    return data["volumes"]


def publish_plan(disk, identity, plan, excluded, legacy=()):
    admin.require_admin()
    if mounted_disk(disk) != identity or plan.root.parent != disk:
        raise OSError("Disk changed during inventory.")
    ref = CampaignRef(disk.name, plan.root.name)
    ref.resolve(disk.parent)
    folder = directory(directory(disk / PROJECTS) / ref.campaign)
    ignored = {plan.root / p for p in excluded}
    old = set(read_index(folder))
    added = {p.relative_to(plan.root).as_posix() for p in plan.images if ignored.isdisjoint(p.parents)}
    volumes = sorted(old | added)
    _write_json(folder / INDEX, dict(version=1, volumes=volumes, last_excluded=excluded,
                                     legacy=dict(legacy)))
    (folder / INDEX).chmod(0o660)
    return volumes


def legacy_populations(disk):
    base = disk / PROJECTS
    if base.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {base}")
    if base.is_dir():
        for folder in sorted(base.iterdir()):
            if not folder.name.startswith(".") and not folder.is_symlink() and (folder / POPULATION).is_file():
                yield folder


def indexed_population(root, ref, *, issues=None):
    folder = ref.resolve(root, projects=True)
    plants = []
    fields = set(ANNOTATION_FIELDS) - {"junction_tiller_map", "joint_region_map"}
    for relative in read_index(folder):
        project = volume_project_name(relative)
        manifest = f"projets/{project}/{MANIFEST}"
        if not (folder / manifest).is_file():
            continue
        try:
            path = ref.resolve(root, projects=True, relative=manifest)
            state = json.loads(path.read_bytes())
            if not any(state.get(field) for field in fields):
                continue
            source = ref.resolve(root, relative=relative)
            if (path.parent / state["source"]).resolve() != source.resolve():
                raise ValueError(f"Project does not match indexed TIFF: {path}")
            plants.append(dict(id=relative, project=project, metadata={}))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if issues is None:
                raise ValueError(f"{manifest}: {exc}") from exc
            issues.append(f"{manifest}: {exc}")
    key = uuid5(NAMESPACE_URL, f"rice-atlas:volumes/{ref.disk}/{ref.campaign}").hex
    return dict(type="population", version=1, population_id=key, disk_campaign=ref.campaign, plants=plants)


def mounted_populations(root, *, individual=None):
    """Return population folders from the mounted project inventory and any scan issues."""
    folders, issues = [], []
    for disk in scan_disks(root):
        issues.extend(disk.issues)
        if disk.status in ("offline", "inventory unavailable"):
            continue
        try:
            folders.extend(legacy_populations(root / disk.name))
        except (OSError, ValueError) as exc:
            issues.append(str(exc))
        for campaign in disk.campaigns:
            if individual is not None:
                ref = campaign.ref
                try:
                    population = indexed_population(root, ref, issues=issues)
                    if population["plants"]:
                        individual[population["population_id"]] = ref
                except FileNotFoundError:
                    pass
                except (OSError, ValueError) as exc:
                    issues.append(str(exc))
            if not campaign.populations:
                continue
            try:
                project = campaign.ref.resolve(root, projects=True)
            except (OSError, ValueError) as exc:
                issues.append(str(exc))
                continue
            folders.extend(project / "populations" / name for name in campaign.populations)
    return folders, issues


def _read_manifest(folder, relative):
    file = folder / _relative(relative) / MANIFEST if relative else folder / POPULATION
    if file.resolve(strict=True) != file:
        raise ValueError(f"Unexpected symbolic link: {file}")
    return file, file.read_bytes()


def match_population(folder, campaigns):
    """Only a whole population matching exactly one campaign can be attached."""
    data = read_population(folder)
    if data["version"] != 2 or not data["plants"]:
        raise ValueError("Automatic attachment requires a nonempty version 2 population.")
    disk = folder.parent.parent
    records = []
    for plant in data["plants"]:
        for rel in (plant["project"], *plant.get("associated", {}).values()):
            file, original = _read_manifest(folder, rel)
            state = json.loads(original)
            source = Path(state["source"])
            if data.get("disk_campaign"):
                base = disk / data["disk_campaign"]
                tail = (file.parent / source).resolve().relative_to(base)
            else:
                # v2 expresses paths relative to a sibling image_folder, not a basename search.
                base = folder.parent / data["image_folder"]
                tail = Path(os.path.normpath(file.parent / source)).relative_to(base)
            records.append((file, original, tail, state["shape"]))
    matches = []
    for campaign in campaigns:
        if data.get("disk_campaign") and campaign != data["disk_campaign"]:
            continue
        ref = CampaignRef(disk.name, campaign)
        paths = []
        for file, original, tail, shape in records:
            try:
                path = ref.resolve(disk.parent, relative=tail.as_posix())
                if _shape(path, header_only=True) != shape:
                    break
            except FileNotFoundError:
                break
            paths.append((file, original, path))
        else:
            matches.append((ref, paths))
    if len(matches) != 1:
        raise ValueError(f"{folder.name}: {len(matches)} complete matching campaigns; not attached.")
    return matches[0]


def attach_population(folder, campaigns, expected, identity):
    admin.require_admin()
    disk = folder.parent.parent
    if mounted_disk(disk) != identity:
        raise OSError("Disk changed before attachment.")
    pop, original_pop = _read_manifest(folder, None)
    ref, changes = match_population(folder, campaigns)
    if ref != expected:
        raise ValueError("The proposed association changed; rescan the disk.")
    data = json.loads(original_pop)
    if data.get("disk_campaign") == ref.campaign:
        return
    backup = directory(folder / (".before-disk-attachment-" + uuid4().hex))
    originals = [(file, original) for file, original, _ in changes] + [(pop, original_pop)]
    for file, original in originals:
        copy = backup / file.relative_to(folder)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(original)
    written = []
    try:
        updates = [(file, original, dict(json.loads(original), source=os.path.relpath(source, file.parent)))
                   for file, original, source in changes]
        for file, original, updated in updates + [(pop, original_pop, dict(data, disk_campaign=ref.campaign))]:
            if mounted_disk(disk) != identity or file.read_bytes() != original:
                raise OSError(f"Disk or manifest changed: {file}")
            _write_json(file, updated)
            written.append(file)
            file.chmod(0o660)
    except (ValueError, OSError):
        if mounted_disk(disk) == identity:
            for file in reversed(written):
                copy = backup / file.relative_to(folder)
                _write_json(file, json.loads(copy.read_bytes()))
                file.chmod(0o660)
        raise


def volume_project_name(relative):
    from hashlib import sha256
    return sha256(relative.encode()).hexdigest()


def open_volume_project(disk, campaign, relative):
    """Create only application files; leave the raw tree untouched."""
    mounted_disk(disk)
    ref = CampaignRef(disk.name, campaign)
    source = ref.resolve(disk.parent, relative=relative)
    root = ref.resolve(disk.parent, projects=True)
    if relative not in read_index(root):
        raise ValueError("Volume is not indexed.")
    project = directory(directory(root / "projets") / volume_project_name(relative))
    file = project / MANIFEST
    if not file.exists():
        try:
            write_project(project, dict(version=2, source=os.path.relpath(source, project),
                                        shape=_shape(source, header_only=True), axes="ZYX",
                                        talles=[], racines=[], brouillon=None), create=True)
            file.chmod(0o660)
        except FileExistsError:
            pass
    if file.is_symlink() or (project / json.loads(file.read_bytes())["source"]).resolve() != source:
        raise ValueError(f"Project does not match indexed source: {file}")
    return project
