"""Discover candidate plants before writing anything into an experiment."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from contextlib import ExitStack
from pathlib import Path

from .population import POPULATION, SingleSlice, _shape, sibling_atlas_paths
from .project import MANIFEST, read_project, write_project, _write_json
from .tiff_properties import voxel_size_um


@dataclass
class Candidate:
    source: Path
    identifier: str
    sizes: dict
    conflict: bool


@dataclass
class ScanPlan:
    root: Path
    counts: dict  # relative folder -> (importable TIFF volumes, immediate subfolders)
    images: list
    manifests: list
    errors: list

    @property
    def total(self):
        return len(self.images)

    @property
    def flagged(self):
        return {p for p, (files, dirs) in self.counts.items() if files >= 100 or dirs >= 100}

    @property
    def needs_review(self):
        return self.total > 1000 or bool(self.flagged)


def plan_experiment(folder):
    root = Path(folder).resolve()
    if (root / POPULATION).exists() or (root / MANIFEST).exists():
        raise ValueError("This folder is already a project. Use “Browse shared data…” → “Open another project…”.")
    plan = ScanPlan(root, {}, [], [], [])

    def report(error):
        plan.errors.append((Path(error.filename), str(error)))

    for dirname, dirs, names in os.walk(root, onerror=report):
        base = Path(dirname)
        if POPULATION in names:
            dirs.clear()
            continue
        if MANIFEST in names:
            dirs.clear()  # A plant's own derived images are not new acquisitions.
            plan.manifests.append(base)
            plan.counts[base.relative_to(root)] = (0, 0)
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (base / d).is_symlink())
        volumes = []
        for name in sorted(names):
            image = base / name
            if name.startswith(".") or image.suffix.lower() not in (".tif", ".tiff") or image.is_symlink():
                continue
            try:
                _shape(image, header_only=True)
            except SingleSlice:
                continue
            except (OSError, ValueError) as exc:
                plan.errors.append((image, f"{image} : {exc}"))
            else:
                volumes.append(image)
        plan.counts[base.relative_to(root)] = (len(volumes), len(dirs))
        plan.images.extend(volumes)
    return plan


def scan_experiment(folder):
    return scan_selected(plan_experiment(folder))


def scan_selected(plan, excluded=()):
    root = plan.root
    ignored = {root / path for path in excluded}
    def included(path):
        return path not in ignored and ignored.isdisjoint(path.parents)

    issues = [message for path, message in plan.errors if included(path)]
    images = {image for image in plan.images if included(image)}
    projects = defaultdict(list)
    for base in plan.manifests:
        if included(base):
            try:
                state = read_project(base)
                source = (base / state["source"]).resolve()
                if included(source):
                    projects[source].append(base / MANIFEST)
            except (OSError, ValueError) as exc:
                issues.append(f"{base.relative_to(root)} : {exc}")

    entries = []
    for image in sorted(images | projects.keys()):
        manifests = projects.get(image, ())
        try:
            if image not in images:
                _shape(image, header_only=True)
            sizes = voxel_size_um(image)
        except SingleSlice:
            continue
        except (OSError, ValueError) as exc:
            issues.append(f"{image} : {exc}")
            continue
        for source in manifests or (image,):
            name = source.parent.name if manifests else source.stem
            entries.append(Candidate(source, name, sizes, len(manifests) > 1))
    counts = Counter(entry.identifier for entry in entries)
    used = set()
    for entry in entries:
        name = entry.identifier
        if counts[name] > 1:
            rel = entry.source.relative_to(root)
            name = "/".join(rel.parent.parts if entry.source.name == MANIFEST else rel.with_suffix("").parts)
        ident, n = name, 1
        while ident in used:
            n += 1
            ident = f"{name} ({n})"
        entry.identifier = ident
        used.add(ident)
    return entries, issues


def acquisition_groups(images, entries):
    groups = {}
    for entry in entries:
        rel = entry.source.relative_to(images)
        if (len(rel.parts) < 3 or rel.parts[1] not in ("Archi", "Junction_HR", "Lowarea_HR")
                or entry.source.name == MANIFEST):
            raise ValueError(f"{rel}: expected layout: plant/Archi or plant/type_HR/stack.tif.")
        plant, role = rel.parts[:2]
        acquisitions = groups.setdefault(plant, {})
        if role in acquisitions:
            raise ValueError(f"{plant}: multiple {role} acquisitions.")
        acquisitions[role] = entry
    for plant, acquisitions in groups.items():
        if "Archi" not in acquisitions:
            raise ValueError(f"{plant}: missing Archi acquisition.")
    return groups


def create_linked_atlas(images, destination, groups, *, protocol="", excluded_folders=()):
    images, destination = sibling_atlas_paths(images, destination)
    if not groups:
        raise ValueError("Choose at least one plant.")
    with ExitStack() as undo:
        destination.mkdir()  # Never reuse or overwrite an existing atlas.
        undo.callback(destination.rmdir)
        data = dict(type="population", version=2, image_folder=images.name, plants=[])
        if excluded_folders:
            data["import_excluded_folders"] = sorted(excluded_folders)
        for plant, roles in groups.items():
            record = dict(id=plant, metadata={"protocol": protocol} if protocol else {}, associated={})
            for role, entry in roles.items():
                rel = entry.source.resolve().relative_to(images)
                if rel.parts[:2] != (plant, role):
                    raise ValueError("The acquisition does not match the plant.")
                project = destination / plant / role
                if not project.parent.exists():
                    project.parent.mkdir()
                    undo.callback(project.parent.rmdir)
                project.mkdir()
                undo.callback(project.rmdir)
                sizes = voxel_size_um(entry.source)
                write_project(project, dict(version=2, source=os.path.relpath(entry.source, project),
                    shape=_shape(entry.source, header_only=True), axes="ZYX", talles=[], racines=[],
                    brouillon=None, **({"voxel_size_um": sizes} if sizes else {})), create=True)
                undo.callback((project / MANIFEST).unlink)
                path = project.relative_to(destination).as_posix()
                if role == "Archi":
                    record["project"] = path
                else:
                    record["associated"][role] = path
            data["plants"].append(record)
        _write_json(destination / POPULATION, data, create=True)
        undo.pop_all()
