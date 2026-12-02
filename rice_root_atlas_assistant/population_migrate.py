"""Move a population created inside its scan folder into a sibling atlas."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil

from .population import POPULATION, _reject_links, read_population, sibling_atlas_paths, source_allowed
from .project import MANIFEST, _write_json, read_project, write_project


BACKUP = ".avant-migration"


def migrate_population(folder, destination):
    """Move registered project directories with the application closed; return the new index."""
    images, atlas = sibling_atlas_paths(folder, destination)
    if atlas.exists() or atlas.is_symlink():
        raise FileExistsError(atlas)
    index = images / POPULATION
    data = read_population(images)
    if data["version"] != 1 or index.is_symlink():
        raise ValueError("Expected an in-place population without a symbolic-link index.")
    data.update(version=2, image_folder=images.name)
    projects = {}
    for plant in data["plants"]:
        name = plant["project"]
        old = images / name
        if (len(Path(name).parts) != 1 or name in (BACKUP, POPULATION)
                or old.is_symlink() or not (old / MANIFEST).is_file()):
            raise ValueError(f"Expected a direct plant subfolder to move: {old}")
        for directory, dirs, files in os.walk(old):
            _reject_links(directory, dirs + files)
        projects[old] = (atlas / old.name, read_project(old, preserve_legacy=True))

    for old, (new, state) in projects.items():
        source = (old / state["source"]).resolve(strict=True)
        if not source.is_file() or not source.is_relative_to(images):
            raise ValueError(f"Expected a TIFF inside the original population: {source}")
        rel = source.relative_to(images)
        owner = images / rel.parts[0]
        if owner in projects:
            source = projects[owner][0] / source.relative_to(owner)
        state["source"] = Path(os.path.relpath(source, new)).as_posix()

    with ExitStack() as undo:
        atlas.mkdir()
        undo.callback(atlas.rmdir)
        backup = atlas / BACKUP
        backup.mkdir()
        undo.callback(shutil.rmtree, backup)
        for old, (new, state) in projects.items():
            saved = backup / old.name
            saved.mkdir()
            os.link(old / MANIFEST, saved / MANIFEST)
            old.rename(new)
            undo.callback(new.rename, old)
            undo.callback(os.replace, saved / MANIFEST, new / MANIFEST)
            write_project(new, state)
            source = (new / state["source"]).resolve()
            if not source_allowed(atlas, data, source):
                raise ValueError(f"TIFF outside the migrated population: {source}")
        for new, state in projects.values():
            if not (new / state["source"]).is_file():
                raise ValueError(f"Missing TIFF after moving {new}")
        dest_index = atlas / POPULATION
        _write_json(dest_index, data, create=True)
        undo.callback(dest_index.unlink)
        read_population(atlas)
        index.rename(backup / POPULATION)
        undo.pop_all()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="In-place population folder (e.g. Images)")
    parser.add_argument("destination", type=Path, help="New sibling folder (e.g. Atlas)")
    args = parser.parse_args()
    try:
        data = migrate_population(args.folder, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Moved {len(data['plants'])} plant project(s) to {args.destination}.")


if __name__ == "__main__":
    main()
