"""Verified, portable snapshot of the inference library, without training data."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from . import admin, disk_inventory, shared_model


def destination():
    root = disk_inventory.inventory_root()
    disks = [p for p in root.glob("SUNRICE_00_*")
             if disk_inventory.DISK_NAME.fullmatch(p.name) and not p.is_symlink()
             and os.path.ismount(p)]
    if len(disks) != 1:
        raise ValueError("Exactly one mounted SUNRICE_00 disk is required.")
    disk = disks[0]
    projects = disk/disk_inventory.PROJECTS
    folder = projects/".model-snapshots"
    if projects.is_symlink() or not projects.is_dir() or folder.is_symlink():
        raise ValueError(f"Missing or invalid project storage: {projects}")
    folder.mkdir(mode=0o770, exist_ok=True)
    if folder.stat().st_dev != disk.stat().st_dev or not os.path.ismount(disk):
        raise ValueError("SUNRICE_00 storage changed. Check the disk and retry.")
    return folder/"latest.zip"


def active_files(library):
    from . import (brush_segmentation, joint_segformer3d, junction_detectors, shoot_model,
                   stake_segformer3d, stake_training, t0_segmentation, tiller_surface)

    candidates = [module.checkpoint(library) for module in
                  (brush_segmentation, joint_segformer3d, stake_segformer3d,
                   t0_segmentation, tiller_surface)]
    candidates.append(t0_segmentation.checkpoint(library, kind="root_axes"))
    candidates.extend(junction_detectors.checkpoint(kind, library)
                      for kind in (*junction_detectors.KINDS, "joint_tissue"))
    candidates.extend(library/name for name in ("grain/model.pt", "grain-center/model.pt",
                                                "junction/head.json"))
    files = {path for path in candidates if path.is_file()}
    root = shared_model.active_path(library)
    if root:
        files.update((root, root.with_name("version.json")))
    shoot = library/"shoot-transition-b1"
    if (shoot/shoot_model.CHECKPOINT).is_file():
        files.add(shoot/shoot_model.CHECKPOINT)
    elif (shoot/"model.safetensors").is_file():
        files.update((shoot/"model.safetensors", shoot/"config.json"))
    stake = library/"stake-models"
    if (stake/"active.json").is_file():
        files.add(stake/"active.json")
        for key in {stake_training.active_id(library), stake_training.active_geometry_id(library)} - {None}:
            version = stake/"versions"/shared_model._key(key)
            files.update((version/"version.json", version/"templates.npz"))
            if (version/"segmenter.npy").is_file():
                files.add(version/"segmenter.npy")
            if (version/"segformer").is_dir():
                files.update((version/"segformer/config.json", version/"segformer/model.safetensors"))
    if not files:
        raise ValueError("No active models found in the shared library.")
    if (stake/"materials.json").is_file():
        files.add(stake/"materials.json")
    inventory = {}
    for path in sorted(files):
        info = path.stat()
        if not path.is_file() or not info.st_size or not path.resolve().is_relative_to(library):
            raise ValueError(f"Invalid model file: {path}")
        inventory[path.relative_to(library).as_posix()] = (info.st_ino, info.st_size, info.st_mtime_ns)
    return inventory


def save(library, progress):
    admin.require_admin()
    library = library.resolve(strict=True)
    inventory = active_files(library)
    target = destination()
    checksums = {}
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with ZipFile(stream, "w") as archive:
                for i, name in enumerate(inventory, 1):
                    progress(f"Saving {i}/{len(inventory)}: {name}")
                    digest = sha256()
                    with (library/name).open("rb") as source, archive.open(name, "w") as output:
                        while chunk := source.read(1024*1024):
                            digest.update(chunk)
                            output.write(chunk)
                    checksums[name] = digest.hexdigest()
                archive.writestr("snapshot.json", json.dumps({
                    "created": datetime.now().astimezone().isoformat(), "sha256": checksums}, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            progress("Verifying the saved models…")
            with ZipFile(temporary) as archive:
                if json.loads(archive.read("snapshot.json"))["sha256"] != checksums:
                    raise ValueError("Backup manifest verification failed.")
                for name, expected in checksums.items():
                    digest = sha256()
                    with archive.open(name) as source:
                        while chunk := source.read(1024*1024):
                            digest.update(chunk)
                    if digest.hexdigest() != expected:
                        raise ValueError(f"Verification failed: {name}")
            if inventory != active_files(library) or destination() != target:
                raise ValueError("Models or disk changed during backup. Please retry.")
            temporary.chmod(0o660)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return f"Verified {len(inventory)} files. Saved to {target}"
