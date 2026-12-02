"""Disposable project-local cache for the fine 3D overview."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np

from .diagnostics import log


# Bump when fine downsampling or overview mask semantics change.
VERSION = 3


def source_stamp(source):
    stat = source.stat()
    return str(source.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def cached_overview(volume, masks, extend, *, cancelled, project, stamp, compute, noise=None):
    path = project / "cache" / "volume-3d-x3.npz"
    inputs = [VERSION, stamp, volume.shape, volume.dtype.str, masks, bool(masks and extend)]
    if masks and noise is not None:
        inputs.append(noise)
    key = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    member = key + ".npy"
    try:
        with ZipFile(path) as archive:
            if member in archive.namelist():
                with archive.open(member) as stream:
                    data = np.lib.format.read_array(stream, allow_pickle=False)
                if data.shape != tuple((n+2)//3 for n in volume.shape) or data.dtype != volume.dtype:
                    raise ValueError("dimensions ou type inattendus")
                log.info("Aperçu 3D ×3 chargé depuis le cache du projet.")
                return None if cancelled.is_set() else data
    except FileNotFoundError:
        pass
    except (OSError, BadZipFile, ValueError, EOFError) as error:
        log.warning("Cache 3D illisible, recalcul : %s", error)

    options = dict(noise=noise) if masks and noise is not None else {}
    data = compute(volume, masks, extend, cancelled=cancelled, **options)
    if data is None or cancelled.is_set():
        return None
    temp = None
    try:
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            np.savez(stream, **{key: data})
        if not cancelled.is_set():
            temp.replace(path)
            log.info("Aperçu 3D ×3 enregistré dans le projet.")
    except OSError as error:
        log.warning("Cache 3D non enregistré : %s", error)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return data
