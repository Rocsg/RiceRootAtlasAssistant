"""Read-only selection between DEV and official inference checkpoints."""
from functools import lru_cache
import logging
import os
from pathlib import Path
from pickle import UnpicklingError


log = logging.getLogger(__name__)


def official_library():
    path = os.getenv("RICE_ATLAS_INFERENCE_LIBRARY")
    return Path(path) if path else None


@lru_cache(maxsize=128)
def _compatible(path, validate, inode, size, mtime):
    try:
        validate(path)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, UnpicklingError) as exc:
        log.warning("Skipping unusable model %s: %s", path, exc)
        return False
    return True


def newest(local, official, validate):
    candidates = []
    for path in (local, official):
        if path is None:
            continue
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            log.warning("Cannot inspect model %s: %s", path, exc)
            continue
        candidates.append((path, info))
    # Stable ordering gives DEV priority in case of an exact timestamp tie.
    for path, info in sorted(candidates, key=lambda pair: pair[1].st_mtime_ns, reverse=True):
        if _compatible(path, validate, info.st_ino, info.st_size, info.st_mtime_ns):
            return path
    return None


def inference_file(library, relative, validate):
    local = library / relative
    official = official_library()
    if official is None:
        return local
    return newest(local, official / relative, validate) or local
