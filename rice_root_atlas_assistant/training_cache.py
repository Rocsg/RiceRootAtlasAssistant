"""Population-local root tracking examples. No fallback to the model library."""
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import tifffile


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _label(value):
    text = re.sub(r"[^\w-]+", "_", value)[:48]
    return f"{text}-{fingerprint(value)[:12]}"


def archive_path(folder, record):
    digest = record["cache"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid root cache fingerprint.")
    return (folder/"training-cache"/_label(record["plant"])/_label(record["acquisition"])
            /"root-tracking"/("root-"+_label(record["organ"]))/(digest+".npz"))


def prepare_directory(folder, directory, *, shared):
    device = folder.stat().st_dev
    if shared and os.name == "posix" and device == Path("/").stat().st_dev:
        raise ValueError(f"Training cache on the system filesystem is disabled: {folder}")
    current = folder
    for part in directory.relative_to(folder).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Unexpected link in training cache: {current}")
        if not current.exists():
            current.mkdir(exist_ok=True)
            if os.name == "posix":
                current.chmod(0o2770)
        if current.stat().st_dev != device:
            raise ValueError(f"Cache must stay on the population disk: {current}")


@contextmanager
def volume_for_training(source, directory):
    try:
        volume = tifffile.memmap(source, mode="r")
    except ValueError:
        # Compressed TIFFs need a writable mapping. Never use the system temp dir.
        with NamedTemporaryFile(dir=directory, suffix=".raw") as scratch:
            yield tifffile.imread(source, out=scratch.name)
    else:
        yield volume


@contextmanager
def publish(destination):
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            if os.name == "posix":
                temporary.chmod(0o660)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def provenance(record, count):
    return np.asarray(json.dumps(dict(record, examples=count,
                                      created=datetime.now().astimezone().isoformat())))
