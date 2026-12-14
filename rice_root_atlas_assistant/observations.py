"""Publish independent events to a plant's journal."""
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .vocabulary import load_vocabulary, match_keyword


def append_observation(project, text, xyz, camera):
    if not text.strip():
        raise ValueError("An observation cannot be empty.")
    term, kind = match_keyword(text, load_vocabulary())
    return append_event(project, "observation", xyz=xyz, camera_3d=camera, text=text,
                        keyword=term, keyword_type=kind)


def append_event(project, action, **details):
    event = dict(version=1, action=action, id=uuid4().hex,
                 timestamp=datetime.now(timezone.utc).isoformat(), user=getpass.getuser(),
                 instance=os.environ.get("RICE_ATLAS_INSTANCE", "standard"), **details)
    journal = Path(project) / "journal"
    try:
        journal.mkdir()
    except FileExistsError:
        if journal.is_symlink() or not journal.is_dir():
            raise ValueError("The project journal is not a regular directory.")
    else:
        journal.chmod(0o2770)
    with NamedTemporaryFile(dir=journal, mode="w", encoding="utf-8") as tmp:
        json.dump(event, tmp, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o660)
        os.fsync(tmp.fileno())
        os.link(tmp.name, journal / (event["id"] + ".json"))
    return event
