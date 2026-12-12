"""Read observation journals only, without descending into acquisition directories."""
import json
from pathlib import Path
import re

from .disk_inventory import PROJECTS
from .vocabulary import fold, match_keyword


def _dirs(parent):
    if not parent.is_symlink() and parent.is_dir():
        yield from (p for p in parent.iterdir() if not p.is_symlink() and p.is_dir())


def _journals(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Select an existing project, journal or inventory campaign folder.")
    if folder.name == "journal":
        yield folder
        return
    bases = [folder]
    if folder.parent.name == PROJECTS:
        bases.extend(_dirs(folder / "projets"))
        for population in _dirs(folder / "populations"):
            bases.extend(_dirs(population / "projets"))
    for base in bases:
        journal = base / "journal"
        if journal.is_dir() and not journal.is_symlink():
            yield journal


def suggestions(folder, doc):
    records = {}
    stop = set("the and are with for dans avec une des les sur est par pour aux du de".split())
    for journal in _journals(Path(folder)):
        for path in sorted(journal.iterdir()):
            if path.suffix != ".json" or path.is_symlink() or not path.is_file():
                continue
            try:
                event = json.loads(path.read_bytes())
                if not isinstance(event, dict):
                    raise ValueError("Expected a journal event.")
                if event.get("action") != "observation":
                    continue
                text = event.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Expected observation text.")
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if match_keyword(text, doc)[1] is not None:
                continue
            words = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text)
            terms = [w for w in words if len(w) >= 3 and not w.isdigit() and fold(w) not in stop]
            if 1 < len(words) <= 6:
                terms.append(text.strip())
            counted = set()
            for term in terms:
                key = fold(term)
                if key not in counted and match_keyword(term, doc)[1] is None:
                    counted.add(key)
                    row = records.setdefault(key, [term, 0, text])
                    row[1] += 1
    return sorted(records.values(), key=lambda row: (-row[1], fold(row[0])))
