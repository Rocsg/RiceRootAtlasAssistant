"""Shared protocol descriptions and anatomy preview defaults."""
import json
from importlib.resources import files


CATALOG = json.loads(files(__package__).joinpath("protocols.json").read_text(encoding="utf-8"))


def protocol_entries(value):
    """Resolve whole labels only; custom descriptors remain valid population metadata."""
    if isinstance(value, str):
        for part in value.split("+"):
            label = part.strip().upper()
            if label in CATALOG:
                yield CATALOG[label]
