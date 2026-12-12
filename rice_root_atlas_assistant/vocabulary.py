"""Versioned keyword dictionary. Only whole entries are translated."""
import json
from pathlib import Path
import re
import unicodedata


VOCABULARY = Path(__file__).with_name("vocabulary.json")
TYPES = ("Genotype", "Stage", "Protocol", "Observation")
VALUES = ("None", "Integer")


def fold(text):
    chars = unicodedata.normalize("NFD", text.casefold())
    return " ".join("".join(c for c in chars if not unicodedata.combining(c)).split())


def validate(doc):
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("entries"), list):
        raise ValueError("Unsupported vocabulary format.")
    seen = set()
    for i, row in enumerate(doc["entries"], 1):
        if (not isinstance(row, dict) or row.get("type") not in TYPES or row.get("value") not in VALUES
                or not isinstance(row.get("aliases"), list)):
            raise ValueError(f"Row {i}: invalid type, value or aliases.")
        for label in [row.get("term"), *row["aliases"]]:
            if not isinstance(label, str) or not fold(label):
                raise ValueError(f"Row {i}: a term or alias is empty.")
            if label.count("{n}") != int(row["value"] == "Integer"):
                raise ValueError(f"Row {i}: integer terms and their aliases need exactly one {{n}}.")
            key = fold(label)
            if key in seen:
                raise ValueError(f"Row {i}: duplicate term or alias: {label}")
            seen.add(key)
    return doc


def load_vocabulary():
    return validate(json.loads(VOCABULARY.read_text(encoding="utf-8")))


def match_keyword(text, doc):
    """Return canonical text and type, or the exact original input and no type."""
    key = fold(text)
    # Exact entries take precedence over a more general numeric template.
    for row in sorted(doc["entries"], key=lambda r: r["value"] == "Integer"):
        for label in [row["term"], *row["aliases"]]:
            parts = fold(label).split("{n}")
            match = re.fullmatch(r"([0-9]+)".join(map(re.escape, parts)), key)
            if match:
                return row["term"].replace("{n}", match[1]) if match.groups() else row["term"], row["type"]
    return text, None
