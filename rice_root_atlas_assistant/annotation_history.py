"""Per-plant history for the annotations shown on population cards."""
from datetime import date

from .shoot_points import FIELD


HISTORY = "global_annotation_history"
COLUMNS = (("stake", "Tut.", "Tuteur"), ("t0", "T0", "T0"),
           ("tiller", "T.St.", "TillerStart"), ("junction", "Jon.", "Jonction"),
           ("roots", "Rac.", "Nb roots"), ("anatomy", "Anato", "Anatomie"))
MODES = {"Gen": "généré", "Cor": "corrigé", "Man": "manuel", "DD": "ancien Z global",
         "X": "absent", "?": "provenance inconnue", "Ver": "vérifié"}


def _anatomy(roots):
    rows = []
    for root in roots:
        review = root.get("review")
        checks = tuple(isinstance(review, dict) and review.get(k) is True
                       for k in ("stele", "contour", "aerenchyma"))
        rows.append((root.get("anatomy") or None, checks))
    return rows if any(record or any(checks) for record, checks in rows) else None


def _anatomy_mode(rows):
    return "Ver" if all(all(checks) for _, checks in rows) else "Gen"


def _values(state):
    talles, slot = state.get("talles", []), state.get("junction_slot")
    return dict(stake=state.get("tuteurs") or None,
                t0=talles[slot-1] if type(slot) is int and 1 <= slot <= len(talles) else None,
                tiller=state.get(FIELD) or None, legacy=state.get("shoot_transition"),
                junction=state.get("junction_mask"), roots=len(state.get("racines", [])),
                anatomy=_anatomy(state.get("racines", [])))


def updated_history(previous, state, modes):
    history = dict(previous.get(HISTORY, {}))
    before = _values(previous)
    for key, value in _values(state).items():
        if before[key] == value:
            continue
        last = history.get(key, {}).get("mode")
        if value is None:
            mode = "X"
        elif key == "legacy":
            mode = "DD"
        elif key == "anatomy":
            mode = _anatomy_mode(value)
        else:
            mode = modes.get(key, "Cor" if last in ("Gen", "Cor") else "Man")
        history[key] = dict(mode=mode, date=date.today().isoformat())
    return history


def validate_history(history):
    if not isinstance(history, dict):
        raise ValueError("Invalid global annotation history.")
    for record in history.values():
        if not isinstance(record, dict) or record.get("mode") not in MODES:
            raise ValueError("Invalid global annotation mode.")
        if not isinstance(record.get("date"), str):
            raise ValueError("Invalid global annotation date.")
        date.fromisoformat(record["date"])


def card_annotations(state):
    values, history = _values(state), state.get(HISTORY, {})
    columns = []
    for key, short, name in COLUMNS:
        record = history.get(key, {})
        if key == "tiller" and not values[key] and values["legacy"] is not None:
            mode, record = "DD", history.get("legacy", {})
        elif key == "roots" and (values[key] or record):
            mode = "Man"  # It counts validated paths, not automatic drafts.
        elif values[key] is None or (key == "roots" and not values[key]):
            mode = "X"
        elif key == "anatomy":
            mode = _anatomy_mode(values[key])
        else:
            mode = record.get("mode", "Man" if key == "tiller" else "?")
        day = date.fromisoformat(record["date"]).strftime("%d%m") if record else (
            "—" if mode == "X" else "?")
        columns.append((short, mode, day, name))
    return columns
