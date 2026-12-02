"""Append-only structured records for shared-model training runs."""
from datetime import datetime
import json
from time import monotonic


class TrainingLog:
    def __init__(self, library, run_id):
        self.started = monotonic()
        folder = library/"entrainements"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder/(run_id+".jsonl")

    def write(self, event, **fields):
        record = dict(event=event, time=datetime.now().astimezone().isoformat(timespec="microseconds"),
                      elapsed_seconds=monotonic()-self.started, **fields)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line+"\n")
