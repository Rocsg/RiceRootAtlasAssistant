"""TensorBoard events and Second Exp specimen selection for shared models."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import isfinite
from numbers import Real
from pathlib import Path
from random import SystemRandom
from uuid import uuid4


_writer = ContextVar("training_event_writer", default=None)
VALIDATION_PREFIX = "Held-out validation plants: "


class TrainingDetail(str):
    """Transient epoch progress for verbose reporters, not the shared models panel."""


@contextmanager
def events(library, kind, progress):
    from tensorboardX import SummaryWriter

    folder = library/"tensorboard"/kind/uuid4().hex
    with SummaryWriter(logdir=str(folder), flush_secs=5) as writer:
        token = _writer.set(writer)
        try:
            if progress is not None:
                progress(f"TensorBoard: {folder}")
            yield
        finally:
            _writer.reset(token)


def logged_training(kind):
    def decorate(fn):
        @wraps(fn)
        def run(library, *args, **kwargs):
            with events(library, kind, kwargs.get("progress")):
                return fn(library, *args, **kwargs)
        return run
    return decorate


def scalars(step, **values):
    writer = _writer.get()
    if writer is not None:
        for key, value in values.items():
            if isinstance(value, Real) and isfinite(value):
                writer.add_scalar(key.replace("_", "/", 1), value, step)


def validation_names(names, report):
    names = sorted(names)
    text = ", ".join(names) if names else "none"
    report(f"{VALIDATION_PREFIX}{text}.")
    writer = _writer.get()
    if writer is not None:
        writer.add_text("validation/plants", text)


def second_exp(folder):
    return any("".join(c for c in part.lower() if c.isalnum()).endswith("secondexp")
               for part in Path(folder).parts)


def specimen(plant):
    return plant.split("/", 1)[0]


def draw_three(plants):
    plants = sorted(set(plants))
    # Keep at least one eligible specimen for training.
    return set(SystemRandom().sample(plants, 3)) if len(plants) >= 4 else set()
