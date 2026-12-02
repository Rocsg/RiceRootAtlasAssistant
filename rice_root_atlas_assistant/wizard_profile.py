"""Aggregate wall-clock timings for one wizard worker."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter


_active = ContextVar("wizard_profile", default=None)


@contextmanager
def phase(name):
    profile = _active.get()
    if profile is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        profile[name][0] += perf_counter()-started
        profile[name][1] += 1


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            with phase(name):
                return fn(*args, **kwargs)
        return run
    return decorate


def profile_run(stage, log, fn, *args, **kwargs):
    measurements = defaultdict(lambda: [0., 0])
    token = _active.set(measurements)
    started = perf_counter()
    status = "interrupted"
    try:
        result = fn(*args, **kwargs)
        status = "ok"
        return result
    finally:
        _active.reset(token)
        details = "; ".join(f"{key}={seconds:.3f}s/{count}"
                            for key, (seconds, count) in sorted(measurements.items()))
        log(f"PROFILE {stage} [{status}] total={perf_counter()-started:.3f}s "
            f"(nested, seconds/calls): {details}")
