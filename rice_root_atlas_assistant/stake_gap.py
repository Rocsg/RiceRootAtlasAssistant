"""Bounded reacquisition along the last measured stake trajectory."""
import numpy as np

from .wizard_profile import timed

MAX_GAP_UM = 40_000.


@timed("stake.reacquire")
def reacquire(z, end, failed_z, centers, velocity, radius, voxel_um, step, observe, report):
    """Return two measured stations or an unverified endpoint (never both)."""
    sign = 1 if end > z else -1
    limit = min(abs(end-z), int(MAX_GAP_UM/voxel_um))
    if limit <= abs(failed_z-z):
        return (), None
    stride = max(step, round(250/voxel_um))
    # A regression over recent measured centers is less noisy than the last step.
    history = sorted((k for k in centers if 0 <= sign*(z-k) <= 1500/voxel_um),
                     key=lambda k: abs(k-z))[:32]
    center = centers[z]
    if len(history) >= 3:
        offsets = np.asarray(history)-z
        velocity = (offsets @ np.array([centers[k]-center for k in history]))/(offsets @ offsets)
    terminal = z+sign*limit
    predict = lambda at: center+velocity*(at-z)
    report(f"Z={failed_z}: searching along the stake trajectory up to Z={terminal} (max 40 mm).")
    # Leave space for an independent confirmation inside the search limit.
    last_probe = limit-min(step, limit-abs(failed_z-z))
    distances = range(abs(failed_z-z)+step, last_probe, stride)
    for distance in (*distances, last_probe):
        if distance <= abs(failed_z-z):
            continue
        at = z+sign*distance
        check = at+sign*min(step, limit-distance)
        expected = predict(at)
        first = observe(at, expected)
        if first is None or np.linalg.norm(first-expected) > .65*radius:
            continue
        expected = first+velocity*(check-at)
        second = observe(check, expected)
        if second is not None and np.linalg.norm(second-expected) <= .30*radius:
            report(f"Reacquired stake at Z={at}, confirmed at Z={check}; "
                   f"Z={min(z, at)}–{max(z, at)} needs review (interpolated).")
            return (at, check), None
    report(f"Stake not reacquired through Z={terminal}; extrapolation is preview only.")
    return (), (terminal, predict(terminal))


def trajectory_preview(z, center, endpoint, radii, axes):
    if endpoint is None:
        return None
    other, predicted = endpoint
    nodes = sorted([[z, *center.tolist()], [other, *predicted.tolist()]])
    return dict(nodes=nodes, axes=axes, radii=radii,
                ellipses=[dict(z=node[0], axes=axes, radii=radii) for node in nodes])


def record_gaps(diag, gaps, previews, nodes, report):
    lo, hi = nodes[0][0], nodes[-1][0]
    gaps = sorted((min(a, b), max(a, b)) for a, b in gaps if lo <= min(a, b) < max(a, b) <= hi)
    previews = [p for z, p in previews if z in (lo, hi)]
    review = [(a+b)//2 for a, b in gaps]
    review.extend((p["nodes"][0][0]+p["nodes"][-1][0])//2 for p in previews)
    if gaps:
        note = ("Reacquired after a gap; check interpolated Z ranges before confirming: "
                + ", ".join(f"{a}–{b}" for a, b in gaps) + ".")
        diag["notes"].append(note)
        report(note)
    if previews:
        diag["notes"].append("Cyan extrapolation beyond the measured track is not part of the mask.")
    diag.update(bridged_z=gaps, tracking_previews=previews, gap_review_z=review)
