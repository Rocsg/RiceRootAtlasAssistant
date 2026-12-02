"""Conservative circular-edge tracking between independently detected anchors."""
import numpy as np
from scipy import ndimage as ndi

from .wizard_profile import timed


def _search(image, predicted, radius, reference=None, *, span=None, step=None):
    span = max(1, int(round(.085*radius))) if span is None else span
    step = max(1, int(round(span/3))) if step is None else step
    shifts = np.array([(y, x) for y in range(-span, span+1, step)
                       for x in range(-span, span+1, step)])
    if not np.any(np.all(shifts == 0, axis=1)):
        shifts = np.vstack((shifts, [0, 0]))
    theta = np.linspace(0, 2*np.pi, 96, endpoint=False)
    direction = np.array([np.cos(theta), np.sin(theta)])
    centers = predicted[None, :] + shifts
    c = centers.T[:, :, None]
    distance = max(1., .035*radius)
    inner = c + direction[:, None, :]*(radius-distance)
    outer = c + direction[:, None, :]*(radius+distance)
    valid = np.ones(inner.shape[1:], dtype=bool)
    for i, size in enumerate(image.shape):
        valid &= (inner[i] >= 0) & (inner[i] < size-1) & (outer[i] >= 0) & (outer[i] < size-1)
    shape = valid.shape
    values = ndi.map_coordinates(image, inner.reshape(2, -1), order=1, mode="constant").reshape(shape)
    values -= ndi.map_coordinates(image, outer.reshape(2, -1), order=1, mode="constant").reshape(shape)
    scores = np.full(len(centers), -np.inf)
    penalty = .03*reference if reference is not None else 0.
    for i in range(len(centers)):
        observed = values[i, valid[i]]
        if len(observed) >= 30:
            scores[i] = np.percentile(observed, 40) - penalty*np.sum(shifts[i]**2)/max(span**2, 1)
    i = int(np.argmax(scores))
    if not np.isfinite(scores[i]):
        return None
    return centers[i], float(scores[i]), int(valid[i].sum())


def _observe(volume, z, predicted, radius, reference=None):
    image = ndi.gaussian_filter(np.asarray(volume[z], dtype=np.float32), 1)
    return _search(image, predicted, radius, reference)


def partial_outline(image, center, radius, ellipse, predicted=None):
    """Compare visible edge support and continuity for a nominal-radius circle."""
    image = ndi.gaussian_filter(np.asarray(image, dtype=np.float32), 1)
    candidate = _search(image, center, radius)
    if candidate is None:
        return None
    candidate = _search(image, candidate[0], radius)
    if candidate is None:
        return None
    span = max(1, int(round(.025*radius)))
    candidate = _search(image, candidate[0], radius, span=span, step=1)
    if candidate is None:
        return None
    found, score, visible = candidate
    dynamic = float(np.percentile(image[::5, ::5], 99) - np.percentile(image[::5, ::5], 5))
    if not np.isfinite(dynamic) or score <= max(1.e-8, .05*dynamic):
        return None
    if ellipse is not None:
        c, radii, axes, _ = ellipse
        theta = np.linspace(0, 2*np.pi, 96, endpoint=False)
        vectors = axes @ (radii[:, None] * np.array([np.cos(theta), np.sin(theta)]))
        lengths = np.linalg.norm(vectors, axis=0)
        directions = vectors / lengths
        distance = max(1., .035*radius)
        inner = c[:, None] + directions*(lengths-distance)
        outer = c[:, None] + directions*(lengths+distance)
        valid = np.ones(len(theta), dtype=bool)
        for i, size in enumerate(image.shape):
            valid &= ((inner[i] >= 0) & (inner[i] < size-1)
                      & (outer[i] >= 0) & (outer[i] < size-1))
        if valid.sum() >= 30:
            values = ndi.map_coordinates(image, inner[:, valid], order=1, mode="constant")
            values -= ndi.map_coordinates(image, outer[:, valid], order=1, mode="constant")
            ellipse_score = float(np.percentile(values, 40))
            if score <= max(ellipse_score*1.1, ellipse_score + .01*dynamic):
                if (predicted is None or score < .8*ellipse_score
                        or np.linalg.norm(c-predicted) <=
                        np.linalg.norm(found-predicted) + .04*radius):
                    return None
    return found, np.array([radius, radius]), np.eye(2), visible/96


@timed("stake.circular_track")
def follow(volume, first, second, nominal_radius, *, progress=None, voxel_um=None,
           gaps=None, previews=None, rescue=None, spacing=50, advance=lambda _: None):
    """Track a constant radius, optionally reacquiring along the measured trajectory."""
    from .stake_gap import reacquire, trajectory_preview
    report = progress or (lambda _: None)
    radii = np.array([first["radii"], second["radii"]], dtype=float)
    if (np.max(radii, axis=1).max() / np.min(radii, axis=1).min() > 1.3
            or np.any(radii < .8*nominal_radius) or np.any(radii > 1.2*nominal_radius)):
        report("Circular fallback rejected: anchor sizes or eccentricity are inconsistent.")
        return None
    radius = float(np.mean(radii))
    anchors = []
    for hit in (first, second):
        z = hit["z"]
        found = _observe(volume, z, hit["center"], radius)
        if found is None:
            report(f"Circular fallback rejected: insufficient visible boundary at Z={z}.")
            return None
        center, score, visible = found
        sample = np.asarray(volume[z, ::5, ::5], dtype=float)
        dynamic = float(np.percentile(sample, 99) - np.percentile(sample, 5))
        if not np.isfinite(dynamic) or score <= max(1e-8, .05*dynamic):
            report(f"Circular fallback rejected: low boundary contrast at Z={z} ({score:.2f}).")
            return None
        anchors.append((z, center, score, visible))
    (a, c1, s1, _), (b, c2, s2, _) = anchors
    reference = min(s1, s2)
    slope = (c2-c1)/(b-a)
    hits = {a: c1}
    report(f"Circular fallback: radius={radius:.1f} voxels; anchor edge scores "
           f"{s1:.1f}, {s2:.1f}; step={spacing} slices.")

    def walk(start, end, lower, upper):
        z, center, velocity = start, hits[start], slope.copy()
        last_reported = start
        advance(lower)
        while z != end:
            advance(lower+(upper-lower)*abs(z-start)/abs(end-start))
            next_z = z + int(np.clip(end-z, -spacing, spacing))
            predicted = center + velocity*(next_z-z)
            found = _observe(volume, next_z, predicted, radius, reference)
            if found is None or found[1] < .25*reference:
                if voxel_um is not None:
                    supported = set()
                    def observe(at, expected):
                        hit = _observe(volume, at, expected, radius, reference)
                        if hit is not None and hit[1] >= .25*reference:
                            center = hit[0]
                        elif rescue is not None and at != b:
                            center = rescue(at, expected, radius)
                            if center is not None:
                                supported.add(at)
                        else:
                            return None
                        if at == b and np.linalg.norm(center-c2) > .3*radius:
                            return None
                        return center

                    measured = {}
                    def probe(at, expected):
                        measured[at] = observe(at, expected)
                        return measured[at]

                    pair, endpoint = reacquire(z, end, next_z, hits, velocity, radius,
                                               voxel_um, spacing, probe, report)
                    if pair:
                        retry, confirm = pair
                        if supported.intersection(pair):
                            report(f"SegFormer2D supported circular stake reacquisition at Z={retry}, "
                                   f"confirmed at Z={confirm}.")
                        if gaps is not None:
                            gaps.append((z, retry))
                        hits.update((k, measured[k]) for k in pair)
                        velocity = (hits[confirm]-hits[retry])/(confirm-retry)
                        z, center = confirm, hits[confirm]
                        continue
                    if previews is not None and endpoint is not None:
                        previews.append((z, trajectory_preview(z, center, endpoint, [radius]*2,
                                                                [[1., 0.], [0., 1.]])))
                report(f"Circular fallback stopped at Z={next_z}: weak or insufficient visible edge.")
                return False
            next_center, score, visible = found
            if next_z == b and np.linalg.norm(next_center-c2) > .3*radius:
                report(f"Circular fallback rejected: tracked center disagrees with second anchor at Z={b}.")
                return False
            velocity = .85*velocity + .15*(next_center-center)/(next_z-z)
            z, center = next_z, next_center
            hits[z] = center
            if abs(z-last_reported) >= 500 or z == end:
                report(f"Circular fallback Z={z}: center Y={center[0]:.1f}, X={center[1]:.1f}; "
                       f"edge score={score:.1f}, visible rays={visible}/96.")
                last_reported = z
        advance(upper)
        return True

    if not walk(a, b, 0., .5):
        return None
    walk(a, 0, .5, .75)
    walk(b, len(volume)-1, .75, 1.)
    return radius, sorted((z, center) for z, center in hits.items())
