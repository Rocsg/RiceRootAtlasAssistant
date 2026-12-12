"""Read-only, template-based detection of a single stake in an isotropic ZYX scan."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator, make_smoothing_spline
from scipy.optimize import least_squares
from scipy.signal import correlate

from . import stake_center
from .stake_gap import reacquire, record_gaps, trajectory_preview
from .wizard_profile import phase, timed


TRACK_STEP = 50


class StakeDetectionUncertain(ValueError):
    """Unconfirmed detections to display as previews, never as a mask."""
    def __init__(self, message, candidates=(), review_z=None):
        super().__init__(message)
        self.candidates = list(candidates)
        self.review_z = review_z


@dataclass
class _Example:
    patch: np.ndarray
    radius: float  # in scan voxels
    material: str
    index: int


def _examples(templates, voxel_um):
    examples = []
    for i, t in enumerate(templates):
        try:
            patch = np.asarray(t["patch"], dtype=float)
            radius = float(t["radius_um"]) / voxel_um
            material = t["material"]
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"Invalid stake template {i}: expected patch, radius_um and material.") from err
        if (patch.ndim != 2 or patch.shape[0] != patch.shape[1] or len(patch) < 3
                or not np.isfinite(patch).all() or np.ptp(patch) == 0
                or not np.isfinite(radius) or radius <= 0
                or not isinstance(material, str) or not material.strip()):
            raise ValueError(f"Invalid stake template {i}: check patch, radius_um and material.")
        examples.append(_Example(patch, radius, material, i))
    if not examples:
        raise ValueError("Provide at least one trained stake template.")
    return examples


def _kernel(example, stride):
    r = example.radius / stride
    d = np.arange(-int(1.5*r), int(1.5*r)+1)
    n = len(example.patch)
    coords = (n-1)/2 + d*n/(3*r)
    return ndi.map_coordinates(example.patch, np.meshgrid(coords, coords, indexing="ij"),
                               order=1, mode="nearest")


def _match(image, kernel, radius):
    """Zero-mean NCC over *observed* pixels; no synthetic edge at the scan border."""
    pad = int(.4*radius)
    a = np.pad(np.asarray(image, dtype=float), pad, constant_values=np.nan)
    valid = np.isfinite(a)
    if not valid.any():
        return None
    a[valid] -= a[valid].mean()
    a[~valid] = 0
    kernel = kernel - kernel.mean()
    n = kernel.size

    def box(a):
        return ndi.uniform_filter(a, size=kernel.shape, mode="constant") * n

    mask = valid.astype(float)
    count = box(mask)
    denom = np.maximum(1, count)
    sa = box(a)
    sk = correlate(mask, kernel, mode="same")
    var_a = box(a*a) - sa*sa/denom
    var_k = correlate(mask, kernel*kernel, mode="same") - sk*sk/denom
    usable = ((count >= .32*n) & (var_a > max(var_a.max(), 1.e-30)*1.e-10)
              & (var_k > max(var_k.max(), 1.e-30)*1.e-10))
    if not usable.any():
        return None
    cross = correlate(a, kernel, mode="same") - sa*sk/denom
    score = np.full(a.shape, -1.)
    score[usable] = np.clip(cross[usable]/np.sqrt(var_a[usable]*var_k[usable]), -1, 1)
    # Prefer a complete disk when a small fragment matches about as well.
    score *= .8 + .2*np.minimum(1, count/n)
    ij = np.unravel_index(score.argmax(), score.shape)
    peak = float(score[ij])
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    separate = (yy-ij[0])**2 + (xx-ij[1])**2 >= (1.5*radius)**2
    if peak < .48 or score[separate].max(initial=-1) > peak-.035:
        return None
    return np.array(ij)-pad, peak


def _outline(image, center, r):
    """Fit a robust conic to radial edge samples, ignoring missing/outlying rays."""
    theta = np.arange(64) * (2*np.pi/64)
    rays = np.array([np.cos(theta), np.sin(theta)])
    d = np.linspace(.48*r, 1.55*r, max(9, int(2.2*r)))
    coords = center[:, None, None] + rays[:, :, None]*d
    profile = ndi.map_coordinates(np.asarray(image, dtype=float), coords, order=1,
                                  mode="constant", cval=np.nan)
    edge = np.abs(np.diff(profile, axis=1))
    edge[~np.isfinite(edge)] = 0
    mid = (d[:-1] + d[1:])/2
    k = (edge * np.exp(-.5*((mid/r-1)/.4)**2)).argmax(axis=1)
    strength = edge[np.arange(len(k)), k]
    keep = (strength > .12*np.percentile(strength, 85)) & (strength > 0)
    if keep.sum() < 24:
        return None
    y, x = rays[:, keep]*mid[k[keep]]/r

    # Center and symmetric quadratic form in nominal-radius units.
    def residual(p):
        u, v = y-p[0], x-p[1]
        return p[2]*u*u + 2*p[3]*u*v + p[4]*v*v - 1

    def objective(p):
        # A short arc alone admits ellipses with very distant centers. Use
        # the template center/size as a weak prior when the disk is clipped.
        prior = (1-keep.mean())*(p - [0, 0, 1, 0, 1])
        return np.r_[residual(p), prior]

    p = least_squares(objective, [0, 0, 1, 0, 1], loss="soft_l1",
                      f_scale=max(.04, .5/r), max_nfev=60).x
    vals, axes = np.linalg.eigh([[p[2], p[3]], [p[3], p[4]]])
    inliers = np.abs(residual(p)) < max(.15, 1.8/r)
    coverage = inliers.sum()/len(theta)
    if (coverage < .36 or np.linalg.norm(p[:2]) > .5 or vals[0] < 1/1.65**2
            or vals[1] > 1/.48**2):
        return None
    radii = r/np.sqrt(vals)
    if coverage < .6 and (max(radii) > r + max(.3*r, 4)
                          or min(radii) < r - max(.28*r, 4)):
        return None
    return center + r*p[:2], radii, axes, coverage


@timed("stake.contour")
def _observe(volume, z, example, predicted=None, *, reasons=None):
    def failed(message):
        if reasons is not None:
            reasons.append(message)
        return None

    r = example.radius
    shape = np.array(volume.shape[1:])
    if r < 2 or r > min(shape):
        return failed(f"nominal radius {r:.1f} voxels is incompatible with the image")
    stride = max(1, int(r/12))
    if predicted is None:
        lo, hi = np.zeros(2, dtype=int), shape
    else:
        lo = np.maximum(0, np.floor(predicted-2.4*r).astype(int))
        hi = np.minimum(shape, np.ceil(predicted+2.4*r+1).astype(int))
    if np.any(hi <= lo):
        return failed("predicted search window is outside the image")
    image = volume[z, lo[0]:hi[0]:stride, lo[1]:hi[1]:stride]
    with phase("stake.template_match"):
        match = _match(image, _kernel(example, stride), r/stride)
    if match is None:
        return failed("template match was too weak or ambiguous")
    peak, score = match
    center = lo + peak*stride
    if predicted is not None and np.linalg.norm(center-predicted) > .85*r+1:
        return failed(f"candidate moved {np.linalg.norm(center-predicted):.1f} voxels "
                      f"from prediction (limit {.85*r+1:.1f})")
    lo = np.maximum(0, np.floor(center-1.6*r).astype(int))
    hi = np.minimum(shape, np.ceil(center+1.6*r+1).astype(int))
    section = volume[z, lo[0]:hi[0], lo[1]:hi[1]]
    with phase("stake.ellipse_fit"):
        fit = _outline(section, center-lo, r)
    outline_method = "ellipse"
    if np.any(center-r < 0) or np.any(center+r >= shape):
        from .stake_circle import partial_outline
        circular = partial_outline(section, center-lo, r, fit,
                                   None if predicted is None else predicted-lo)
        if circular is not None:
            fit = circular
            outline_method = "partial_circle"
    if fit is None:
        return failed("ellipse fit rejected the observed edge")
    c, radii, axes, coverage = fit
    return dict(z=z, center=c+lo, radii=radii, axes=axes, score=score,
                coverage=coverage, confidence=score*np.sqrt(coverage),
                outline_method=outline_method)


def _learned_outline(image, h, segmenter):
    """Validate the predicted silhouette against the independent geometric fit."""
    center, radii, axes = h["center"], h["radii"], h["axes"]
    r = np.sqrt(np.prod(radii))
    spacing = 3*r/49
    dy, dx = np.meshgrid((np.arange(49)-24)*spacing, (np.arange(49)-24)*spacing,
                         indexing="ij")
    coords = np.array([dy, dx]) + center[:, None, None]
    if any(c.min() < 0 or c.max() > n-1 for c, n in zip(coords, image.shape)):
        return False
    lo = np.floor(coords.min(axis=(1, 2))).astype(int)
    hi = np.ceil(coords.max(axis=(1, 2))).astype(int)+1
    patch = ndi.map_coordinates(image[lo[0]:hi[0], lo[1]:hi[1]], coords-lo[:, None, None],
                                order=1, output=np.float32)
    if not np.isfinite(patch).all():
        return False
    prob = np.asarray(segmenter(patch))
    if (prob.shape != patch.shape or prob.dtype.kind not in "fiu"
            or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1):
        return False
    mask = prob >= .5
    if not mask[24, 24] or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return False
    offsets = np.stack((dy, dx), axis=-1)
    def agrees(expected, minimum):
        return (mask & expected).sum() >= minimum*(mask | expected).sum()

    if not agrees(np.square((offsets @ axes)/radii).sum(axis=-1) <= 1, .75):
        return False
    points = offsets[mask]
    shift = points.mean(axis=0)
    if np.linalg.norm(shift) > .20*r:
        return False
    vals, basis = np.linalg.eigh(np.cov(points.T, bias=True))
    if vals.min() <= 0:
        return False
    # A uniformly filled ellipse has second moments a²/4, b²/4.
    fitted = 2*np.sqrt(vals)
    if not agrees(np.square(((offsets-shift) @ basis)/fitted).sum(axis=-1) <= 1, .90):
        return False
    h.update(center=center+shift, radii=fitted[::-1], axes=basis[:, ::-1])
    return True


@timed("stake.segformer")
def _neural_observe(volume, z, center, radii, predict, *, context=False):
    """Propose an ellipse from a local crop without relying on template matching."""
    radius = np.sqrt(np.prod(radii))
    d = (np.arange(49)-24)*(3*radius/49)
    offsets = np.stack(np.meshgrid(d, d, indexing="ij"), axis=-1)
    coords = offsets + center
    bounds = np.asarray(volume.shape[1:])-1
    inside = (coords >= 0) & (coords <= bounds)
    valid = inside.all(axis=-1)
    prior = np.linalg.norm(offsets, axis=-1) <= radius
    if (valid & prior).sum() < .6*prior.sum():
        return None
    coords = np.clip(np.where(inside, coords, center-offsets), 0, bounds)
    lo = np.floor(coords.min(axis=(0, 1))).astype(int)
    hi = np.ceil(coords.max(axis=(0, 1))).astype(int)+1
    patch = ndi.map_coordinates(volume[z, lo[0]:hi[0], lo[1]:hi[1]],
                                (coords-lo).transpose(2, 0, 1), order=1, output=np.float32)
    if not np.isfinite(patch).all() or np.ptp(patch[valid]) == 0:
        return None
    name = "segformer3d" if context else "segformer2d"
    prob = np.asarray(predict(volume, z, center, radius, valid) if context else predict(patch, valid))
    if prob.shape != patch.shape or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError(f"Invalid {name} stake probability map.")
    components, n = ndi.label(prob >= .6)
    if not n:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    mask = components == sizes.argmax()
    if (mask[[0, -1]].any() or mask[:, [0, -1]].any()
            or (mask & valid).sum() < .6*mask.sum()):
        return None
    points = offsets[mask]
    ratio = len(points)*(d[1]-d[0])**2/(np.pi*radius**2)
    if not .6 <= ratio <= 1.4:
        return None
    shift = points.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(points.T, bias=True))
    if np.linalg.norm(shift) > .65*radius or values[0] <= 0:
        return None
    fitted = 2*np.sqrt(values)
    if np.any(np.abs(np.log(fitted/np.sort(radii))) > np.log(1.3)):
        return None
    ellipse = np.square(((offsets-shift) @ axes)/fitted).sum(axis=-1) <= 1
    agreement = (ellipse & mask & valid).sum()/max(1, ((ellipse | mask) & valid).sum())
    if agreement < .75:
        return None
    score = float(prob[mask & valid].mean())
    return dict(z=z, center=center+shift, radii=fitted, axes=axes, score=score,
                confidence=score, coverage=float(agreement), outline_method=name)


@timed("stake.spline")
def _smooth_track(hits, recovered, step, radius):
    zs = np.array(sorted(hits))
    if len(zs) == 1:
        z = zs[0]
        hit = hits[z]
        return [(int(z), hit["center"], hit["radii"], hit["axes"])], []
    order = [np.argsort(hits[z]["radii"]) for z in zs]
    centers = np.array([hits[z]["center"] for z in zs])
    log_radii = np.log([hits[z]["radii"][i] for z, i in zip(zs, order)])
    bases = {z: hits[z]["axes"][:, i] for z, i in zip(zs, order)}
    values = np.column_stack((centers, log_radii))

    def deviation(delta):
        return np.maximum(np.linalg.norm(delta[..., :2], axis=-1)/(.22*radius),
                          np.max(np.abs(delta[..., 2:]), axis=-1)/np.log(1.22))

    score = np.zeros(len(zs))
    if len(zs) >= 3:
        span = zs[2:]-zs[:-2]
        fraction = ((zs[1:-1]-zs[:-2])/span)[:, None]
        expected = values[:-2]+fraction*(values[2:]-values[:-2])
        score[1:-1] = deviation(values[1:-1]-expected)
        # Reject only isolated deviations bracketed by mutually consistent measurements.
        eligible = (span <= 2*step) & (deviation(values[2:]-values[:-2]) <= 2)
        rejected = [i for i in range(1, len(zs)-1)
                    if eligible[i-1] and score[i] > max(1., score[i-1], score[i+1])
                    and not any(z in recovered for z in range(zs[i-1]+1, zs[i+1]))]
    else:
        rejected = []
    keep = np.ones(len(zs), dtype=bool)
    keep[rejected] = False
    kept = zs[keep]
    stations = sorted(set(zs) | set(recovered))
    if len(kept) >= 5:
        # Express Z in tracking steps so the same flexibility applies at every pitch.
        weights = np.array([hits[z]["confidence"] for z in kept])
        fit = np.column_stack([make_smoothing_spline(kept/step, column, w=weights, lam=.5)(
            np.asarray(stations)/step) for column in values[keep].T])
    else:
        fit = PchipInterpolator(kept, values[keep], axis=0)(stations)
    rejected_z = [int(zs[i]) for i in rejected]
    for z in [*recovered, *rejected_z]:
        i = np.searchsorted(kept, z)
        lo, hi = kept[i-1:i+1]
        fraction = (z-lo)/(hi-lo)
        # Blend ellipse matrices, not angles (the principal axes have arbitrary signs).
        def matrix(k):
            radii = np.sort(hits[k]["radii"])
            return (bases[k]*np.square(radii)) @ bases[k].T
        _, bases[z] = np.linalg.eigh((1-fraction)*matrix(lo)+fraction*matrix(hi))
    geometry = [(int(z), row[:2], np.exp(row[2:][::-1]), bases[z][:, ::-1])
                for z, row in zip(stations, fit)]
    return geometry, rejected_z


def detect(volume, voxel_um, templates, *, margin_um=0., progress=None, segmenter=None, rescue=None,
           context_predictor=None, stabilize_center=False,
           advance=lambda _: None):
    """Return ``(stake.inside-compatible model, diagnostics)`` or raise ValueError.

    ``volume`` is a sliceable ZYX array; ``voxel_um`` is scalar isotropic pitch.
    Each example has ``patch`` (centered grayscale square spanning 3 nominal
    radii, pixel centers half a pixel inside the FOV), ``radius_um`` and
    ``material``. Positive margin expands both fitted semiaxes in micrometres.
    No input is modified. ``progress``, if supplied, receives status strings.
    Optional ``segmenter(raw_square)`` returns aligned foreground probabilities
    or None. Only complete 3-equal-area-radius crops with a compatible predicted
    silhouette refine accepted geometry; learning cannot extend coverage.

    Two global searches must agree on an example, first at 1/4 and 3/4
    depth, then at progressively inward and alternate depths if needed. If
    those searches fail, two nearby observations can seed a near-vertical track. Local
    measurements follow the stake in both Z directions, at most 50 slices
    apart under normal conditions. After a local failure the search can
    extend up to 40 mm along the track, requiring two compatible observations.
    A smoothing spline reconstructs short gaps and isolated centre/radius
    outliers between trusted observations. If the anchors cannot be connected,
    only the longest contiguous run tracked from the first anchor with confidence >= .60 at three or
    more stations is retained; otherwise detection abstains. ``missing_z``
    lists inclusive uncovered intervals. ``review_z`` is the first failed
    station visited, or the least confident measured slice. Confidence is a
    heuristic (NCC times square root of supported perimeter fraction), not a
    calibrated probability.
    """
    if (np.ndim(voxel_um) or not np.isfinite(voxel_um) or voxel_um <= 0
            or np.ndim(margin_um) or not np.isfinite(margin_um) or margin_um < 0):
        raise ValueError("Expected positive scalar voxel_um and non-negative scalar margin_um.")
    if len(volume.shape) != 3 or volume.shape[0] < 2 or min(volume.shape[1:]) < 3:
        raise ValueError("Expected a ZYX volume with two distinct anchor slices.")
    examples = _examples(templates, voxel_um)
    last = volume.shape[0]-1
    diag = dict(observations=[], notes=[], confidence=0.)

    def report(message):
        if progress is not None:
            progress(message)

    def observe_contour(z, example, expected=None, *, reasons=None):
        if context_predictor is not None and expected is not None:
            hit = _neural_observe(volume, z, expected, [example.radius]*2, context_predictor, context=True)
            if hit is not None and np.linalg.norm(hit["center"]-expected) <= .45*example.radius:
                return hit
        hit = _observe(volume, z, example, expected, reasons=reasons) if expected is not None else (
            _observe(volume, z, example, reasons=reasons))
        if context_predictor is not None and hit is not None and expected is None:
            refined = _neural_observe(volume, z, hit["center"], hit["radii"], context_predictor, context=True)
            if refined is not None and np.linalg.norm(refined["center"]-hit["center"]) <= .45*example.radius:
                return refined
        return hit

    best = None
    singles = []
    observed = {ex.index: {} for ex in examples}
    left, right = [], []
    depths = tuple(dict.fromkeys(last * numerator // 16 for numerator in (4, 6, 7, 5, 2)))
    sampled = {z for a in depths for z in (a, last-a)}
    searched = 0
    for inward in depths:
        outer = last-inward
        if left:
            where = "closer to the middle" if inward > left[-1] else "at another depth"
            report(f"No anchor pair yet; searching {where} at Z={inward}, {outer}.")
        left.append(inward)
        right.append(outer)
        for ex in examples:
            report(f"Searching Z={inward}, {outer} for {ex.material} (example {ex.index})")
            hits = observed[ex.index]
            for z in (inward, outer):
                why = []
                hit = observe_contour(z, ex, reasons=why)
                searched += 1
                advance(.15*searched/(2*len(depths)*len(examples)))
                if hit is None:
                    report(f"Z={z}: no unambiguous contour for {ex.material}: {why[0]}.")
                    continue
                hits[z] = hit
                singles.append((hit["confidence"], ex, hit))
                y, x = hit["center"]
                report(f"Z={z}: {ex.material} center Y={y:.1f}, X={x:.1f}; "
                       f"match={hit['score']:.2f}, edge coverage={hit['coverage']:.2f}, "
                       f"confidence={hit['confidence']:.2f} (heuristic), "
                       f"outline={hit['outline_method']}.")
            # Keep a valid outer anchor when only the other side needed a retry.
            for a in left:
                for b in right:
                    if a in hits and b in hits:
                        pair = hits[a], hits[b]
                        quality = (b-a, min(p["confidence"] for p in pair))
                        if best is None or quality > best[0]:
                            best = quality, ex, pair
        if best is not None:
            break
    central_seed = False
    if best is None:
        report("No distant anchor pair; looking for two compatible slices near the middle.")
        mid = last/2
        probes = sorted({round(last*i/64) for i in range(65)} - sampled,
                        key=lambda z: (abs(z-mid), z))
        # Try already observed contours as well as fresh slices.
        seeds = [(ex, hit) for _, ex, hit in sorted(
            singles, key=lambda item: (abs(item[2]["z"]-mid), -item[0]))]

        def nearby_pair(ex, seed):
            step = max(1, min(5, int(ex.radius/2)))
            for offset in (step, -step, 2*step, -2*step, 1, -1):
                z = seed["z"]+offset
                if not 0 <= z <= last:
                    continue
                hit = observe_contour(z, ex, seed["center"])
                if (hit is not None
                        and np.linalg.norm(hit["center"]-seed["center"]) <= .25*ex.radius
                        and np.max(np.abs(np.log(np.sort(hit["radii"]) /
                                                 np.sort(seed["radii"])))) <= np.log(1.3)):
                    return tuple(sorted((seed, hit), key=lambda h: h["z"]))
            return None

        for z in [None, *probes]:
            advance(.15)
            if z is not None:
                seeds = []
                for ex in examples:
                    hit = observe_contour(z, ex)
                    if hit is not None:
                        singles.append((hit["confidence"], ex, hit))
                        seeds.append((ex, hit))
                seeds.sort(key=lambda item: item[1]["confidence"], reverse=True)
            for ex, seed in seeds:
                pair = nearby_pair(ex, seed)
                if pair is not None:
                    best = None, ex, pair
                    central_seed = True
                    report(f"Found two nearby stake anchors at Z={pair[0]['z']}, {pair[1]['z']}; "
                           "initializing outward tracking vertically.")
                    break
            if best is not None:
                break
    if best is None:
        selected = [max(singles, key=lambda item: item[0])] if singles else []
        raise StakeDetectionUncertain(
            "Could not identify two compatible stake contours after trying other depths. "
            "No automatic mask was created; draw the two ellipses manually.",
            [_preview(ex, hit) for _, ex, hit in selected])
    _, ex, (first, second) = best
    a, b = first["z"], second["z"]
    diag.update(anchors=[a, b], anchor_fallback=len(left) > 1 or central_seed,
                material=ex.material, template_index=ex.index)
    hits = {a: first, b: second}
    recovered = {}
    gaps, previews = [], []
    slope = (second["center"]-first["center"])/(b-a)
    step = TRACK_STEP
    report(f"Selected {ex.material}, example {ex.index}; "
           f"following between anchors Z={a}, {b} with step {step} slices.")

    @timed("stake.walk")
    def walk(start, end, lower, upper):
        current = hits[start]
        velocity = np.zeros_like(slope) if central_seed and (end < a or end > b) else slope.copy()
        last_reported = start
        advance(lower)
        report(f"Following stake from Z={start} toward Z={end}.")
        while current["z"] != end:
            advance(lower+(upper-lower)*abs(current["z"]-start)/abs(end-start))
            dz = int(np.clip(end-current["z"], -step, step))
            z = current["z"] + dz
            predicted = current["center"] + velocity*dz
            if abs(z-last_reported) >= 500 or z == end:
                report(f"Following {ex.material}: Z={z}, target Z={end}.")
                last_reported = z
            why = []
            hit = hits.get(z) or observe_contour(z, ex, predicted, reasons=why)
            if hit is None or np.linalg.norm(hit["center"]-predicted) > ex.radius:
                sign = 1 if dz > 0 else -1
                resumed = False
                for extra in sorted({max(1, step//2), step}):
                    retry = z+sign*extra
                    if sign*(end-retry) <= 0:
                        continue
                    confirm = retry+sign*min(step, abs(end-retry))
                    report(f"Z={z}: trying to reacquire the stake at Z={retry}, then Z={confirm}.")
                    previous = current
                    confirmations = []
                    for target in (retry, confirm):
                        expected = previous["center"]+velocity*(target-previous["z"])
                        found = hits.get(target) or observe_contour(target, ex, expected, reasons=[])
                        if (found is None or found["confidence"] < .60
                                or np.linalg.norm(found["center"]-expected) > .45*ex.radius
                                or np.max(np.abs(np.log(np.sort(found["radii"]) /
                                                       np.sort(previous["radii"])))) > np.log(1.3)):
                            break
                        confirmations.append(found)
                        previous = found
                    if len(confirmations) == 2:
                        recovered[z] = current["z"], retry
                        report(f"Resumed tracking at Z={retry}; confirmed at Z={confirm}. "
                               f"Z={z} will be interpolated.")
                        for found in confirmations:
                            interval = found["z"]-current["z"]
                            velocity = .5*(velocity+(found["center"]-current["center"])/interval)
                            hits[found["z"]] = current = found
                        resumed = True
                        break
                if resumed:
                    continue
                stations = {}
                def observe(at, expected):
                    found = hits.get(at) or observe_contour(at, ex, expected, reasons=[])
                    if (found is None or found["confidence"] < .60
                            or np.linalg.norm(found["center"]-expected) > .65*ex.radius
                            or np.max(np.abs(np.log(np.sort(found["radii"]) /
                                                   np.sort(current["radii"])))) > np.log(1.3)):
                        found = (None if at in hits or rescue is None else
                                 _neural_observe(volume, at, expected, current["radii"], rescue))
                        if found is None:
                            return None
                    stations[at] = found
                    return found["center"]

                pair, endpoint = reacquire(current["z"], end, z,
                                           {k: h["center"] for k, h in hits.items()},
                                           velocity, ex.radius, voxel_um, step, observe, report)
                if pair:
                    retry, confirm = pair
                    if any(stations[k]["outline_method"] == "segformer2d" for k in pair):
                        report(f"SegFormer2D supported stake reacquisition at Z={retry}, confirmed at Z={confirm}.")
                    gaps.append((current["z"], retry))
                    hits.update((k, stations[k]) for k in pair)
                    velocity = (hits[confirm]["center"]-hits[retry]["center"])/(confirm-retry)
                    current = hits[confirm]
                    continue
                preview = trajectory_preview(current["z"], current["center"], endpoint,
                                             current["radii"].tolist(), current["axes"].tolist())
                if preview:
                    previews.append((current["z"], preview))
                reason = (why[0] if why else
                          f"anchor moved {np.linalg.norm(hit['center']-predicted):.1f} voxels "
                          f"from prediction (limit {ex.radius:.1f})")
                report(f"Stopped at Z={z}: {reason}; previous center "
                       f"Y={current['center'][0]:.1f}, X={current['center'][1]:.1f}, "
                       f"predicted Y={predicted[0]:.1f}, X={predicted[1]:.1f}, "
                       f"previous confidence={current['confidence']:.2f} (heuristic).")
                diag.setdefault("review_z", z)
                diag["notes"].append(
                    f"The stake could not be followed reliably at Z={z}; "
                    "tracking stopped there to avoid masking uncertain areas.")
                report(diag["notes"][-1])
                return False
            velocity = .5*(velocity + (hit["center"]-current["center"])/dz)
            hits[z] = current = hit
        advance(upper)
        return True

    connected = walk(a, b, .15, .55)
    walk(a, 0, .55, .65)
    if connected:
        walk(b, last, .65, .85)
    else:
        diag["preview_anchors"] = [_preview(ex, first), _preview(ex, second)]
        # Never hand disconnected nodes to stake.inside: it interpolates
        # between *every* consecutive pair, even across a long missing span.
        del hits[b]
        runs = [[]]
        for z in sorted(hits):
            if hits[z]["confidence"] >= .60:
                runs[-1].append(z)
            elif runs[-1]:
                runs.append([])
        runs = [run for run in runs if len(run) >= 3]
        from .stake_circle import follow
        circular_gaps, circular_previews = [], []
        def rescue_center(z, expected, radius):
            found = _neural_observe(volume, z, expected, [radius]*2, context_predictor or rescue,
                                    context=context_predictor is not None)
            return None if found is None else found["center"]

        tracked = follow(volume, first, second, ex.radius, progress=report,
                         voxel_um=voxel_um, gaps=circular_gaps, previews=circular_previews,
                         spacing=step,
                         rescue=rescue_center if rescue is not None or context_predictor is not None else None,
                         advance=lambda fraction: advance(.65+.2*fraction))
        if tracked is not None:
            radius, points = tracked
            axes = [[1., 0.], [0., 1.]]
            zz, centers = zip(*points)
            if stabilize_center:
                centers = stake_center.stabilize(zz, centers, voxel_um)
            nodes = [[int(z), *center.tolist()] for z, center in zip(zz, centers)]
            ellipses = [dict(z=z, axes=axes, radii=[radius+margin_um/voxel_um]*2)
                        for z, _ in points]
            lo, hi = nodes[0][0], nodes[-1][0]
            missing = [[i, j] for i, j in ((0, lo-1), (hi+1, last)) if i <= j]
            notes = ([f"Partial coverage: mask only Z={lo}–{hi}; "
                      + ", ".join(f"Z={i}–{j}" for i, j in missing) + " left unmasked."]
                     if missing else [])
            notes.append("Circular edge tracking: check the contour and plant contacts before confirming.")
            diag.pop("preview_anchors", None)
            diag.update(covered_z=[lo, hi], missing_z=missing, notes=notes,
                        review_z=min(max(diag["review_z"], lo), hi), method="circular_edge")
            record_gaps(diag, circular_gaps, circular_previews, nodes, report)
            advance(.99)
            return dict(nodes=nodes, axes=axes, radii=ellipses[0]["radii"],
                        ellipses=ellipses, material=ex.material, origin="wizard"), diag
        if not runs:
            raise StakeDetectionUncertain(
                f"{diag['notes'][0]} No reliable continuous section could be confirmed. "
                "The cyan contour is an unverified interpolation between two detections, "
                "not an automatic mask. "
                "Use the manual ellipse option to define the stake.",
                [_preview(ex, first), _preview(ex, second)], diag["review_z"])
        hits = {z: hits[z] for z in max(runs, key=lambda run: run[-1]-run[0])}
    lo, hi = min(hits), max(hits)
    missing = [[i, j] for i, j in ((0, lo-1), (hi+1, last)) if i <= j]
    diag.update(covered_z=[lo, hi], missing_z=missing)
    if missing:
        ranges = ", ".join(f"Z={i}–{j}" for i, j in missing)
        warning = f"Partial coverage: mask only Z={lo}–{hi}; {ranges} left unmasked."
        diag["notes"].insert(0, warning)
        report(warning)
    report(f"Preparing {len(hits)} measured ellipses for Z={lo}–{hi}.")
    advance(.85)
    diag["partial_circles"] = sum(h["outline_method"] == "partial_circle" for h in hits.values())
    report(f"Clipped-image circular fits: {diag['partial_circles']}/{len(hits)} stations; "
           f"nominal radius={ex.radius:.1f} voxels.")
    if diag["partial_circles"]:
        diag["notes"].append("Clipped circular contours use the template's nominal radius; "
                             "verify the diameter and nearby roots before confirming.")
    for i, (z, h) in enumerate(sorted(hits.items()), 1):
        h["learned"] = (h["outline_method"] != "segformer3d" and segmenter is not None
                        and _learned_outline(volume[z], h, segmenter))
        diag["observations"].append({k: h[k] for k in
                                     ("z", "score", "coverage", "confidence", "learned", "outline_method")})
        advance(.85+.12*i/len(hits))
    recovered_z = sorted(z for z, bounds in recovered.items() if all(k in hits for k in bounds))
    # Do not let a spline span an unmeasured gap: the mask interpolates between
    # the endpoints, while independently smoothing the measured portions.
    zs = np.array(sorted(hits))
    starts = sorted({max(p) for p in gaps if all(k in hits for k in p)})
    geometry, rejected = [], []
    for portion in np.split(zs, np.searchsorted(zs, starts).astype(int)):
        smooth, outliers = _smooth_track({z: hits[z] for z in portion},
                                        [z for z in recovered_z if portion[0] < z < portion[-1]],
                                        step, ex.radius)
        geometry.extend(smooth)
        rejected.extend(outliers)
    reconstructed = sorted(recovered_z + rejected)
    diag.update(recovered_z=recovered_z, rejected_z=rejected, reconstructed_z=reconstructed)
    if reconstructed:
        note = (f"Spline reconstructed {len(recovered_z)} missed and {len(rejected)} "
                f"outlier stations; review from Z={reconstructed[0]}.")
        diag["notes"].append(note)
        report(f"{note} Recovered Z={recovered_z}; rejected Z={rejected}.")
    accepted = {z: h for z, h in hits.items() if z not in rejected}
    diag["confidence"] = min(h["confidence"] for h in accepted.values())
    diag.setdefault("review_z", reconstructed[0] if reconstructed else
                    min(accepted, key=lambda z: accepted[z]["confidence"]))
    zz, centers, _, _ = zip(*geometry)
    if stabilize_center:
        centers = stake_center.stabilize(zz, centers, voxel_um,
                                         [accepted[z]["confidence"] if z in accepted else .25 for z in zz])
        report(f"Stabilized the automatic centerline with a {stake_center.MIN_RADIUS_UM/1000:g} mm "
               "discrete curvature radius limit.")
    nodes = [[z, *center.tolist()] for z, center in zip(zz, centers)]
    ellipses = [dict(z=z, radii=(radii+margin_um/voxel_um).tolist(), axes=axes.tolist())
                for z, _, radii, axes in geometry]
    record_gaps(diag, [p for p in gaps if all(k in hits for k in p)], previews, nodes, report)
    advance(.99)
    return dict(nodes=nodes, axes=ellipses[0]["axes"], radii=ellipses[0]["radii"],
                ellipses=ellipses, material=ex.material, origin="wizard"), diag


def detect_with_rescue(volume, voxel_um, baseline, templates, rescue, *, progress, advance,
                       segmenter=None):
    """Keep the original proposal if the hybrid would abandon any of its Z coverage."""
    geometry = None
    try:
        progress("Following the stake with the existing geometric detector.")
        with phase("stake.geometry_pass"):
            geometry = detect(volume, voxel_um, baseline, segmenter=segmenter, progress=progress,
                              advance=lambda fraction: advance(.45*fraction))
        if geometry[1]["covered_z"] == [0, volume.shape[0]-1]:
            return geometry
    except StakeDetectionUncertain as exc:
        progress(f"Geometric detection was inconclusive: {exc}")

    try:
        progress("Checking incomplete coverage with SegFormer2D support.")
        with phase("stake.hybrid_pass"):
            hybrid = detect(volume, voxel_um, templates, progress=progress, rescue=rescue,
                            advance=lambda fraction: advance(.45+.55*fraction))
    except StakeDetectionUncertain as exc:
        if geometry is None:
            raise
        progress(f"SegFormer2D-assisted detection was inconclusive; keeping the geometric proposal: {exc}")
        return geometry
    if geometry is not None:
        first, last = geometry[1]["covered_z"]
        lo, hi = hybrid[1]["covered_z"]
        if lo > first or hi < last:
            progress(f"Keeping geometric coverage Z={first}–{last}; the assisted result "
                     f"would lose part of that coverage (Z={lo}–{hi}).")
            return geometry
        if (lo, hi) == (first, last):
            progress("SegFormer2D did not extend coverage; keeping the geometric proposal.")
            return geometry
    return hybrid


def _preview(example, hit):
    z = int(hit["z"])
    axes, radii = hit["axes"].tolist(), hit["radii"].tolist()
    return dict(nodes=[[z, *hit["center"].tolist()]], axes=axes, radii=radii,
                ellipses=[dict(z=z, axes=axes, radii=radii)], material=example.material)
