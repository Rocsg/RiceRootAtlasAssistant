"""Circular anatomy proposals in the coordinate system of one unrolled section."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, label, map_coordinates


SECTION_HALF = 36


def reference_level(volume, point):
    """Measure the median of a complete 5×5×5 cube in the original TIFF."""
    return float(np.median(reference_patch(volume, point)))


def reference_patch(volume, point):
    center = np.asarray(point, dtype=float)
    if not np.isfinite(center).all():
        raise ValueError("Cliquer sur un voxel valide.")
    center = np.rint(center)
    if np.any(center < 2) or np.any(center >= np.asarray(volume.shape)-2):
        raise ValueError("Choisir un point à au moins deux voxels du bord du TIFF.")
    patch = volume[tuple(slice(i-2, i+3) for i in center.astype(int))]
    if not np.isfinite(patch).all():
        raise ValueError("Le cube de mesure contient des voxels non valides.")
    return patch


def calibration_midpoint(references):
    if (not isinstance(references, dict) or set(references) != {"background", "water"}
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in references.values())
            or references["water"] <= references["background"]):
        raise ValueError("The water reference must be brighter than the background.")
    return .5*references["background"] + .5*references["water"]


def _clusters(mask):
    regions, _ = label(mask, structure=np.ones((3, 3), bool))
    keep = np.bincount(regions.ravel()) >= 3
    keep[0] = False
    return keep[regions]


def xylem_preview(plane, valid, geometry, references, *, cavitated=True, iodinated=True):
    """Propose dark and bright clusters in the stele only."""
    midpoint = calibration_midpoint(references)
    water = references["water"]
    sy, sx, sr = geometry[:3]
    y, x = np.ogrid[:plane.shape[0], :plane.shape[1]]
    stele = ((y-sy)**2 + (x-sx)**2 <= sr**2) & valid & np.isfinite(plane)
    dark = _clusters(stele & (plane <= midpoint)) if cavitated else np.zeros_like(stele)
    if not iodinated:
        return dark, np.zeros_like(stele), None
    bright = _clusters(stele & (plane >= water+(water-midpoint)))
    peak = float(plane[bright].max()) if bright.any() else None
    threshold = None if peak is None else .5*water + .5*peak
    if threshold is not None:
        bright = _clusters(stele & (plane >= threshold))
    return dark, bright, threshold


def anchored_contours(records, distance, index, baseline):
    """Apply local corrections to the automatic profile, never to other anchors."""
    geometry, quality = baseline(index)
    nearby = [i for i in range(max(0,index-5), min(len(distance),index+6))
              if records.get(str(i), {}).get("dark_px") is not None]
    left = next((i for i in reversed(nearby) if i <= index), None)
    right = next((i for i in nearby if i > index), None)
    if left is not None and right is not None and right-left <= 6:
        t = (distance[index]-distance[left])/(distance[right]-distance[left])
        return ((1-t)*np.asarray(records[str(left)]["geometry"])+t*np.asarray(records[str(right)]["geometry"]),
                quality+" · entre deux ancres")
    result = geometry.copy()
    for i in (left, right):
        if i is not None:
            delta = np.asarray(records[str(i)]["geometry"])-baseline(i)[0]
            result += (1-abs(index-i)/6)*delta
    return result, quality+(" · correction locale" if nearby else "")


def _radial_edges(plane, center, outer_level=None):
    cy, cx = center
    radii = np.arange(int(min(cy, cx, plane.shape[0]-1-cy, plane.shape[1]-1-cx))+1)
    angles = np.arange(64)[:, None] * (2*np.pi/64)
    samples = map_coordinates(plane.astype(float), [cy+radii*np.sin(angles),
                                                      cx+radii*np.cos(angles)], order=1)
    smoothed = gaussian_filter1d(samples, 1., axis=1)
    edges = -np.gradient(smoothed, axis=1)
    profile = gaussian_filter1d(np.median(samples, axis=0), 1.)
    drop = -np.gradient(profile)
    peaks = np.flatnonzero((drop[1:-1] >= drop[:-2]) & (drop[1:-1] > drop[2:]))+1
    peaks = peaks[(peaks >= 2) & (drop[peaks] > max(0., .08*drop.max()))]
    if outer_level is not None and len(radii) >= 4:
        below = profile < outer_level
        crossings = np.flatnonzero(~below[:-3] & below[1:-2] & below[2:-1] & below[3:])
        for r in reversed(crossings):
            inner = peaks[peaks+2 < r]
            if len(inner):
                # Interpolate threshold crossings per ray instead of fitting the strongest drop.
                inside = smoothed[:, :-1] >= outer_level
                outside = smoothed[:, 1:] < outer_level
                candidates = inside & outside
                inner_radius = int(inner[np.argmax(drop[inner])])
                return (inner_radius, int(r)), edges, angles, (candidates, smoothed)
    pairs = [(s, r) for s in peaks for r in peaks if s+2 < r]
    if not pairs:
        return None, edges, angles, None
    return max(pairs, key=lambda pair: drop[pair[0]]+drop[pair[1]]), edges, angles, None


def propose_radii(plane, center):
    return _radial_edges(plane, center)[0]


INNER_RADIUS_FRACTION = .87  # Provisional linear ratio, not an area fraction.
CONTOUR_COLORS = ("#f537c8", "#46f05a", "#ffd54a")


def inner_rim(plane, valid, geometry):
    """Find a concentric dark-to-bright edge supported around the outer annulus."""
    sy, sx, sr, cy, cx, outer = geometry
    fallback = (INNER_RADIUS_FRACTION, "estimated")
    core = sr + np.hypot(sy-cy, sx-cx)
    radii = np.arange(max(.55*outer, core+1), outer-1, .5)
    if len(radii) < 5:
        return fallback
    angles = np.arange(64)[:, None] * (2*np.pi/64)
    image = np.where(valid, plane, np.nan).astype(float)

    def sample(r):
        return map_coordinates(image, [cy+r*np.sin(angles), cx+r*np.cos(angles)],
                               order=1, mode="constant", cval=np.nan)

    samples = sample(radii)
    usable = np.isfinite(samples).all(axis=1)
    samples[~usable] = 0
    gradient = np.gradient(gaussian_filter1d(samples, 1.5, axis=1), axis=1)
    peak = gradient.argmax(axis=1)
    strength = gradient[np.arange(len(peak)), peak]
    # Reject flat/ramping profiles and isolated bright cortex sectors.
    noise = np.median(np.abs(gradient - np.median(gradient, axis=1)[:, None]), axis=1)
    use = usable & (peak > 0) & (peak < len(radii)-1) & (strength > 3*noise) & (strength > 0)
    if use.sum() < 32:
        return fallback
    candidates = radii[peak]
    radius = np.median(candidates[use])
    use &= np.abs(candidates-radius) <= max(1.5, outer*.06)
    # A weak fluctuation within a solid root is not the inner edge of a bright ring.
    width = max(1., .06*outer)
    inside, rim, outside = sample(np.array([radius-width, min(radius+width, outer-.5),
                                            outer+width])).T
    use &= (rim > outside) & (rim-inside > .25*(rim-outside))
    if use.sum() < 32 or sum(s.any() for s in np.array_split(use, 8)) < 6:
        return fallback
    return float(np.median(candidates[use])/outer), "detected"


def observed_contours(plane, center, outer_level=None):
    """Estimate two independent circles from angularly distributed edge samples."""
    pair, edges, angles, crossings = _radial_edges(plane, center, outer_level)
    if pair is None:
        return None
    directions = np.column_stack((np.sin(angles), np.cos(angles)))
    circles = []
    for circle, radius in enumerate(pair):
        width = min(max(3, round(radius*.35)), (pair[1]-pair[0])//2)
        start = max(1, radius-width)
        if circle == 1 and crossings is not None:
            candidates, samples = crossings
            offsets = np.arange(start, min(radius+width+1, candidates.shape[1]))
            score = np.where(candidates[:, offsets], np.abs(offsets-radius), np.inf)
            use = np.isfinite(score).any(axis=1)
            i = offsets[score.argmin(axis=1)]
            a, b = samples[np.arange(len(i)), i], samples[np.arange(len(i)), i+1]
            fraction = np.divide(a-outer_level, a-b, out=np.zeros_like(a), where=use)
            points = directions*(i+fraction)[:, None]
        else:
            band = edges[:, start:radius+width+1]
            peaks = band.argmax(axis=1)
            strengths = band.max(axis=1)
            use = (strengths > .12*np.max(strengths)) & (peaks > 0) & (peaks < band.shape[1]-1)
            points = directions*(start+peaks[:, None])
        for _ in range(2):
            if sum(np.any(s) for s in np.array_split(use, 8)) < 6 or use.sum() < 20:
                return observed_contours(plane, center) if crossings is not None else None
            p = points[use]
            cy, cx, k = np.linalg.lstsq(np.column_stack((2*p, np.ones(len(p)))),
                                         (p*p).sum(axis=1), rcond=None)[0]
            r = np.sqrt(max(0., k+cy*cy+cx*cx))
            use &= np.abs(np.hypot(points[:,0]-cy, points[:,1]-cx)-r) <= 1.5
        circles.extend((center[0]+cy, center[1]+cx, r))
    sy,sx,sr,ry,rx,rr = circles
    if sr+np.hypot(sy-ry,sx-rx) < rr:
        return np.array(circles)
    return observed_contours(plane, center) if crossings is not None else None


class LocalContours:
    def __init__(self, stack, half):
        self.stack, self.half = stack, half
        self.observations = {}

    def __call__(self, index):
        indices = range(max(0,index-3), min(len(self.stack),index+4))
        h = self.half
        for i in indices:
            if i not in self.observations:
                self.observations[i] = observed_contours(self.stack[i], (h,h))
        current = self.observations[index]
        neighbors = [self.observations[i] for i in indices if i != index and self.observations[i] is not None]
        if len(neighbors) < 2:
            if current is not None:
                return current, "Edges detected · few reliable neighbors"
            return np.array([h,h,h/6,h,h,h/2]), "Not detected"
        trend = np.median(neighbors, axis=0)
        if current is None:
            return trend, "Douteux : bords absents · estimation des voisins"
        changes = (current-trend).reshape(2,3)
        shift = max(np.hypot(*changes[:,:2].T).max(), np.abs(changes[:,2]).max())
        if shift > 2.5:
            return trend, f"Uncertain: local deviation of {shift:.1f} px"
        return .65*current+.35*trend, f"Consistent edges · local deviation {shift:.1f} px"


RADIUS_STEP = .01  # At most one pixel of radius change per 100 sections.


def radius_trend(raw, fallback):
    """Robust running median, ignoring absent observations; bound slope symmetrically."""
    n = len(raw)
    known = np.flatnonzero(np.isfinite(raw).all(axis=1))
    if not len(known):
        return np.tile(fallback, (n, 1))
    # Only aggregate at measured positions; do not let a long gap vote in the median.
    left = np.searchsorted(known, known-50)
    right = np.searchsorted(known, known+51)
    values = raw[known]
    median = np.array([np.median(values[a:b], axis=0) for a,b in zip(left,right)])
    x = np.arange(n)
    trend = np.column_stack([np.interp(x, known, v) for v in median.T])
    trend = gaussian_filter1d(trend, 12, axis=0, mode="nearest")
    ramp = RADIUS_STEP*x[:,None]

    def lower_envelope(y):
        forward = np.minimum.accumulate(y-ramp, axis=0)+ramp
        backward = np.minimum.accumulate((y+ramp)[::-1], axis=0)[::-1]-ramp
        return np.minimum(forward, backward)

    return (lower_envelope(trend)-lower_envelope(-trend))/2


class RootContours(LocalContours):
    def __init__(self, stack, half, outer_level=None):
        super().__init__(stack, half)
        self.outer_level = outer_level
        self.raw = np.full((len(stack),2), np.nan)
        self.cursor = 0
        self.trend = None

    def scan(self, count):
        stop = min(self.cursor+count, len(self.stack))
        for i in range(self.cursor, stop):
            observation = observed_contours(self.stack[i], (self.half,self.half), self.outer_level)
            self.observations[i] = observation
            if observation is not None:
                self.raw[i] = observation[[2,5]]
        self.cursor = stop
        if stop == len(self.stack):
            self.trend = radius_trend(self.raw, [self.half/6,self.half/2])

    def refit(self, records):
        """Keep the global trend wherever compatible with the nearest manual anchors."""
        self.radii = self.trend.copy()
        self.conflict = np.zeros(len(self.stack), bool)
        anchors = sorted(int(k) for k,v in records.items() if v["dark_px"] is not None)
        for left,right in zip([None,*anchors], [*anchors,None]):
            start = 0 if left is None else left
            end = len(self.stack) if right is None else right+1
            x = np.arange(start,end)[:,None]
            lower = np.full((len(x),2), -np.inf)
            upper = -lower
            for i in (left,right):
                if i is not None:
                    anchor = np.asarray(records[str(i)]["geometry"])[[2,5]]
                    margin = abs(x-i)*RADIUS_STEP
                    lower = np.maximum(lower, anchor-margin)
                    upper = np.minimum(upper, anchor+margin)
            fit = np.clip(self.trend[start:end], lower, upper)
            if left is not None and right is not None:
                a,b = [np.asarray(records[str(i)]["geometry"])[[2,5]] for i in (left,right)]
                incompatible = abs(b-a) > RADIUS_STEP*(right-left)+1e-9
                if incompatible.any():
                    fit[:,incompatible] = (a+(b-a)*(x-left)/(right-left))[:,incompatible]
                    self.conflict[start:end] = True
            self.radii[start:end] = fit
        self.error = np.max(np.abs(self.raw-self.radii), axis=1)

    def proposal(self, records, distance, index):
        geometry, status = anchored_contours(records, distance, index, self)
        geometry[[2,5]] = self.radii[index]
        if self.conflict[index]:
            status += " · ancres de rayons incompatibles avec la pente cible"
        elif np.isfinite(self.error[index]):
            status += f" · deviation from profile: {self.error[index]:.1f} px"
        return geometry, status

    def worst(self, records):
        remaining = np.isfinite(self.error)
        for key in records:
            remaining[int(key)] = False
        return int(np.argmax(np.where(remaining, self.error, -np.inf))) if remaining.any() else None


def cortical_mask(shape, geometry):
    sy, sx, sr, ry, rx, rr = geometry
    y, x = np.indices(shape)
    stele = np.hypot(y-sy, x-sx)
    root = np.hypot(y-ry, x-rx)
    return stele, root, (stele > sr) & (root <= rr)


def section_overlay(plane, valid, geometry, threshold, labels=None, blind=False):
    """Return RGBA overlay, cortical area, dark area and any reason not to measure."""
    sy, sx, sr, ry, rx, rr = geometry
    _, root, cortex = cortical_mask(plane.shape, geometry)
    dark = cortex & (plane <= threshold) & valid
    rgba = np.zeros((*plane.shape, 4), np.uint8)
    if not blind:
        rgba[dark] = (45, 145, 255, 155)
    if labels is not None:
        usable = cortex & valid
        for value, color in enumerate(((0, 210, 255, 210), (245, 180, 60, 210), (235, 45, 55, 210)), 1):
            painted = (labels == value) & usable
            rgba[painted] = color
            dark[painted] = value == 1
    reason = ""
    if np.hypot(sy-ry, sx-rx)+sr >= rr or not cortex.any():
        reason = "The stele must be inside the root."
    elif (min(ry-rr, rx-rr, plane.shape[0]-1-ry-rr, plane.shape[1]-1-rx-rr) < 0
          or not valid[root <= rr].all()):
        reason = "Contour truncated by the edge of the TIFF or slice."
    return rgba, int(cortex.sum()), int(dark.sum()), reason
