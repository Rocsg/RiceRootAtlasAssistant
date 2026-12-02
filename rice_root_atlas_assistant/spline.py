"""Fit a lightly simplified, physically constrained cubic to an ordered voxel path."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .core import recenter
from .tiff_properties import DEFAULT_SETTINGS_UM


class NoSpline(ValueError):
    def __init__(self, point):
        self.point = point
        super().__init__(f"No admissible spline near ZYX {point}; raw path retained. "
                         "Click the last good point, then a reliable center, and choose Correct.")


def fit_line(raw, voxel_um=DEFAULT_SETTINGS_UM[0], radius_um=DEFAULT_SETTINGS_UM[1],
             tolerance_um=DEFAULT_SETTINGS_UM[2], anchors=(), shape=None,
             *, ceiling_um=None, centers=None, soft=False, at_input=False):
    p = np.asarray(raw, float)
    tol = tolerance_um / voxel_um
    protected = {0, len(p)-1, *anchors}
    spikes = set()
    for i in range(1, len(p)-1):
        # Only an isolated excursion, with mutually close neighbours, is disposable.
        a, b = p[i-1]-p[i], p[i+1]-p[i]
        if (np.linalg.norm(a-b) <= tol and min(np.linalg.norm(a),np.linalg.norm(b)) > tol
                and a@b > .75*np.linalg.norm(a)*np.linalg.norm(b)):
            spikes.add(i)
    # Alternating jitter is not a series of isolated outliers on one side.
    rejected = sorted(i for i in spikes-protected if i-1 not in spikes and i+1 not in spikes)
    keep = np.ones(len(p), bool)
    keep[rejected] = False
    obs = p[keep]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(obs,axis=0),axis=1))]
    raw_t = np.interp(np.arange(len(p)), np.flatnonzero(keep), t)
    fixed = t[np.isin(np.flatnonzero(keep),list(protected))]
    distinct = np.r_[True,np.diff(t)>0]
    t, obs = t[distinct], obs[distinct]
    if len(t) < 2:
        raise ValueError("Path has no length.")
    # Include every observation and knots in the verification grid. Between grid
    # points acceleration is affine, so ||a|| is bounded by its endpoint values.
    s = np.unique(np.r_[t,np.arange(0,t[-1],.25)])
    h = np.diff(s)
    baseline = np.stack([np.interp(s,t,c) for c in obs.T],axis=1)
    target = obs if centers is None else np.asarray(centers)[keep][distinct]
    guides = [target]
    if centers is not None and not np.array_equal(target,obs):
        guides.append(obs)
    ceiling = tolerance_um if ceiling_um is None else max(tolerance_um,ceiling_um)
    best = None
    relaxed = None
    least_violation = np.inf
    # Try local means before exact knots: a single noisy voxel should not
    # steer the whole cubic. Both passes are checked against the observations.
    for guide, averaged, spacing in ((g, avg, step) for g in guides for avg in (True,False)
                                    for step in (48,32,24,16,12,8,4,2,1)):
        knots = np.unique(np.r_[fixed, t[np.minimum(len(t)-1,np.searchsorted(t,np.arange(0,t[-1],spacing)))]])
        window = np.minimum(np.minimum(knots,t[-1]-knots),spacing/2)
        window[np.isin(knots,fixed)] = 0
        samples = knots[:,None] + window[:,None]*np.linspace(-1,1,11) if averaged else knots[:,None]
        knots_xyz = np.column_stack([np.interp(samples,t,c).mean(axis=1) for c in guide.T])
        pinned = np.isin(knots,fixed)
        knots_xyz[pinned] = obs[np.searchsorted(t,knots[pinned])]
        curve = CubicSpline(knots, knots_xyz, bc_type="natural")
        line = curve(s)
        outside = shape is not None and (np.any(line < -1e-8) or np.any(line > np.asarray(shape)-1+1e-8))
        if outside and soft:
            # A coordinate-monotone cubic stays in the TIFF even at its faces.
            curve = PchipInterpolator(knots,knots_xyz,axis=0)
            line = curve(s)
        a = np.linalg.norm(curve(s,2),axis=1)
        amax = np.maximum(a[:-1],a[1:])
        speed = np.linalg.norm(curve((s[:-1]+s[1:])/2,1),axis=1) - amax*h/2
        # kappa <= ||acceleration|| / speed², including between samples.
        k = amax / np.maximum(speed,1e-12)**2
        err = np.linalg.norm(line-baseline,axis=1)
        dev = np.maximum(err[1:],err[:-1]) + amax*h*h/8
        violation = np.maximum(k*radius_um/voxel_um,dev*voxel_um/ceiling)
        violation[speed <= 0] = np.inf
        worst = violation.max()
        if soft and averaged and spacing >= 8:
            # Penalize both corner cutting and small-radius turns, not raw jitter alone.
            velocity = curve(s,1)
            curvature = np.linalg.norm(np.cross(velocity,curve(s,2)),axis=1)/np.maximum(
                np.linalg.norm(velocity,axis=1),1e-8)**3
            penalty = (np.max(err)/tol + np.sqrt(np.mean(err**2))/tol
                       + np.log1p(curvature.max()*radius_um/voxel_um))
            if relaxed is None or penalty < relaxed[0]:
                relaxed = penalty,curve,line,float(dev.max()*voxel_um)
        if worst < least_violation or best is None and not np.isfinite(least_violation):
            near = baseline[violation.argmax()].round().astype(int).tolist()
            least_violation = worst
        if outside or worst > 1+1e-9 or (shape is not None and
                (np.any(line < -1e-8) or np.any(line > np.asarray(shape)-1+1e-8))):
            continue
        maximum = float(dev.max()*voxel_um)
        tier = max(0,int(np.ceil((maximum-tolerance_um-1e-8)/5)))
        score = (tier, float(np.mean(np.sum((curve(t)-target)**2,axis=1))))
        if best is None or score < best[0]:
            best = score,curve,line,maximum
    is_relaxed = best is None
    if is_relaxed and relaxed is None:
        raise NoSpline(near)
    if is_relaxed:
        _,curve,line,maximum = relaxed
    else:
        (tier,_),curve,line,maximum = best
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    samples = np.unique(np.r_[np.arange(0,arc[-1],1.),np.interp(fixed,s,arc),arc[-1]])
    u = raw_t if at_input else np.interp(samples,arc,s)
    result = curve(u)
    for index in protected:
        result[np.argmin(abs(u-raw_t[index]))] = p[index]
    if shape is not None:
        result = np.clip(result,0,np.asarray(shape)-1)
    original = np.column_stack([np.interp(u,raw_t,c) for c in p.T])
    flag = np.linalg.norm(result-original,axis=1)*voxel_um > tolerance_um
    if is_relaxed:
        v = curve(u,1)
        speed = np.linalg.norm(v,axis=1)
        flag |= (speed < 1e-6) | (np.linalg.norm(np.cross(v,curve(u,2)),axis=1)*radius_um
                                  > voxel_um*speed**3)
    review = np.flatnonzero(flag)
    return result, dict(voxel_um=voxel_um, radius_um=radius_um, tolerance_um=tolerance_um,
                        relaxed=is_relaxed, applied_tolerance_um=(max(maximum,tolerance_um) if is_relaxed
                        else min(ceiling,tolerance_um+5*tier)), rejected=rejected,
                        review_indices=review.tolist(),max_deviation_um=maximum)


def fit_preview(raw, voxel_um=DEFAULT_SETTINGS_UM[0], radius_um=DEFAULT_SETTINGS_UM[1],
                tolerance_um=DEFAULT_SETTINGS_UM[2], anchors=(), shape=None, volume=None,
                *, at_input=False, recenter_cache=None):
    measure = recenter if recenter_cache is None else recenter_cache.recenter
    centers, count = (None,0) if volume is None else measure(volume, raw)
    line, info = fit_line(raw, voxel_um, radius_um, tolerance_um, anchors, shape,
                          ceiling_um=80., centers=centers,soft=True,at_input=at_input)
    info["measured_centers"] = count
    return line,info
