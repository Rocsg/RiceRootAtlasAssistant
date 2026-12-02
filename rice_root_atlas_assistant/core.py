"""CPU baseline for bright roots in isotropic ZYX volumes."""
from collections import Counter
import re

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .tiff_properties import DEFAULT_SETTINGS_UM
from .annular import AnnularGuide
from .endpoints import VolumeBoundary


def clean_root_name(text):
    return re.sub(r"[^a-zA-Z0-9_-]", "", text)


def tiller_number(slot, junction_slot=None):
    if junction_slot is None:
        return slot
    return 0 if slot == junction_slot else slot-int(slot > junction_slot)


def root_names(roots, junction_slot=None):
    keys = [(tiller_number(r["talle"], junction_slot), r["type"]) for r in roots]
    if any(not isinstance(code,str) or not code or clean_root_name(code)!=code for _, code in keys):
        raise ValueError("Expected name: letters A–Z or a–z, numbers, hyphens (-), or underscores (_).")
    counts, seen = Counter(keys), Counter()
    reserved = {f"T{t}_{code}" for t,code in keys}
    names = []
    for key in keys:
        suffix = ""
        n = seen[key] + 1
        base = f"T{key[0]}_{key[1]}"
        while counts[key] > 1 or key[1] == "R":
            k,suffix = n,""
            while k:
                k, i = divmod(k - 1, 26)
                suffix = chr(97 + i) + suffix
            if base+suffix not in reserved:
                break
            n += 1
        names.append(base+suffix)
        reserved.add(names[-1])
        seen[key] = n
    return names


class GrowthGuard:
    def __init__(self, tiller, roots=(), *, inward=False):
        self.inward = inward
        self.tiller = None if tiller is None else np.asarray(tiller,dtype=float)
        self.lines = [(name,cKDTree(arc_samples(r["path"]))) for name,r in zip(root_names(roots),roots)]

    def avoid_capture(self,scores,dist,axis,index,origin,pos,direction,contact_peaks=None):
        rows,cols = np.where(np.isfinite(scores) & (dist>=2))
        if not self.lines or not len(rows):
            return scores,None
        points = np.insert(np.column_stack((rows,cols))+origin,axis,index,axis=1)
        blocked = np.zeros(len(points),bool)
        winner = scores[rows,cols].argmax()
        cause = None
        for name,tree in self.lines:
            old,_ = tree.query(pos)
            if old>13:
                continue
            gap,near = tree.query(points)
            tangent = (tree.data[np.minimum(near+3,tree.n-1)]-
                       tree.data[np.maximum(near-3,0)])
            tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-8)
            # A transverse crossing is not a capture. A lateral jump onto a
            # neighbouring longitudinal tube is, even if that jump is transverse.
            parallel = np.abs(tangent @ direction)>.55
            veto = parallel & ((gap<=3) | ((gap<=6) & (gap<old-.25)))
            blocked |= veto
            if veto[winner]:
                cause = name
        if cause is None:
            return scores,None
        # Do not accept the flank of the same bright tube as a second centre.
        cores = dist>=ndi.maximum_filter(dist,size=3)-1e-8
        proposed = cores[rows,cols]
        if contact_peaks is not None and (~blocked).any():
            proposed[~blocked] |= contact_peaks(points[~blocked])
        eligible = ~blocked & proposed
        ranked = np.full_like(scores,-np.inf)
        ranked[rows[eligible],cols[eligible]] = scores[rows[eligible],cols[eligible]]
        return ranked,cause

    def stop_reason(self,recent):
        p = np.asarray(recent,dtype=float)
        s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        if s[-1]<8:
            return None
        probes = np.column_stack([np.interp(s[-1]+np.array([-8.,-4.,0.]),s,col) for col in p.T])
        for name,tree in self.lines:
            dist,idx = tree.query(probes)
            progress = np.diff(idx)
            if dist.max()<=3 and (np.all(progress>=3) or np.all(progress<=-3)):
                return f"path runs alongside previously validated root {name}"
        if self.tiller is not None:
            steps = np.diff(probes,axis=0)
            inward = self.tiller-probes[:-1]
            if self.inward:
                inward = -inward
            norms = np.linalg.norm(inward,axis=1)*np.linalg.norm(steps,axis=1)
            if np.all(np.sum(steps*inward,axis=1)>np.cos(np.pi/4)*norms):
                if self.inward:
                    return "confirmed turn outward (angle < 45° over 8 voxels)"
                return "confirmed turn toward the tiller (angle < 45° over 8 voxels)"
        return None


def beam_vote(scores, dist, axis, index, origin, history, *, voxel_um=DEFAULT_SETTINGS_UM[0],
              radius_um=DEFAULT_SETTINGS_UM[1]):
    """Prefer the centres predicted by several recent path directions."""
    history = np.asarray(history, dtype=float)[-101:]
    rows, cols = np.where(np.isfinite(scores) & (dist >= 2))
    if len(history) < 11 or not len(rows):
        return scores
    candidates = np.column_stack((rows, cols)) + origin
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(history, axis=0), axis=1))]
    radius = radius_um / voxel_um
    votes, weights = [], []
    for window in (10, 20, 50, 100):
        if len(history) <= window:
            continue
        direction = history[-1] - history[-window-1]
        length = np.linalg.norm(direction)
        if length < 1e-8:
            continue
        direction /= length
        if abs(direction[axis]) < .25:
            continue
        travel = (index-history[-1,axis]) / direction[axis]
        if travel <= 0:
            continue
        center = np.delete(history[-1] + travel*direction, axis)
        angle = min(np.pi/3, (arc[-1]-arc[-window-1])/(2*radius))
        width = 1. + travel*np.tan(angle)
        offset = np.linalg.norm(candidates-center, axis=1)
        votes.append(np.exp(-.5*(offset/width)**2))
        weights.append(1./(1.+angle**2))
    if not votes:
        return scores
    result = scores.copy()
    scale = max(1., np.ptp(scores[rows, cols]))
    result[rows, cols] += .1755*scale*np.average(votes, axis=0, weights=weights)
    return result


def trace(volume, seed, tiller, radius=15, *, report=None, heading=None, max_points=None, roots=(), inward=False,
          report_stop=None,
          prefix=(), voxel_um=DEFAULT_SETTINGS_UM[0], radius_um=DEFAULT_SETTINGS_UM[1]):
    """Trace outward from the seed; the tiller is a direction hint, not a waypoint."""
    steps = trace_steps(volume, seed, tiller, radius, report=report,
                        heading=heading,max_points=max_points,roots=roots,inward=inward,
                        prefix=prefix,voxel_um=voxel_um,radius_um=radius_um)
    path = []
    while True:
        try:
            path.append(next(steps))
        except StopIteration as stop:
            if report_stop is not None:
                report_stop(stop.value)
            return np.asarray(path)


def trace_steps(volume, seed, tiller, radius=15, *, report=None, heading=None, max_points=None,
                vote=None,roots=(),prefix=(),inward_guess=False,contact_peaks=None,ambiguity_grace=0,
                inward=False,voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1],section_guide=None,
                annular_vote=True, initial_z=None):
    if not np.isfinite([voxel_um, radius_um]).all() or voxel_um <= 0 or radius_um <= 0:
        raise ValueError("Voxel size and curvature radius must be positive and finite.")
    seed = np.rint(seed).astype(int)
    if seed.shape != (3,) or np.any(seed < 0) or np.any(seed >= volume.shape):
        raise ValueError("The point must be inside the volume.")
    radial = seed - np.asarray(tiller, dtype=float) if heading is None else np.array(heading, dtype=float)
    length = np.linalg.norm(radial)
    if length < 1e-6:
        raise ValueError("Click the root away from the center of its tiller.")
    radial /= length
    origin = np.maximum(seed-radius, 0)
    box = volume[tuple(slice(a, b+radius+1) for a,b in zip(origin, seed))]
    local = tuple(seed-origin)
    smooth = ndi.gaussian_filter(box.astype(float), 1.2)
    bg = np.percentile(smooth, 10)
    labels, _ = ndi.label(smooth > bg + .48*(smooth[local]-bg))
    direction = radial
    if labels[local]:
        coords = np.argwhere(labels == labels[local])
        if len(coords) >= 6:
            values, axes = np.linalg.eigh(np.cov(coords.T))
            tangent = axes[:, -1]
            projection = tangent @ radial
            if values[-1] > 1.6*values[-2] and abs(projection) > .2:
                direction = tangent * np.sign(projection)
    log = report if report is not None else lambda message: None
    axis = int(np.argmax(abs(direction)))
    if initial_z is not None:
        if initial_z not in (-1,1):
            raise ValueError("Invalid Z direction.")
        if len(prefix):
            direction = radial
        if direction[0]*initial_z < (.25 if len(prefix) else .7):
            direction = np.array([initial_z,0.,0.])
        axis = 0
    def plane_at(point, axis, index):
        plane = np.moveaxis(volume, axis, 0)[index]
        y, x = np.delete(point, axis).round().astype(int)
        origin = np.maximum([y-radius, x-radius], 0)
        return plane[origin[0]:y+radius+1, origin[1]:x+radius+1], origin

    scale_patch, offset = plane_at(seed, axis, seed[axis])
    y0, x0 = np.delete(seed, axis) - offset
    background = np.percentile(scale_patch, 10)
    contrast = float(np.median(scale_patch[max(0,y0-2):y0+3, max(0,x0-2):x0+3])) - background
    ring = AnnularGuide(voxel_um) if annular_vote else None
    if contrast <= 0 and (ring is None or ring.propose(volume,seed,direction,axis,seed[axis]) is None):
        raise ValueError("No bright center detected. Move the point.")
    threshold = background + 0.48 * contrast

    pos = seed.astype(float)
    guard = GrowthGuard(tiller,roots,inward=inward)
    prefix = list(prefix[-100:])
    path = [pos]
    visited = {tuple(seed)}
    log(f"Start ZYX {seed.tolist()}, initial direction {direction.round(2).tolist()}, "
        f"local threshold {threshold:.1f}.")
    yield pos
    pending = []
    while True:
        if inward and np.linalg.norm(pos-tiller)<=1:
            reason = "tiller center reached"
            break
        if max_points is not None and len(path) >= max_points:
            reason = "geometric seed ready for the network"
            break
        best = int(np.argmax(abs(direction)))
        if (initial_z is None or len(path)>1) and abs(direction[best]) > 1.2 * abs(direction[axis]):
            axis = best
            log(f"Turn at point {len(path)}: now progressing along {'ZYX'[axis]}.")
        index = round(pos[axis]) + int(np.sign(direction[axis]))
        if not 0 <= index < volume.shape[axis]:
            reason = VolumeBoundary(axis, -1 if index < 0 else 1)
            break
        patch, origin = plane_at(pos, axis, index)
        sm = ndi.gaussian_filter(patch.astype(float), 1.2)
        mask = sm > threshold
        wall = ring.propose(volume,pos,direction,axis,index) if ring is not None else None
        homogeneous = not mask.any() or mask.all()
        if homogeneous and wall is None:
            reason = f"window entirely {'dark' if not mask.any() else 'bright'} at threshold {threshold:.1f}"
            break
        dist = (np.zeros_like(sm) if homogeneous else
                ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1])
        yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        predicted = np.delete(pos + direction/abs(direction[axis]), axis) - origin
        delta = np.hypot(yy-predicted[0], xx-predicted[1])
        # A compact bright core that already lies on the prediction is trustworthy.
        # A full/empty window, broad plateau or displaced core is not.
        local_core = dist[delta<=1.5].max(initial=0)
        if 2 <= local_core <= 8 and local_core >= .8*dist[delta<=5].max(initial=0):
            wall = None
        proposal = section_guide.propose(volume,pos,axis,index) if section_guide is not None else None
        eligible = delta <= 5
        if wall is not None:
            wy,wx = wall-origin
            wall_gap = np.hypot(yy-wy,xx-wx)
            # Only a small neighbourhood of a supported wall centre is a new core.
            dist = np.maximum(dist,np.maximum(0.,4.-wall_gap))
            eligible |= wall_gap<=2
        if proposal is not None:
            lateral = proposal-origin
            gap = np.hypot(yy-lateral[0], xx-lateral[1])
            eligible |= (gap <= 2) & (dist >= 2)
        scores = np.where(eligible, dist-.25*delta, -np.inf)
        geometry_peak = np.unravel_index(np.argmax(scores),dist.shape) if inward_guess else None
        if vote is not None:
            scores = vote(path,axis,index,origin,scores,dist)
        scores = beam_vote(scores,dist,axis,index,origin,(prefix+path[-101:])[-101:],
                           voxel_um=voxel_um,radius_um=radius_um)
        if proposal is not None:
            cores = np.isfinite(scores) & (dist >= 2)
            if cores.any():
                scores[cores] += max(1.,np.ptp(scores[cores])) * np.exp(-.5*(gap[cores]/1.8)**2)
        if wall is not None:
            cores = np.isfinite(scores) & (dist>=2)
            if cores.any():
                scores[cores] += 1.25*max(1.,np.ptp(scores[cores]))*np.exp(-.5*(wall_gap[cores]/2.)**2)
        scores,neighbour = guard.avoid_capture(scores,dist,axis,index,origin,pos,direction,
                            (lambda candidates: contact_peaks(path,candidates,axis)) if contact_peaks else None)
        if neighbour is not None and not np.isfinite(scores).any():
            reason = f"capture avoided by {neighbour}: no other distinct core"
            break
        peak = np.unravel_index(np.argmax(scores), dist.shape)
        if dist[peak] < 2:
            reason = "no bright core wide enough within 5 pixels of the predicted position"
            break
        ambiguous = False
        if inward_guess:
            # The neural vote may legitimately pick a point off the EDT peak.
            # A single geometric peak is not a competitor to itself.
            competing = ((dist == ndi.maximum_filter(dist,size=5)) & (delta<=5)
                         & (np.hypot(yy-geometry_peak[0],xx-geometry_peak[1])>=4)
                         & (dist>=.85*dist[geometry_peak]))
            broad = dist[geometry_peak]>=radius*.55
            ambiguous = (broad or competing.any()) and (not homogeneous or wall is None or wall_gap[peak]>2)
            if ambiguous and len(pending)>=ambiguity_grace:
                cause = "wide plateau" if broad else "multiple possible centers"
                reason = f"{cause} (ambiguous across {len(pending)+1} slice(s))"
                break
        new = np.insert(origin + peak, axis, index).astype(float)
        reason = guard.stop_reason((prefix+path[-12:])[-12:]+[new])
        if reason:
            break
        key = tuple(new)
        if key in visited:
            reason = "return to a previously visited point"
            break
        visited.add(key)
        path.append(new)
        step = new - path[max(0,len(path)-6)]
        direction = .75*direction + .25*step/max(np.linalg.norm(step), 1e-9)
        direction /= np.linalg.norm(direction)
        pos = new
        target = np.percentile(sm, 10) + .48*(sm[peak]-np.percentile(sm, 10))
        threshold += .04*(target-threshold)
        if ambiguous:
            pending.append(new)
        else:
            yield from pending
            pending.clear()
            yield new
    log(f"Stopped: {reason}. Last ZYX point {pos.astype(int).tolist()} ({len(path)} points).")
    if len(path) < 3 and heading is None:
        raise ValueError(f"Path too short: {reason}. Move the point.")
    return reason


def _toward_tiller(volume,seed,tiller,*,roots=(),limit=None,measured=False,
                   voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1]):
    seed,target = np.asarray(seed,float),np.asarray(tiller,float)
    path = [seed]
    distance = np.linalg.norm(target-seed)
    reason = "tiller center reached"
    if distance>1:
        stream = trace_steps(volume,seed,target if measured else None,heading=target-seed,
                             inward_guess=True,roots=roots,inward=measured,ambiguity_grace=3 if measured else 0,
                             voxel_um=voxel_um,radius_um=radius_um)
        try:
            next(stream)
        except ValueError as exc:
            reason = str(exc)
        else:
            # Measured roots may turn sideways; their finite walk is bounded by
            # the image, visited voxels and the mirrored direction guard above.
            for _ in range(limit if limit is not None else volume.size):
                try:
                    point = next(stream)
                except StopIteration as stop:
                    reason = stop.value
                    break
                remaining = np.linalg.norm(target-point)
                if not measured and distance-remaining < .15*np.linalg.norm(point-path[-1]):
                    reason = "the center is no longer moving closer to the tiller"
                    break
                path.append(point)
                distance = remaining
                if distance<=1:
                    break
            else:
                reason = "seed for combined tracking" if measured else "connection search limit"
    return path,reason


def tiller_guess(volume,seed,tiller,*,voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1]):
    target = np.asarray(tiller,float)
    path,reason = _toward_tiller(volume,seed,target,limit=512,voxel_um=voxel_um,radius_um=radius_um)
    measured = len(path)-1
    if not np.array_equal(path[-1],target):
        path.append(target)
    return dict(path=np.asarray(path).tolist(),last_tracked=measured,reason=reason,
                kind="estimated",width_ratio=.5)


def trace_from_interior(volume,point,tiller,*,roots=(),max_outward=None,max_inward=None,report=None,report_stop=None,
                        voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1]):
    point,target = np.rint(point).astype(int),np.asarray(tiller,float)
    if np.linalg.norm(point-target)<1e-6:
        raise ValueError("Choose a root center distinct from the tiller.")
    inward,reason = _toward_tiller(volume,point,target,roots=roots,measured=True,limit=max_inward,
                                   voxel_um=voxel_um,radius_um=radius_um)
    heading = point-inward[min(len(inward)-1,5)] if len(inward)>1 else point-target
    outward = trace(volume,point,target,heading=heading,roots=roots,max_points=max_outward,
                    report=report,report_stop=report_stop,voxel_um=voxel_um,radius_um=radius_um)
    path = np.vstack((inward[::-1],outward[1:]))
    if len(path)<3:
        raise ValueError("No sufficiently clear segment on both sides of the point. Choose another center.")
    # Only the straight, unobserved gap belongs to the display-only extension.
    gap = [path[0].tolist()]
    if not np.array_equal(path[0],target):
        gap.append(target.tolist())
    guess = dict(path=gap,last_tracked=0,reason=reason,kind="estimated",width_ratio=.5)
    if report:
        report(f"Toward the tiller: {len(inward)-1} steps tracked; {reason}. "
               "The estimated connection is excluded from the measured path.")
    return path,len(inward)-1,guess


_RECENTER_TANGENT = 3


def _measure_center_shifts(volume, path, start, stop, radius, max_shift):
    """Measure raw shifts on [start, stop), using tangents from the full path."""
    shifts = np.zeros((stop-start, 3))
    valid = np.zeros(stop-start, dtype=bool)
    radii = (radius, round(1.6*radius), round(2.4*radius))
    outer = radii[-1]
    grid = np.arange(-outer, outer+1)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    for i in range(max(start,1), min(stop,len(path)-1)):
        tangent = (path[min(len(path)-1,i+_RECENTER_TANGENT)]
                   - path[max(0,i-_RECENTER_TANGENT)])
        if np.linalg.norm(tangent) < 1e-6:
            continue
        tangent /= np.linalg.norm(tangent)
        a = np.cross(tangent, np.eye(3)[np.argmin(abs(tangent))])
        a /= np.linalg.norm(a)
        b = np.cross(tangent,a)
        coords = path[i,:,None,None] + a[:,None,None]*yy + b[:,None,None]*xx
        cut = ndi.map_coordinates(volume, coords, output=float, order=1, mode="nearest")
        smooth = ndi.gaussian_filter(cut, 1)
        for r in radii:
            section = smooth[outer-r:outer+r+1,outer-r:outer+r+1]
            lo, hi = np.percentile(section,[10,90])
            if hi <= lo:
                continue
            labels, _ = ndi.label(ndi.binary_fill_holes(section > (lo+hi)/2))
            obj = labels[r,r]
            if not obj or np.any(labels[[0,-1],:] == obj) or np.any(labels[:,[0,-1]] == obj):
                continue
            dy, dx = np.argwhere(labels == obj).mean(axis=0) - r
            if np.hypot(dy,dx) <= max_shift:
                shifts[i-start] = dy*a + dx*b
                valid[i-start] = True
            break
    return shifts, valid


def _apply_center_shifts(path, shifts, valid):
    shifts = ndi.gaussian_filter1d(shifts, 1, axis=0)
    return path + shifts*valid[:,None], int(valid.sum())


def recenter(volume, path, radius=15, max_shift=4):
    """Estimate the outside contour in normal planes; leave ambiguous sections alone."""
    path = np.asarray(path, dtype=float)
    return _apply_center_shifts(path, *_measure_center_shifts(volume,path,0,len(path),radius,max_shift))


class RecenteringCache:
    """Reuse TIFF measurements whose position and tangent are unchanged."""
    window = 256

    def __init__(self):
        self.clear()

    def clear(self):
        self.volume = self.path = self.shifts = self.valid = None

    def recenter(self, volume, path):
        path = np.asarray(path, dtype=float)
        old = self.path
        n = len(path)
        shifts = np.zeros_like(path)
        valid = np.zeros(n, dtype=bool)
        start, stop = 0, n
        if self.volume is volume and old is not None and n >= len(old):
            m = len(old)
            if n == m and np.array_equal(path,old):
                return _apply_center_shifts(path,self.shifts,self.valid)
            # A former endpoint (and its tangent neighbours) must be measured again.
            if np.array_equal(path[:m],old):
                start = max(0,m-_RECENTER_TANGENT)
                shifts[:start],valid[:start] = self.shifts[:start],self.valid[:start]
            elif np.array_equal(path[n-m:],old):
                halo = min(m,_RECENTER_TANGENT)
                stop = n-m+halo
                shifts[stop:],valid[stop:] = self.shifts[halo:],self.valid[halo:]
        for lo in range(start,stop,self.window):
            hi = min(lo+self.window,stop)
            shifts[lo:hi],valid[lo:hi] = _measure_center_shifts(volume,path,lo,hi,15,4)
        self.volume,self.path,self.shifts,self.valid = volume,path.copy(),shifts,valid
        return _apply_center_shifts(path,shifts,valid)


def splice(volume, path, target, *, last_good=None, report=None,tiller=None,roots=(),inward=False,
           voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1], follow=True,report_stop=None):
    """Preserve the prefix and constrain the bridge by its two manual endpoints."""
    path = np.asarray(path, dtype=float)
    target = np.rint(target).astype(int)
    if np.any(target < 0) or np.any(target >= volume.shape):
        raise ValueError("The resume point is outside the volume.")
    end = len(path)-1
    if last_good is not None:
        distances = np.linalg.norm(path-last_good, axis=1)
        end = int(distances.argmin())
        if distances[end] > 5:
            raise ValueError("Click the last good point on the cyan path (within 5 voxels).")
    gap = np.linalg.norm(target-path[end])
    if gap < 1:
        raise ValueError("Choose a new point farther along the same root.")
    guide = np.linspace(path[end], target, int(np.ceil(gap))+1)
    bridge, n = recenter(volume, guide)
    if report:
        report(f"Guided connection of {gap:.1f} voxels: {n}/{len(bridge)-2} sections recentered; "
               "the others are interpolated and should be checked. Resuming along the connection.")
    if not follow:
        return np.concatenate([path[:end+1], bridge[1:]])
    heading = bridge[-1] - bridge[max(0,len(bridge)-6)]
    try:
        tail = trace(volume, target, tiller, report=report, heading=heading, roots=roots, inward=inward,
                     prefix=np.vstack((path[:end+1],bridge[1:-1])),voxel_um=voxel_um,radius_um=radius_um,
                     report_stop=report_stop)
    except ValueError as exc:
        if report:
            report(f"No automatic extension: {exc} Connection retained until the next click.")
        tail = np.array([target])
    return np.concatenate([path[:end+1], bridge[1:], tail[1:]])


def arc_samples(path, step=1.0):
    path = np.asarray(path, dtype=float)
    path = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
    if len(path) < 2:
        raise ValueError("The path must contain two distinct positions.")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    if len(s) > 1 and d[-1]-s[-1] < 1e-8:
        s = s[:-1]
    return np.column_stack([np.interp(np.r_[s,d[-1]], d, col) for col in path.T])


def smooth_centerline(path):
    # Filter on a finer grid to avoid aliasing voxel-scale zigzags before smoothing.
    step = .25
    samples = arc_samples(path, step)
    smooth = ndi.gaussian_filter1d(samples, 1.2/step, axis=0, mode="nearest")
    smooth[[0,-1]] = samples[[0,-1]]
    return arc_samples(smooth)


def straight_frames(path, *, sampled=False):
    """Centres and local (row, column) unit vectors in source ZYX coordinates."""
    path = np.asarray(path, dtype=float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if len(path) < 2 or np.any(np.diff(d) <= 0):
        raise ValueError("The path must contain at least two distinct, ordered points.")
    centers = path if sampled else arc_samples(path)
    normals = np.gradient(centers, axis=0)
    rows, cols = np.empty_like(centers), np.empty_like(centers)
    axis = None
    for i, (center, tangent) in enumerate(zip(centers, normals)):
        if np.linalg.norm(tangent) < 1e-8:
            tangent = centers[min(i+1,len(centers)-1)] - center
        tangent /= np.linalg.norm(tangent)
        if axis is None or abs(axis @ tangent) > .99:
            axis = np.eye(3)[np.argmin(abs(tangent))]
        axis = axis - (axis @ tangent)*tangent
        axis /= np.linalg.norm(axis)
        rows[i], cols[i] = np.cross(tangent, axis), axis
    return centers, rows, cols


def sample_frames(volume, frames, half):
    centers, rows, cols = frames
    yy, xx = np.mgrid[-half:half, -half:half]
    stack = np.empty((len(centers), 2*half, 2*half), dtype=volume.dtype)
    for i, center in enumerate(centers):
        coords = center[:,None,None] + cols[i,:,None,None]*xx + rows[i,:,None,None]*yy
        stack[i] = ndi.map_coordinates(volume, coords, order=1, mode="constant")
    return stack


def straighten(volume, path, half=16, *, sampled=False):
    """Orthogonal cross sections in the original intensities, one voxel apart."""
    return sample_frames(volume, straight_frames(path,sampled=sampled), half)
