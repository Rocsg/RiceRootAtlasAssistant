"""Short-range registration of whole sections on the current tracking axis."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import correlate


def _patch(plane, center, radius):
    lo, hi = center-radius, center+radius+1
    if np.any(lo < 0) or np.any(hi > plane.shape):
        return None
    return ndi.gaussian_filter(plane[lo[0]:hi[0], lo[1]:hi[1]].astype(float), 1.)


def _unit(patch):
    centered = patch-patch.mean()
    norm = np.linalg.norm(centered)
    return centered/norm if norm > 1e-8 else None


def _match(search, template):
    size = template.shape[0]
    def sums(image):
        ii = np.pad(image.cumsum(0).cumsum(1), ((1,0),(1,0)))
        return ii[size:,size:]-ii[:-size,size:]-ii[size:,:-size]+ii[:-size,:-size]
    energy = sums(search**2)-sums(search)**2/template.size
    ncc = correlate(search, template, mode="valid", method="fft") / np.sqrt(np.maximum(energy,1e-12))
    peak = np.array(np.unravel_index(ncc.argmax(), ncc.shape))
    y,x = np.ogrid[:ncc.shape[0],:ncc.shape[1]]
    best = ncc[tuple(peak)]
    if best < .65 or best-ncc[(y-peak[0])**2+(x-peak[1])**2 >= 16].max() < .015:
        return None
    return peak-(np.array(ncc.shape)-1)//2


class SectionGuide:
    def __init__(self):
        self.key = self.reference = self.end = None

    def propose(self, volume, pos, axis, index):
        pos = np.rint(pos).astype(int)
        center = np.delete(pos, axis)
        sign = index-pos[axis]
        planes = np.moveaxis(volume, axis, 0)
        key = (axis, sign)
        if self.key != key:
            self.reference = self.end = None
            self.key = key
        if self.end is None or sign*(index-self.end) > 0:
            start = center
            # Keep the registration track independent of small ranking errors,
            # but re-anchor after a veto or a substantial disagreement.
            if self.end is not None and self.target is not None and np.linalg.norm(center-self.target) <= 4:
                start = self.target
            else:
                self.reference = None
            self.start_index = pos[axis]
            self.start = start
            self.end = int(np.clip(self.start_index+5*sign, 0, len(planes)-1))
            self.target = None
            previous = _patch(planes[self.start_index], start, 30)
            search = _patch(planes[self.end], start, 37)
            if previous is not None and search is not None:
                unit = _unit(previous)
                if unit is not None:
                    if self.reference is None or abs(self.start_index-self.anchor) >= 100:
                        self.reference, self.anchor = unit, self.start_index
                    offset = _match(search, .6*unit+.4*self.reference)
                    if offset is not None:
                        self.target = start+offset
        if self.target is None:
            return None
        fraction = (index-self.start_index)/(self.end-self.start_index)
        return self.start+fraction*(self.target-self.start)
