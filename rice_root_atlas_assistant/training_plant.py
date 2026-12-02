"""Repeatable voxel phantom and ground truth for the navigation tutorial."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from . import stake
from .ray_pick import section_masks


COLLAR = (111, 72, 72)
HOOK = (62, 88, 52)
LANDING_Z = 62
NEARBY_ROOTS_Z = 71
EXAM_Z = 36
VOXEL_UM = 75
ROOT_RADIUS_UM = (300, 500)
STAKE_SLICES = (70, 210)


def stake_center(z):
    return 48 + .025*z, 116 + .04*z


@dataclass(frozen=True)
class TrainingPlant:
    volume: np.ndarray
    twin: np.ndarray
    other: np.ndarray
    stake_voxels: np.ndarray
    background_noise: tuple[float, float]

    def mask_stake(self, model):
        display = stake.display_block(self.volume, section_masks([model], len(self.volume)),
                                      (0, 0, 0), self.volume.shape)
        if np.count_nonzero(display[self.stake_voxels]) > .12 * np.count_nonzero(self.stake_voxels):
            raise ValueError("Too much of the stake is still visible. Move the points closer to its outer edge.")
        if np.any((display == 0) & (self.volume >= 30) & ~self.stake_voxels):
            raise ValueError("The mask cuts into the plant. Tighten the outlines around the stake.")
        return stake.display_block(self.volume, section_masks([model], len(self.volume)),
                                   (0, 0, 0), self.volume.shape, noise=self.background_noise)

    def at_oval_center(self, point, target_z):
        z, y, x = point
        if abs(z - target_z) > 2:
            return False
        return np.linalg.norm(np.array([y, x]) - self.twin[round(z)]) <= 3.5

    def on_exam_root(self, point):
        if point is None:
            return False
        z, y, x = point
        return 29 <= z <= 55 and np.linalg.norm(np.array([y, x]) - self.twin[z]) <= 6


def _curve(knots):
    knots = np.asarray(knots, dtype=float)
    z = np.arange(np.ceil(knots[0, 0]), np.floor(knots[-1, 0]) + 1)
    return z, CubicSpline(knots[:, 0], knots[:, 1:])(z)


def _section_radius_um(radius_um, aspect, i, z, *, root=True):
    tapered = radius_um * (.66 + .34 * np.minimum(1., (i + 1) / 18)) * (1 + .05*np.sin(.18*z))
    if not root:
        return tapered
    low, high = ROOT_RADIUS_UM
    # Bound both semi-axes, including the oval profiles.
    return np.clip(tapered, low / min(1., aspect), high / max(1., aspect))


def make_training_plant(seed=173):
    volume = np.zeros((384, 144, 144), dtype=np.uint8)
    yy, xx = np.ogrid[:volume.shape[1], :volume.shape[2]]

    def paint(knots, radius_um, aspect=1, phase=0, core=33, *, root=False, cavities=(),
              zigzag=False):
        z_values, centers = _curve(knots)
        if zigzag:
            k = np.asarray(knots)
            centers[:, 1] = np.interp(z_values, k[:, 0], k[:, 2])
        path = np.full((len(volume), 2), np.nan)
        radii = _section_radius_um(radius_um, aspect, np.arange(len(z_values)), z_values, root=root) / VOXEL_UM
        if not root:
            radii[:] = radius_um / VOXEL_UM
        for z, (y, x), r in zip(z_values.astype(int), centers, radii):
            path[z] = y, x
            u, v = (xx - x) / r, (yy - y) / (aspect*r)
            d = np.hypot(v, u)
            angle = np.arctan2(yy - y, xx - x)
            intensity = (104 + 19*np.cos(5*angle + .11*z + phase) * d
                         + core*np.exp(-7*d*d) + 10*np.sin(.22*z + phase)
                         + 16*np.exp(-90*(d-.72)**2))
            tissue = np.where(d < 1, intensity * np.clip(2.4*(1.12-d), .3, 1), 0)
            for j, size in enumerate(cavities):
                theta = 2*np.pi*j/len(cavities) + .16*np.sin(.12*z + phase)
                c, s = np.cos(theta), np.sin(theta)
                radial, tangent = u*c + v*s - .61, v*c - u*s
                tissue[radial**2 + (tangent/.73)**2 <= size**2] = 0
            np.maximum(volume[z], tissue.astype(np.uint8), out=volume[z])
        return path

    paint([(103, 72, 72), COLLAR, (139, 73, 72), (200, 70, 75),
           (275, 62, 70), (355, 73, 81)], 675, 1.08)
    paint([(32, 96, 65), (43, 97, 40), (51, 96, 62), (57, 91, 47), HOOK,
           (66, 86, 53), (73, 83, 39), (81, 81, 59), (100, 78, 65), COLLAR],
          490, 1.05, 0, 85, root=True, zigzag=True, cavities=(.29, .20, .25, .16, .26, .21, .24, .18))
    other = paint([(16, 48, 62), (36, 57, 78), (48, 62, 88), (62, 75, 96),
                   (78, 76, 100), (95, 71, 89), COLLAR], 360, 1, 1.2, 55, root=True)
    twin = paint([(19, 97, 112), (36, 93, 78), (48, 88, 86), (62, 85, 95),
                  (77, 89, 107), (95, 82, 86), COLLAR], 320, 1.42, 2.8, 49,
                 root=True, cavities=(.24, .19, .23))
    for phase, knots in enumerate((
        [(23, 102, 24), (45, 82, 30), (69, 54, 35), (86, 46, 61), COLLAR],
        [(16, 36, 96), (41, 28, 94), (68, 34, 86), (92, 48, 76), COLLAR],
        [(28, 110, 93), (45, 114, 75), (73, 109, 66), (96, 93, 69), COLLAR],
        [(41, 37, 45), (62, 45, 52), (89, 58, 60), COLLAR],
    )):
        paint(knots, 300 + 20*phase, 1, phase, 110 if phase == 3 else 33, root=True)

    rng = np.random.default_rng(seed)
    occupied = volume != 0
    volume[occupied] = np.clip(volume[occupied].astype(np.int16)
                               + rng.integers(-7, 8, size=occupied.sum()), 31, 255)
    volume[~occupied] = rng.integers(0, 16, size=(~occupied).sum(), dtype=np.uint8)
    z = np.arange(len(volume))[:, None, None]
    cy, cx = stake_center(z)
    dy, dx = yy - cy, xx - cx
    support = (dy/15)**2 + (dx/10)**2 <= 1
    grain = 165 + 20*np.sin(1.7*dx + .06*dy) + 10*np.cos(.17*z + .7*dy)
    volume[support] = grain[support]
    sample = volume[60:65, 12:17, 12:17]
    return TrainingPlant(volume, twin, other, support, (float(sample.mean()), float(sample.std())))
