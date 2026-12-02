"""CPU start detector: a shared candidate-centred radial frame in TIFF ZYX."""
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import expit


LEGACY_ARCH = "seed-conv3d-d4-h12-v1"
ARCH = "seed-radial3d-d4-h12-v2"
OFFSETS = np.array(list(product((-4, 0, 4), repeat=3)))
SHAPES = ((27, 12), (12,), (12, 1), (1,))


def annotations(roots, tillers):
    pairs = [(r["seed"], tillers[r["talle"]-1]) for r in roots]
    pairs = np.asarray(pairs, dtype=float).reshape(-1, 2, 3)
    pairs = pairs[np.linalg.norm(pairs[:,0]-pairs[:,1], axis=1) > 1e-6]
    return pairs[:,0], pairs[:,1]


def fingerprint(seeds, tillers):
    return sha256(np.asarray([seeds, tillers], dtype="<f8").tobytes()).hexdigest()


def aligned_features(volume, points, tiller):
    """Return valid rows and patches indexed (outward, transverse, transverse).

    Each point has its own basis, also for jittered training examples. The least
    parallel TIFF axis fixes the roll; training may augment roll, never polarity.
    """
    points = np.asarray(points, dtype=float)
    delta = points - tiller
    length = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(length) & (length > 1e-6)
    if not valid.any():
        return valid, np.empty((0, len(OFFSETS)), np.float32)
    d = delta[valid] / length[valid, None]
    u = np.cross(d, np.eye(3)[np.argmin(abs(d), axis=1)])
    u /= np.linalg.norm(u, axis=1)[:, None]
    basis = np.stack((d, u, np.cross(d, u)), axis=1)
    coords = points[valid, None, :] + OFFSETS @ basis
    # Crop BEFORE scipy conversion (e.g. non-native endian TIFF). Never
    # convert an entire memory-mapped stack just to read one patch batch.
    lo = np.clip(np.floor(coords.min(axis=(0,1))).astype(int), 0, np.array(volume.shape)-1)
    hi = np.clip(np.ceil(coords.max(axis=(0,1))).astype(int), 0, np.array(volume.shape)-1)
    src = volume[tuple(slice(a,b+1) for a,b in zip(lo,hi))]
    if src.dtype.name == "float16":
        src = src.astype(np.float32)
    features = map_coordinates(src, (coords-lo).transpose(2,0,1), order=1,
                               output=np.float32, mode="nearest", prefilter=False)
    return valid, features


def unpack(model):
    weights = [np.asarray(w, dtype=np.float32) for w in model["weights"]]
    if (model["architecture"] != ARCH or tuple(w.shape for w in weights) != SHAPES
            or not all(np.isfinite(w).all() for w in weights)
            or not np.isfinite(model["center"]) or not np.isfinite(model["scale"])
            or model["scale"] <= 0):
        raise ValueError("Paramètres du réseau de départs invalides.")
    return weights


def normalize(values, center, scale):
    return np.clip((values-center)/scale, -6, 6)


def forward(x, weights):
    kernel, bias, output, intercept = weights
    h = np.tanh(x @ kernel + bias)
    return h, expit(h @ output + intercept)


def fit(volume, seeds, tillers, previous=None, cancel=None):
    """Warm-start after each validation; rehearse old seeds, never train on tracks."""
    seeds, tillers = (np.asarray(a, dtype=float) for a in (seeds,tillers))
    if (not len(seeds) or seeds.ndim != 2 or seeds.shape[1] != 3 or seeds.shape != tillers.shape
            or not np.isfinite([seeds,tillers]).all()
            or np.any(np.linalg.norm(seeds-tillers, axis=1) <= 1e-6)):
        raise ValueError("Un départ validé avec une direction talle → départ est nécessaire.")
    rng = np.random.default_rng(71 + len(seeds))
    start = previous["trained"] if previous else 0
    if not 0 <= start < len(seeds):
        raise ValueError("Nombre de départs incompatible avec cette mise à jour.")
    if previous:
        if previous["annotations"] != fingerprint(seeds[:start], tillers[:start]):
            raise ValueError("Annotations incompatibles avec le réseau de départs.")
        weights = [w.copy() for w in unpack(previous)]
        center, scale = previous["center"], previous["scale"]
    else:
        local = volume[tuple(slice(max(0,s-16), s+17) for s in np.rint(seeds[0]).astype(int))]
        center = float(np.median(local))
        scale = max(float(np.std(local, dtype=np.float64)), 1e-6)
        weights = [(rng.normal(size=shape)*.18).astype(np.float32) if len(shape) == 2
                   else np.zeros(shape, np.float32) for shape in SHAPES]

    indices = np.arange(start, len(seeds))
    if start:
        indices = np.r_[indices, rng.choice(start, min(start, 12), replace=False)]
    # Only supervise the local annotation neighbourhood; overlapping labels use max.
    xs, ys = [], []
    for index in indices:
        if cancel is not None and cancel.is_set():
            return None
        seed = seeds[index]
        delta = np.r_[rng.normal(0, 3, (96,3)), rng.uniform(-14,14,(160,3)), [[0,0,0]]]
        points = np.clip(seed + np.rint(delta).astype(int), 0, np.array(volume.shape)-1)
        valid, features = aligned_features(volume, points, tillers[index])
        points = points[valid]
        nearby = seeds[(np.max(abs(seeds-seed), axis=1) <= 32)
                       & (tillers == tillers[index]).all(axis=1)]
        sq_dist = np.min(np.sum((points[:,None]-nearby)**2, axis=2), axis=1)
        xs.append(normalize(features, center, scale).reshape(-1,3,3,3))
        ys.append(np.exp(-sq_dist/(2*5**2)))
    x, y = np.concatenate(xs), np.concatenate(ys).astype(np.float32)
    m, v = ([np.zeros_like(w) for w in weights] for _ in range(2))
    for step in range(1, 81):
        if cancel is not None and cancel.is_set():
            return None
        idx = rng.integers(len(y), size=96)
        patch = np.rot90(x[idx], int(rng.integers(4)), axes=(2,3))
        if rng.integers(2):
            patch = patch[:,:,:,::-1]
        patch = patch.reshape(len(idx), 27)
        h, score = forward(patch, weights)
        err = (score-y[idx,None])/len(idx)
        dh = (err @ weights[2].T)*(1-h*h)
        grads = (patch.T @ dh, dh.sum(axis=0), h.T @ err, err.sum(axis=0))
        for i, g in enumerate(grads):
            m[i] = .9*m[i]+.1*g
            v[i] = .999*v[i]+.001*g*g
            weights[i] -= .008*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    return dict(architecture=ARCH, trained=len(seeds), annotations=fingerprint(seeds,tillers),
                center=center, scale=scale,
                weights=[w.tolist() for w in weights])


def predict(volume, points, tiller, model):
    valid, features = aligned_features(volume, points, tiller)
    result = np.full(len(valid), np.nan, np.float32)
    result[valid] = forward(normalize(features, model["center"], model["scale"]),
                            unpack(model))[1][:,0]
    return result
