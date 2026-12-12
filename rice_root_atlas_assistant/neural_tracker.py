"""CPU/CUDA centreline transfer from SegFormer3D (Perera, Navard & Yilmaz, 2024).

Only the frozen first transformer stage is used. Three tangent-aligned cubes
(behind, current, ahead) condition a local ranking head, not a tumour mask.
No network access, upstream source, or weights are bundled. For a first fit
place the official BraTS2017 weights at ``source_path()`` or set
RICE_SEGFORMER3D_WEIGHTS. The upstream repository is GPL-3.0; there is no
separate permissive weight licence on the mirror. Portable models contain
part of those weights: verify rights before redistributing them.
"""
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, label


STEP, HISTORY = 5, 3
LOCAL_ARCH = "brats17-segformer3d-transport-rank-v2"
ARCH = "brats17-segformer3d-transport-multiscale-v3"
TUNED_CONTEXT_ARCH = "brats17-segformer3d-tail-mlp-v1"
TUNED_ARCH = "brats17-segformer3d-tail-mlp-64-v2"
TUNED_ARCHS = (TUNED_ARCH, TUNED_CONTEXT_ARCH)
OLD_ARCH = "brats17-segformer3d-stage1-rank-v1"
OFFICIAL = "https://drive.google.com/file/d/1MfcyyS6yEEC2-wQ5SHgC3v9sUVo285-I/view"
MIRROR = "https://huggingface.co/pnavard/SegFormer3D/resolve/main/segformer3d_brats_best.pth"
SHA256 = "483662ce1f1dbbaf0b5451b716d4fd3d56ada215218c37790d576e2b3c10b063"
_STAGE_SHA256 = "e10bab9ea3b33de5aff59c051782ea895a08815a35cea039a64e40231e19cfd2"
NOTICE = "SegFormer3D, Perera/Navard/Yilmaz, CVPRW 2024; https://github.com/OSUPCVLab/SegFormer3D"
_R = 16
_SEARCH = 6
_LOCAL_DIM = 32 * 2 + 3
_DIM = _LOCAL_DIM + 32
_GRID = np.indices((2*_R+1,)*3, dtype=np.float32).reshape(3, -1) - _R
PATCH64_SHAPE = (33, 64, 64)
PATCH64_VOXEL_UM = 17.
RANKING_MARGIN = 1.
RANKER_EPOCHS = 64
RANKER_LEARNING_RATE = .08
RANKER_REGULARIZATION = .02
_GRID64 = (np.indices(PATCH64_SHAPE, dtype=np.float32)
           - ((np.asarray(PATCH64_SHAPE, dtype=np.float32)-1)/2)[:,None,None,None]).reshape(3, -1)


def _torch():
    try:
        import torch
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
            raise RuntimeError("PyTorch >= 2.6 requis.")
        return torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("Installer PyTorch >= 2.6 (CPU ou CUDA).") from exc


@lru_cache(maxsize=1)
def _backend():
    t = _torch()
    if os.getenv("RICE_ATLAS_DEVICE","auto").lower()=="cpu":
        return "cpu","CPU (battery-saving mode forced)"
    if not t.cuda.is_available():
        return "cpu","CPU (CUDA indisponible)"
    try:
        t.ones(1,device="cuda").add_(1).item()
        return "cuda","GPU CUDA · "+t.cuda.get_device_name()
    except RuntimeError as exc:
        return "cpu",f"CPU (CUDA test failed: {exc})"


_cuda_failure = None


def device_status():
    try:
        return f"CPU (repli CUDA : {_cuda_failure})" if _cuda_failure else _backend()[1]
    except RuntimeError as exc:
        return f"network unavailable: {exc}"


@lru_cache(maxsize=1)
def _cuda_encoder(items):
    return {name:tensor.to("cuda") for name,tensor in items}


def source_path():
    override = os.getenv("RICE_SEGFORMER3D_WEIGHTS")
    if override:
        return Path(override).expanduser()
    return Path(_torch().hub.get_dir()) / "checkpoints" / "segformer3d_brats_best.pth"


@lru_cache(maxsize=4)
def _digest(path, size, mtime):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _verified_source():
    path = source_path()
    try:
        info = path.stat()
    except FileNotFoundError:
        raise ValueError(f"Poids BraTS absents : {path}. Source : {OFFICIAL}") from None
    if info.st_size != 18220102 or _digest(path, info.st_size, info.st_mtime_ns) != SHA256:
        raise ValueError("Le SHA256 du checkpoint BraTS officiel ne correspond pas.")
    return path


def availability():
    """Whether a *first* fit is possible. Imported models need only CPU torch."""
    try:
        _torch()
        _verified_source()
    except (OSError, RuntimeError, ValueError) as exc:
        return False, str(exc)
    return True, f"{device_status()} · SegFormer3D BraTS2017 weights verified."


def _shapes():
    shapes = {}
    def pair(name, weight, bias):
        shapes[name+".weight"], shapes[name+".bias"] = weight, bias
    pair("embed_1.patch_embeddings", (32,4,7,7,7), (32,))
    pair("embed_1.norm", (32,), (32,))
    pair("norm1", (32,), (32,))
    for i in range(2):
        p = f"tf_block1.{i}."
        for name in ("norm1", "norm2", "attention.sr_norm"):
            pair(p+name, (32,), (32,))
        for name, n, m in (("attention.query",32,32), ("attention.key_value",64,32),
                           ("attention.proj",32,32), ("mlp.fc1",128,32), ("mlp.fc2",32,128)):
            pair(p+name, (n,m), (n,))
        pair(p+"attention.sr", (32,32,4,4,4), (32,))
        pair(p+"mlp.dwconv.dwconv", (128,1,3,3,3), (128,))
        pair(p+"mlp.dwconv.bn", (128,), (128,))
        for name in ("running_mean", "running_var"):
            shapes[p+"mlp.dwconv.bn."+name] = (128,)
    return shapes


_SHAPES = _shapes()
_TAIL = {k: v for k, v in _SHAPES.items() if k.startswith("tf_block1.1.")
         and k.endswith((".weight", ".bias"))}
_MLP = {"h1.weight": (64, _LOCAL_DIM), "h1.bias": (64,), "h2.weight": (16, 64),
        "h2.bias": (16,), "out.weight": (1, 16)}
_MLP_CONTEXT = {**_MLP, "h1.weight": (64, _DIM)}


def _validate(model, *, allow_legacy=False):
    t = _torch()
    tuned = isinstance(model, dict) and model.get("architecture") in TUNED_ARCHS
    architectures = (*TUNED_ARCHS, ARCH, LOCAL_ARCH) + ((OLD_ARCH,) if allow_legacy else ())
    if (not isinstance(model, dict) or model.keys() != {
            "architecture", "source_sha256", "attribution", "encoder", "head", "weak", "strong"} | ({"tail"} if tuned else set())
            or model["architecture"] not in architectures or model["source_sha256"] != SHA256
            or model["attribution"] != NOTICE
            or any(type(model[k]) is not int or model[k] < 0 for k in ("weak", "strong"))
            or not isinstance(model["encoder"], dict) or model["encoder"].keys() != _SHAPES.keys()):
        raise ValueError("Incompatible centerline model format.")
    dim = _DIM if model["architecture"]==ARCH else _LOCAL_DIM
    tensors = [(k, model["encoder"][k], s) for k,s in _SHAPES.items()]
    if tuned:
        mlp = _MLP if model["architecture"] == TUNED_ARCH else _MLP_CONTEXT
        for group, shapes in (("tail", _TAIL), ("head", mlp)):
            if not isinstance(model[group], dict) or model[group].keys() != shapes.keys():
                raise ValueError(f"Incompatible parameters: {group}.")
            tensors.extend((k, model[group][k], s) for k,s in shapes.items())
    else:
        tensors.append(("head", model["head"], (dim,)))
    for key, v, shape in tensors:
        if (type(v) is not t.Tensor or v.device.type != "cpu" or v.layout != t.strided
                or v.dtype != t.float32 or tuple(v.shape) != shape or not v.is_contiguous()
                or not np.isfinite(v.detach().numpy()).all()
                or (key.endswith("running_var") and (v.detach().numpy() < 0).any())):
            raise ValueError(f"Tenseur centreline invalide : {key}")
    digest = hashlib.sha256()
    for key in sorted(_SHAPES):
        digest.update(model["encoder"][key].detach().numpy().astype("<f4", copy=False))
    if digest.hexdigest() != _STAGE_SHA256:
        raise ValueError("Frozen-stage weights do not match BraTS2017.")
    return model


def save(model, path):
    """Validate first; never leave a partial checkpoint in place."""
    _validate(model)
    path = Path(path)
    staged = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    try:
        _torch().save(model, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load(path, *, allow_legacy=False):
    if Path(path).stat().st_size > 2_000_000:
        raise ValueError("Checkpoint centreline trop grand.")
    model = _torch().load(path, weights_only=True, map_location="cpu")
    if isinstance(model,dict) and model.get("architecture")==OLD_ARCH and not allow_legacy:
        raise ValueError("Legacy centerline frame: retrain from validated roots before transfer.")
    return _validate(model,allow_legacy=allow_legacy)


def _stage(weights, cubes, *, stride=4, stage=1):
    """Run one pretrained SegFormer3D encoder stage."""
    if stage not in (1, 2, 3, 4) or (stage == 1 and stride not in (1, 4)):
        raise ValueError("Pas de l'encodeur attendu : 1 ou 4 voxels.")
    t = _torch()
    f = t.nn.functional
    def args(name):
        return weights[name+".weight"], weights[name+".bias"]
    def norm(x, name):
        return f.layer_norm(x, (x.shape[-1],), *args(name))
    def linear(x, name):
        return f.linear(x, *args(name))
    def tokens(x):
        return x.flatten(2).transpose(1, 2)
    embed = f"embed_{stage}"
    w, b = args(f"{embed}.patch_embeddings")
    # Replicating one normalized CT channel into all MRI channels is exactly
    # equivalent to summing the input kernels before convolution.
    if stage == 1:
        x = f.conv3d(cubes[:, None], w.sum(1, keepdim=True), b, stride=stride, padding=3)
    else:
        x = f.conv3d(cubes, w, b, stride=2, padding=1)
    spatial = x.shape[-3:]
    def grid(v):
        return v.transpose(1, 2).reshape(len(cubes), -1, *spatial)
    x = norm(tokens(x), f"{embed}.norm")
    heads = (1, 2, 5, 8)[stage-1]
    ratio = (4, 2, 1, 1)[stage-1]
    def split(v):
        return v.reshape(*v.shape[:2], heads, -1).transpose(1, 2)
    for i in range(2):
        p = f"tf_block{stage}.{i}."
        a = norm(x, p+"norm1")
        reduced = a
        if ratio > 1:
            reduced = tokens(f.conv3d(grid(a), *args(p+"attention.sr"), stride=ratio))
            reduced = norm(reduced, p+"attention.sr_norm")
        kv = linear(reduced, p+"attention.key_value")
        k, v = kv.chunk(2, dim=-1)
        q = linear(a, p+"attention.query")
        a = f.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(1, 2).reshape_as(q)
        x = x + linear(a, p+"attention.proj")
        m = grid(linear(norm(x, p+"norm2"), p+"mlp.fc1"))
        m = f.conv3d(m, *args(p+"mlp.dwconv.dwconv"), padding=1, groups=m.shape[1])
        bn = p+"mlp.dwconv.bn"
        m = f.batch_norm(m, weights[bn+".running_mean"], weights[bn+".running_var"], *args(bn))
        x = x + linear(f.gelu(tokens(m)), p+"mlp.fc2")
    return grid(norm(x, f"norm{stage}"))


def _frame(history, tiller=None):
    """Causal frame, transported on fixed arclength stations from the root seed."""
    h = np.asarray(history,dtype=float)
    if h.ndim!=2 or h.shape[1]!=3 or not len(h) or not np.isfinite(h).all():
        return None
    h,arc = _line(h)
    end = arc[-1]
    stations = np.arange(STEP,end-1e-8,STEP)
    if end>1e-8:
        stations = np.r_[stations,end]
    def sample(s):
        return np.stack([np.interp(s,arc,col) for col in h.T],axis=-1)
    directions = sample(stations)-sample(np.maximum(0,stations-(HISTORY-1)*STEP))
    initial = h[0]-np.asarray(tiller) if tiller is not None else None
    if initial is not None and np.linalg.norm(initial)>1e-8:
        directions = np.vstack((initial,directions))
    if not len(directions):
        return None
    lengths = np.linalg.norm(directions,axis=1)
    if np.any(lengths < 1e-6) or (len(h)>1 and directions[-1] @ (h[-1]-h[-2])<=0):
        return None
    directions /= lengths[:,None]
    d = directions[0]
    u = np.cross(d, np.eye(3)[np.argmin(abs(d))])
    u /= np.linalg.norm(u)
    for tangent in directions[1:]:
        # Shortest rotation carrying d to tangent; u is perpendicular to d.
        denom = 1+d @ tangent
        if denom<1e-6:
            return None
        u -= ((u @ tangent)/denom)*(d+tangent)
        u /= np.linalg.norm(u)
        d = tangent
    return h[-1], np.stack([d, u, np.cross(d,u)])


def _patches(volume, frame, *, wide=False, voxel_um=10., photometry=None):
    point, axes = frame
    center = point + STEP*axes[0]
    shape = np.asarray(volume.shape)
    if shape.shape != (3,) or np.any(center < 0) or np.any(center > shape-1):
        return None
    # Slice before materializing: dask/memmap acquisitions stay out of RAM.
    coords = (axes.T @ _GRID)[None] + (
        point + np.array([-STEP,0,STEP])[:,None]*axes[0])[:,:,None]
    lo = np.clip(np.floor(coords.min(axis=(0,2))).astype(int), 0, shape-1)
    hi = np.clip(np.ceil(coords.max(axis=(0,2))).astype(int), 0, shape-1)
    box = np.asarray(volume[tuple(slice(a,b+1) for a,b in zip(lo,hi))], dtype=np.float32)
    cubes = map_coordinates(box, (coords-lo[:,None]).transpose(1,0,2),
                            order=1, mode="nearest").reshape(3, 33,33,33)
    if not np.isfinite(cubes).all() or (not wide and np.ptp(cubes[-1,_R]) <= 1e-6):
        return None
    cubes = np.clip((cubes - cubes.mean()) / max(cubes.std(), 1e-6), -6, 6)
    if wide:
        if not np.isfinite(voxel_um) or voxel_um <= 0:
            raise ValueError("Taille de voxel invalide pour le champ neuronal.")
        spacing = max(1.,1000./(32*voxel_um))
        coords = center[:,None]+axes.T@(_GRID*spacing)
        if isinstance(volume,np.ndarray):
            context = map_coordinates(volume,coords,output=np.float32,order=1,mode="nearest")
        else:
            # Sample sparse points without materialising a millimetre cube at native resolution.
            xyz = np.clip(coords,0,shape[:,None]-1)
            lower = xyz.astype(int)
            frac = xyz-lower
            context = np.zeros(xyz.shape[1],dtype=np.float32)
            for corner in np.ndindex(2,2,2):
                bits = np.array(corner)[:,None]
                idx = tuple(np.minimum(lower+bits,shape[:,None]-1))
                context += np.prod(np.where(bits,frac,1-frac),axis=0)*np.asarray(volume.vindex[idx])
        context = context.reshape(33,33,33)
        if not np.isfinite(context).all() or (context.std()<1e-6 and cubes.std()<1e-6):
            return None
        context = np.clip((context-context.mean())/max(context.std(),1e-6),-6,6)
        cubes = np.concatenate((cubes,context[None]))
    if photometry is not None:
        gain, bias = photometry
        cubes = np.clip(cubes*gain+bias, -6, 6)
    return cubes, center, spacing if wide else 1.


def patch_step(architecture, voxel_um):
    if architecture != TUNED_ARCH:
        return STEP
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("Taille de voxel invalide pour le champ neuronal.")
    return STEP * PATCH64_VOXEL_UM / voxel_um


def _patches64(volume, frame, *, voxel_um, photometry=None):
    point, axes = frame
    step = patch_step(TUNED_ARCH, voxel_um)
    spacing = step / STEP
    center = point + step*axes[0]
    shape = np.asarray(volume.shape)
    if shape.shape != (3,) or np.any(center < 0) or np.any(center > shape-1):
        return None
    oriented = np.asarray(axes.T, dtype=np.float32) @ (_GRID64 * np.float32(spacing))
    centers = point + np.array([-step, 0, step])[:,None]*axes[0]
    sigma = .5*np.sqrt(max(0., spacing**2-1.))
    margin = int(np.ceil(4*sigma))
    lo = np.clip(np.floor(oriented.min(axis=1)+centers.min(axis=0)).astype(int)-margin, 0, shape-1)
    hi = np.clip(np.ceil(oriented.max(axis=1)+centers.max(axis=0)).astype(int)+margin, 0, shape-1)
    box = np.asarray(volume[tuple(slice(a,b+1) for a,b in zip(lo,hi))], dtype=np.float32)
    if sigma > 0:
        box = gaussian_filter(box, sigma, mode="nearest")
    cubes = np.stack([map_coordinates(box, oriented + np.asarray(p-lo, dtype=np.float32)[:,None],
                                      order=1, mode="nearest").reshape(PATCH64_SHAPE) for p in centers])
    if not np.isfinite(cubes).all() or cubes.std() <= 1e-6:
        return None
    cubes = np.clip((cubes-cubes.mean())/cubes.std(), -6, 6)
    if photometry is not None:
        gain, bias = photometry
        cubes = np.clip(cubes*gain+bias, -6, 6)
    return cubes, center, spacing


def _features(volume, frame, encoder, *, wide=False, voxel_um=10., photometry=None):
    patches = _patches(volume, frame, wide=wide, voxel_um=voxel_um, photometry=photometry)
    if patches is None:
        return None
    cubes, center, spacing = patches
    def forward(weights, inputs):
        t = _torch()
        grid = _stage(weights, inputs)
        # Token centres are spaced four voxels apart (padding 3, kernel 7).
        return t.nn.functional.interpolate(grid[:,:,4], size=(33,33), mode="bilinear",
                                           align_corners=True).cpu().numpy()
    features = encode_blocks(encoder,cubes,forward)
    window = slice(_R-_SEARCH,_R+_SEARCH+1)
    ahead = features[2,:,window,window]
    reference = features[:2,:,_R,_R].mean(0)[:,None,None]
    image = cubes[2,_R]
    smooth = gaussian_filter(image, 1.2)
    local = smooth - gaussian_filter(image, 3)
    feats = np.concatenate([ahead, abs(ahead-reference),
                            np.stack([image, smooth, local])[:,window,window]])
    if wide:
        # Return scores on the original voxel grid, NOT on the coarse context grid.
        xy = _R+np.arange(-_SEARCH,_SEARCH+1)/spacing
        indices = np.stack(np.meshgrid(xy,xy,indexing="ij"))
        feats = np.concatenate((feats,[map_coordinates(channel,indices,order=1)
                                       for channel in features[3]]))
    return np.moveaxis(feats, 0, -1), center


def encode_blocks(encoder,cubes,forward):
    global _cuda_failure
    t = _torch()
    with t.inference_mode():
        inputs = t.from_numpy(cubes)
        if not _cuda_failure and _backend()[0]=="cuda":
            try:
                return forward(_cuda_encoder(tuple(encoder.items())),inputs.to("cuda"))
            except RuntimeError as exc:
                _cuda_failure = str(exc)
                _cuda_encoder.cache_clear()
                logging.getLogger("rice_root_atlas_assistant").warning(
                    "SegFormer3D: CUDA failed, continuing on CPU: %s",exc)
        return forward(encoder,inputs)


def _line(path):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or not len(path) or path.shape[1] != 3 or not np.isfinite(path).all():
        raise ValueError("Trajet ZYX non valide.")
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0),axis=1)>1e-6]
    path = path[keep]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0),axis=1))]
    return path, arc


def _examples(root, limit, *, step=STEP):
    path, arc = _line(root["path"])
    if np.linalg.norm(root["seed"]-path[-1]) < np.linalg.norm(root["seed"]-path[0]):
        path, arc = _line(path[::-1])
    def sample(s):
        return np.array([np.interp(s, arc, a) for a in path.T]).T
    def prefix(end):
        return np.vstack((path[arc<end-1e-8],sample(end)))
    s = np.arange(step if "tiller_zyx" in root else 3*step, arc[-1]+1e-6, step)
    for i in np.linspace(0,len(s)-1,min(len(s),limit),dtype=int):
        yield prefix(s[i]-step), sample(s[i]), None
    for record in root.get("center_corrections", []):
        after = np.asarray(record["after"], dtype=float)
        before = np.asarray(record["before"], dtype=float)
        # Index is on the raw proposal, not the arclength-resampled path.
        raw = root.get("raw_path", root["path"])
        index = int(record["index"])
        if (not 0 <= index < len(raw) or after.shape != (3,) or before.shape != (3,)
                or not np.isfinite([after,before]).all()):
            raise ValueError("Correction centreline invalide.")
        # Raw index also disambiguates self-crossings; transfer normalized
        # arclength, then find corrected position in a short neighbourhood.
        _, raw_arc = _line(raw[:index+1])
        _, total_arc = _line(raw)
        guess = arc[-1]*raw_arc[-1]/max(total_arc[-1], 1e-6)
        if np.linalg.norm(path[0]-raw[-1]) < np.linalg.norm(path[0]-raw[0]):
            guess = arc[-1]-guess
        nearby = abs(arc-guess) <= max(3*step, np.min(abs(arc-guess)))
        nearest = np.where(nearby, np.linalg.norm(path-after,axis=1), np.inf).argmin()
        end = arc[nearest]-step
        if end > 0:
            yield prefix(end), after, before


def initial_ranker(previous=None):
    t = _torch()
    if previous is None:
        state = t.load(_verified_source(), map_location="cpu", weights_only=True)
        encoder = {k: state["segformer_encoder."+k] for k in _SHAPES}
        head = t.zeros(_DIM)
    else:
        _validate(previous,allow_legacy=True)
        encoder = previous["encoder"]
        head = previous["head"].detach().clone() if previous["architecture"]==ARCH else t.zeros(_DIM)
        if previous["architecture"]==LOCAL_ARCH:
            head[:_LOCAL_DIM] = previous["head"]
    return encoder, head


def rolled_frame(frame, angle):
    p, (d, u, v) = frame
    c, s = np.cos(angle), np.sin(angle)
    return p, np.stack((d, c*u+s*v, -s*u+c*v))


def ranking_examples(volume, roots, encoder, *, cancelled=None, augment=False,
                     check=None, stations=None, capture=None, patch64=False):
    if patch64 and capture is None:
        raise ValueError("The 64 × 64 format requires a patch cache.")
    roots = list(roots)
    samples, importance = [], []
    weak = strong = 0
    rng = np.random.default_rng(2026)
    for root in roots:
        limit = stations or max(1,min(16,96//len(roots)))
        voxel_um = root.get("voxel_um",10.)
        step = patch_step(TUNED_ARCH, voxel_um) if patch64 else STEP
        for i, (history, after, before) in enumerate(_examples(root, limit, step=step)):
            if check:
                check()
            if cancelled is not None and cancelled.is_set():
                return None
            frame = _frame(history,root.get("tiller_zyx"))
            if frame is None:
                continue
            kwargs = {}
            if augment:
                if i % 3:
                    continue
                frame = rolled_frame(frame, rng.uniform(-np.pi, np.pi))
                kwargs["photometry"] = rng.uniform(.9, 1.1), rng.uniform(-.12, .12)
            settings = dict(voxel_um=voxel_um, **kwargs)
            if patch64:
                result = _patches64(volume,frame,**settings)
            elif capture is None:
                result = _features(volume,frame,encoder,wide=True,**settings)
            else:
                result = _patches(volume,frame,wide=True,**settings)
            if result is None:
                continue
            field, center = result[:2]
            def index_of(p):
                return np.rint((frame[1][1:] @ (p-center))).astype(int) + _SEARCH
            y, x = index_of(after)
            side = 2*_SEARCH+1
            if not (0 <= y < side and 0 <= x < side):
                continue
            # Only two local *ranking* comparisons, not background voxels.
            # A correction supersedes weak evidence with an explicit rejected location.
            neighbours = [(y-3,x),(y+3,x),(y,x-3),(y,x+3)]
            off = (weak+strong) % 4
            refs = [neighbours[off], neighbours[(off+2)%4]]
            rejected = tuple(index_of(before)) if before is not None else None
            if rejected is not None:
                refs.insert(0, rejected)
            refs = [(a,b) for a,b in refs if 0 <= a < side and 0 <= b < side and (a,b) != (y,x)]
            if refs:
                if capture is None:
                    samples.extend(field[y,x]-field[a,b] for a,b in refs)
                    importance.extend([6. if before is not None else 1.] * len(refs))
                elif patch64:
                    capture(field, result[2], (y,x), refs, before is not None, augment,
                            distance=np.linalg.norm(np.diff(history,axis=0),axis=1).sum(),
                            rejected=rejected if rejected in refs else None)
                else:
                    capture(field, result[2], (y,x), refs, before is not None, augment)
                weak += before is None
                strong += before is not None
    return (np.asarray(samples, dtype=np.float32).reshape(-1, _DIM),
            np.asarray(importance, dtype=np.float32), weak, strong)


def fit_ranker(encoder, head, samples, importance, weak, strong, *, check=None, on_epoch=None):
    if not len(samples):
        raise ValueError("No annotated segment is available for neural tracking.")
    t = _torch()
    delta = t.from_numpy(samples)
    weight = t.from_numpy(importance)
    # Small convex pairwise logistic head, proximal warm-start regularization.
    initial = head.clone()
    head.requires_grad_()
    epochs = RANKER_EPOCHS
    for epoch in range(1, epochs+1):
        if check:
            check()
        loss = ((t.nn.functional.softplus(RANKING_MARGIN-delta@head)*weight).sum()/weight.sum()
                + RANKER_REGULARIZATION*(head-initial).square().sum())
        grad, = t.autograd.grad(loss, head)
        with t.no_grad():
            head -= RANKER_LEARNING_RATE*grad
        if on_epoch is not None:
            on_epoch(epoch, epochs, loss.item())
    return _validate(dict(architecture=ARCH, source_sha256=SHA256, attribution=NOTICE,
                          encoder=encoder, head=head.detach(), weak=weak, strong=strong))


def train(volume, roots, previous=None, *, cancelled=None):
    """Fit a tangent-plane ranker. Rehearse all supplied roots, no count-based split."""
    if cancelled is not None and cancelled.is_set():
        return None
    encoder, head = initial_ranker(previous)
    batch = ranking_examples(volume, roots, encoder, cancelled=cancelled)
    return None if batch is None else fit_ranker(encoder, head, *batch)


def score_plane(model, volume, history, *, tiller=None, voxel_um=10.):
    """Unthresholded candidate evidence, with its centre and transverse axes in ZYX."""
    frame = _frame(history,tiller)
    return frame_scores(model,volume,frame,voxel_um=voxel_um)


def frame_scores(model, volume, frame, *, voxel_um=10.):
    if frame is not None and model["architecture"] in TUNED_ARCHS:
        from .tail_ranker import inference
        patches = (_patches64(volume,frame,voxel_um=voxel_um) if model["architecture"] == TUNED_ARCH
                   else _patches(volume,frame,wide=True,voxel_um=voxel_um))
        if patches is None:
            return None
        cubes, center, spacing = patches
        return inference(model, cubes, spacing), center, frame[1][1:]
    result = _features(volume,frame,model["encoder"],wide=model["architecture"]==ARCH,
                       voxel_um=voxel_um) if frame is not None else None
    if result is None:
        return None
    field, center = result
    score = field @ model["head"].numpy()
    return (score,center,frame[1][1:]) if np.isfinite(score).all() else None


def predict(model, volume, history, *, tiller=None, voxel_um=10.):
    """Standalone neural decision (the hybrid tracker uses the whole score plane)."""
    result = score_plane(model,volume,history,tiller=tiller,voxel_um=voxel_um)
    if result is None:
        return None
    score,center,axes = result
    maxima, count = label(score == maximum_filter(score, size=5))
    if not count or not np.isfinite(score).all():
        return None
    i = np.unravel_index(score.argmax(), score.shape)
    peak = score[i]
    if (np.min(i) == 0 or np.max(i) == 2*_SEARCH or peak-np.median(score) < .25
            or np.sum(maxima == maxima[i]) > 4):
        return None
    others = (maxima > 0) & (maxima != maxima[i])
    if others.any() and peak-score[others].max() < max(.18, .18*(peak-np.median(score))):
        return None
    point = center + (np.asarray(i)-_SEARCH) @ axes
    if np.any(point < 0) or np.any(point > np.array(volume.shape)-1):
        return None
    return point
