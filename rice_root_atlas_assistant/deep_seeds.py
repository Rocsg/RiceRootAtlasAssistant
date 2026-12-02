"""Radial start detector with a frozen SegFormer3D encoder and a separate head."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import expit

from . import neural_tracker as net
from .seed_net import annotations, fingerprint

ARCH = "brats17-segformer3d-radial-start-v1"
DIM = 65
GRID = np.indices((17,17,17),dtype=np.float32).reshape(3,-1)-8
BATCH = 24


@lru_cache(maxsize=1)
def _encoder(path):
    state = net._torch().load(path,map_location="cpu",weights_only=True)
    return {k:state["segformer_encoder."+k] for k in net._SHAPES}


def _cubes(volume,points,tiller,angles,scales):
    d = points-tiller
    d /= np.linalg.norm(d,axis=1)[:,None]
    u = np.cross(d,np.eye(3)[np.argmin(abs(d),axis=1)])
    u /= np.linalg.norm(u,axis=1)[:,None]
    u = np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*np.cross(d,u)
    axes = np.stack((d,u,np.cross(d,u)),axis=2)
    coords = points[:,:,None]+(axes @ GRID)*scales[:,None,None]
    lo = np.clip(np.floor(coords.min(axis=(0,2))).astype(int),0,np.array(volume.shape)-1)
    hi = np.clip(np.ceil(coords.max(axis=(0,2))).astype(int),0,np.array(volume.shape)-1)
    box = np.asarray(volume[tuple(slice(a,b+1) for a,b in zip(lo,hi))])
    if box.dtype==np.float16:
        box = box.astype("f")
    return map_coordinates(box,(coords-lo[None,:,None]).transpose(1,0,2),order=1,
                           output=np.float32,mode="nearest").reshape(-1,17,17,17)


def _features(volume,points,tiller,center,scale,angles,scales):
    cubes = np.clip((_cubes(volume,points,tiller,angles,scales)-center)/scale,-6,6)
    def describe(weights,x):
        grid = net._stage(weights,x)
        return net._torch().cat((grid[:,:,2,2,2],grid.mean(dim=(2,3,4))),dim=1).cpu().numpy()
    encoder = _encoder(net._verified_source())
    features = net.encode_blocks(encoder,cubes,describe)
    return np.column_stack((features,cubes[:,7:10,7:10,7:10].mean(axis=(1,2,3))))


def unpack(model):
    weights = np.asarray(model["weights"],dtype=np.float32)
    if (model["architecture"]!=ARCH or model["encoder_sha256"]!=net.SHA256 or
            weights.shape!=(DIM+1,) or not np.isfinite(weights).all() or
            not np.isfinite([model["center"],model["scale"]]).all() or model["scale"]<=0):
        raise ValueError("Tête de départs SegFormer3D invalide.")
    return weights


def fit(volume,seeds,tillers,previous=None,cancel=None):
    seeds,tillers = np.asarray(seeds,float),np.asarray(tillers,float)
    if (not len(seeds) or seeds.shape!=tillers.shape or seeds.ndim!=2 or seeds.shape[1]!=3
            or not np.isfinite([seeds,tillers]).all() or np.any(np.linalg.norm(seeds-tillers,axis=1)<1e-6)):
        raise ValueError("Chaque départ doit avoir une direction talle → départ valide.")
    # Refit the small convex head with all starts; do not carry deleted labels forward.
    local = volume[tuple(slice(max(0,i-16),i+17) for i in np.rint(seeds[0]).astype(int))]
    center,scale = float(np.median(local)),max(1e-6,float(np.std(local,dtype=np.float64)))
    xs,ys = [],[]
    for i,(seed,tiller) in enumerate(zip(seeds,tillers)):
        rng = np.random.default_rng(117+i)
        delta = np.r_[np.zeros((8,3)),rng.normal(0,3,(24,3)),rng.uniform(-16,16,(40,3))]
        pts = np.clip(seed+delta,0,np.array(volume.shape)-1)
        pts = pts[np.linalg.norm(pts-tiller,axis=1)>1e-6]
        same = seeds[np.all(tillers==tiller,axis=1)]
        for first in range(0,len(pts),BATCH):
            if cancel is not None and cancel.is_set():
                return None
            p = pts[first:first+BATCH]
            angles = np.deg2rad(rng.uniform(-12,12,len(p)))
            scales = rng.uniform(.9,1.1,len(p))
            xs.append(_features(volume,p,tiller,center,scale,angles,scales))
            dist2 = np.min(((p[:,None]-same)**2).sum(axis=2),axis=1)
            ys.append(np.exp(-dist2/50))
    x = np.vstack(xs).astype(float)
    x = np.column_stack((x,np.ones(len(x))))
    y = np.clip(np.concatenate(ys),.02,.98)
    w = np.linalg.solve(x.T@x+np.eye(DIM+1)*.01*len(x),x.T@np.log(y/(1-y)))
    return dict(architecture=ARCH,encoder_sha256=net.SHA256,trained=len(seeds),
                annotations=fingerprint(seeds,tillers),center=center,scale=scale,weights=w.tolist())


def predict(volume,points,tiller,model,*,voxel_size=1):
    p = np.asarray(points,float)
    ids = np.flatnonzero(np.linalg.norm(p-tiller,axis=1)>1e-6)
    scores = np.full(len(p),np.nan,np.float32)
    w = unpack(model)
    for first in range(0,len(ids),BATCH):
        i = ids[first:first+BATCH]
        x = _features(volume,p[i],tiller,model["center"],model["scale"],np.zeros(len(i)),
                      np.full(len(i),1./voxel_size))
        scores[i] = expit(x@w[:-1]+w[-1])
    return scores
