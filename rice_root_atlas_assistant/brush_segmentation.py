"""Whole T0 cube segmentation supervised exclusively by manual brush marks."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from . import joint_segformer3d as joint, shoot_brush as brush, tiller_surface as radial
from .population import source_allowed, training_population as read_population
from .project import read_project
from .shared_model import catalogue, library_folder
from .model_selection import inference_file
from .training_events import logged_training, scalars

ARCH = "junction-tiller-brush-whole372-v1"
EPOCHS = 40


def checkpoint(library=None):
    name = f"shoot-models/{ARCH}.pt"
    return library/name if library is not None else inference_file(library_folder(), name, _load_model)


def raster(stamps, shape, origin, step, *, keep_small=False, edits=False):
    labels = np.full(shape,-1,np.int8) if edits else np.zeros(shape,np.uint8)
    for s in stamps:
        center = (np.array(s["center"])-origin)/step
        radius = s["radius"]/step
        # Thin disks must survive downsampling even between two output planes.
        delta = np.maximum(radius,.5)
        lo = np.maximum(0,np.ceil(center-delta).astype(int))
        hi = np.minimum(shape,np.floor(center+delta).astype(int)+1)
        axis = s["axis"]
        if axis >= 0:
            i = int(np.floor(center[axis]+.5))
            if not 0 <= i < shape[axis]:
                continue
            lo[axis],hi[axis] = i,i+1
        if (hi<=lo).any():
            continue
        region = tuple(slice(a,b) for a,b in zip(lo,hi))
        grid = np.ogrid[region]
        mask = sum((p-c)**2 for k,(p,c) in enumerate(zip(grid,center)) if k!=axis) <= radius**2
        if keep_small and not mask.any():
            nearest = np.floor(center+.5).astype(int)
            if np.all((nearest >= 0) & (nearest < shape)):
                labels[tuple(nearest)] = s["label"]
            continue
        np.copyto(labels[region],s["label"],where=mask)
    return labels


def apply_joint_brush(labels, stamps, origin, step, valid, *, shoot=(), edits=(), examples=False):
    """Brush 4/5 map to network background/tiller; zero is unlabelled."""
    marks = raster(stamps, labels.shape, origin, step, keep_small=True)
    if shoot or edits:
        changes = raster(edits, labels.shape, origin, step, keep_small=True, edits=True)
        if examples:
            labels[changes == 0] = -1
        marks = brush.merge_labels(marks, raster(shoot, labels.shape, origin, step, keep_small=True), changes)
    painted = (marks != 0) & valid
    marks[marks == 4] = 0
    marks[marks == 5] = 4
    labels[painted] = marks[painted]


def scans(library, selected, tmp, check, report):
    records, seen = catalogue(library), set()
    for key in selected:
        folder = Path(records[key]["folder"])
        pop = read_population(folder)
        for plant in pop["plants"]:
            for rel in (plant["project"],*plant.get("associated",{}).values()):
                check()
                project = folder/rel
                state = read_project(project)
                marks = state.get(brush.FIELD)
                if not marks:
                    continue
                if not state.get("junction_slot") or not state.get("spline_settings_um"):
                    report(f"Skipping {rel}: confirm T0 and voxel size.")
                    continue
                source = (project/state["source"]).resolve()
                if not source_allowed(folder,pop,source):
                    raise ValueError(f"TIFF outside population: {source}")
                if source in seen:
                    continue
                seen.add(source)
                t0 = np.asarray(state["talles"][state["junction_slot"]-1])
                voxel = state["spline_settings_um"][0]
                try:
                    vol = tifffile.memmap(source,mode="r")
                except ValueError:
                    vol = tifffile.imread(source,out="memmap")
                if list(vol.shape)!=state["shape"]:
                    raise ValueError(f"CT dimensions changed: {source}")
                x,_,tissue = radial.sample_cube(vol,t0,voxel,state.get("tuteurs",[]),state.get("background_noise"),check)
                y = raster(marks,x.shape,t0+joint.OFFSETS[0]/voxel,joint.PITCH_UM/voxel)
                y[~tissue] = 0
                ids = [np.flatnonzero(y.ravel()==k) for k in (1,2)]
                report(f"{rel}: {len(ids[0])} junction / {len(ids[1])} tiller supervised cube voxels.")
                if any(a.size for a in ids):
                    f = tmp/f"{len(seen)}.npy"
                    np.save(f,x)
                    yield f,ids


@logged_training(ARCH)
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Brush training cancelled; active checkpoint unchanged.")
    path = checkpoint(library)
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dataset = list(scans(library,selected,Path(tmp),check,progress))
        if not all(any(ids[k].size for _,ids in dataset) for k in range(2)):
            raise ValueError("Paint and save both junction and tiller examples in tissue inside the T0 cube.")
        t = joint.net._torch()
        device,name = joint.net._backend()
        weights = radial.pretrained_encoder(t)
        model = joint.model_for(t,weights,2).to(device)
        opt = t.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad],lr=.001),
                             dict(params=model.encoder.parameters(),lr=.0001)])
        progress(f"Brush SegFormer3D · {name} · {EPOCHS} epochs on painted tissue only; training loss, not independent validation.")
        rng = np.random.default_rng(42)
        for epoch in range(1,EPOCHS+1):
            if epoch == joint.WARMUP+1:
                model.unfreeze_tail()
                progress("Unfreezing stage 4; stages 1–3 remain frozen.")
            losses = []
            for i in rng.permutation(len(dataset)):
                check()
                file,ids = dataset[i]
                image = np.load(file,mmap_mode="r")
                k,flip = int(rng.integers(4)),rng.random()<.5
                x = np.rot90(image,k,axes=(1,2))
                if flip:
                    x = x[:,:,::-1]
                # Balance reviewed classes; rotate exactly the same sparse sites as the CT.
                groups = [rng.choice(a,min(16384,len(a)),replace=False) for a in ids]
                z,y,h = np.unravel_index(np.concatenate(groups),image.shape)
                for _ in range(k):
                    y,h = image.shape[1]-1-h,y
                if flip:
                    h = image.shape[2]-1-h
                logits = model(t.tensor(np.ascontiguousarray(x),device=device)[None].mul_(rng.uniform(.8,1.2)))
                v = logits[:,z,y,h].T
                target = t.tensor(np.repeat([0,1],[len(a) for a in groups]),device=device)
                loss = t.nn.functional.cross_entropy(v,target,weight=1/t.bincount(target,minlength=2).float().clamp_min(1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                del v,logits,loss
            scalars(epoch,training_loss=np.mean(losses))
            progress(f"Epoch {epoch}/{EPOCHS} · brush loss {np.mean(losses):.3f}")
        joint.activate(t,dict(arch=ARCH,names=list(weights),state=model.state_dict()),
                       Path(tmp)/"candidate.pt",path,check)
    progress("Activated brush model. Shoot → Generate and correct tissue map.")


def smooth(score,tissue):
    # One face-neighbour pass: no contributions across an air voxel.
    total = np.where(tissue,score*6,0)
    count = np.full(score.shape,6,np.uint8)
    for axis in range(3):
        x,m = score.swapaxes(0,axis),tissue.swapaxes(0,axis)
        acc,n = total.swapaxes(0,axis),count.swapaxes(0,axis)
        for a,b in ((slice(1,None),slice(None,-1)),(slice(None,-1),slice(1,None))):
            acc[a] += x[b]*m[b]
            n[a] += m[b]
    return np.where(tissue,1+(total>=.5*count).astype(np.uint8),0).astype(np.uint8)


def predict(editor):
    return predict_cube(editor.volume,editor.tillers[editor.junction_slot-1],editor.fit_fields[0].value(),
                        editor.stakes,editor.background_noise)


def _load_model(file):
    t = joint.net._torch()
    r = t.load(file,map_location="cpu",weights_only=True)
    if not isinstance(r, dict) or r.get("arch")!=ARCH:
        raise ValueError("Incompatible brush model.")
    model = joint.model_for(t,{k:r["state"][f"encoder.{i}"] for i,k in enumerate(r["names"])},2)
    model.load_state_dict(r["state"])
    return model


def predict_cube(volume,t0,voxel,stakes,noise,*,check=lambda:None):
    file = checkpoint()
    if not file.is_file():
        raise ValueError("Click 'Train jonction/tiller from brush' in Shared models first.")
    t = joint.net._torch()
    device,_ = joint.net._backend()
    model = _load_model(file).to(device).eval()
    t0 = np.asarray(t0)
    x,_,tissue = radial.sample_cube(volume,t0,voxel,stakes,noise,check)
    with t.inference_mode():
        logits = model(t.as_tensor(x,device=device)[None])
        score = (logits[1]-logits[0]).sigmoid().cpu().numpy()
    return smooth(score,tissue),t0+joint.OFFSETS[0]/voxel,joint.PITCH_UM/voxel
