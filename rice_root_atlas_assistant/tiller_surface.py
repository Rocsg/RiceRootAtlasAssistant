"""Whole T0 cube context with sparse per-tiller radial surface supervision."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi
import tifffile

from . import joint_segformer3d as joint, junction_detectors as jd, neural_tracker as net
from .population import source_allowed, training_population as read_population
from .project import read_project
from .shared_model import catalogue, library_folder
from .model_selection import inference_file
from .shoot_points import FIELD
from .transition_smoothing import smooth_crossings
from .training_events import logged_training, scalars

PITCH = 200.
HALF = np.array([14, 10, 10])
PAD = np.array([8, 3, 3])
ARCH = f"tiller-radial-segformer3d-brats-t0-whole{joint.SIZE}-v2"
EPOCHS = 64
VIEWS_PER_POINT = 3
WARMUP = 3
BATCH = 6


def checkpoint(library=None):
    name = f"shoot-models/{ARCH}.pt"
    return library/name if library is not None else inference_file(library_folder(), name, _load_model)


def radial_grid(point, t0, voxel, half):
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Confirm the voxel calibration before surface detection.")
    point, t0 = np.asarray(point, float), np.asarray(t0, float)
    if point.shape != (3,) or t0.shape != (3,) or not np.isfinite([point, t0]).all():
        raise ValueError("A confirmed T0 and a native ZYX location are required.")
    step = PITCH/voxel
    axis = point-t0
    axis[0] = max(0., axis[0])
    if np.linalg.norm(axis) < 1.e-8:
        raise ValueError("No horizontal direction at this XY of T0; choose a point on the tiller.")
    axis /= np.linalg.norm(axis)
    ref = np.array([0., 0., 1.]) if abs(axis[0]) > .95 else np.array([1., 0., 0.])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    d, a, b = [np.arange(-h, h+1)*step for h in half]
    base = point + a[:, None, None]*u + b[None, :, None]*v
    outward = base-t0
    outward[..., 0] = np.maximum(0., outward[..., 0])
    radius = np.linalg.norm(outward, axis=-1)
    dirs = outward/np.maximum(radius[..., None], 1.e-8)
    xyz = base[None]+d[:, None, None, None]*dirs
    # Do not continue a ray through its origin into another tiller.
    good = (radius > 1.e-8) & (radius+d[:, None, None] > 0)
    return xyz, good


def sample_cube(volume, t0, voxel, stakes, noise, check):
    if not np.isfinite(voxel) or voxel <= 0 or np.shape(t0) != (3,) or not np.isfinite(t0).all():
        raise ValueError("Confirm T0 and the voxel calibration before sampling the cube.")
    axes = jd.crop_axes(t0, voxel, joint.OFFSETS)
    return jd.image_crop(volume, axes, joint.PITCH_UM/voxel, stakes, noise, check, with_tissue=True)


def patch_at(cube, point, t0, voxel, half, scan_shape):
    """Local query: CT, tissue, validity and normalized cube ZYX for each radial sample."""
    coords, good = radial_grid(point, t0, voxel, half)
    good &= ((coords >= 0) & (coords <= np.asarray(scan_shape)-1)).all(-1)
    delta = np.moveaxis((coords-t0)*(voxel/joint.PITCH_UM), -1, 0)
    indices = delta + (joint.SIZE-1)/2
    image, valid, tissue = (ndi.map_coordinates(a, indices, order=order, prefilter=False)
                            for a, order in zip(cube, (1, 0, 0)))
    good &= valid
    if not good[tuple(half)]:
        raise ValueError("Point outside valid CT in the T0 cube or inside the stake.")
    return np.stack((image*good, tissue & good, good, *(delta/(joint.SIZE/2)))).astype(np.float32), coords


def pretrained_encoder(t):
    source = t.load(net._verified_source(), map_location="cpu", weights_only=True)
    prefix = "segformer_encoder."
    return {k[len(prefix):]: v for k,v in source.items() if k.startswith(prefix) and v.is_floating_point()}


def network(t, weights):
    nn = t.nn
    class SurfaceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = tuple(weights)
            self.encoder = nn.ParameterList(nn.Parameter(v.clone(), requires_grad=False) for v in weights.values())
            self.project = nn.ModuleList(nn.Conv3d(c, 12, 1) for c in (32,64,160,256))
            self.fuse = nn.Sequential(nn.Conv3d(51,16,3,padding=1), nn.GroupNorm(4,16), nn.GELU())
            self.refine = nn.Sequential(nn.Conv3d(18,16,3,padding=1), nn.GroupNorm(4,16), nn.GELU(),
                                        nn.Conv3d(16,1,1))

        def unfreeze_tail(self):
            for name, p in zip(self.names, self.encoder):
                if name.startswith(("embed_4.", "tf_block4.", "norm4.")) and not name.endswith(
                        ("running_mean", "running_var")):
                    p.requires_grad_(True)

        def encode(self, cube):
            w = dict(zip(self.names, self.encoder))
            return self.fuse(joint.global_features(t, cube, w, self.project))

        def forward(self, context, rays):
            # Pack rays along depth to query one context without replicating the cube.
            b, _, d, u, v = rays.shape
            grid = rays[:, [5,4,3]].movedim(1,-1).reshape(1,b*d,u,v,3)
            sampled = nn.functional.grid_sample(context, grid, padding_mode="border", align_corners=False)
            features = sampled.reshape(-1,b,d,u,v).transpose(0,1)
            logits = self.refine(t.cat((features,rays[:,:2]), dim=1))[:,0]
            return logits.masked_fill(rays[:,2] == 0, -1.e4)

    return SurfaceNet()


def draw(image, rng, augment):
    start = rng.integers(0, 2*PAD+1)
    target = HALF+PAD-start
    crop = image[(slice(None), *[slice(a,a+n) for a,n in zip(start,2*HALF+1)])].copy()
    if augment:
        if rng.random() < .5:
            crop = crop.swapaxes(2, 3)
            target[[1, 2]] = target[[2, 1]]
        for axis in (1,2):
            if rng.random() < .5:
                crop = np.flip(crop, axis=axis+1)
                target[axis] = 2*HALF[axis]-target[axis]
    return np.ascontiguousarray(crop), target


def leaf_score(logits, dim):
    """CDF at voxel centres: a boundary mass at d gives 0, 0.5, 1 around d."""
    mass = logits.softmax(dim=dim)
    return (mass.cumsum(dim=dim)-.5*mass).clamp(0, 1)


def boundary_index(logits, dim):
    return (leaf_score(logits, dim)-.5).abs().argmin(dim=dim)


def radial_loss(t, logits, target, tissue):
    """Supervise the crossing at the click and the ordered score in nearby tissue."""
    score = leaf_score(logits, 1)
    click = score.gather(1, target[:, None])
    bins = t.arange(logits.shape[1], device=logits.device)[None]
    side = (bins != target[:, None]) & (tissue > 0)
    expected = (bins > target[:, None]).to(score.dtype)
    side_loss = ((score-expected).square()*side).sum(1)/side.sum(1).clamp_min(1)
    return t.nn.functional.cross_entropy(logits, target) + (click-.5).square().mean() + side_loss.mean()


def surface_bending(t, logits, tissue):
    """Penalize lateral zigzags, not a tilted plane or empty space between tissues."""
    bins = t.arange(logits.shape[1], device=logits.device)[None, :, None, None]
    depth = (logits.softmax(1)*bins).sum(1)
    index = depth.detach().round().long().clamp(0, logits.shape[1]-1)
    supported = tissue.gather(1, index[:, None]).squeeze(1) > 0
    cost = depth.new_zeros(())
    count = depth.new_zeros(())
    for axis in (1, 2):
        d, ok = depth.transpose(axis, -1), supported.transpose(axis, -1)
        valid = ok[..., :-2] & ok[..., 1:-1] & ok[..., 2:]
        curvature = d[..., 2:]-2*d[..., 1:-1]+d[..., :-2]
        cost += (t.nn.functional.smooth_l1_loss(curvature, t.zeros_like(curvature), reduction="none")*valid).sum()
        count += valid.sum()
    return cost/count.clamp_min(1)


def training_scans(library, selected, cache, rng, check, progress):
    scans, seen = [], set()
    records = catalogue(library)
    for key in selected:
        folder = Path(records[key]["folder"])
        pop = read_population(folder)
        for plant in pop["plants"]:
            for rel in (plant["project"], *plant.get("associated", {}).values()):
                check()
                project = folder/rel
                state = read_project(project)
                if not state.get(FIELD):
                    continue
                slot = state.get("junction_slot")
                if not slot or not state.get("spline_settings_um"):
                    progress(f"Skipped {plant['id']}: confirm T0 and voxel size first.")
                    continue
                t0, voxel = state["talles"][slot-1], state["spline_settings_um"][0]
                source = (project/state["source"]).resolve()
                if not source_allowed(folder, pop, source):
                    raise ValueError(f"TIFF outside population: {source}")
                if source in seen:
                    continue
                seen.add(source)
                try:
                    volume = tifffile.memmap(source, mode="r")
                except ValueError:
                    volume = tifffile.imread(source, out="memmap")
                if list(volume.shape) != state["shape"]:
                    raise ValueError(f"CT dimensions differ from saved points: {source}")
                try:
                    cube = sample_cube(volume, t0, voxel, state.get("tuteurs", []),
                                       state.get("background_noise"), check)
                except ValueError as exc:
                    check()
                    progress(f"Skipped {plant['id']}: {exc}")
                    continue
                groups, held = [], []
                for g in state[FIELD]:
                    group = []
                    for point in g["points_zyx"]:
                        check()
                        try:
                            image, _ = patch_at(cube, point, t0, voxel, HALF+PAD, volume.shape)
                        except ValueError as exc:
                            progress(f"Skipped point {point}: {exc}")
                            continue
                        group.append(image)
                    if group:
                        order = rng.permutation(len(group))
                        n = max(1,len(group)//5) if len(group) >= 5 else 0
                        held.extend(group[i] for i in order[:n])
                        groups.append([group[i] for i in order[n:]])
                        progress(f"{plant['id']} · tiller {g['tiller_id']}: {len(group)-n} training points, {n} reserved.")
                if groups:
                    file = cache/f"cube-{len(scans)}.npy"
                    np.save(file, cube[0])
                    scans.append((file, groups, held))
                del cube
    if not scans:
        raise ValueError("No usable per-tiller points with confirmed T0.")
    return scans


def cube_view(t, cube, device, turns, mirror, gain):
    a = np.rot90(cube, turns, axes=(1, 2))
    if mirror:
        a = a[:,:,::-1]
    return t.tensor(np.ascontiguousarray(a), device=device)[None].mul_(gain)


def ray_batch(t, rows, device, turns, mirror, gain):
    images, indices = zip(*rows)
    rays = np.stack(images)
    rays[:,0] *= gain
    for _ in range(turns):
        rays[:,4:6] = np.stack((-rays[:,5], rays[:,4]), axis=1)
    if mirror:
        rays[:,5] *= -1
    return t.as_tensor(rays, device=device), t.as_tensor(np.stack(indices), device=device).T


@logged_training("tiller-radial-segformer3d")
def train_and_activate(library, selected, *, cancelled, progress):
    def check():
        if cancelled.is_set():
            raise ValueError("Tiller training cancelled; previous model unchanged.")

    check()
    progress(f"Per-tiller leaf transition · {ARCH} · 40 mm T0 cube · "
             f"{EPOCHS} epochs · 50% score at annotated clicks.")
    rng = np.random.default_rng(42)
    path = checkpoint(library)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        scans = training_scans(library, selected, Path(tmp), rng, check, progress)
        candidate = Path(tmp)/"candidate.pt"
        fit(scans, candidate, rng, check, progress)
        check()
        candidate.replace(path)
    progress("Activated radial SegFormer3D. Shoot → Generate and edit transition points.")


def fit(scans, candidate, rng, check, progress):
    t = net._torch()
    device, name = net._backend()
    progress(f"Radial SegFormer3D · {joint.SIZE}³ T0 cubes · BraTS pretrained · {name} · {EPOCHS} epochs; "
             "validation on reserved points, not unseen plants.")
    weights = pretrained_encoder(t)
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(42)
        model = network(t, weights).to(device)
    opt = t.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad], lr=.001),
                         dict(params=model.encoder.parameters(), lr=.0001)])
    best_error = np.inf
    draws = max(len(group) for _, groups, _ in scans for group in groups)

    def batch(context, points, random, augment, transform):
        rows = [draw(p, random, augment) for p in points]
        x, (d,u,v) = ray_batch(t, rows, device, *transform)
        dense = model(context, x)
        ids = t.arange(len(rows), device=device)
        return dense[ids, :, u, v], d, dense, x[:,1], x[ids,1,:,u,v]

    for epoch in range(1,EPOCHS+1):
        if epoch == WARMUP+1:
            model.unfreeze_tail()
            progress("Unfreezing pretrained stage 4 (lr 0.0001); stages 1–3 stay frozen.")
        model.train()
        losses = []
        for _ in range(VIEWS_PER_POINT):
            for idx in rng.permutation(len(scans)):
                check()
                file, groups, _held = scans[idx]
                transform = (rng.integers(4), rng.random()<.5, np.clip(rng.normal(1,.1), .7, 1.3))
                cube = cube_view(t, np.load(file, mmap_mode="r"), device, *transform)
                context = model.encode(cube)
                # Accumulate all local query gradients; backprop through the global encoder once.
                local = context.detach().requires_grad_()
                points = [g[i] for g in groups for i in
                          np.r_[rng.permutation(len(g)), rng.integers(len(g), size=draws-len(g))]]
                rng.shuffle(points)
                opt.zero_grad(set_to_none=True)
                for j in range(0,len(points),BATCH):
                    check()
                    scores, target, dense, tissue, ray = batch(local, points[j:j+BATCH], rng, True, transform)
                    loss = radial_loss(t,scores,target,ray) + .05*surface_bending(t,dense,tissue)
                    (loss * (len(target)/len(points))).backward()
                    losses.append(loss.item())
                context.backward(local.grad)
                opt.step()
                del local, context, cube
        errors, click_errors = [], []
        model.eval()
        vrng = np.random.default_rng(17)
        with t.inference_mode():
            for file, _, held in scans:
                if not held:
                    continue
                check()
                identity = (0, False, 1.)
                context = model.encode(cube_view(t, np.load(file, mmap_mode="r"), device, *identity))
                for j in range(0,len(held),BATCH):
                    check()
                    scores, target, _, _, _ = batch(context, held[j:j+BATCH], vrng, False, identity)
                    errors.extend((boundary_index(scores,1)-target).abs().cpu().tolist())
                    clicks = leaf_score(scores,1).gather(1,target[:,None])
                    click_errors.extend((clicks-.5).abs().flatten().cpu().tolist())
        error = np.mean(errors)*PITCH if errors else None
        mean = np.mean(losses)
        if not np.isfinite(mean):
            raise ValueError("Non-finite tiller training loss; checkpoint unchanged.")
        if error is not None:
            scalars(epoch, validation_mae_um=error, validation_click_error_pp=100*np.mean(click_errors))
        if error is None or error < best_error:
            t.save(dict(arch=ARCH, encoder_sha256=net.SHA256, names=list(weights), epoch=epoch,
                        reserved_mae_um=None if error is None else float(error), state=model.state_dict()),candidate)
            if error is not None:
                best_error = error
        scalars(epoch, training_loss=mean)
        progress(f"Epoch {epoch}/{EPOCHS} · loss {mean:.3f}" +
                 (f" · reserved-point mean radial error {error:.0f} µm"
                  f" · mean |click score − 50%| {100*np.mean(click_errors):.1f} pp"
                  if error is not None else " · no validation points"))


def _load_model(path):
    t = net._torch()
    rec = t.load(path, map_location="cpu", weights_only=True)
    if not isinstance(rec, dict) or rec.get("arch") != ARCH or rec.get("encoder_sha256") != net.SHA256:
        raise ValueError("Incompatible radial model. Train per-tiller leaf transition again.")
    model = network(t, {k: rec["state"][f"encoder.{i}"] for i,k in enumerate(rec["names"])})
    model.load_state_dict(rec["state"])
    return model


def surface(volume, point, voxel, masks, noise, library=None, *, t0, return_grid=False, capture=None):
    t = net._torch()
    device, _ = net._backend()
    path = checkpoint(library)
    if not path.is_file():
        raise ValueError("Train the 40 mm cube per-tiller leaf transition model in Shared models first.")
    model = _load_model(path).to(device).eval()
    cube = sample_cube(volume, t0, voxel, masks, noise, lambda: None)
    image, coords = patch_at(cube, point, t0, voxel, HALF, volume.shape)
    with t.inference_mode():
        context = model.encode(t.as_tensor(cube[0][None], device=device))
        logits = model(context, t.as_tensor(image[None], device=device))[0]
        indices = boundary_index(logits,0).cpu().numpy()
        if capture is not None:
            capture(image, coords, leaf_score(logits,0).cpu().numpy())
    u,v = np.indices(indices.shape)
    supported = (image[1,indices,u,v] > 0) & (indices > 0) & (indices < 2*HALF[0])
    components, n = ndi.label(supported)
    if not n:
        raise ValueError("No supported transition near this click.")
    nearest = np.argwhere(supported)
    near = nearest[np.argmin(np.sum((nearest-HALF[1:])**2, axis=1))]
    keep = components == components[tuple(near)]
    depths = smooth_crossings(indices, keep, image[1])
    lo, hi = np.floor(depths).astype(int), np.ceil(depths).astype(int)
    a, b = coords[lo,u,v], coords[hi,u,v]
    points = (a + (depths-lo)[...,None]*(b-a))[keep]
    if return_grid:
        return points, PITCH/voxel, np.argwhere(keep)
    return points, PITCH/voxel
