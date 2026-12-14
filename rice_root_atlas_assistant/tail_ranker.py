"""Pairwise centre scoring with the last transformer block and an MLP."""
from math import isfinite
from collections import OrderedDict
from contextlib import ExitStack
import numpy as np
from scipy.ndimage import gaussian_filter
from zipfile import ZipFile, ZIP_DEFLATED

from . import neural_tracker as net
from .training_cache import provenance

PATCH_CACHE_SCHEMA = 8
MANUAL_WEIGHT = 6.
AUTO_PAIRS = 4
EPOCHS = 100
RANDOM_SEED = 2026
TAIL_LEARNING_RATE = 2e-5
MLP_LEARNING_RATE = .001
WEIGHT_DECAY = .01
GRAD_CLIP_NORM = 2.


def station_limit(root):
    _, arc = net._line(root["path"])
    return min(128, max(4, int(np.ceil(arc[-1]/40))))


def write_patch_cache(stream, volume, roots, check, *, record=None):
    rows = []
    root_ids = []
    distances = []
    def capture(cubes, spacing, pos, refs, strong, augmented, *, rejected, distance):
        i = len(rows)
        with archive.open(f"p{i}.npy", "w") as entry:
            np.lib.format.write_array(entry, cubes.astype(np.float16), allow_pickle=False)
        indices = [y*13+x for y,x in [pos, *refs]]
        manual = -1 if rejected is None else rejected[0]*13+rejected[1]
        rows.append([spacing, int(strong), int(augmented), *indices, *([-1]*(4-len(indices))), manual])
        root_ids.append(root["_shared_root_key"])
        distances.append(distance)
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for root in roots:
            limit = station_limit(root)
            for augment in (False, True):
                net.ranking_examples(volume, [root], None, augment=augment, stations=limit,
                                     check=check, capture=capture, patch64=True)
        with archive.open("stations.npy", "w") as entry:
            np.lib.format.write_array(entry, np.asarray(rows, dtype=np.float32).reshape(-1, 8), allow_pickle=False)
        with archive.open("root_ids.npy", "w") as entry:
            np.lib.format.write_array(entry, np.asarray(root_ids, dtype="U80"), allow_pickle=False)
        with archive.open("distances.npy", "w") as entry:
            np.lib.format.write_array(entry, np.asarray(distances), allow_pickle=False)
        if record is not None:
            with archive.open("metadata.npy", "w") as entry:
                np.lib.format.write_array(entry, provenance(record, len(rows)), allow_pickle=False)


def _image(cubes, spacing, points=None):
    image = cubes[2,16]
    smooth = gaussian_filter(image, 1.2)
    channels = np.stack((image, smooth, smooth-gaussian_filter(image, 3)))
    if image.shape == (33,33):
        return channels[:,10:23,10:23].copy()
    from scipy.ndimage import map_coordinates
    center = (image.shape[0]-1)/2
    if points is None:
        axis = center + np.arange(-net._SEARCH, net._SEARCH+1)/spacing
        coords = np.meshgrid(axis, axis, indexing="ij")
    else:
        coords = (center + points/spacing).T[:,:,None]
    return np.stack([map_coordinates(c, coords, order=1, mode="nearest") for c in channels])


def _scores(weights, inputs, spacing, image, points=None):
    t = net._torch()
    f = t.nn.functional
    planes = net._stage(weights, inputs)[:,:,4]
    xy = t.arange(-net._SEARCH,net._SEARCH+1,device=inputs.device,dtype=inputs.dtype)
    if len(inputs) == 4:
        planes = f.interpolate(planes, size=(33,33), mode="bilinear", align_corners=True)
        ahead = planes[2,:,10:23,10:23]
        previous = planes[:2,:,16,16].mean(0)[:,None,None]
        y,x = t.meshgrid(xy/(16*spacing), xy/(16*spacing), indexing="ij")
        context = f.grid_sample(planes[3:4], t.stack((x,y),dim=-1)[None], align_corners=True)[0]
        extras = (context,)
    else:
        # Encoder tokens are centred at input positions 0, 4, …, 60.
        center = (inputs.shape[-1]-1)/2
        scale = 2/(4*(planes.shape[-1]-1))
        origin = center*scale-1
        if points is None:
            axis = origin+xy*(scale/spacing)
            y,x = t.meshgrid(axis,axis,indexing="ij")
        else:
            y,x = (origin+t.as_tensor(points,device=inputs.device,dtype=inputs.dtype)
                   *(scale/spacing)).T.unsqueeze(-1)
        ahead = f.grid_sample(planes[2:3], t.stack((x,y),dim=-1)[None],
                              padding_mode="border", align_corners=True)[0]
        previous = f.grid_sample(planes[:2], xy.new_full((2,1,1,2), origin),
                                 align_corners=True).mean(0)
        extras = ()
    field = t.cat((ahead, (ahead-previous).abs(),
                   t.as_tensor(image,device=inputs.device), *extras)).permute(1,2,0)
    hidden = f.gelu(f.linear(field, weights["h1.weight"], weights["h1.bias"]))
    hidden = f.gelu(f.linear(hidden, weights["h2.weight"], weights["h2.bias"]))
    return f.linear(hidden, weights["out.weight"]).squeeze(-1)


def inference(model, cubes, spacing):
    weights = {**model["encoder"], **model["tail"], **model["head"]}
    image = _image(cubes, spacing)
    def forward(w, inputs):
        return _scores(w, inputs, spacing, image).cpu().numpy()
    return net.encode_blocks(weights, cubes, forward)


def station_sets(records, *, held_specimens=()):
    """Keep pointers in RAM, not the 3D patches per station."""
    train, val = [], []
    for plant, path in records:
        with np.load(path, allow_pickle=False) as data:
            rows,ids,dist = data["stations"],data["root_ids"],data["distances"]
        if held_specimens:
            if plant.split("/", 1)[0] in held_specimens:
                val.extend((plant, path, i, row, str(ids[i])) for i, row in enumerate(rows)
                           if row[1] == 0 and row[2] == 0)
            else:
                train.extend((plant, path, i, row, str(ids[i])) for i, row in enumerate(rows))
            continue
        for root in np.unique(ids):
            indices = np.flatnonzero(ids==root)
            regular = indices[(rows[indices,1]==0)&(rows[indices,2]==0)]
            positions = np.unique(dist[regular])
            held = np.zeros(len(positions),bool)
            buffer = held.copy()
            # Spread contiguous blocks along the root. Keep a reproducible offset
            # per root so all short trajectories don't reserve the same end.
            from hashlib import sha256
            rng = np.random.default_rng(int.from_bytes(sha256(str(root).encode()).digest()[:8],"big"))
            if len(positions)>=3:
                for block in np.array_split(np.arange(len(positions)),max(1,len(positions)//24)):
                    size = max(1,round(.2*len(block)))
                    j = int(rng.integers(block[0],block[-1]-size+2))
                    if len(block)<=4:
                        j = block[0] if j%2 else block[-1]-size+1
                    held[j:j+size] = True
                    buffer[max(j-1,0):j+size+1] = True
            for i in indices:
                s = (plant,path,i,rows[i],str(root))
                j = np.argmin(abs(positions-dist[i])) if len(positions) else None
                if j is None or not buffer[j]:
                    train.append(s)
                elif held[j] and not rows[i,2]:
                    val.append(s)
    return train,val


def _augment(cubes, indices, turns, gain, bias):
    indices = indices.copy()
    valid = indices >= 0
    y, x = np.divmod(indices[valid], 13)
    for _ in range(turns):
        y, x = 12-x, y
    indices[valid] = 13*y+x
    rotated = np.rot90(cubes, turns, axes=(-2,-1))
    return np.ascontiguousarray(np.clip(rotated*gain+bias, -6, 6)), indices


def _training_points(positive, rejected, spacing, rng):
    center = np.asarray(divmod(positive, 13), dtype=float)-net._SEARCH
    radii = [3, 4, 5, rng.choice((6, 8, 10))]
    points = [center]
    for radius in radii:
        angles = rng.uniform(0, 2*np.pi)+np.arange(8)*np.pi/4
        candidates = center + radius*spacing*np.column_stack((np.sin(angles), np.cos(angles)))
        visible = np.all(abs(candidates) <= ((net.PATCH64_SHAPE[-1]-1)/2)*spacing, axis=1)
        if not visible.any():
            raise ValueError("No neighbor in the 64 × 64 patch at the requested distance.")
        points.append(candidates[rng.choice(np.flatnonzero(visible))])
    if rejected >= 0:
        points.append(np.asarray(divmod(rejected, 13))-net._SEARCH)
    return np.asarray(points, dtype=np.float32)


EPOCH_STATIONS = 512


def epoch_sample(stations, rng):
    subset = []
    for augmented in (False, True):
        pool = [s for s in stations if bool(s[3][2]) == augmented]
        n = min(len(pool), EPOCH_STATIONS-len(subset))
        subset.extend(pool[i] for i in rng.choice(len(pool), n, replace=False))
        if len(subset) == EPOCH_STATIONS:
            break
    return subset


def _read_stations(stations, check, cache=None):
    from itertools import groupby
    from operator import itemgetter
    path_of = itemgetter(1)
    for path, group in groupby(sorted(stations, key=path_of), key=path_of):
        with ExitStack() as stack:
            data = None
            for station in group:
                check()
                key = path, station[2]
                patch = cache.pop(key, None) if cache is not None else None
                if patch is None:
                    if data is None:
                        data = stack.enter_context(np.load(path, allow_pickle=False))
                    patch = data[f"p{station[2]}"]
                if cache is not None:
                    # Fixed-size 3 x 33 x 64 x 64 float16 patches; < 1 GiB per run.
                    cache[key] = patch
                    if len(cache) > 1024:
                        cache.popitem(last=False)
                yield station, patch.astype(np.float32)


def fit(encoder, old, pools, tests, check, report, *, on_checkpoint=None, on_epoch=None):
    cache = OrderedDict()
    t = net._torch()
    device = "cpu" if net._cuda_failure else net._backend()[0]
    weights = {k:v.to(device) for k,v in encoder.items()}
    tail = {k:weights[k].detach().clone().requires_grad_() for k in net._TAIL}
    rng = t.Generator().manual_seed(RANDOM_SEED)
    mlp = {k: (t.randn(s, generator=rng) / np.sqrt(s[-1]) if len(s)==2 else t.zeros(s))
           .to(device).requires_grad_() for k,s in net._MLP.items()}
    weights.update(tail)
    weights.update(mlp)
    optimizer = t.optim.AdamW([dict(params=list(tail.values()), lr=TAIL_LEARNING_RATE),
                               dict(params=list(mlp.values()), lr=MLP_LEARNING_RATE)],
                              weight_decay=WEIGHT_DECAY)
    def evaluate(station, cubes, params, *, augment=False):
        row = station[3]
        indices = row[3:].astype(int)
        spacing = float(row[0])
        if augment:
            cubes, indices = _augment(cubes, indices, random.integers(4),
                                      random.uniform(.9, 1.1), random.uniform(-.12, .12))
            points = _training_points(indices[0], indices[-1], spacing, random)
            score = _scores(params, t.from_numpy(cubes).to(device), spacing,
                            _image(cubes, spacing, points), points).flatten()
            return score[0]-score[1:]
        score = _scores(params, t.from_numpy(cubes).to(device), spacing, _image(cubes, spacing)).flatten()
        refs = indices[1:-1]
        return score[indices[0]]-score[refs[refs>=0].tolist()]
    random = np.random.default_rng(RANDOM_SEED)
    used = {key: set() for key in pools}
    best = None
    strong = sum(int(s[3][1]) for pool in pools.values() for s in pool)

    def snapshot(checkpoint):
        parameters = {k:v.detach().cpu().clone() for k,v in {**tail, **mlp}.items()}
        roots = {key: values.copy() for key, values in used.items()}
        if on_checkpoint is not None:
            model = dict(architecture=net.TUNED_ARCH, source_sha256=net.SHA256, attribution=net.NOTICE,
                         encoder=encoder, weak=sum(map(len,pools.values()))-strong, strong=strong,
                         tail={k:parameters[k] for k in tail}, head={k:parameters[k] for k in mlp})
            on_checkpoint(model, roots, checkpoint.copy())
        return parameters, roots

    # Fixed, bounded cost each epoch; final comparison still uses every held station.
    monitors = {key:[stations[i] for i in np.linspace(0,len(stations)-1,min(64,len(stations)),dtype=int)]
                for key,stations in tests.items()}
    epochs = EPOCHS
    report(f"3 patches 33 × 64 × 64 at {net.PATCH64_VOXEL_UM:g} µm · last SegFormer block + "
           f"MLP 67 → 64 → 16 → 1 · {device} · {epochs} epochs.")
    for key, stations in pools.items():
        plant_count = len({s[0] for s in stations})
        originals = sum(not s[3][2] for s in stations)
        report(f"Population {key[:8]}: {plant_count} training plant(s), "
               f"{originals} stations originales + {len(stations)-originals} variantes, "
               f"{len(tests[key])} held-out stations; {min(EPOCH_STATIONS,len(stations))} sampled per epoch.")
        if tests[key]:
            held = tests[key]
            training_roots = {(s[1],s[4]) for s in stations}
            split = ("plante" if held[0][0] not in {s[0] for s in stations} else
                     "racine" if (held[0][1],held[0][4]) not in training_roots else "tronçon de la même racine")
            report(f"Validation par {split} : {len(monitors[key])} stations fixes suivies par époque.")
        else:
            report(f"Population {key[:8]} : validation indisponible (pas assez de stations distinctes).")
    report("Each epoch: axial rotations and intensity variations are resampled.")
    report(f"Per station: random neighbors at 3, 4, 5, and 6/8/10 model voxels "
           f"({net.PATCH64_VOXEL_UM:g} µm/voxel), equally weighted; corrected position: weight ×{MANUAL_WEIGHT:g}.")
    for epoch in range(1, epochs+1):
        optimizer.zero_grad()
        total = 0.
        for key, stations in pools.items():
            subset = epoch_sample(stations, random)
            used[key].update((s[1].stem, s[4]) for s in subset)
            norm = AUTO_PAIRS*len(subset) + MANUAL_WEIGHT*sum(s[3][-1]>=0 for s in subset)
            for station, cubes in _read_stations(subset, check, cache):
                delta = evaluate(station, cubes, weights, augment=True)
                penalties = t.nn.functional.softplus(net.RANKING_MARGIN-delta)
                loss = (penalties[:AUTO_PAIRS].sum()+MANUAL_WEIGHT*penalties[AUTO_PAIRS:].sum()) / (len(pools)*norm)
                loss.backward()
                total += loss.detach().item()
        t.nn.utils.clip_grad_norm_([*tail.values(), *mlp.values()], GRAD_CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        val_loss = good = count = 0
        with t.no_grad():
            for stations in monitors.values():
                for station,cubes in _read_stations(stations,check,cache):
                    delta = evaluate(station,cubes,weights)
                    val_loss += t.nn.functional.softplus(net.RANKING_MARGIN-delta).sum().item()
                    good += (delta>0).sum().item()
                    count += delta.numel()
        val = "validation indisponible"
        if count:
            mean_loss = val_loss/count
            if not isfinite(mean_loss):
                raise ValueError(f"Perte de validation non finie à l’époque {epoch}.")
            if best is None or mean_loss < best["validation_loss"]:
                best = dict(epoch=epoch, validation_loss=mean_loss)
                best_weights, best_used = snapshot(best)
            val = f"validation loss: {mean_loss:.5f} · centres mieux classés : {100*good/count:.1f} %"
        elif on_checkpoint is not None:
            snapshot(dict(epoch=epoch, validation_loss=None))
        if on_epoch is not None:
            on_epoch(epoch=epoch, total_epochs=epochs, training_loss=total,
                     validation_loss=val_loss/count if count else None,
                     validation_accuracy=good/count if count else None, validation_comparisons=count)
        report(f"Epoch {epoch} / {epochs} · training loss: {total:.5f} · {val}")
    if best is not None:
        with t.no_grad():
            for k, v in best_weights.items():
                weights[k].copy_(v)
        used = best_used
        report(f"Checkpoint retenu : époque {best['epoch']} / {epochs} "
               f"(perte de validation minimale : {best['validation_loss']:.5f}).")
    else:
        best = dict(epoch=epochs, validation_loss=None)
        report(f"Checkpoint retenu : dernière époque ({epochs}), faute de validation.")
    scores = {}
    oldparams = None
    if old is not None and old["architecture"] == net.TUNED_ARCH:
        oldparams = {k:v.to(device) for k,v in old["encoder"].items()}
        oldparams.update({k:v.to(device) for k,v in {**old["tail"], **old["head"]}.items()})
    elif old is not None:
        report("Ancien format : pas de comparaison directe sur les nouveaux patches de validation.")
    report("Évaluation finale sur toutes les stations réservées, sans augmentation.")
    with t.no_grad():
        for key, stations in tests.items():
            good = other = count = 0
            for station, cubes in _read_stations(stations, check, cache):
                delta = evaluate(station, cubes, weights)
                good += (delta>0).sum().item()
                count += delta.numel()
                if oldparams is not None:
                    other += (evaluate(station, cubes, oldparams)>0).sum().item()
            if count:
                scores[key] = dict(candidate=good/count, active=other/count if oldparams is not None else None)
    return dict(architecture=net.TUNED_ARCH, source_sha256=net.SHA256, attribution=net.NOTICE,
                encoder=encoder, weak=sum(map(len,pools.values()))-strong, strong=strong,
                tail={k:v.detach().cpu() for k,v in tail.items()},
                head={k:v.detach().cpu() for k,v in mlp.items()}), scores, used, best
