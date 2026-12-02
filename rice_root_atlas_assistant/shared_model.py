"""Application-owned centreline library. Projects never own or update these weights."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic
from uuid import UUID, uuid4

import numpy as np
import tifffile

from . import neural_tracker as net
from . import tail_ranker
from .population import POPULATION, read_population, source_allowed
from .project import _write_json, read_project
from .tiff_properties import DEFAULT_SETTINGS_UM, prepare_calibration, voxel_size_um
from .training_log import TrainingLog
from .training_events import draw_three, logged_training, scalars, second_exp, specimen, validation_names


def library_folder():
    override = os.getenv("RICE_ATLAS_LIBRARY")
    if override:
        return Path(override).expanduser().resolve()
    return Path(os.getenv("XDG_DATA_HOME") or Path.home()/".local/share") / "RiceRootAtlasAssistant/bibliotheque"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _key(value):
    if not isinstance(value, str) or UUID(value).hex != value:
        raise ValueError("Identifiant de bibliothèque invalide.")
    return value


def register(folder, library, *, known_only=False):
    folder = Path(folder).resolve()
    pop = read_population(folder)
    key = pop.get("population_id")
    if key is None:
        if known_only:
            return
        key = uuid4().hex
        _write_json(folder/POPULATION, dict(pop, population_id=key))
    dest = library/"populations"/(_key(key)+".json")
    if known_only and not dest.exists():
        return
    record = dict(folder=str(folder), name=folder.name)
    if not dest.exists() or _read(dest) != record:
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_json(dest, record)
    return key


def catalogue(library):
    return {f.stem: _read(f) for f in sorted((library/"populations").glob("*.json"))}


def versions(library):
    records = [_read(f) for f in (library/"versions").glob("*/version.json")]
    return sorted(records, key=lambda r: r["created"], reverse=True)


def active_path(library):
    history = versions(library)
    if not history:
        return None
    path = library/"versions"/_key(history[0]["id"])/"centre.pt"
    if not path.is_file():
        raise ValueError(f"Modèle partagé actif introuvable : {path}")
    return path


def root_keys(roots):
    from collections import Counter
    from .center_flow import root_id
    counts = Counter()
    keys = []
    for root in roots:
        digest = root_id(root)
        counts[digest] += 1
        keys.append(f"{digest}:{counts[digest]}")
    return keys


def _extract(library, folder, key, encoder, check, report, *, tune_tail=False):
    pop = read_population(folder)
    if pop.get("population_id") != key:
        raise ValueError(f"La population de {folder} a changé. Relocaliser la source.")
    records = []
    for i, plant in enumerate(pop["plants"], 1):
        for role, rel in [("principale", plant["project"]), *plant.get("associated", {}).items()]:
            check()
            label = f"{folder.name} · plante {i}/{len(pop['plants'])} ({plant['id']}, {role})"
            report(f"{label} : lecture des annotations.")
            project = folder/rel
            state = read_project(project)
            roots = [dict(r, _shared_root_key=k) for r,k in zip(state["racines"], root_keys(state["racines"]))]
            if not roots:
                report(f"{label} : aucun trajet validé et enregistré, acquisition ignorée.")
                continue
            source = project/state["source"]
            if not source_allowed(folder, pop, source):
                raise ValueError(f"TIFF hors de la population : {source}")
            if not state.get("physical_settings_v1"):
                state = prepare_calibration(state, voxel_size_um(source))
            voxel = state.get("spline_settings_um", DEFAULT_SETTINGS_UM)[0]
            roots = [dict(r, tiller_zyx=state["talles"][r["talle"]-1], voxel_um=voxel) for r in roots]
            stat = source.stat()
            patch_format = ([tail_ranker.PATCH_CACHE_SCHEMA, net.TUNED_ARCH, net.PATCH64_SHAPE,
                             net.PATCH64_VOXEL_UM] if tune_tail else [2, net.ARCH])
            signature = [*patch_format, net.SHA256, key, rel, state["source"], state["shape"],
                         stat.st_size, stat.st_mtime_ns,
                         [{k: r.get(k) for k in ("path", "seed", "tiller_zyx", "voxel_um",
                                                "raw_path", "center_corrections", "_shared_root_key")} for r in roots]]
            if len(roots) > 12:
                # Older caches listed all eligible roots in the signature but extracted only 12.
                signature.append("all-roots")
            digest = sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
            dest = library/"exemples"/(digest+".npz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                report(f"{label} : ouverture du TIFF.")
                try:
                    volume = tifffile.memmap(source, mode="r")
                except ValueError:
                    volume = tifffile.imread(source, out="memmap")
                if list(volume.shape) != state["shape"]:
                    raise ValueError(f"Dimensions incompatibles : {source}")
                report(f"{label} : extraction sur {len(roots)} trajet(s) validé(s).")
                if tune_tail:
                    report(f"{label} : extraction selon la longueur (cible : 1 station / 40 voxels, maximum 128 par trajet), puis augmentations.")
                else:
                    delta, weights, weak, strong = net.ranking_examples(volume, roots, encoder, check=check, stations=4)
                    report(f"{label} : augmentation (rotations et intensités).")
                    aug, aw, w, s = net.ranking_examples(volume, roots, encoder, check=check, stations=4, augment=True)
                    arrays = dict(delta=np.concatenate((delta, aug)), original=len(delta),
                                  weights=np.concatenate((weights, aw)), weak=weak+w, strong=strong+s)
                with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    try:
                        if tune_tail:
                            tail_ranker.write_patch_cache(stream, volume, roots, check)
                        else:
                            np.savez_compressed(stream, **arrays)
                        stream.flush()
                        temp.replace(dest)
                    finally:
                        temp.unlink(missing_ok=True)
                del volume
            else:
                report(f"{label} : exemples déjà en cache.")
            record = dict(plant=plant["id"], acquisition=rel, cache=digest, roots=len(roots))
            if tune_tail:
                record["patch_schema"] = tail_ranker.PATCH_CACHE_SCHEMA
            records.append(record)
    return records


def training_budget(tune_tail):
    return 1800 if tune_tail else 600


class TrainingBudgetExceeded(TimeoutError):
    pass


class TrainingCancelled(ValueError):
    pass


@logged_training("roots")
def train_candidate(library, selected, *, budget=None, cancelled=None, progress=None, tune_tail=False):
    """Train a shared model and record this run independently of its outcome."""
    if not selected:
        raise ValueError("Choisir au moins une population.")
    selected = list(dict.fromkeys(selected))
    if not selected:
        raise ValueError("Choisir au moins une population.")
    run_id = uuid4().hex
    log = TrainingLog(library, run_id)
    budget = training_budget(tune_tail) if budget is None else budget
    parameters = (dict(epochs=tail_ranker.EPOCHS, optimizer="AdamW",
                       tail_learning_rate=tail_ranker.TAIL_LEARNING_RATE,
                       head_learning_rate=tail_ranker.MLP_LEARNING_RATE,
                       weight_decay=tail_ranker.WEIGHT_DECAY,
                       gradient_clip_norm=tail_ranker.GRAD_CLIP_NORM,
                       random_seed=tail_ranker.RANDOM_SEED, stations_per_population=tail_ranker.EPOCH_STATIONS,
                       automatic_pairs_per_station=tail_ranker.AUTO_PAIRS, manual_weight=tail_ranker.MANUAL_WEIGHT,
                       patch_voxel_um=net.PATCH64_VOXEL_UM, patch_cache_schema=tail_ranker.PATCH_CACHE_SCHEMA)
                  if tune_tail else
                  dict(epochs=net.RANKER_EPOCHS, optimizer="gradient_descent",
                       learning_rate=net.RANKER_LEARNING_RATE, regularization=net.RANKER_REGULARIZATION))
    log.write("start", schema_version=1, run_id=run_id, populations=selected,
              architecture=net.TUNED_ARCH if tune_tail else net.ARCH, budget_seconds=budget,
              loss="pairwise_softplus", margin=net.RANKING_MARGIN, source_sha256=net.SHA256,
              parameters=parameters)

    def report(message):
        log.write("message", message=message)
        if progress is not None:
            progress(message)

    def epoch(**metrics):
        log.write("epoch", **metrics)
        scalars(metrics["epoch"], **{k: v for k, v in metrics.items() if k != "epoch"})

    result = None
    try:
        result = _train_candidate(library, selected, budget=budget, cancelled=cancelled,
                                  report=report, on_epoch=epoch, tune_tail=tune_tail, run_id=run_id,
                                  log=log)
        return result
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            status = ("budget" if isinstance(error, TrainingBudgetExceeded) else
                      "cancelled" if isinstance(error, TrainingCancelled) else "error")
            log.write("finish", status=status, error_type=type(error).__name__, error=str(error))
        elif result is not None:
            log.write("finish", status=result["status"], version_id=result["id"],
                      checkpoint=result.get("checkpoint"), scores=result["scores"])
            for population, scores in result["scores"].items():
                if scores:
                    scalars((result.get("checkpoint") or {}).get("epoch", 0),
                            **{f"validation_{metric}/{population}": value
                               for metric, value in scores.items()})


def _train_candidate(library, selected, *, budget, cancelled, report, on_epoch, tune_tail, run_id, log):
    deadline = monotonic()+budget
    def check():
        if cancelled is not None and cancelled.is_set():
            raise TrainingCancelled("Entraînement annulé. Le modèle actif est inchangé.")
        if monotonic() >= deadline:
            raise TrainingBudgetExceeded("Budget d’entraînement atteint. Exemples terminés conservés ; relancer pour poursuivre.")
    check()
    report("Chargement de l’encodeur.")
    active = active_path(library)
    log.write("context", compared_to=active.parent.name if active else None)
    old = net.load(active) if active else None
    encoder, head = net.initial_ranker(old)
    head.zero_()  # Refit on this selection, not on the previous population mix.
    history = versions(library)
    known = catalogue(library)
    contributions, tests = {}, {}
    pools = {}
    architecture = net.TUNED_ARCH if tune_tail else net.ARCH
    deltas, weights = [], []
    weak = strong = 0
    keys = list(dict.fromkeys(selected))
    for i, key in enumerate(keys, 1):
        check()
        source = known[key]
        folder = Path(source["folder"])
        report(f"Population {i}/{len(keys)} : {folder.name}.")
        if (folder/POPULATION).is_file():
            records = _extract(library, folder, key, encoder, check, report, tune_tail=tune_tail)
        else:
            report("Source hors ligne : réutilisation de la contribution enregistrée, sans relire les annotations.")
            records = next((v["contributions"][key] for v in history if key in v["contributions"]
                            and v.get("architecture", net.ARCH) == architecture
                            and (not tune_tail or all(r.get("patch_schema") == tail_ranker.PATCH_CACHE_SCHEMA
                                                      for r in v["contributions"][key]))), None)
            if records is None:
                raise ValueError(f"{folder} : relocaliser la population pour le premier entraînement de cette variante.")
        batches = []
        for rec in records:
            check()
            digest = rec["cache"]
            if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
                raise ValueError("Empreinte de contribution invalide.")
            path = library/"exemples"/(digest+".npz")
            if tune_tail:
                batches.append((rec["plant"], path))
                continue
            with np.load(path, allow_pickle=False) as data:
                if int(data["original"]):
                    batches.append((rec["plant"], data["delta"], data["weights"],
                                    int(data["weak"]), int(data["strong"]), int(data["original"])))
        held_specimens = draw_three(specimen(b[0]) for b in batches) if second_exp(folder) else set()
        if held_specimens:
            validation_names((f"{folder.parent.name}/{plant}" for plant in held_specimens), report)
        if tune_tail:
            if held_specimens:
                pools[key], tests[key] = tail_ranker.station_sets(batches, held_specimens=held_specimens)
            else:
                pools[key], tests[key] = tail_ranker.station_sets(batches)
        if not (pools[key] if tune_tail else batches):
            raise ValueError(f"{folder.name} : aucun tronçon exploitable parmi les trajets validés et enregistrés.")
        contributions[key] = records
        if tune_tail:
            continue
        plants = sorted({b[0] for b in batches})
        held = held_specimens or ({specimen(plants[-1])} if len({specimen(p) for p in plants}) > 1 else set())
        pool = [b for b in batches if specimen(b[0]) not in held]
        tests[key] = [b[1][:b[5]] for b in batches if specimen(b[0]) in held]
        deltas.extend(b[1] for b in pool)
        importance = np.concatenate([b[2] for b in pool])
        weights.append(importance/importance.sum())  # Equal total weight per population.
        weak += sum(b[3] for b in pool)
        strong += sum(b[4] for b in pool)
    snapshot = None

    def remember(model, used, checkpoint):
        nonlocal snapshot
        snapshot = model, used, checkpoint

    def save_candidate(model, used, checkpoint, scores, *, status, activate):
        saved_contributions = {population: [dict(record) for record in records]
                               for population, records in contributions.items()}
        if tune_tail:
            for population, records in saved_contributions.items():
                for record in records:
                    root_ids = [root for cache, root in used[population] if cache == record["cache"]]
                    record.pop("trained_roots", None)
                    record.pop("root_keys_version", None)
                    if all(root is not None and ":" in root for root in root_ids):
                        record["trained_roots"] = sorted(root_ids)
                        record["root_keys_version"] = 1
        key = uuid4().hex
        dest = library/("versions" if activate else "recuperation")/key
        dest.mkdir(parents=True)
        record = dict(id=key, created=datetime.now().astimezone().isoformat(timespec="microseconds"),
                      contributions=saved_contributions, scores=scores, architecture=architecture,
                      compared_to=active.parent.name if active else None, status=status, training_run=run_id)
        if checkpoint is not None:
            record["checkpoint"] = checkpoint
        net.save(model, dest/"centre.pt")
        _write_json(dest/"version.json", record)
        log.write("checkpoint_saved", version_id=key, checkpoint=checkpoint, status=status,
                  activated=activate, location=str(dest.relative_to(library)))
        if activate:
            report(f"Modèle partagé {key[:8]} prêt ; il sera utilisé aux prochaines ouvertures de plante.")
        else:
            report(f"Checkpoint conservé sans activation : {dest}")
        return record

    completed = saved = False
    try:
        if tune_tail:
            model, scores, used, checkpoint = tail_ranker.fit(
                encoder, old, pools, tests, check, report, on_checkpoint=remember, on_epoch=on_epoch)
        else:
            report(f"Ajustement des poids sur {sum(map(len, deltas))} comparaisons.")
            def epoch_done(current, total, loss):
                remember(dict(architecture=net.ARCH, source_sha256=net.SHA256, attribution=net.NOTICE,
                              encoder=encoder, head=head.detach().clone(), weak=weak, strong=strong),
                         None, dict(epoch=current, validation_loss=None))
                on_epoch(epoch=current, total_epochs=total, training_loss=loss,
                         validation_loss=None, validation_accuracy=None, validation_comparisons=0)
                report(f"Époque {current} / {total} · perte d’entraînement : {loss:.5f}")
            model = net.fit_ranker(encoder, head, np.concatenate(deltas), np.concatenate(weights), weak, strong,
                                   check=check, on_epoch=epoch_done)
            used, checkpoint = None, None
            report("Évaluation sur les plantes réservées, si disponibles.")
            scores = {}
            linear_reference = old is not None and old["architecture"] == net.ARCH
            if old is not None and not linear_reference:
                report("Pas de score de référence non linéaire à partir des descripteurs gelés.")
            for key, fields in tests.items():
                check()
                if fields:
                    delta = np.concatenate(fields)
                    scores[key] = dict(candidate=float(np.mean(delta @ model["head"].numpy() > 0)),
                                       active=float(np.mean(delta @ old["head"].numpy() > 0)) if linear_reference else None)
        check()
        report("Sauvegarde du candidat.")
        record = save_candidate(model, used, checkpoint, scores, status="completed", activate=True)
        completed = True
        return record
    except TrainingBudgetExceeded:
        if snapshot is None:
            raise
        model, used, checkpoint = snapshot
        report(f"Budget atteint : sauvegarde du checkpoint de l’époque {checkpoint['epoch']} ; "
               "évaluation finale indisponible.")
        record = save_candidate(model, used, checkpoint, {}, status="budget", activate=True)
        saved = True
        return record
    finally:
        if not completed and not saved and snapshot is not None:
            model, used, checkpoint = snapshot
            save_candidate(model, used, checkpoint, {}, status="interrupted", activate=False)


def root_training_status(library, population, project, roots):
    """True/False only with per-root provenance; None means the version predates it."""
    active = active_path(library)
    if active is None:
        return [False]*len(roots)
    version = _read(active.parent/"version.json")
    key = read_population(population).get("population_id")
    if key not in version["contributions"]:
        return [False]*len(roots)
    relative = Path(project).resolve().relative_to(Path(population).resolve()).as_posix()
    record = next((r for r in version["contributions"][key] if r["acquisition"] == relative), None)
    if record is None:
        return [False]*len(roots)
    if "trained_roots" not in record or record.get("root_keys_version") != 1:
        return [None]*len(roots)
    used = set(record["trained_roots"])
    return [key in used for key in root_keys(roots)]
