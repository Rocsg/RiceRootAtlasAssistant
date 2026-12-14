import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from rice_root_atlas_assistant import shared_model as lib
from rice_root_atlas_assistant.population import create_population, add_plant, read_population
from rice_root_atlas_assistant.project import read_project, write_project


class SharedModelTests(unittest.TestCase):
    def test_dev_inference_selects_newest_compatible_file_per_model_without_writes(self):
        from rice_root_atlas_assistant import junction, joint_tissue, junction_detectors

        with TemporaryDirectory() as tmp:
            dev, official = Path(tmp)/"dev", Path(tmp)/"official"
            head = dict(architecture=junction.ARCH, encoder_sha256=lib.net.SHA256,
                        head={"h": [1.]}, tail={"t": [1.]})
            pilot = dict(version=1, classes=list(joint_tissue.CLASSES),
                         pitch_um=junction_detectors.PITCH_UM, weights=[[1., 2., 3., 4.]]*21)
            local, remote = junction.model_path(dev), junction.model_path(official)
            for path, data, timestamp in (
                    (local, head, 10), (remote, head, 20),
                    (junction_detectors.checkpoint("joint_tissue", dev), pilot, 20),
                    (junction_detectors.checkpoint("joint_tissue", official), pilot, 10)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data))
                os.utime(path, (timestamp, timestamp))
            with patch.dict(os.environ, RICE_ATLAS_LIBRARY=str(dev),
                            RICE_ATLAS_INFERENCE_LIBRARY=str(official)), \
                    patch.object(junction, "HEAD_SHAPES", {"h": (1,)}), \
                    patch.object(lib.net, "_TAIL", {"t": (1,)}):
                self.assertEqual(junction.model_path(), remote)
                self.assertEqual(junction.model_path(dev), local)
                self.assertEqual(junction_detectors.checkpoint("joint_tissue"),
                                 junction_detectors.checkpoint("joint_tissue", dev))
                self.assertEqual(json.loads(local.read_text()), head)
                remote.write_text(json.dumps(dict(head, architecture="legacy")))
                with self.assertLogs("rice_root_atlas_assistant.model_selection", level="WARNING"):
                    self.assertEqual(junction.model_path(), local)
                remote.unlink()
                self.assertEqual(junction.model_path(), local)

    def test_versioned_root_inference_follows_new_weights_not_the_training_destination(self):
        with TemporaryDirectory() as tmp:
            dev, official = Path(tmp)/"dev", Path(tmp)/"official"
            for library, key, time in ((dev, "a"*32, 10), (official, "b"*32, 20)):
                version = library/"versions"/key
                version.mkdir(parents=True)
                (version/"version.json").write_text(json.dumps(dict(id=key, created="2026-01-01")))
                (version/"centre.pt").write_bytes(b"model")
                os.utime(version/"centre.pt", (time, time))
            with patch.dict(os.environ, RICE_ATLAS_INFERENCE_LIBRARY=str(official)), \
                    patch.object(lib.net, "load") as load:
                self.assertEqual(lib.inference_path(dev), lib.active_path(official))
                self.assertTrue(lib.active_path(dev).is_relative_to(dev))
                os.utime(lib.active_path(dev), (30, 30))
                self.assertEqual(lib.inference_path(dev), lib.active_path(dev))
                self.assertEqual(load.call_count, 2)

    def test_tail_checkpoint_snapshot_survives_incomplete_epoch(self):
        ranker = lib.tail_ranker
        torch = lib.net._torch()
        row = np.array([1,0,0,0,1,2,3,4,-1])
        train = ("plant", Path("example.npz"), 0, row, "train:1")
        held = ("plant", Path("example.npz"), 1, row, "held:1")
        cubes = np.zeros((3,33,64,64), dtype=np.float32)
        for validate in (True, False):
            with self.subTest(validate=validate):
                snapshots = []
                train_steps = []
                def scores(params, inputs, spacing, image, points=None):
                    tail, head = params["block"], params["head"][0]
                    if points is not None:
                        train_steps.append((tail.item(), head.item()))
                        if len(train_steps) == 3:
                            raise TimeoutError("budget")
                        return torch.cat(((tail+head).reshape(1), tail.new_zeros(4)))
                    center = 2 if len(train_steps) == 1 else -2
                    return tail.new_tensor([center,0,0,0,0])
                with patch.object(lib.net, "_backend", return_value=("cpu",)), \
                     patch.object(lib.net, "_TAIL", ("block",)), \
                     patch.object(lib.net, "_MLP", {"head": (1,)}), \
                     patch.object(ranker, "_read_stations",
                                  side_effect=lambda stations, check, cache: ((s,cubes) for s in stations)), \
                     patch.object(ranker, "_scores", side_effect=scores):
                    with self.assertRaises(TimeoutError):
                        ranker.fit({"block": torch.zeros(())}, None, {"pop": [train]},
                                   {"pop": [held] if validate else []}, lambda: None, lambda _: None,
                                   on_checkpoint=lambda model, used, checkpoint:
                                   snapshots.append((model, used, checkpoint)))
                model, used, checkpoint = snapshots[-1]
                self.assertEqual(checkpoint["epoch"], 1 if validate else 2)
                self.assertEqual(used, {"pop": {("example", "train:1")}})
                self.assertNotEqual(model["tail"]["block"].item(), train_steps[checkpoint["epoch"]-1][0])
                if validate:
                    self.assertNotEqual(model["tail"]["block"].item(), train_steps[2][0])
                else:
                    self.assertEqual(model["tail"]["block"].item(), train_steps[2][0])

    def test_interrupted_training_saves_checkpoint_with_correct_activation(self):
        torch = lib.net._torch()
        for tune_tail in (True, False):
            for interruption in ("budget", "cancel", "error", "io_timeout"):
                with self.subTest(tune_tail=tune_tail, interruption=interruption), TemporaryDirectory() as tmp:
                    folder, library = Path(tmp)/"pop", Path(tmp)/"library"
                    folder.mkdir()
                    (folder/lib.POPULATION).touch()
                    key = "a"*32
                    cache = "b"*64
                    record = dict(plant="plant", acquisition="project", cache=cache, roots=1, organ="root:1")
                    if not tune_tail:
                        archive = lib.training_cache.archive_path(folder, record)
                        archive.parent.mkdir(parents=True)
                        np.savez(archive, original=1,
                                 delta=np.ones((1,1), dtype=np.float32), weights=np.ones(1),
                                 weak=1, strong=0)
                    previous = library/"versions"/("c"*32)
                    previous.mkdir(parents=True)
                    (previous/"centre.pt").touch()
                    lib._write_json(previous/"version.json", dict(
                        id="c"*32, created="2000", contributions={}, scores={}))
                    encoder, head = {}, torch.zeros(1)
                    def interrupt():
                        if interruption == "budget":
                            raise lib.TrainingBudgetExceeded("budget")
                        if interruption == "cancel":
                            raise lib.TrainingCancelled("cancelled")
                        if interruption == "io_timeout":
                            raise TimeoutError("I/O timeout")
                        raise RuntimeError("error")
                    def fit_tail(encoder, old, pools, tests, check, report, *, on_checkpoint, on_epoch):
                        on_checkpoint({"marker": 1}, {key: {(cache, "root:1")}},
                                      dict(epoch=3, validation_loss=.4))
                        on_checkpoint({"marker": 2}, {key: {(cache, "root:1")}},
                                      dict(epoch=5, validation_loss=.3))
                        interrupt()
                    def fit_linear(encoder, head, samples, weights, weak, strong, *, check, on_epoch):
                        with torch.no_grad():
                            head.add_(2)
                        on_epoch(2, 64, 1.)
                        interrupt()
                    def save(model, path):
                        Path(path).write_text(str(model.get("marker", model.get("head").item()
                                                            if "head" in model else None)))
                    with patch.object(lib, "catalogue", return_value={key: {"folder": str(folder)}}), \
                         patch.object(lib, "_extract", return_value=[record]), \
                         patch.object(lib.net, "load", return_value={"architecture": lib.net.ARCH}), \
                         patch.object(lib.net, "initial_ranker", return_value=(encoder, head)), \
                         patch.object(lib.net, "save", side_effect=save), \
                         patch.object(lib.tail_ranker, "station_sets", return_value=([1], [2])), \
                         patch.object(lib.tail_ranker, "fit", side_effect=fit_tail), \
                         patch.object(lib.net, "fit_ranker", side_effect=fit_linear):
                        if interruption == "budget":
                            result = lib.train_candidate(library, [key], tune_tail=tune_tail)
                            dest = lib.active_path(library).parent
                            self.assertEqual(result["status"], "budget")
                            self.assertEqual(result["scores"], {})
                        else:
                            error = {"cancel": ValueError, "error": RuntimeError, "io_timeout": TimeoutError}
                            with self.assertRaises(error[interruption]):
                                lib.train_candidate(library, [key], tune_tail=tune_tail)
                            self.assertEqual(lib.active_path(library).parent, previous)
                            dest, = (library/"recuperation").iterdir()
                            result = lib._read(dest/"version.json")
                            self.assertEqual(result["status"], "interrupted")
                        self.assertEqual(result["checkpoint"]["epoch"], 5 if tune_tail else 2)
                        self.assertEqual((dest/"centre.pt").read_text(), "2" if tune_tail else "2.0")
                        if tune_tail:
                            self.assertEqual(result["contributions"][key][0]["trained_roots"], ["root:1"])
                        logs = list((library/"entrainements").glob("*.jsonl"))
                        self.assertEqual(len(logs), 1)
                        events = [json.loads(line) for line in logs[0].read_text().splitlines()]
                        self.assertEqual(result["training_run"], logs[0].stem)
                        saved, = [event for event in events if event["event"] == "checkpoint_saved"]
                        self.assertEqual(saved["version_id"], result["id"])
                        self.assertEqual(saved["activated"], interruption == "budget")
                        self.assertEqual(saved["location"], str(dest.relative_to(library)))
                        self.assertEqual(events[-1]["event"], "finish")
                        self.assertEqual(events[-1]["status"], {
                            "budget": "budget", "cancel": "cancelled",
                            "error": "error", "io_timeout": "error"}[interruption])

    def test_budget_checkpoint_is_a_loadable_model(self):
        ready, reason = lib.net.availability()
        if not ready:
            self.skipTest(reason)
        torch = lib.net._torch()
        with TemporaryDirectory() as tmp:
            folder, library = Path(tmp)/"pop", Path(tmp)/"library"
            folder.mkdir()
            (folder/lib.POPULATION).touch()
            key, cache = "a"*32, "b"*64
            record = dict(plant="plant", acquisition="project", cache=cache, roots=1, organ="root:1")
            def fit_tail(encoder, old, pools, tests, check, report, *, on_checkpoint, on_epoch):
                model = dict(architecture=lib.net.TUNED_ARCH, source_sha256=lib.net.SHA256,
                             attribution=lib.net.NOTICE, encoder=encoder, weak=1, strong=0,
                             tail={k: encoder[k].clone() for k in lib.net._TAIL},
                             head={k: torch.zeros(shape) for k, shape in lib.net._MLP.items()})
                on_checkpoint(model, {key: {(cache, "root:1")}}, dict(epoch=1, validation_loss=.5))
                raise lib.TrainingBudgetExceeded("budget")
            with patch.object(lib, "catalogue", return_value={key: {"folder": str(folder)}}), \
                 patch.object(lib, "_extract", return_value=[record]), \
                 patch.object(lib.tail_ranker, "station_sets", return_value=([1], [2])), \
                 patch.object(lib.tail_ranker, "fit", side_effect=fit_tail):
                result = lib.train_candidate(library, [key], tune_tail=True)
            loaded = lib.net.load(lib.active_path(library))
            self.assertEqual(loaded["architecture"], lib.net.TUNED_ARCH)
            self.assertEqual(result["checkpoint"]["epoch"], 1)

    def test_real_training_checks_budget_and_cancellation_between_epochs(self):
        from threading import Event
        ready, reason = lib.net.availability()
        if not ready:
            self.skipTest(reason)
        torch = lib.net._torch()
        for tune_tail in (True, False):
            for cancelled in (False, True):
                with self.subTest(tune_tail=tune_tail, cancelled=cancelled), TemporaryDirectory() as tmp:
                    folder, library = Path(tmp)/"pop", Path(tmp)/"library"
                    folder.mkdir()
                    (folder/lib.POPULATION).touch()
                    key, cache = "a"*32, "b"*64
                    record = dict(plant="plant", acquisition="project", cache=cache, roots=1, organ="root:1")
                    if not tune_tail:
                        archive = lib.training_cache.archive_path(folder, record)
                        archive.parent.mkdir(parents=True)
                        np.savez(archive, original=1,
                                 delta=np.ones((1,lib.net._DIM), dtype=np.float32), weights=np.ones(1),
                                 weak=1, strong=0)
                    row = np.array([1,0,0,0,1,2,3,4,-1])
                    train = ("plant", Path("example.npz"), 0, row, "train:1")
                    held = ("plant", Path("example.npz"), 1, row, "held:1")
                    cubes = np.zeros((3,33,64,64), dtype=np.float32)
                    now, stop, messages = [0], Event(), []
                    def progress(message):
                        messages.append(message)
                        if message.startswith(("Epoch 1 /", "Époque 1 /")):
                            if cancelled:
                                stop.set()
                            else:
                                now[0] = 100
                    def read(stations, check, cache):
                        for station in stations:
                            check()
                            yield station, cubes
                    def scores(params, inputs, spacing, image, points=None):
                        tail = params[next(iter(lib.net._TAIL))].reshape(-1)[0]
                        head = params["out.weight"].reshape(-1)[0]
                        return torch.cat(((tail+head).reshape(1), tail.new_zeros(4)))
                    with patch.object(lib, "catalogue", return_value={key: {"folder": str(folder)}}), \
                         patch.object(lib, "_extract", return_value=[record]), \
                         patch.object(lib, "monotonic", side_effect=lambda: now[0]), \
                         patch.object(lib.tail_ranker, "station_sets", return_value=([train], [held])), \
                         patch.object(lib.tail_ranker, "_read_stations", side_effect=read), \
                         patch.object(lib.tail_ranker, "_scores", side_effect=scores), \
                         patch.object(lib.net, "_backend", return_value=("cpu",)):
                        if cancelled:
                            with self.assertRaisesRegex(ValueError, "annulé"):
                                lib.train_candidate(library, [key], budget=10, cancelled=stop,
                                                    tune_tail=tune_tail, progress=progress)
                            self.assertIsNone(lib.active_path(library))
                            dest, = (library/"recuperation").iterdir()
                            saved = lib._read(dest/"version.json")
                        else:
                            saved = lib.train_candidate(library, [key], budget=10, cancelled=stop,
                                                        tune_tail=tune_tail, progress=progress)
                            dest = lib.active_path(library).parent
                            self.assertEqual(saved["status"], "budget")
                        self.assertEqual(saved["checkpoint"]["epoch"], 1)
                        self.assertEqual(lib.net.load(dest/"centre.pt")["architecture"],
                                         lib.net.TUNED_ARCH if tune_tail else lib.net.ARCH)
                        logfile = library/"entrainements"/(saved["training_run"]+".jsonl")
                        events = [json.loads(line) for line in logfile.read_text().splitlines()]
                        start = events[0]
                        self.assertEqual(start["event"], "start")
                        self.assertEqual(start["schema_version"], 1)
                        self.assertEqual(start["populations"], [key])
                        self.assertEqual(start["budget_seconds"], 10)
                        self.assertEqual(start["loss"], "pairwise_softplus")
                        self.assertEqual(start["margin"], 1.)
                        self.assertEqual(start["parameters"]["epochs"], 100 if tune_tail else 64)
                        self.assertEqual(start["parameters"]["optimizer"],
                                         "AdamW" if tune_tail else "gradient_descent")
                        epoch, = [event for event in events if event["event"] == "epoch"]
                        self.assertEqual((epoch["epoch"], epoch["total_epochs"]),
                                         (1, 100 if tune_tail else 64))
                        self.assertIsInstance(epoch["training_loss"], float)
                        if tune_tail:
                            self.assertIsInstance(epoch["validation_loss"], float)
                            self.assertIsInstance(epoch["validation_accuracy"], float)
                            self.assertEqual(epoch["validation_comparisons"], 4)
                        else:
                            self.assertIsNone(epoch["validation_loss"])
                            self.assertIsNone(epoch["validation_accuracy"])
                            self.assertEqual(epoch["validation_comparisons"], 0)
                        self.assertEqual(events[-1]["status"], "cancelled" if cancelled else "budget")

    def test_completed_linear_training_logs_all_epochs_and_result(self):
        ready, reason = lib.net.availability()
        if not ready:
            self.skipTest(reason)
        with TemporaryDirectory() as tmp:
            folder, library = Path(tmp)/"pop", Path(tmp)/"library"
            folder.mkdir()
            (folder/lib.POPULATION).touch()
            key, cache = "a"*32, "b"*64
            record = dict(plant="plant", acquisition="project", cache=cache, roots=1, organ="root:1")
            archive = lib.training_cache.archive_path(folder, record)
            archive.parent.mkdir(parents=True)
            np.savez(archive, original=1,
                     delta=np.ones((1,lib.net._DIM), dtype=np.float32), weights=np.ones(1),
                     weak=1, strong=0)
            with patch.object(lib, "catalogue", return_value={key: {"folder": str(folder)}}), \
                 patch.object(lib, "_extract", return_value=[record]):
                result = lib.train_candidate(library, [key])
            logfile = library/"entrainements"/(result["training_run"]+".jsonl")
            events = [json.loads(line) for line in logfile.read_text().splitlines()]
            epochs = [event for event in events if event["event"] == "epoch"]
            self.assertEqual([event["epoch"] for event in epochs], list(range(1, 65)))
            self.assertEqual(events[-1]["status"], "completed")
            self.assertEqual(events[-1]["version_id"], result["id"])
            self.assertEqual(events[-1]["scores"], result["scores"])
            self.assertTrue(all(event["elapsed_seconds"] >= 0 and "time" in event for event in events))

    def test_log_write_failure_is_reported(self):
        with TemporaryDirectory() as tmp, \
             patch.object(lib.TrainingLog, "write", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                lib.train_candidate(Path(tmp), ["a"*32])

    def test_log_records_early_cancellation_and_error(self):
        from threading import Event
        for cancel in (True, False):
            with self.subTest(cancel=cancel), TemporaryDirectory() as tmp:
                library, stop = Path(tmp), Event()
                if cancel:
                    stop.set()
                with patch.object(lib.net, "initial_ranker", side_effect=RuntimeError("test failure")):
                    with self.assertRaises(lib.TrainingCancelled if cancel else RuntimeError):
                        lib.train_candidate(library, ["a"*32], cancelled=stop)
                logfile, = (library/"entrainements").glob("*.jsonl")
                events = [json.loads(line) for line in logfile.read_text().splitlines()]
                self.assertEqual(events[-1]["event"], "finish")
                self.assertEqual(events[-1]["status"], "cancelled" if cancel else "error")
                self.assertEqual(events[-1]["error_type"], "TrainingCancelled" if cancel else "RuntimeError")
                self.assertFalse((library/"recuperation").exists())

    def test_tail_fit_restores_best_weights_before_final_evaluation(self):
        ranker = lib.tail_ranker
        torch = lib.net._torch()
        row = np.array([1,0,0,0,1,2,3,4,-1])
        path = Path("example.npz")
        train = ("plant", path, 0, row, "train")
        held = ("plant", path, 1, row, "held")
        cubes = np.zeros((3,33,64,64), dtype=np.float32)
        for validate in (True, False):
            with self.subTest(validate=validate):
                snapshots = []
                train_steps = []
                epoch_metrics = []
                def scores(params, inputs, spacing, image, points=None):
                    tail, head = params["block"], params["head"][0]
                    if points is not None:
                        train_steps.append((tail.item(), head.item()))
                        return torch.cat(((tail+head).reshape(1), tail.new_zeros(4)))
                    snapshots.append((tail.item(), head.item()))
                    # The first two epochs tie for best; the final epoch ranks below them.
                    center = 2 if len(train_steps) <= 2 or len(snapshots) == 101 else -2
                    return tail.new_tensor([center,0,0,0,0])
                with patch.object(lib.net, "_backend", return_value=("cpu",)), \
                     patch.object(lib.net, "_TAIL", ("block",)), \
                     patch.object(lib.net, "_MLP", {"head": (1,)}), \
                     patch.object(ranker, "_read_stations",
                                  side_effect=lambda stations, check, cache: ((s,cubes) for s in stations)), \
                     patch.object(ranker, "_scores", side_effect=scores):
                    model, results, _, checkpoint = ranker.fit(
                        {"block": torch.zeros(())}, None,
                        {"pop": [train]}, {"pop": [held] if validate else []}, lambda: None, lambda _: None,
                        on_epoch=lambda **values: epoch_metrics.append(values))
                self.assertEqual(len(train_steps), 100)
                self.assertEqual(len(epoch_metrics), 100)
                saved = (model["tail"]["block"].item(), model["head"]["head"].item())
                if validate:
                    self.assertEqual(checkpoint["epoch"], 1)
                    self.assertAlmostEqual(checkpoint["validation_loss"], np.log1p(np.exp(-1)))
                    self.assertEqual(len(snapshots), 101)
                    self.assertEqual(saved, snapshots[0])
                    self.assertEqual(saved, snapshots[-1])
                    self.assertNotEqual(saved, snapshots[99])
                    self.assertEqual(results["pop"]["candidate"], 1.)
                    self.assertAlmostEqual(epoch_metrics[0]["validation_loss"], np.log1p(np.exp(-1)))
                    self.assertEqual(epoch_metrics[0]["validation_accuracy"], 1.)
                    self.assertEqual(epoch_metrics[0]["validation_comparisons"], 4)
                else:
                    self.assertEqual(checkpoint, {"epoch": 100, "validation_loss": None})
                    self.assertNotEqual(saved, train_steps[-1])
                    self.assertEqual(results, {})
                    self.assertIsNone(epoch_metrics[0]["validation_loss"])
                    self.assertIsNone(epoch_metrics[0]["validation_accuracy"])
                    self.assertEqual(epoch_metrics[0]["validation_comparisons"], 0)

    def test_patch_extraction_includes_all_saved_paths_but_not_draft(self):
        with TemporaryDirectory() as tmp:
            folder, library = Path(tmp)/"pop", Path(tmp)/"library"
            create_population(folder)
            key = lib.register(folder, library)
            image = folder/"plant.tif"
            tifffile.imwrite(image, np.zeros((32,32,32), dtype=np.uint8))
            add_plant(folder, image, "plant", {})
            project = folder/read_population(folder)["plants"][0]["project"]
            state = read_project(project)
            roots = [dict(type="R1", talle=1, seed=[1,16,x],
                          path=[[z,16,x] for z in range(1,30)]) for x in range(13)]
            state.update(talles=[[0,16,16]], racines=roots, brouillon=roots[0])

            with patch.object(lib, "read_project", return_value=state), \
                 patch.object(lib.tail_ranker, "write_patch_cache") as extract:
                records = lib._extract(library, folder, key, None, lambda: None, lambda _: None, tune_tail=True)
            self.assertEqual(extract.call_count, 13)
            self.assertEqual(len(records), 13)
            self.assertEqual([call.args[2][0]["path"] for call in extract.call_args_list],
                             [root["path"] for root in roots])
            self.assertFalse((library/"exemples").exists())
            state["racines"] = roots[1:]
            with patch.object(lib, "read_project", return_value=state), \
                 patch.object(lib.tail_ranker, "write_patch_cache") as regenerate:
                def run():
                    return lib._extract(library, folder, key, None, lambda: None, lambda _: None, tune_tail=True)
                self.assertEqual(run(), records[1:])
                regenerate.assert_not_called()
                state["racines"][0]["path"][3][1] += 1
                corrected = run()
                regenerate.assert_called_once()
                self.assertEqual(corrected[1:], records[2:])
                self.assertNotEqual(corrected[0]["cache"], records[1]["cache"])
                state["racines"] = []
                self.assertEqual(run(), [])
                self.assertTrue(lib.training_cache.archive_path(folder, records[0]).is_file())

    def test_segment_validation_spans_each_root_without_adjacent_stations_or_variants(self):
        from rice_root_atlas_assistant.tail_ranker import station_sets
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)/"stations.npz"
            np.savez(cache,stations=[[1,0,i//100] for i in range(200)],
                     root_ids=(["a"]*50+["b"]*50)*2,distances=list(range(50))*4)
            train,val = station_sets([("plant",cache)])
            for root in ("a","b"):
                held = {s[2]%50 for s in val if s[4]==root}
                self.assertEqual(len(held),10)
                self.assertEqual(len([s for s in held if s<25]),5)
                self.assertFalse(any(s[3][2] for s in val))
                self.assertTrue(all(min(abs(s[2]%50-i) for i in held)>1 for s in train if s[4]==root))
    def test_epoch_sample_prioritizes_512_distinct_originals_per_population(self):
        from rice_root_atlas_assistant.tail_ranker import epoch_sample
        rng = np.random.default_rng(42)
        for originals, variants, expected in [(1250,400,512), (500,100,512), (36,12,48)]:
            pool = [(None,None,i,(0,0,i>=originals)) for i in range(originals+variants)]
            subset = epoch_sample(pool,rng)
            self.assertEqual(len(subset), expected)
            self.assertEqual(len({s[2] for s in subset}), expected)
            self.assertEqual(sum(not s[3][2] for s in subset), min(originals,512))

    def test_long_trajectory_stations_span_arclength_regardless_of_annotation_density(self):
        from rice_root_atlas_assistant.tail_ranker import station_limit
        for points in (2, 5001):
            root = dict(path=[[float(z),10,10] for z in np.linspace(0,5000,points)],
                        seed=[0,10,10], tiller_zyx=[-5,10,10])
            zs = [target[0] for _,target,_ in lib.net._examples(root, station_limit(root))]
            self.assertEqual(len(zs), 125)
            self.assertEqual((zs[0], zs[-1]), (5, 5000))
            self.assertLessEqual(max(np.diff(zs)), 45)

    def test_dynamic_rotation_keeps_candidates_on_the_same_voxels(self):
        from rice_root_atlas_assistant.tail_ranker import _augment
        indices = np.array([3*13+2, 8*13+9, 4, -1])
        cubes = np.zeros((4,33,33,33), np.float32)
        for value, idx in enumerate(indices[:3], 1):
            y,x = divmod(idx, 13)
            cubes[:,16,10+y,10+x] = value
        for turns in range(4):
            patches, labels = _augment(cubes, indices, turns, .95, .1)
            self.assertEqual(labels[-1], -1)
            for value, idx in enumerate(labels[:3], 1):
                y,x = divmod(idx, 13)
                np.testing.assert_allclose(patches[:,16,10+y,10+x], value*.95+.1, atol=1e-6)

    def test_roll_preserves_root_axis_and_rotates_transverse_labels(self):
        frame = np.array([3., 1., 2.]), np.eye(3)
        p, axes = lib.net.rolled_frame(frame, np.pi/2)
        np.testing.assert_array_equal(p, frame[0])
        np.testing.assert_array_equal(axes[0], frame[1][0])
        np.testing.assert_allclose(axes @ np.array([0., 1., 0.]), [0., 0., -1.], atol=1e-12)
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)

    def test_patch64_preserves_physical_sampling_and_native_candidate_grid(self):
        from rice_root_atlas_assistant.tail_ranker import _augment, _image
        net = lib.net
        signals = []
        for voxel, n in ((17., 81), (5., 245)):
            z, y, x = np.ogrid[:n, :n, :n]
            mid = n//2
            volume = (voxel*(.2*(z-mid)+.6*(y-mid)+(x-mid))).astype(np.float32)
            point = np.full(3, mid, dtype=float)
            patches, ahead, spacing = net._patches64(volume, (point,np.eye(3)), voxel_um=voxel)
            self.assertEqual(patches.shape, (3,33,64,64))
            self.assertEqual(patches.dtype, np.float32)
            np.testing.assert_allclose((ahead-point)*voxel,[85,0,0])
            self.assertAlmostEqual(spacing,17/voxel)
            signal = _image(patches, spacing)[0]
            native_increment = np.diff(signal[6])
            np.testing.assert_allclose(native_increment, native_increment[0], atol=1e-6)
            rotated, _ = _augment(patches, np.array([4, -1]), 1, 1., 0.)
            np.testing.assert_allclose(_image(rotated, spacing)[0], np.rot90(signal), atol=1e-6)
            signals.append((patches, native_increment.mean()/voxel))
        np.testing.assert_allclose(signals[0][0], signals[1][0], atol=2e-6)
        np.testing.assert_allclose(signals[0][1], signals[1][1], atol=1e-7)

    def test_training_neighbours_use_physical_radii_and_redraw_directions(self):
        from rice_root_atlas_assistant.tail_ranker import _training_points
        rng = np.random.default_rng(42)
        far = set()
        for spacing in (17/5, 17/17.24):
            drawn = []
            for _ in range(20):
                points = _training_points(168, 0, spacing, rng)
                np.testing.assert_array_equal(points[[0,-1]], [[6,6],[-6,-6]])
                radii = np.linalg.norm(points[1:5]-points[0], axis=1)/spacing
                np.testing.assert_allclose(radii[:3], [3,4,5], atol=1e-6)
                far.add(round(float(radii[3])))
                drawn.append(tuple(points[1]))
            self.assertGreater(len(set(drawn)), 1)
        self.assertEqual(far, {6,8,10})

    def test_budget_and_no_auto_registration(self):
        with TemporaryDirectory() as tmp:
            folder, library = Path(tmp)/"pop", Path(tmp)/"library"
            create_population(folder)
            lib.register(folder, library, known_only=True)
            self.assertFalse(library.exists())
            key = lib.register(folder, library)
            with self.assertRaises(TimeoutError):
                lib.train_candidate(library, [key], budget=0)
            self.assertIsNone(lib.active_path(library))
            logfile, = (library/"entrainements").glob("*.jsonl")
            events = [json.loads(line) for line in logfile.read_text().splitlines()]
            self.assertEqual([event["event"] for event in events], ["start", "finish"])
            self.assertEqual(events[-1]["status"], "budget")

    def test_train_automatically_use_latest_relocate_and_reject_offline(self):
        ready, reason = lib.net.availability()
        if not ready:
            self.skipTest(reason)
        with TemporaryDirectory() as tmp:
            folder, library = Path(tmp)/"pop", Path(tmp)/"library"
            create_population(folder)
            key = lib.register(folder, library)
            for name in ("A", "B"):
                image = folder/f"{name}.tif"
                y, x = np.ogrid[:48, :48]
                data = np.broadcast_to(np.exp(-((y-24)**2+(x-24)**2)/8), (56,48,48))
                tifffile.imwrite(image, data.astype("f"))
                add_plant(folder, image, name, {})
                project = folder/read_population(folder)["plants"][-1]["project"]
                state = read_project(project)
                path = [[z,24,24] for z in range(10,44)]
                root = dict(type="R1", talle=1, seed=path[0], path=path)
                state.update(talles=[[4,24,24]], racines=[root, dict(root, review={"path": True})])
                write_project(project, state)
            from qtpy.QtWidgets import QApplication
            from rice_root_atlas_assistant.shared_panel import SharedPanel
            from rice_root_atlas_assistant.workspace import Workspace
            from rice_root_atlas_assistant.widget import Assistant
            from napari.components import ViewerModel
            app = QApplication.instance() or QApplication([])
            with patch.object(lib, "library_folder", return_value=library), \
                    patch("rice_root_atlas_assistant.shared_panel.mounted_populations", return_value=([], [])), \
                    patch("rice_root_atlas_assistant.shared_panel.ROOT_TUNE_TAIL", False):
                panel = SharedPanel(None)
                self.assertEqual(panel.selected(), {key})
                self.assertEqual(panel.junction_training.text(), "Train T0 center detector")
                panel.start.click()
                deadline = monotonic()+60
                while panel.worker is not None and monotonic() < deadline:
                    app.processEvents()
                    sleep(.02)
                self.assertIsNone(panel.worker)
                app.processEvents()
                lines = panel.log.toPlainText().splitlines()
                epochs = [line.split("Époque ")[1].split(" ·")[0] for line in lines if "Époque " in line]
                self.assertEqual(epochs, [f"{i} / 64" for i in range(1, 65)])
                self.assertTrue(any("augmentation" in line for line in lines))
                self.assertIn("prochaines ouvertures", lines[-1])
                self.assertFalse(panel.timer.isActive())
            first = panel.history[0]
            self.assertEqual(lib.active_path(library).parent.name, first["id"])
            with self.assertRaises(TimeoutError):
                lib.train_candidate(library, [key], budget=0)
            self.assertEqual(lib.active_path(library).parent.name, first["id"])
            one_project = folder/read_population(folder)["plants"][0]["project"]
            self.assertEqual(lib.root_training_status(library, folder, one_project,
                                                      read_project(one_project)["racines"]), [None, None])
            self.assertIn(key, first["scores"])
            for rec in first["contributions"][key]:
                self.assertEqual(rec["roots"], 1)
                with np.load(lib.training_cache.archive_path(folder, rec)) as batch:
                    self.assertGreater(len(batch["delta"]), int(batch["original"]))
            panel.close()
            messages = []
            tuned = lib.train_candidate(library, [key], tune_tail=True, progress=messages.append)
            self.assertTrue(any("Epoch 100 / 100 · training loss:" in line for line in messages))
            self.assertEqual(sum("validation loss:" in line and "centres mieux classés" in line
                                 for line in messages),100)
            self.assertIn(f"Checkpoint retenu : époque {tuned['checkpoint']['epoch']} / 100",
                          "\n".join(messages))
            self.assertEqual(lib.versions(library)[0]["checkpoint"], tuned["checkpoint"])
            self.assertEqual(lib.active_path(library).parent.name, tuned["id"])
            self.assertIsNone(tuned["scores"][key]["active"])
            self.assertTrue(any("pas de comparaison directe" in line for line in messages))
            for record in tuned["contributions"][key]:
                with np.load(lib.training_cache.archive_path(folder, record)) as batch:
                    self.assertEqual(batch["p0"].shape, (3,33,64,64))
                    self.assertEqual(json.loads(str(batch["metadata"]))["organ"], record["organ"])
            model = lib.net.load(lib.active_path(library))
            self.assertEqual(model["architecture"], lib.net.TUNED_ARCH)
            for entry in read_population(folder)["plants"]:
                project_path = folder/entry["project"]
                roots = read_project(project_path)["racines"]
                status = lib.root_training_status(library, folder, project_path, roots)
                self.assertEqual(status, [True, True])
            self.assertEqual(set(model["head"]), set(lib.net._MLP))
            self.assertTrue(any(not v.equal(model["encoder"][k]) for k,v in model["tail"].items()))
            field, _, _ = lib.net.score_plane(model, data.astype("f"), path, tiller=[4,24,24])
            self.assertEqual(field.shape, (13,13))
            self.assertTrue(np.isfinite(field).all())
            self.assertGreater(np.ptp(field), 0)
            legacy = dict(model, architecture=lib.net.TUNED_CONTEXT_ARCH, head={
                **model["head"], "h1.weight": lib.net._torch().zeros(lib.net._MLP_CONTEXT["h1.weight"])})
            checkpoint = library/"legacy-tuned.pt"
            lib.net.save(legacy, checkpoint)
            legacy = lib.net.load(checkpoint)
            legacy_field, _, _ = lib.net.score_plane(legacy, data.astype("f"), path, tiller=[4,24,24])
            self.assertEqual(legacy_field.shape, (13,13))
            self.assertTrue(np.isfinite(legacy_field).all())
            with patch.object(lib, "library_folder", return_value=library), patch.object(Assistant, "open_views"):
                host = Workspace(ViewerModel())
                host.show_population(folder)
                host.open_plant(project)
                flow = host.editor.center_flow
                self.assertEqual(flow.shared_file, lib.active_path(library))
                flow.maybe_train(force=True)
                self.assertIsNone(flow.worker)
                self.assertNotIn("active", flow.state())
                host.go_back()
                host.leave_population()
                host.close()
            moved = folder.rename(folder.with_name("moved"))
            self.assertEqual(lib.register(moved, library, known_only=True), key)
            self.assertEqual(lib.catalogue(library)[key]["folder"], str(moved))
            with patch.object(lib.net, "ranking_examples", side_effect=AssertionError):
                second = lib.train_candidate(library, [key])
            self.assertEqual(first["contributions"], second["contributions"])
            self.assertIsNone(second["scores"][key]["active"])
            self.assertEqual(lib.active_path(library).parent.name, second["id"])
            moved.rename(moved.with_name("offline"))
            with self.assertRaisesRegex(ValueError, "offline"):
                lib.train_candidate(library, [key])
            self.assertEqual(lib.active_path(library).parent.name, second["id"])
