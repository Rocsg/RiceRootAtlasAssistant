"""Project-local, versioned centreline learning and cancellable growth."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic, perf_counter
from uuid import uuid4

import numpy as np
from scipy.ndimage import map_coordinates,maximum_filter,label
from napari.qt.threading import create_worker
from qtpy.QtCore import QObject, QTimer
from qtpy.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QLabel

from .tiff_properties import DEFAULT_SETTINGS_UM


DIRECTORY = "modeles-centre"


def root_id(root):
    fields = {k: root.get(k) for k in ("seed", "path", "center_corrections", "talle", "type")}
    fields["type"] = root.get("original_type",fields["type"])
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checkpoint(folder, name):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".pt"):
        raise ValueError("Nom de checkpoint de ligne centrale invalide.")
    return Path(folder) / DIRECTORY / name


def write_version(folder, model, tag):
    from . import neural_tracker
    name = f"{tag}-{uuid4().hex}.pt"
    path = checkpoint(folder, name)
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        neural_tracker.save(model, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return name


def train_version(volume, roots, folder, previous, ids, cancelled=None):
    from . import neural_tracker
    model = neural_tracker.load(checkpoint(folder, previous),allow_legacy=True) if previous else None
    model = neural_tracker.train(volume, roots, previous=model, cancelled=cancelled)
    if cancelled is not None and cancelled.is_set():
        return None
    name = write_version(folder, model, f"racines-{len(ids):04d}")
    if cancelled is not None and cancelled.is_set():
        checkpoint(folder, name).unlink(missing_ok=True)
        return None
    return name, ids, model


def import_version(folder, path):
    from . import neural_tracker
    model = neural_tracker.load(path)
    if model.get("architecture") in neural_tracker.TUNED_ARCHS:
        raise ValueError("This unfrozen model must be used through the shared library, not for local training.")
    return write_version(folder, model, "initial"), [], model


def grow_chunk(model, volume, history, cancel, steps=6, predict=None, *, tiller=None):
    if predict is None:
        from . import neural_tracker
        def predict(model,volume,path):
            return neural_tracker.predict(model,volume,path,tiller=tiller)
    path = np.asarray(history, dtype=float)
    additions = []
    reason = ""
    for _ in range(steps):
        if cancel.is_set():
            break
        point = predict(model, volume, path)
        if point is None:
            reason = "Uncertain center: check the endpoint or indicate a reliable center."
            break
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("The model predicted an invalid position.")
        if np.any(point < 0) or np.any(point > np.asarray(volume.shape)-1):
            reason = "Bord du volume atteint."
            break
        if np.linalg.norm(path-point, axis=1).min() < .75:
            reason = "Returning to a previously visited point."
            break
        additions.append(point)
        path = np.vstack((path, point))
    return additions, reason


def neural_share(trained_roots, *, imported=False):
    return min(80, max(70 if imported else 60, 55+5*trained_roots)) / 100


class GrowthProfile:
    def __init__(self):
        self.tracking = 0.
        self.neural = 0.
        self.evaluations = 0
        self.points = 0

    def evaluate(self, function, *args, **kwargs):
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.neural += perf_counter()-start
            self.evaluations += 1

    def advance(self, steps):
        start = perf_counter()
        try:
            point = next(steps)
            self.points += 1
            return point
        finally:
            self.tracking += perf_counter()-start

    def snapshot(self):
        return self.tracking, self.neural, self.evaluations, self.points

    def report_since(self, previous):
        elapsed, neural, evaluations, points = (a-b for a,b in zip(self.snapshot(),previous))
        return (f"Combined tracking profile ({points} point(s)): geometry and ranking "
                f"{max(0.,elapsed-neural):.3f} s; network {neural:.3f} s "
                f"({evaluations} evaluation(s)); total compute time {elapsed:.3f} s.")


def distinct_peaks(score):
    maxima = (score==maximum_filter(score,size=3)) & (score-np.median(score)>=.25)
    maxima[[0,-1],:] = False
    maxima[:,[0,-1]] = False
    groups,count = label(maxima)
    peaks = []
    for i in range(1,count+1):
        pts = np.argwhere(groups==i)
        if len(pts)<=4:
            peaks.append(pts.mean(axis=0))
    return np.asarray(peaks).reshape(-1,2)


def hybrid_steps(model,volume,history,tiller,weight,*,from_seed=False,roots=(),inward=False,profile=None,
                 voxel_um=DEFAULT_SETTINGS_UM[0],radius_um=DEFAULT_SETTINGS_UM[1],section_vote=False,
                 annular_vote=True, initial_z=None):
    from .core import trace_steps
    from .section_vote import SectionGuide
    from .neural_tracker import score_plane,frame_scores,_frame,STEP,patch_step
    history = np.asarray(history,dtype=float)
    prefix = history[:1] if from_seed else history
    # Negating the initial tangent also reverses one transverse axis in
    # _frame's right-handed basis. The actual tiller remains the guard target.
    frame_origin = 2*prefix[0]-np.asarray(tiller) if inward else tiller
    field = last = None
    def evaluate(function, *args, **kwargs):
        return function(*args, **kwargs) if profile is None else profile.evaluate(function, *args, **kwargs)
    def vote(path,axis,index,origin,geo,dist):
        nonlocal field,last
        if last is None or np.linalg.norm(path[-1]-last)>=STEP:
            field = evaluate(score_plane,model,volume,np.vstack((prefix[:-1],path)),tiller=frame_origin,voxel_um=voxel_um)
            last = path[-1]
        if field is None:
            return geo
        rows,cols = np.where(np.isfinite(geo) & (dist>=2))
        if not len(rows):
            return geo
        score,center,axes = field
        candidates = np.insert(np.column_stack((rows,cols))+origin,axis,index,axis=1)
        coords = axes @ (candidates-center).T + (np.array(score.shape)[:,None]-1)/2
        # Missing coverage casts a neutral vote. Do not amplify nearly flat neural scores.
        neural = map_coordinates(score-np.median(score),coords,order=1,mode="constant",cval=0)
        g = geo[rows,cols]
        combined = np.full_like(geo,-np.inf)
        combined[rows,cols] = ((1-weight)*(g-g.min())/max(1.,np.ptp(g))
                               +weight*neural/max(.25,np.ptp(score)))
        return combined
    heading = prefix[-1]-prefix[max(0,len(prefix)-6)] if len(prefix)>1 else None
    def contact_peaks(path,candidates,axis):
        frame = _frame(np.vstack((prefix[:-1],path)),frame_origin)
        evidence = np.zeros(len(candidates),bool)
        if frame is None or not len(candidates):
            return evidence
        pos,axes = frame
        if abs(axes[0,axis])<.25:
            return evidence
        center = pos+axes[0]*((candidates[0,axis]-pos[axis])/axes[0,axis])
        planes = []
        step = patch_step(model.get("architecture"), voxel_um)
        for ahead in (0,3):
            field = evaluate(frame_scores,model,volume,(center+(ahead-step)*axes[0],axes),voxel_um=voxel_um)
            if field is None:
                return evidence
            peaks = distinct_peaks(field[0])
            if not len(peaks):
                return evidence
            planes.append(peaks-(np.array(field[0].shape)-1)/2)
        offsets = (candidates-center) @ axes[1:].T
        for peak in planes[0]:
            if np.linalg.norm(planes[1]-peak,axis=1).min()<=2:
                errors = np.linalg.norm(offsets-peak,axis=1)
                nearest = errors.argmin()
                if errors[nearest]<=1:
                    evidence[nearest] = True
        return evidence

    stream = trace_steps(volume,prefix[-1],tiller,heading=heading,vote=vote,roots=roots,prefix=prefix[:-1],
                         contact_peaks=contact_peaks,inward=inward,
                         voxel_um=voxel_um,radius_um=radius_um,
                         section_guide=SectionGuide() if section_vote and not inward else None,
                         annular_vote=annular_vote,initial_z=initial_z)
    next(stream)  # already in the draft
    visited = {tuple(np.rint(p)) for p in prefix[:-1]}
    while True:
        try:
            point = next(stream)
        except StopIteration as stop:
            return stop.value
        if tuple(point) in visited:
            return "return to the previous path"
        yield point


class CenterFlow(QObject):
    def __init__(self, owner, layout):
        super().__init__(owner)
        self.owner = owner
        self.population_mode = False
        self.shared_file = None
        self.active = self.base = self.model = None
        self.legacy_encoder = None
        self.ids = []
        self.draft_versions = []
        self.inward_pending = False
        self.queued_restart = None
        self.single_side = False
        self.worker = self.growing = self.cancel = None
        self.retired = Event()
        self.epoch = 0
        self.task_epoch = 0
        self.task_ids = []
        self.imported = self.importing = False
        self.enabled = QCheckBox("Use neural tracking when available")
        self.enabled.setChecked(True)
        self.enabled.toggled.connect(self.toggle)
        layout.addWidget(self.enabled)
        self.section_vote = QCheckBox("Compare slices toward the tip (experimental)")
        self.section_vote.toggled.connect(self.save_preference)
        layout.addWidget(self.section_vote)
        self.label = QLabel("Centerline: training starts after the first validated root.")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        row = QHBoxLayout()
        self.import_button = owner.button("Import a model…", self.import_dialog)
        row.addWidget(self.import_button)
        layout.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(owner.button("Export model…", self.export_dialog))
        from . import admin
        self.train_button = owner.button("Retrain on validated roots", lambda: self.maybe_train(force=True))
        self.train_button.setVisible(admin.is_admin())
        row.addWidget(self.train_button)
        layout.addLayout(row)

    def use_library(self, path):
        self.population_mode = True
        self.shared_file = path
        self.import_button.hide()
        self.train_button.hide()

    def refresh_shared_model(self):
        if self.population_mode:
            from .shared_model import inference_path, library_folder
            latest = inference_path(library_folder())
            if latest != self.shared_file:
                self.shared_file = latest
                self.model = None
                self.refresh()
            if latest is None:
                raise ValueError("No shared model available. Train a model from the home screen before tracking.")

    @property
    def tracking_version(self):
        if self.population_mode:
            return f"partage-{self.shared_file.parent.name}" if self.shared_file else None
        return self.active

    def status(self, text):
        self.label.setText("Centerline: " + text)
        self.owner.journal(self.label.text())

    def toggle(self, enabled):
        if not enabled:
            self.stop_growth()
        self.refresh()
        self.save_preference()

    def save_preference(self):
        if self.owner.project is not None:
            try:
                self.owner.save_project()
            except (ValueError,OSError) as exc:
                self.owner.message(f"Tracking preference was not saved: {exc}")

    def refresh(self):
        self.owner.refresh_tracking_status()
        self.owner.interrupt_button.setEnabled(self.cancel is not None or self.queued_restart is not None)
        self.section_vote.setEnabled(self.enabled.isChecked() and self.cancel is None)

    def state(self):
        if self.population_mode:
            return dict(use_for_growth=self.enabled.isChecked(), section_vote=self.section_vote.isChecked())
        return dict(active=self.active, initial=self.base, roots=self.ids, frame_version=2,
                    legacy_encoder=self.legacy_encoder,
                    use_for_growth=self.enabled.isChecked(), section_vote=self.section_vote.isChecked())

    def restore(self, state):
        from qtpy.QtCore import QSignalBlocker
        with QSignalBlocker(self.enabled):
            self.enabled.setChecked(True if self.population_mode else state.get("use_for_growth",True))
        with QSignalBlocker(self.section_vote):
            self.section_vote.setChecked(False if self.population_mode else state.get("section_vote",False))
        if self.population_mode:
            self.status(f"shared model {self.shared_file.parent.name[:8]} · frozen weights."
                        if self.shared_file else "no shared model: train a model before tracking.")
            self.refresh()
            return
        self.active = state.get("active")
        self.base = state.get("initial")
        self.ids = state.get("roots", [])
        self.legacy_encoder = state.get("legacy_encoder")
        if self.legacy_encoder:
            checkpoint(self.owner.project,self.legacy_encoder)
        for name in (self.active, self.base):
            if name and not checkpoint(self.owner.project, name).is_file():
                self.status(f"checkpoint missing ({name}). Import a model or retrain.")
                if name == self.active:
                    self.active, self.ids = None, []
                if name == self.base:
                    self.base = None
        if state.get("frame_version",1)==1 and (self.active or self.base):
            self.legacy_encoder = self.active or self.base
            self.active = self.base = None
            self.ids = []
            self.status("Legacy model retained; a new oriented-frame model must be trained.")
        self.refresh()
        if self.active:
            self.status(f"Model restored: {self.active}.")

    def invalidate(self):
        self.stop_growth()
        self.epoch += 1
        self.active, self.ids, self.model = self.base, [], None
        self.refresh()

    def maybe_train(self, *, force=False):
        from . import admin
        if self.population_mode or not admin.is_admin():
            return
        w = self.owner
        if not w.roots or not w.project or self.worker is not None:
            return
        ids = [root_id(root) for root in w.roots]
        if ids == self.ids and self.active and not force:
            return
        prefix = ids[:len(self.ids)] == self.ids
        previous = (self.active if prefix else self.base) or self.legacy_encoder
        roots = deepcopy(w.roots)
        for root in roots:
            root["tiller_zyx"] = list(w.tillers[root["talle"]-1])
            root["voxel_um"] = w.fit_fields[0].value()
        self.task_epoch, self.task_ids = self.epoch, ids
        self.importing = False
        self.worker = create_worker(train_version,w.volume,roots,w.project,previous,ids,self.retired)
        self.status(f"Training in the background on {len(ids)} validated root(s)…")
        self.start_worker()

    def start_worker(self):
        self.worker.returned.connect(self.ready)
        self.worker.errored.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def ready(self, result):
        if result is None:
            return
        name, ids, model = result
        if self.task_epoch != self.epoch:
            checkpoint(self.owner.project,name).unlink(missing_ok=True)
            return
        old = self.base,self.active,self.ids,self.model,self.legacy_encoder
        if self.importing:
            self.base = name
        self.legacy_encoder = None
        self.active,self.ids,self.model = name,ids,model
        try:
            self.owner.save_project()
        except (ValueError,OSError) as exc:
            self.base,self.active,self.ids,self.model,self.legacy_encoder = old
            self.failed(exc)
            return
        self.status(f"Checkpoint saved: {name}.")
        if self.importing:
            self.owner.status.setText("Pretrained network ready for tracking.")
        self.imported = self.importing
        self.refresh()

    def failed(self, exc):
        if self.owner.retired:
            return
        self.status(f"Model not updated — {exc}. Annotations remain saved.")
        self.owner.status.setText(self.label.text())

    def finished(self):
        self.worker = None
        if self.owner.retired:
            return
        ids = [root_id(root) for root in self.owner.roots]
        retrain = self.imported or self.task_epoch != self.epoch or self.task_ids != ids
        self.imported = False
        if retrain:
            self.maybe_train()

    def import_dialog(self):
        if not self.owner.project or self.worker is not None:
            raise ValueError("Open a project and wait for training to finish before importing.")
        path,_ = QFileDialog.getOpenFileName(self.owner,"Initial centerline model","","Checkpoint (*.pt)")
        if not path:
            return
        self.import_model(Path(path))

    def import_model(self, path):
        self.stop_growth()
        self.importing = True
        self.task_epoch,self.task_ids = self.epoch,[root_id(r) for r in self.owner.roots]
        self.owner.message(f"Importing pretrained network: {path.name}…")
        self.worker = create_worker(import_version,self.owner.project,path)
        self.start_worker()

    def export_dialog(self):
        from shutil import copyfile
        if not self.tracking_version:
            raise ValueError("No centerline model is ready to export.")
        path,_ = QFileDialog.getSaveFileName(self.owner,"Export for another plant","centerline.pt",
                                             "Checkpoint (*.pt)")
        if path:
            source = self.shared_file or checkpoint(self.owner.project,self.active)
            target = Path(path)
            if target.resolve() == source.resolve():
                return
            temp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            try:
                copyfile(source,temp)
                os.replace(temp,target)
            finally:
                temp.unlink(missing_ok=True)
            self.status(f"Model exported: {target}.")

    def stop_growth(self):
        self.queued_restart = None
        if self.cancel is not None:
            self.cancel.set()
            self.cancel = None
            self.stream = None
            self.owner.hide_growth_marker()
            self.refresh()

    def resume_corrected(self, inward):
        self.refresh_shared_model()
        self.inward_pending = inward
        self.owner.save_project()
        if self.growing is not None:
            self.queued_restart = self.owner.proposal,inward
            self.refresh()
        else:
            self.toggle_growth(corrected=True)

    def pause_growth(self):
        self.stop_growth()
        self.owner.interrupt_button.setEnabled(False)
        self.status("Tracking paused; the draft is preserved.")

    def toggle_growth(self, *, from_seed=False, corrected=False):
        if self.cancel is not None:
            self.pause_growth()
        elif self.growing is None and self.owner.proposal is not None:
            self.refresh_shared_model()
            if not self.tracking_version and not corrected:
                return
            if self.owner.slice_edit is not None:
                self.owner.arm()
            self.single_side = corrected or (self.inward_pending and self.owner.corrected_inward)
            self.cancel = Event()
            self.growth_model = self.model
            self.growth_version = self.tracking_version if self.enabled.isChecked() else None
            self.growth_file = (self.shared_file or checkpoint(self.owner.project,self.growth_version)
                                if self.growth_version else None)
            self.from_seed = from_seed
            self.stream = None
            self.last_follow = None
            self.profile = GrowthProfile()
            self.growth_voxel_um, self.growth_radius_um = (field.value() for field in self.owner.fit_fields[:2])
            self.weight = neural_share(len(self.ids), imported=self.shared_file is not None or self.base is not None)
            self.status(f"Candidate votes: geometry {1-self.weight:.0%}, network {self.weight:.0%}."
                        if self.growth_file else "resuming geometrically from the corrected center.")
            self.refresh()
            self.next_chunk()

    def next_chunk(self):
        from . import neural_tracker
        if self.cancel is None or self.owner.proposal is None or self.growing is not None:
            return
        token,model,path = self.cancel,self.growth_model,self.growth_file
        volume,history = self.owner.volume,self.owner.proposal.copy()
        first,self.from_seed = self.from_seed,False
        tiller = np.array(self.owner.tillers[self.owner.tiller.currentIndex()],dtype=float)
        stream,weight = self.stream,self.weight
        profile = self.profile
        voxel_um,radius_um = self.growth_voxel_um,self.growth_radius_um
        roots = tuple(self.owner.roots)
        inward = self.inward_pending
        section_vote = self.section_vote.isChecked()
        if inward:
            history = history[::-1]
        initial_z = None
        if (self.owner.directional_inward_z is not None and
                np.array_equal(history[-1],self.owner.interior_click)):
            initial_z = self.owner.directional_inward_z * (1 if inward else -1)
        def compute():
            runtime = neural_tracker.load(path) if path is not None and model is None else model
            if stream is None and path is None:
                from .core import trace_steps
                steps = trace_steps(volume,history[-1],tiller,heading=history[-1]-history[max(0,len(history)-6)],
                                    prefix=history[:-1],roots=roots,inward=inward,inward_guess=inward,
                                    ambiguity_grace=3,voxel_um=voxel_um,radius_um=radius_um,initial_z=initial_z)
                next(steps)
            else:
                steps = stream if stream is not None else hybrid_steps(runtime,volume,history,tiller,weight,
                        from_seed=first,roots=roots,inward=inward,profile=profile,
                        voxel_um=voxel_um,radius_um=radius_um,section_vote=section_vote,initial_z=initial_z)
            before = profile.snapshot()
            extra,reason = [],None
            for _ in range(64):
                if token.is_set():
                    break
                try:
                    extra.append(profile.advance(steps))
                except StopIteration as stop:
                    reason = stop.value or "end of path"
                    break
            return runtime,(extra,reason),first,steps,profile.report_since(before)
        self.chunk_token = token
        self.growing = create_worker(compute)
        self.growing.returned.connect(self.append_chunk)
        self.growing.errored.connect(self.growth_error)
        self.growing.finished.connect(self.chunk_finished)
        self.growing.start()

    def append_chunk(self,result):
        runtime,chunk,replace_seed,stream,profile_report = result
        self.owner.journal(profile_report)
        if self.cancel is not self.chunk_token or self.owner.proposal is None:
            return
        self.growth_model,(extra,reason),self.stream = runtime,chunk,stream
        if extra:
            if self.growth_version and self.growth_version not in self.draft_versions:
                self.draft_versions.append(self.growth_version)
            if self.inward_pending:
                self.owner.proposal = np.vstack((extra[::-1],self.owner.proposal))
                self.owner.anchors = [i+len(extra) for i in self.owner.anchors]
                self.owner.center_corrections = [dict(r,index=r["index"]+len(extra))
                                                 for r in self.owner.center_corrections]
                self.owner.seed = np.rint(extra[-1]).astype(int)
                start = self.owner.seed.tolist()
                target = self.owner.tillers[self.owner.tiller.currentIndex()]
                self.owner.guess = dict(self.owner.guess,path=[start,target] if start!=target else [start],
                                        reason="combined tracking toward the tiller")
                if self.owner.manual_preview is not None:
                    manual = self.owner.manual_preview
                    self.owner.manual_preview = dict(line=np.vstack((extra[::-1],manual["line"])).tolist(),
                        raw_count=manual["raw_count"]+len(extra),review=[j+len(extra) for j in manual["review"]])
            else:
                history = self.owner.proposal[:1] if replace_seed else self.owner.proposal
                self.owner.proposal = np.vstack((history,extra))
                self.owner.draft_endpoint = None
        if reason and not self.inward_pending:
            from .endpoints import endpoint_observation
            self.owner.draft_endpoint = endpoint_observation(
                reason, self.owner.proposal, self.owner.volume.shape, self.owner.fit_fields[0].value())
        if extra or (reason and not self.inward_pending):
            self.owner.controls()
        if extra:
            now = monotonic()
            if self.last_follow is None or now-self.last_follow >= .25 or reason:
                self.owner.follow_growth(extra[-1])
                self.last_follow = now
        if extra or (reason and not self.inward_pending):
            try:
                self.owner.save_project()
            except (OSError,ValueError) as exc:
                self.growth_error(exc)
                return
        if reason:
            reason = f"Combined tracking complete: {reason}."
            directional = self.owner.directional_inward_z is not None
            if self.inward_pending:
                self.inward_pending = False
                self.stream = None
                self.owner.guess["reason"] = reason
                if self.single_side:
                    self.stop_growth()
                self.status(f"Toward the tiller: {reason}" + ("" if self.single_side else " Tracking toward the tip."))
                try:
                    self.owner.save_project()
                except (OSError,ValueError) as exc:
                    self.growth_error(exc)
                if directional and self.single_side:
                    self.owner.pick_draft_center(0)
                return
            self.stop_growth()
            self.status(reason)
            if directional:
                self.owner.pick_draft_center(len(self.owner.preview.data)-1)

    def growth_error(self,exc):
        if self.cancel is self.chunk_token:
            self.stop_growth()
            self.status(f"Tracking interrupted: {exc}")

    def chunk_finished(self):
        self.growing = None
        if self.owner.retired:
            return
        self.refresh()
        if self.queued_restart is not None:
            draft,inward = self.queued_restart
            self.queued_restart = None
            if self.owner.proposal is draft:
                self.resume_corrected(inward)
            return
        if self.cancel is not None and self.cancel is self.chunk_token:
            QTimer.singleShot(0,self.next_chunk)
