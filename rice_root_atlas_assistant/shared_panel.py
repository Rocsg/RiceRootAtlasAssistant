"""Selection and training of application-owned models."""
from pathlib import Path
from threading import Event
from time import monotonic

from napari.qt.threading import create_worker
from qtpy.QtCore import Qt, QUrl, QTimer, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (QDialog, QFileDialog, QLabel, QListWidget,
                            QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
                            QScrollArea, QSplitter, QVBoxLayout, QWidget)

from . import shared_model as lib
from .population import POPULATION
from .training_events import TrainingDetail, VALIDATION_PREFIX
from .training_map import TrainingMap
from .training_storage import TrainingStorage
from .wizard_layout import maximizable


from . import admin, model_backup

ROOT_TUNE_TAIL = True


class SharedPanel(QDialog):
    progress = Signal(str)
    held_out = Signal(str)

    def __init__(self, parent, current=None):
        super().__init__(parent)
        self.setWindowTitle("Shared models")
        maximizable(self)
        area = (parent or self).screen().availableGeometry()
        self.resize(min(1100, round(area.width()*.92)), min(850, round(area.height()*.90)))
        self.library = lib.library_folder()
        if not self.library.is_symlink():
            self.library.mkdir(parents=True, exist_ok=True)
        self.worker = None
        layout = QVBoxLayout(self)
        self.storage = TrainingStorage(self.library, self)
        layout.addWidget(self.storage)
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(controls)
        splitter.addWidget(scroll)
        controls_layout.addWidget(QLabel("Choose the populations to train on:"))
        self.pops = QListWidget()
        self.pops.setMaximumHeight(96)
        controls_layout.addWidget(self.pops)
        self.add = QPushButton("Add or relocate a population…")
        self.add.clicked.connect(self.pick)
        controls_layout.addWidget(self.add)
        self.joint_training = QPushButton("Train joint root/junction/grain")
        self.joint_training.setToolTip("SegFormer3D: root, junction, grain and background.")
        self.joint_training.clicked.connect(lambda: self.train(kind="joint_segformer3d"))
        font = self.joint_training.font()
        font.setBold(True)
        self.joint_training.setFont(font)
        self.start = QPushButton("Train root tracking model")
        self.start.clicked.connect(self.train)
        self.root_axes_training = QPushButton("Train root-axis detector")
        self.root_axes_training.clicked.connect(lambda: self.train(kind="root_axes"))
        self.stake_training = QPushButton("Train stake SegFormer3D")
        self.stake_training.setToolTip(
            "Train SegFormer3D on accepted annotations from checked populations "
            "and activate it automatically on success.")
        self.stake_training.clicked.connect(lambda: self.train(kind="stake"))
        self.junction_training = QPushButton("Train T0 center detector")
        self.junction_training.clicked.connect(lambda: self.train(kind="junction"))
        self.junction_tissue_training = QPushButton("Train junction tissue detector")
        self.junction_tissue_training.setToolTip("Train the 3D junction tissue segmentation from T0-centered cubes.")
        self.junction_tissue_training.clicked.connect(lambda: self.train(kind="t0_segmentation"))
        self.shoot_training = QPushButton("Train shoot boundary model")
        self.shoot_training.clicked.connect(lambda: self.train(kind="shoot"))
        self.brush_training = QPushButton("Train jonction/tiller from brush")
        self.brush_training.setFont(font)
        self.brush_training.setStyleSheet("QPushButton:enabled { color: white; background: #186c87; padding: 6px; }")
        self.brush_training.setToolTip("Train junction / tiller segmentation from saved brush annotations.")
        self.brush_training.clicked.connect(lambda: self.train(kind="brush"))
        self.surface_training = QPushButton("Legacy: train from transition points")
        self.surface_training.setToolTip("Learn from saved tiller points on the whole 40 mm T0 CT cube. "
                                         "Independent radial SegFormer3D; older patch models are kept.")
        self.surface_training.clicked.connect(lambda: self.train(kind="tiller_surface"))
        self.grain_training = QPushButton("Train grain model")
        self.grain_training.clicked.connect(lambda: self.train(kind="grain"))
        controls_layout.addWidget(TrainingMap([
            ((self.stake_training, None), (self.brush_training, (338, 206))),
            ((self.junction_training, (336, 273)), (self.junction_tissue_training, (383, 287))),
            ((self.joint_training, (339, 348)), (self.grain_training, (191, 429))),
            ((self.start, (260, 468)), (self.root_axes_training, (387, 487))),
        ]), 1)
        controls_layout.addWidget(self.shoot_training)
        controls_layout.addWidget(self.surface_training)
        if not admin.is_admin():
            self.add.setEnabled(False)
            for button in (self.start, self.joint_training, self.root_axes_training,
                           self.stake_training, self.junction_training, self.junction_tissue_training,
                           self.shoot_training, self.brush_training, self.surface_training, self.grain_training):
                button.setEnabled(False)
                button.setToolTip("Training requires the administrator account.")
        self.elapsed = QLabel()
        self.elapsed.hide()
        controls_layout.addWidget(self.elapsed)
        self.validation_info = QLabel()
        self.validation_info.setTextFormat(Qt.PlainText)
        self.validation_info.setWordWrap(True)
        self.validation_info.hide()
        controls_layout.addWidget(self.validation_info)
        self.held_out.connect(self.show_validation, Qt.QueuedConnection)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_elapsed)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMinimumHeight(75)
        splitter.addWidget(self.log)
        splitter.setStretchFactor(1, 1)
        splitter.handle(1).setToolTip("Drag to resize the training log.")
        self.log.hide()
        self.progress.connect(self.log.appendPlainText, Qt.QueuedConnection)
        self.cancel = QPushButton("Cancel training")
        self.cancel.clicked.connect(lambda: self.stop.set())
        self.cancel.hide()
        layout.addWidget(self.cancel)
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.backup = QPushButton("Back up active models to SUNRICE_00")
        self.backup.setToolTip("Replace latest.zip after verification. No training examples or older versions.")
        self.backup.setEnabled(admin.is_admin())
        self.backup.clicked.connect(self.backup_models)
        layout.addWidget(self.backup)
        folder = QPushButton("Open model library folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library))))
        layout.addWidget(folder)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        layout.addWidget(close)
        self.reload_versions()
        selected = set(self.history[0]["contributions"]) if self.history else set(lib.catalogue(self.library))
        if current and admin.is_admin():
            selected.add(lib.register(current, self.library))
        self.reload_populations(selected)

    def reload_populations(self, selected):
        self.pops.clear()
        for key, record in lib.catalogue(self.library).items():
            path = Path(record["folder"])
            offline = "" if (path/POPULATION).is_file() else " · source not found"
            item = QListWidgetItem(f"{record['name']} — {path}{offline}", self.pops)
            item.setData(Qt.UserRole, key)
            item.setCheckState(Qt.Checked if not offline and key in selected else Qt.Unchecked)
            if offline:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)

    def selected(self):
        return {self.pops.item(i).data(Qt.UserRole) for i in range(self.pops.count())
                if self.pops.item(i).checkState() == Qt.Checked}

    def pick(self):
        admin.require_admin()
        path, _ = QFileDialog.getOpenFileName(self, "Choose a population", "", POPULATION)
        if path:
            try:
                key = lib.register(Path(path).parent, self.library)
                self.reload_populations(self.selected() | {key})
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Population", str(exc))

    def reload_versions(self):
        from datetime import datetime
        from . import brush_map
        for field,button in ((brush_map.JOINT,self.joint_training),(brush_map.FIELD,self.brush_training)):
            revision = brush_map.version(field)
            button.setToolTip("Active model: "+(datetime.fromtimestamp(revision/1e9).strftime("%Y-%m-%d %H:%M:%S")
                                                 if revision else "not trained"))
        self.history = lib.versions(self.library)
        active = lib.active_path(self.library)
        self.active_id = active.parent.name if active else None
        self.describe()

    def describe(self):
        if not self.history:
            self.info.setText("No shared root tracking model. Add populations, then start training.")
            return
        record = self.history[0]
        known = lib.catalogue(self.library)
        lines = [f"Root tracking model used at startup: {record['id'][:8]} ({record['created'][:19]}).",
                 "Correct ranking on the validation split (without augmentation):"]
        if record.get("status") == "budget":
            lines.append("Time budget reached: best available checkpoint saved; final evaluation unavailable.")
        for key, records in record["contributions"].items():
            score = record["scores"].get(key)
            text = f"{score['candidate']:.0%}" if score else "no final comparison"
            if score and score["active"] is not None:
                text += f" (baseline {record['compared_to'][:8]}: {score['active']:.0%})"
            lines.append(f"{known[key]['name']} · {sum(r['roots'] for r in records)} checked paths: {text}")
        self.info.setText("\n".join(lines))

    def backup_models(self):
        admin.require_admin()
        if self.worker is not None:
            return
        self.log.clear()
        self.log.show()
        self.elapsed.hide()
        self.validation_info.hide()
        self.training_kind = "backup"
        self.started = monotonic()
        self.worker = create_worker(model_backup.save, self.library, self.progress.emit, _ignore_errors=True)
        self.set_actions_enabled(False)
        self.worker.returned.connect(self.log.appendPlainText)
        self.worker.errored.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def set_actions_enabled(self, enabled):
        for w in (self.pops, self.add, self.start, self.stake_training, self.brush_training,
                  self.junction_training, self.shoot_training, self.surface_training, self.grain_training,
                  self.root_axes_training, self.junction_tissue_training, self.joint_training, self.backup):
            w.setEnabled(enabled)

    def train(self, *, kind="root"):
        admin.require_admin()
        if self.worker is not None:
            return
        if not self.library.is_dir():
            QMessageBox.warning(self, "Shared models", "Model storage is offline. Reconnect it before training.")
            return
        self.storage.refresh()
        selected = sorted(self.selected())
        if not selected:
            QMessageBox.information(self, "Shared model", "Select at least one population.")
            return
        self.stop = Event()
        self.training_kind = kind
        self.started = monotonic()
        self.log.clear()
        self.validation_info.clear()
        self.validation_info.hide()
        self.log.show()
        self.elapsed.show()
        self.update_elapsed()
        self.timer.start(1000)
        if kind == "junction":
            from .junction_training import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "stake":
            from .stake_segformer3d import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "grain":
            from .grain_training import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "tiller_surface":
            from .tiller_surface import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "shoot":
            from .shoot_training import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "brush":
            from .brush_segmentation import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "joint_segformer3d":
            from .joint_segformer3d import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "root_axes":
            from .t0_segmentation import train_and_activate
            fn, options = train_and_activate, {"kind": kind}
        elif kind == "t0_segmentation":
            from .t0_segmentation import train_and_activate
            fn, options = train_and_activate, {}
        else:
            fn, options = lib.train_candidate, {"tune_tail": ROOT_TUNE_TAIL}
        self.worker = create_worker(fn, self.library, selected, cancelled=self.stop,
                                    progress=self.report, _ignore_errors=True, **options)
        self.set_actions_enabled(False)
        self.cancel.show()
        self.info.setText("Extracting data and training. The active model remains unchanged.")
        self.worker.errored.connect(self.failed)
        if kind in ("brush","joint_segformer3d") and getattr(self.parent(),"editor",None) is not None:
            self.worker.returned.connect(self.refresh_open_regions)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def refresh_open_regions(self, _result=None):
        from . import brush_map, brush_segmentation, joint_segformer3d, shoot_brush
        editor = self.parent().editor
        if editor is None or not editor.junction_slot:
            self.report("Model activated; no open specimen with confirmed T0 to refresh.")
            return
        is_joint = self.training_kind == "joint_segformer3d"
        field = brush_map.JOINT if is_joint else brush_map.FIELD
        try:
            revision = brush_map.version(field)
            if is_joint:
                grid = joint_segformer3d.predict_cube(editor.volume,editor.tillers[editor.junction_slot-1],
                        editor.fit_fields[0].value(),editor.stakes,editor.background_noise,
                        check=lambda:None,progress=self.report)
            else:
                grid = brush_segmentation.predict(editor)
            brush_map.save(editor,grid,editor.loaded_state.get(shoot_brush.FIELD,[]),
                           revision=revision,joint=is_joint)
        except (RuntimeError,ValueError,OSError) as exc:
            self.failed(f"Model activated, but the open specimen's map was not refreshed: {exc}")
            return
        self.report("Open specimen's Atlas regions refreshed; other specimens left unchanged.")

    def duration(self):
        minutes, seconds = divmod(int(monotonic()-self.started), 60)
        return f"{minutes:02d}:{seconds:02d}"

    def update_elapsed(self):
        if self.training_kind != "root":
            self.elapsed.setText(f"{self.training_kind.replace('_', ' ').capitalize()} training · elapsed: {self.duration()}")
            return
        budget = lib.training_budget(ROOT_TUNE_TAIL) // 60
        self.elapsed.setText(f"Elapsed: {self.duration()} · budget: {budget} min")

    def report(self, message):
        if isinstance(message, TrainingDetail):
            return
        if message.startswith(VALIDATION_PREFIX):
            self.held_out.emit(message)
        self.progress.emit(f"[{self.duration()}] {message}")

    def show_validation(self, message):
        before = self.validation_info.text()
        self.validation_info.setText(f"{before}\n{message}" if before else message)
        self.validation_info.show()

    def failed(self, exc):
        self.report(str(exc))
        QMessageBox.warning(self, "Model backup" if self.training_kind == "backup" else "Training", str(exc))

    def finished(self):
        self.timer.stop()
        self.storage.refresh()
        self.worker = None
        self.set_actions_enabled(True)
        if self.training_kind == "backup":
            return
        self.update_elapsed()
        self.cancel.hide()
        self.reload_versions()

    def reject(self):
        if self.worker and self.training_kind == "backup":
            self.log.appendPlainText("Please wait for the backup to finish.")
        elif self.worker:
            self.stop.set()
        else:
            super().reject()
