"""Selection and training of application-owned models."""
from pathlib import Path
from threading import Event
from time import monotonic

from napari.qt.threading import create_worker
from qtpy.QtCore import Qt, QUrl, QTimer, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                            QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
                            QSplitter, QVBoxLayout, QWidget)

from . import shared_model as lib
from .population import POPULATION
from .training_events import TrainingDetail, VALIDATION_PREFIX


ROOT_TUNE_TAIL = True


class SharedPanel(QDialog):
    progress = Signal(str)
    held_out = Signal(str)

    def __init__(self, parent, current=None):
        super().__init__(parent)
        self.setWindowTitle("Shared models")
        self.setSizeGripEnabled(True)
        self.library = lib.library_folder()
        self.library.mkdir(parents=True, exist_ok=True)
        self.worker = None
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(controls)
        controls_layout.addWidget(QLabel("Contributing populations · only checked paths are used."))
        self.pops = QListWidget()
        controls_layout.addWidget(self.pops)
        self.add = QPushButton("Add or relocate a population…")
        self.add.clicked.connect(self.pick)
        controls_layout.addWidget(self.add)
        self.start = QPushButton("Train root tracking model")
        self.start.clicked.connect(self.train)
        self.root_axes_training = QPushButton("Train root-axis detector")
        self.root_axes_training.clicked.connect(lambda: self.train(kind="root_axes"))
        root_row = QHBoxLayout()
        root_row.addWidget(self.start)
        root_row.addWidget(self.root_axes_training)
        controls_layout.addLayout(root_row)
        self.stake_training = QPushButton("Train stake model")
        self.stake_training.setToolTip(
            "Train SegFormer2D on accepted annotations from checked populations "
            "and activate it automatically on success.")
        self.stake_training.clicked.connect(lambda: self.train(kind="stake"))
        controls_layout.addWidget(self.stake_training)
        self.junction_training = QPushButton("Train T0 center detector")
        self.junction_training.clicked.connect(lambda: self.train(kind="junction"))
        self.junction_tissue_training = QPushButton("Train junction tissue detector")
        self.junction_tissue_training.setToolTip("Train the 3D junction tissue segmentation from T0-centered cubes.")
        self.junction_tissue_training.clicked.connect(lambda: self.train(kind="t0_segmentation"))
        junction_row = QHBoxLayout()
        junction_row.addWidget(self.junction_training)
        junction_row.addWidget(self.junction_tissue_training)
        controls_layout.addLayout(junction_row)
        self.shoot_training = QPushButton("Train shoot boundary model")
        self.shoot_training.clicked.connect(lambda: self.train(kind="shoot"))
        controls_layout.addWidget(self.shoot_training)
        self.grain_training = QPushButton("Train grain model")
        self.grain_training.clicked.connect(lambda: self.train(kind="grain"))
        controls_layout.addWidget(self.grain_training)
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
        folder = QPushButton("Open model library folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library))))
        layout.addWidget(folder)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        layout.addWidget(close)
        self.reload_versions()
        selected = set(self.history[0]["contributions"]) if self.history else set(lib.catalogue(self.library))
        if current:
            selected.add(lib.register(current, self.library))
        self.reload_populations(selected)

    def reload_populations(self, selected):
        self.pops.clear()
        for key, record in lib.catalogue(self.library).items():
            path = Path(record["folder"])
            offline = "" if (path/POPULATION).is_file() else " · source not found"
            item = QListWidgetItem(f"{record['name']} — {path}{offline}", self.pops)
            item.setData(Qt.UserRole, key)
            item.setCheckState(Qt.Checked if key in selected else Qt.Unchecked)

    def selected(self):
        return {self.pops.item(i).data(Qt.UserRole) for i in range(self.pops.count())
                if self.pops.item(i).checkState() == Qt.Checked}

    def pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a population", "", POPULATION)
        if path:
            try:
                key = lib.register(Path(path).parent, self.library)
                self.reload_populations(self.selected() | {key})
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Population", str(exc))

    def reload_versions(self):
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

    def train(self, *, kind="root"):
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
            from .stake_training import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "grain":
            from .grain_training import train_and_activate
            fn, options = train_and_activate, {}
        elif kind == "shoot":
            from .shoot_training import train_and_activate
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
        for w in (self.pops, self.add, self.start, self.stake_training,
                  self.junction_training, self.shoot_training, self.grain_training,
                  self.root_axes_training, self.junction_tissue_training):
            w.setEnabled(False)
        self.cancel.show()
        self.info.setText("Extracting data and training. The active model remains unchanged.")
        self.worker.errored.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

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
        QMessageBox.warning(self, "Training", str(exc))

    def finished(self):
        self.timer.stop()
        self.update_elapsed()
        self.worker = None
        self.cancel.hide()
        for w in (self.pops, self.add, self.start, self.stake_training,
                  self.junction_training, self.shoot_training, self.grain_training,
                  self.root_axes_training, self.junction_tissue_training):
            w.setEnabled(True)
        self.reload_versions()

    def reject(self):
        if self.worker:
            self.stop.set()
        else:
            super().reject()
