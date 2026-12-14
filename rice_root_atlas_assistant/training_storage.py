"""Measure the actual model library and example cache without reading their contents."""
import os
from pathlib import Path

from qtpy.QtCore import QStorageInfo, QTimer, Qt
from qtpy.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget, QPlainTextEdit
from napari.qt.threading import create_worker


def folder_bytes(folder):
    total = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    total += folder_bytes(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                # Training publishes files by atomic rename.
                continue
    return total


def measure(library):
    library = library.resolve()
    cache = (library / "exemples").resolve()
    try:
        cached = folder_bytes(cache) if cache.exists() else 0
        total = folder_bytes(library)
        if (library / "exemples").is_symlink():
            total += cached
        storage = QStorageInfo(str(cache if cache.exists() else library))
        if not storage.isValid() or not storage.isReady() or storage.bytesTotal() <= 0:
            raise OSError("Cache filesystem unavailable")
        device = os.fsdecode(bytes(storage.device())) or storage.rootPath()
        return (cache, cached, total, device, storage.rootPath(),
                storage.bytesAvailable(), storage.bytesTotal())
    except OSError as exc:
        return str(exc)


def overview(library):
    from .population import indexed_folder
    from .shared_model import catalogue, POPULATION
    lines = []
    try:
        populations = catalogue(library)
    except (ValueError, OSError) as exc:
        return measure(library), str(exc)
    for record in populations.values():
        folder = Path(record["folder"])
        try:
            if not (folder/POPULATION).is_file() and not indexed_folder(folder):
                lines.append(f"{folder.name} · offline")
                continue
            cache = folder/"training-cache"
            storage = QStorageInfo(str(folder))
            if not storage.isReady() or storage.bytesTotal() <= 0 or cache.is_symlink():
                raise OSError("Cache storage unavailable")
            size = folder_bytes(cache) if cache.exists() else 0
            free, total = storage.bytesAvailable(), storage.bytesTotal()
            warning = "Low disk space · " if free < total*.1 else ""
            lines.append(f"{warning}{cache} · {size/2**30:.2f} GiB · "
                         f"{os.fsdecode(bytes(storage.device()))} · {free/2**30:.1f} of {total/2**30:.1f} GiB free")
        except OSError as exc:
            lines.append(f"{folder.name}: {exc}")
    return measure(library), "\n".join(lines)


class TrainingStorage(QWidget):
    def __init__(self, library: Path, parent):
        super().__init__(parent)
        self.library = library
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.details = QLabel("Measuring training storage…")
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
        self.campaigns = QPlainTextEdit()
        self.campaigns.setReadOnly(True)
        self.campaigns.setMaximumHeight(72)
        layout.addWidget(self.campaigns)
        self.worker = None
        self.timer = QTimer(self)
        self.timer.setInterval(15000)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        if self.worker is None:
            self.worker = create_worker(overview, self.library)
            self.worker.returned.connect(self.show_overview)
            self.worker.start()

    def show_overview(self, result):
        stats, lines = result
        self.campaigns.setPlainText(lines)
        self.campaigns.setVisible(bool(lines))
        self.display(stats)

    def display(self, result):
        self.worker = None
        if isinstance(result, str):
            self.details.setText(f"Storage measurement unavailable: {result}")
            self.bar.hide()
            return
        cache, cached, total, device, mount, free, capacity = result
        gib = 1024**3
        low = free < capacity * .10
        self.details.setText(
            f"Central library: {total/gib:.2f} GiB (including {cached/gib:.2f} GiB legacy root cache)\n"
            f"{cache.parent}\n{device} ({mount}) · {free/gib:.1f} GiB available of {capacity/gib:.1f} GiB")
        self.bar.setValue(round(100 * (1 - free / capacity)))
        self.bar.setFormat(("Low disk space · " if low else "") + "%p% used")
        self.bar.setStyleSheet("QProgressBar::chunk {background: #b45309;}" if low else "")
        self.bar.show()
