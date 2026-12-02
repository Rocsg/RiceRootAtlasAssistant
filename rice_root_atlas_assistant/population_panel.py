"""Population mosaic. Only the opened plant needs an image volume."""
import csv
from pathlib import Path

import numpy as np
from qtpy.QtCore import QSize, Qt, QSaveFile, QIODevice
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListView, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QStyle, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .population import FIELDS, add_plant, read_population, relocate_tiff, update_metadata
from .project import MANIFEST, read_project


THUMBNAIL = Path("cache/population-xz.png")
LABELS = dict(genotype="Genotype", condition="Environment", replicate="Replicate",
              stage="Stage", protocol="Protocol")
CHECKS = {"path": "Path", "stele": "Stele", "aerenchyma": "Aerenchyma"}
TIFF = "TIFF (*.tif *.tiff *.TIF *.TIFF)"
SOURCES = f"TIFF or plant project (*.tif *.tiff *.TIF *.TIFF {MANIFEST})"


def voxel_label(sizes):
    if not sizes:
        return "Voxel: not specified"
    values = " × ".join(format(sizes[k], ".6g") if k in sizes else "?" for k in "xyz")
    return f"Voxel X × Y × Z: {values} µm"


def cache_thumbnail(project_folder, volume):
    """Cache a fixed XZ maximum projection from an already opened ZYX array; return its path."""
    dest = Path(project_folder) / THUMBNAIL
    if dest.is_file() and not QImage(str(dest)).isNull():
        return dest
    # Use one stride to preserve aspect ratio, and bound depth sampling separately.
    z, y, x = volume.shape
    step = max(1, (max(z, x) + 191) // 192)
    sample = np.asarray(volume[::step, ::max(1, (y + 63) // 64), ::step], dtype=np.float64)
    sample = np.where(np.isfinite(sample), sample, -np.inf)
    plane = sample.max(axis=1)
    valid = plane[np.isfinite(plane)]
    pixels = np.zeros(plane.shape, np.uint8)
    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
        if hi <= lo:
            lo, hi = valid.min(), valid.max()
        if hi > lo:
            pixels = np.ascontiguousarray(np.clip((plane-lo)/(hi-lo)*255, 0, 255), np.uint8)
    image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                   QImage.Format_Grayscale8)
    dest.parent.mkdir(exist_ok=True)
    output = QSaveFile(str(dest))
    if not output.open(QIODevice.WriteOnly) or not image.save(output, "PNG") or not output.commit():
        raise OSError(f"Could not write thumbnail: {dest}")
    return dest


def _summary(folder, plant):
    project = folder / plant["project"]
    row = dict(plant=plant, project=project, roots=None, checks={}, threshold=None,
               missing=False, error="")
    try:
        state = read_project(project)
        roots = state["racines"]
        row.update(roots=len(roots), threshold=state.get("anatomy_threshold"), sizes=state.get("voxel_size_um", {}),
                   missing=not (project / state["source"]).is_file(),
                   checks={key: sum(isinstance(review := r.get("review"), dict)
                                    and review.get(key) is True for r in roots) for key in CHECKS})
    except (ValueError, OSError) as exc:
        row["error"] = str(exc)
    return row


def _button(layout, label, action):
    button = QPushButton(label)
    button.clicked.connect(action)
    layout.addWidget(button)
    return button


class _Descriptors(QDialog):
    """Stage rows before importing: one stable identifier and descriptor set per source."""

    def __init__(self, parent, sources=(), plant=None, *, scan=None, folder=None, destination=None):
        super().__init__(parent)
        self.setWindowTitle("Population descriptors")
        self.plant = plant
        self.scanned = scan is not None
        self.sources = []
        self.keys = list(FIELDS)
        if plant:
            self.keys.extend(k for k in plant["metadata"] if k not in self.keys)
        layout = QVBoxLayout(self)
        if self.scanned:
            note = QLabel()
            note.setTextFormat(Qt.PlainText)
            note.setText(f"Atlas: {destination}\nImages in {folder} stay in place.")
            note.setWordWrap(True)
        else:
            note = QLabel("Edit this plant's descriptors." if plant else
                          "External TIFFs and projects will be copied into the population.")
        layout.addWidget(note)
        self.table = QTableWidget(0, 2 + len(self.keys))
        layout.addWidget(self.table)
        self.headers()
        if plant:
            self.append(Path(plant["project"]), plant["id"], plant["metadata"])
        elif self.scanned:
            layout.addWidget(QLabel("Select plants to import. Projects sharing a TIFF are unchecked."))
            for entry in scan:
                self.append(entry.source, entry.identifier, {})
                item = self.table.item(self.table.rowCount()-1, 0)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked if entry.conflict else Qt.Checked)
                item.setText(f"{entry.source.relative_to(folder)}\n{voxel_label(entry.sizes)}"
                             + (" · TIFF shared" if entry.conflict else ""))
            self.table.resizeRowsToContents()
            self.table.resizeColumnToContents(0)
        else:
            self.add_sources(sources)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        if not plant:
            if not self.scanned:
                _button(bar, "Add more files…", self.choose_more)
            _button(bar, "Apply value to entire column", self.fill_column)
        _button(bar, "New descriptor…", self.new_field)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(880, 300)

    def headers(self):
        self.table.setHorizontalHeaderLabels(["Source", "Identifiant"] +
                                             [LABELS.get(k, k) for k in self.keys])

    def append(self, source, plant_id, metadata):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.sources.append(source)
        for col, value in enumerate([str(source), plant_id] + [metadata.get(k, "") for k in self.keys]):
            item = QTableWidgetItem(str(value))
            if col == 0 or (self.plant and col == 1):
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, col, item)

    def add_sources(self, sources):
        for src in map(Path, sources):
            if src not in self.sources:
                self.append(src, src.parent.name if src.name == MANIFEST else src.stem, {})

    def choose_more(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Add plants to batch", "", SOURCES)
        self.add_sources(names)

    def fill_column(self):
        col = self.table.currentColumn()
        if col >= 2 and self.table.currentItem() is not None:
            text = self.table.currentItem().text()
            for row in range(self.table.rowCount()):
                self.table.item(row, col).setText(text)

    def new_field(self):
        name, ok = QInputDialog.getText(self, "New descriptor", "Name of the custom field:")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.keys or name in LABELS.values():
            QMessageBox.warning(self, self.windowTitle(), "This descriptor already exists.")
            return
        col = self.table.columnCount()
        self.keys.append(name)
        self.table.insertColumn(col)
        self.headers()
        for row in range(self.table.rowCount()):
            self.table.setItem(row, col, QTableWidgetItem(""))
        self.table.setCurrentCell(0, col)

    def records(self):
        original = self.plant["metadata"] if self.plant else {}
        for row, source in enumerate(self.sources):
            if self.scanned and self.table.item(row, 0).checkState() != Qt.Checked:
                continue
            metadata = {}
            for col, k in enumerate(self.keys, 2):
                value = self.table.item(row, col).text()
                if value or k in original:
                    metadata[k] = original[k] if k in original and value == str(original[k]) else value
            yield source, self.table.item(row, 1).text().strip(), metadata

    def accept(self):
        ids = [plant_id for _, plant_id, _ in self.records()]
        if not ids or not all(ids) or len(set(ids)) != len(ids):
            QMessageBox.warning(self, self.windowTitle(), "Give each plant a unique identifier.")
            return
        super().accept()


class PopulationPanel(QWidget):
    def __init__(self, folder, open_plant, parent=None):
        super().__init__(parent)
        self.folder = Path(folder).resolve()
        self.open_plant = open_plant
        self.rows = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Population · External sources are copied, never moved."))
        bar = QHBoxLayout()
        layout.addLayout(bar)
        _button(bar, "Add one or more plants…", self.import_plants)
        _button(bar, "Export population (CSV)…", self.choose_export)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by identifier or descriptor…")
        layout.addWidget(self.search)
        descriptors = QHBoxLayout()
        layout.addLayout(descriptors)
        self.field = QComboBox()
        self.value = QComboBox()
        descriptors.addWidget(self.field)
        descriptors.addWidget(self.value)
        options = QHBoxLayout()
        layout.addLayout(options)
        self.status = QComboBox()
        self.status.addItem("All plants", "")
        self.status.addItem("No roots", "empty")
        self.status.addItem("Missing TIFF", "missing")
        for key, label in CHECKS.items():
            self.status.addItem(f"{label} to check", key)
        options.addWidget(self.status)
        options.addWidget(QLabel("Sort by"))
        self.sort = QComboBox()
        options.addWidget(self.sort)
        self.cards = QListWidget()
        self.cards.setViewMode(QListView.IconMode)
        self.cards.setMovement(QListView.Static)
        self.cards.setResizeMode(QListView.Adjust)
        self.cards.setIconSize(QSize(136, 80))
        self.cards.setGridSize(QSize(174, 178))
        self.cards.setSelectionMode(QAbstractItemView.SingleSelection)
        layout.addWidget(self.cards)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.open_button = _button(bar, "Open", self.open_selected)
        self.hr_button = _button(bar, "Open HR acquisition…", self.open_hr)
        self.edit_button = _button(bar, "Descriptors…", self.edit_selected)
        self.repair_button = _button(bar, "Locate TIFF…", self.repair_selected)
        self.search.textChanged.connect(self.render)
        self.field.currentIndexChanged.connect(self.field_changed)
        self.value.currentIndexChanged.connect(self.render)
        self.status.currentIndexChanged.connect(self.render)
        self.sort.currentIndexChanged.connect(self.render)
        self.cards.itemActivated.connect(self.open_selected)
        self.cards.currentItemChanged.connect(self.selection_changed)
        self.refresh()

    def refresh(self):
        """Reload summaries from disk after returning from the editor, retaining filters."""
        self.rows = {p["id"]: _summary(self.folder, p) for p in read_population(self.folder)["plants"]}
        keys = set().union(*(row["plant"]["metadata"] for row in self.rows.values()))
        for box, prompt in [(self.sort, "Identifier"), (self.field, "All descriptors")]:
            previous = box.currentData()
            box.blockSignals(True)
            box.clear()
            box.addItem(prompt, None)
            for k in [*FIELDS, *sorted(keys.difference(FIELDS))]:
                box.addItem(LABELS.get(k, k), k)
            box.setCurrentIndex(max(0, box.findData(previous)))
            box.blockSignals(False)
        self.field_changed()

    def field_changed(self):
        key, previous = self.field.currentData(), self.value.currentData()
        self.value.blockSignals(True)
        self.value.clear()
        self.value.addItem("All values", None)
        if key is not None:
            values = {str(r["plant"]["metadata"].get(key, "")) for r in self.rows.values()}
            for value in sorted(values, key=str.casefold):
                self.value.addItem(value or "(not specified)", value)
            self.value.setCurrentIndex(max(0, self.value.findData(previous)))
        self.value.setEnabled(key is not None)
        self.value.blockSignals(False)
        self.render()

    def selected(self):
        item = self.cards.currentItem()
        return self.rows.get(item.data(Qt.UserRole)) if item else None

    def render(self):
        previous = self.selected()
        self.cards.clear()
        query = self.search.text().casefold().strip()
        status, key = self.status.currentData(), self.sort.currentData()
        field, value = self.field.currentData(), self.value.currentData()

        def order(plant_id):
            value = self.rows[plant_id]["plant"]["metadata"].get(key, "")
            return str(value).casefold(), plant_id.casefold(), plant_id

        for plant_id in sorted(self.rows, key=order):
            row = self.rows[plant_id]
            md, n, checks = row["plant"]["metadata"], row["roots"], row["checks"]
            descriptors = " · ".join(f"{LABELS.get(k, k)} : {v}" for k, v in md.items() if v != "")
            if query not in (plant_id + " " + descriptors).casefold():
                continue
            if field is not None and value is not None and str(md.get(field, "")) != value:
                continue
            if ((status == "empty" and n != 0) or (status == "missing" and not row["missing"])
                    or (status in CHECKS and (n is None or checks[status] >= n))):
                continue
            text = [plant_id]
            if key and key in md:
                text.append(str(md[key]))
            elif md.get("genotype") or md.get("condition"):
                text.append(" · ".join(str(md[k]) for k in ("genotype", "condition") if md.get(k)))
            if row["error"]:
                text.append("Unreadable project")
            else:
                text.extend([f"{n} root(s)", f"Path {checks['path']}/{n} · Stele {checks['stele']}/{n}",
                             f"Aerenchyma {checks['aerenchyma']}/{n}"])
                if row["missing"]:
                    text.append("Missing TIFF")
            pixmap = QPixmap(str(row["project"] / THUMBNAIL))
            icon = (self.style().standardIcon(QStyle.SP_FileIcon) if pixmap.isNull() else QIcon(pixmap))
            card = QListWidgetItem(icon, "\n".join(text))
            card.setData(Qt.UserRole, plant_id)
            card.setToolTip("\n".join(filter(None, [plant_id, descriptors, row["error"]])))
            self.cards.addItem(card)
            if previous and previous["plant"]["id"] == plant_id:
                self.cards.setCurrentItem(card)
        if self.cards.currentRow() < 0 and self.cards.count():
            self.cards.setCurrentRow(0)
        self.selection_changed()

    def selection_changed(self):
        row = self.selected()
        self.open_button.setEnabled(bool(row and not row["error"]))
        self.hr_button.setVisible(bool(row and row["plant"].get("associated")))
        self.edit_button.setEnabled(bool(row))
        self.repair_button.setEnabled(bool(row and row["missing"]))
        if row:
            plant = row["plant"]
            text = [plant["id"], *(f"{LABELS.get(k, k)} : {v}" for k, v in plant["metadata"].items()
                                   if v != "")]
            if row["error"]:
                text.append(row["error"])
            else:
                text.append(voxel_label(row["sizes"]))
                if row["threshold"] is not None:
                    text.append(f"Anatomy threshold: {row['threshold']}")
            self.detail.setText(" · ".join(text))
        else:
            self.detail.setText("No matching plants." if self.rows else "Empty population.")

    def open_selected(self):
        row = self.selected()
        if row and not row["error"]:
            try:
                self.open_plant(row["project"])
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Open plant", str(exc))

    def open_hr(self):
        row = self.selected()
        roles = row["plant"]["associated"]
        role, ok = QInputDialog.getItem(self, "Acquisition for " + row["plant"]["id"],
                                        "Open:", list(roles), 0, False)
        if ok:
            try:
                self.open_plant(self.folder / roles[role])
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Open acquisition", str(exc))

    def replacement(self, missing):
        name, _ = QFileDialog.getOpenFileName(self, f"Locate {missing.name} (copied external TIFF)",
                                              str(self.folder), TIFF)
        return Path(name) if name else None

    def repair_selected(self):
        row = self.selected()
        if row and row["missing"]:
            try:
                source = self.replacement(Path(read_project(row["project"])["source"]))
                if source:
                    relocate_tiff(self.folder, row["project"], source)
                    self.refresh()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Locate TIFF", str(exc))

    def import_plants(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Choose TIFFs or plant manifests", "", SOURCES)
        if not names:
            return
        dialog = _Descriptors(self, names)
        if dialog.exec_() != QDialog.Accepted:
            return
        self.import_records(dialog.records())

    def import_records(self, records):
        errors = []
        for src, plant_id, metadata in records:
            try:
                replacement = None
                if src.name == MANIFEST:
                    old = src.parent / read_project(src.parent)["source"]
                    if not old.is_file():
                        replacement = self.replacement(old)
                        if replacement is None:
                            errors.append(f"{plant_id}: TIFF not found.")
                            continue
                add_plant(self.folder, src, plant_id, metadata, replacement=replacement)
            except (ValueError, OSError) as exc:
                errors.append(f"{plant_id} : {exc}")
        self.refresh()
        if errors:
            QMessageBox.warning(self, "Plants not added", "\n".join(errors))

    def edit_selected(self):
        row = self.selected()
        if row:
            dialog = _Descriptors(self, plant=row["plant"])
            if dialog.exec_() == QDialog.Accepted:
                _, plant_id, metadata = next(dialog.records())
                try:
                    update_metadata(self.folder, plant_id, metadata)
                    self.refresh()
                except (KeyError, ValueError, OSError) as exc:
                    QMessageBox.warning(self, "Descriptors", str(exc))

    def export_csv(self, destination):
        """Export all plants, independent of filters. Unreadable counts are left blank."""
        self.refresh()
        rows = list(self.rows.values())
        keys = set().union(*(row["plant"]["metadata"] for row in rows))
        keys = [*FIELDS, *sorted(keys.difference(FIELDS))]
        with Path(destination).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", *["metadata." + k for k in keys], "roots",
                             *[k + "_checked" for k in CHECKS], "anatomy_threshold", "error",
                             *[f"voxel_{axis}_um" for axis in "xyz"]])
            for row in rows:
                plant = row["plant"]
                writer.writerow([plant["id"], *[plant["metadata"].get(k) for k in keys], row["roots"],
                                 *[row["checks"].get(k) for k in CHECKS], row["threshold"], row["error"],
                                 *[row.get("sizes", {}).get(axis) for axis in "xyz"]])

    def choose_export(self):
        name, _ = QFileDialog.getSaveFileName(self, "Export entire population",
                                              str(self.folder / "synthese.csv"), "CSV (*.csv)")
        if name:
            try:
                self.export_csv(name)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "CSV export", str(exc))
