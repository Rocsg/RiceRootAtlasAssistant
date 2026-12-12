"""Disk catalogue, independent of shared training."""
import json
from pathlib import Path

from napari.qt.threading import create_worker
from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QIcon, QPixmap
from qtpy.QtWidgets import (QDialog, QLabel, QListView, QListWidget, QListWidgetItem, QMessageBox,
                            QPushButton, QStyle, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import admin
from .disk_inventory import CampaignRef, PROJECTS, inventory_root, scan_disks
from .disk_projects import (INDEX, attach_population, legacy_populations, match_population,
                            mounted_disk, open_volume_project, publish_plan, read_index, volume_project_name)
from .import_review import ImportReview
from .population import POPULATION, read_population
from .population_panel import THUMBNAIL, cache_thumbnail
from .population_scan import plan_experiment


def discover_legacy(disk, campaigns):
    results, issues = {}, []
    for folder in legacy_populations(disk):
        try:
            ref, changes = match_population(folder, campaigns)
            results.setdefault(ref.campaign, {})[folder.name] = [
                (source.relative_to(disk / ref.campaign).as_posix(), file.parent.relative_to(folder).as_posix())
                for file, _, source in changes]
        except (ValueError, OSError, KeyError) as exc:
            issues.append(f"{folder.name}: {exc}")
    return results, issues


class DiskPanel(QWidget):
    def __init__(self, parent=None, *, open_project=None, open_population=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        layout.addWidget(self.summary)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Disk / campaign / folder", "Status"])
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setColumnWidth(0, 265)
        layout.addWidget(self.tree, 2)
        self.selection = QLabel()
        self.selection.setTextFormat(Qt.PlainText)
        self.selection.setWordWrap(True)
        layout.addWidget(self.selection)
        self.cards = QListWidget()
        self.cards.setViewMode(QListView.IconMode)
        self.cards.setMovement(QListView.Static)
        self.cards.setResizeMode(QListView.Adjust)
        self.cards.setIconSize(QSize(126, 80))
        self.cards.setGridSize(QSize(160, 150))
        self.cards.setWordWrap(True)
        self.cards.setMinimumHeight(160)
        self.cards.itemActivated.connect(self.activate)
        layout.addWidget(self.cards, 3)
        self.images = {}
        self.tree.currentItemChanged.connect(self.select_folder)
        refresh = QPushButton("Refresh SUNRICE inventory")
        refresh.clicked.connect(self.refresh)
        layout.addWidget(refresh)
        self.add = QPushButton("Add / update selected disk…")
        self.add.setVisible(admin.is_admin())
        self.add.clicked.connect(self.begin)
        layout.addWidget(self.add)
        self.progress = QLabel()
        self.progress.setTextFormat(Qt.PlainText)
        self.progress.setWordWrap(True)
        layout.addWidget(self.progress)
        self.worker = None
        self.running = False
        self.open_project = open_project
        self.open_population = open_population
        self.tree.itemDoubleClicked.connect(self.activate)
        self.seen = set()

    def refresh(self):
        root = inventory_root()
        previous = self.tree.currentItem()
        current = previous.data(0, Qt.UserRole) if previous else None
        self.tree.clear()
        self.images.clear()
        self.cards.clear()
        self.selection.clear()
        self.disks = {}
        try:
            disks = scan_disks(root)
        except OSError as exc:
            self.summary.setText(f"SUNRICE inventory unavailable: {exc}")
            return
        present = {disk.name for disk in disks}
        self.disks = {disk.name: disk for disk in disks}
        known = candidates = 0
        active = first = None
        for disk in disks:
            item = QTreeWidgetItem(self.tree, [disk.name, disk.status])
            item.setData(0, Qt.UserRole, ("disk", disk.name))
            if disk.status in ("inventoried", "new disk"):
                if first is None or (disk.status == "inventoried" and first.text(1) == "new disk"):
                    first = item
                if current and current[0] == "disk" and current[1] == disk.name:
                    active = item
            for campaign in disk.campaigns:
                status = campaign.status
                known += status == "known"
                candidates += status == "candidate"
                row = QTreeWidgetItem(item, [campaign.ref.campaign, status])
                row.setData(0, Qt.UserRole, ("folder", campaign.ref, "."))
                if status == "known":
                    try:
                        self.volumes(row, campaign.ref, root)
                    except (ValueError, OSError, KeyError) as exc:
                        QTreeWidgetItem(row, [str(exc), "warning"])
                if current and current[0] != "disk" and current[1] == campaign.ref:
                    active = row
                    if current[0] == "folder":
                        for part in Path(current[2]).parts:
                            child = next((active.child(i) for i in range(active.childCount())
                                          if active.child(i).text(0) == part and active.child(i).text(1) == "folder"), None)
                            if child is None:
                                break
                            active.setExpanded(True)
                            active = child
                for name in campaign.populations:
                    pop = QTreeWidgetItem(row, [name, "population"])
                    pop.setData(0, Qt.UserRole, ("population", campaign.ref, name))
            for issue in disk.issues:
                QTreeWidgetItem(item, [issue, "warning"])
        for name in sorted(self.seen - present):
            QTreeWidgetItem(self.tree, [name, "offline"])
        self.seen.update(present)
        active = active or first
        if active is not None:
            disk_item = active
            while disk_item.parent() is not None:
                disk_item = disk_item.parent()
            disk_item.setExpanded(True)
            self.tree.setCurrentItem(active)
        self.summary.setText(f"{root} · {known} known campaign(s), {candidates} candidate(s)")

    def volumes(self, row, ref, root):
        folder = ref.resolve(root, projects=True)
        paths = read_index(folder)
        if not (folder / INDEX).exists():
            return
        index = json.loads((folder / INDEX).read_bytes())
        linked = {}
        for name, mappings in index.get("legacy", {}).items():
            legacy = CampaignRef(ref.disk, name).resolve(root, projects=True)
            attached = read_population(legacy).get("disk_campaign") == ref.campaign
            node = QTreeWidgetItem(row, [name, "Open existing population" if attached else "Attach existing population…"])
            node.setData(0, Qt.UserRole, ("legacy", ref, name))
            for path, project in mappings:
                linked.setdefault(path, []).append((name, project, attached))
        groups = {Path("."): row}
        self.images[ref] = []
        for path in paths:
            rel = Path(path)
            parent = row
            for prefix in reversed(rel.parents):
                if prefix not in groups:
                    groups[prefix] = QTreeWidgetItem(parent, [prefix.name, "folder"])
                    groups[prefix].setData(0, Qt.UserRole, ("folder", ref, prefix.as_posix()))
                parent = groups[prefix]
            links = linked.get(path, [])
            self.images[ref].append(("image", ref, path, links))

    def select_folder(self, item, previous):
        self.cards.clear()
        self.selection.clear()
        action = item.data(0, Qt.UserRole) if item else None
        if not action:
            return
        if action[0] == "disk":
            title = action[1]
            images = (entry for ref, entries in self.images.items() if ref.disk == title for entry in entries)
        else:
            kind, ref, name = action
            prefix = Path(name) if kind == "folder" else Path(".")
            title = str(Path(ref.campaign) / prefix)
            images = (entry for entry in self.images.get(ref, ()) if prefix in Path(entry[2]).parents)
            if kind == "legacy":
                images = (entry for entry in images if any(link[0] == name for link in entry[3]))
            elif kind == "population":
                self.selection.setText("Double-click the population to open its mosaic.")
                return
        root = inventory_root()
        fallback = self.style().standardIcon(QStyle.SP_FileIcon)
        for entry in images:
            _, ref, relative, links = entry
            base = root / ref.disk / PROJECTS
            project = (base / links[0][0] / links[0][1] if len(links) == 1 else
                       base / ref.campaign / "projets" / volume_project_name(relative))
            thumb = project / THUMBNAIL
            icon = fallback
            if thumb.is_file() and thumb.resolve().is_relative_to(base.resolve()):
                pixmap = QPixmap(str(thumb))
                if not pixmap.isNull():
                    icon = QIcon(pixmap)
            path = Path(relative)
            caption = path.parent.name or ref.campaign
            card = QListWidgetItem(icon, f"{caption}\n{path.name}")
            card.setSizeHint(self.cards.gridSize() - QSize(4, 4))
            card.setData(Qt.UserRole, entry)
            card.setToolTip(f"{ref.campaign}/{relative}" + ("\nExisting project" if links else ""))
            self.cards.addItem(card)
        self.selection.setText(f"{title} · {self.cards.count()} volumes")

    def open_card(self, project):
        editor = self.open_project(project)
        card = self.cards.currentItem()
        if editor is not None and card is not None:
            try:
                card.setIcon(QIcon(str(cache_thumbnail(project, editor.volume))))
            except (OSError, ValueError) as exc:
                editor.message(f"Plant opened; thumbnail was not saved: {exc}")

    def activate(self, item, _column=None):
        action = item.data(Qt.UserRole) if isinstance(item, QListWidgetItem) else item.data(0, Qt.UserRole)
        if not action or action[0] in ("disk", "folder"):
            return
        kind, ref, name, *other = action
        root = inventory_root()
        disk = root / ref.disk
        try:
            identity = mounted_disk(disk)
            if kind == "population":
                self.open_population(ref.resolve(root, projects=True, relative=f"populations/{name}"))
            elif kind == "legacy" or (other and other[0]):
                links = other[0] if other else []
                if links:
                    if len(links) != 1:
                        raise ValueError("Multiple existing projects match. Open the population instead.")
                    name, project, _ = links[0]
                folder = CampaignRef(ref.disk, name).resolve(root, projects=True)
                if read_population(folder).get("disk_campaign") != ref.campaign:
                    admin.require_admin()
                    campaigns = self.campaigns(self.disks[ref.disk])
                    candidate, changes = match_population(folder, campaigns)
                    if candidate != ref:
                        raise ValueError("Association changed. Update the inventory first.")
                    msg = QMessageBox(self)
                    msg.setWindowTitle("Attach existing population in place")
                    msg.setText(f"{folder.name} → {ref.campaign}\n{len(changes)} matching volumes. "
                                "Back up manifests and update their source paths in place? "
                                "Close this population in other sessions first.")
                    msg.setDetailedText("\n".join(f"{f.parent.name} → {p.relative_to(disk)}" for f, _, p in changes))
                    msg.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
                    msg.setDefaultButton(QMessageBox.Cancel)
                    if msg.exec_() != QMessageBox.Yes:
                        return
                    attach_population(folder, campaigns, ref, identity)
                    self.refresh()
                if links:
                    self.open_card(CampaignRef(ref.disk, name).resolve(root, projects=True, relative=project))
                else:
                    self.open_population(folder)
            else:
                self.open_card(open_volume_project(disk, ref.campaign, name))
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, "Disk catalogue", str(exc))

    @staticmethod
    def campaigns(disk):
        return [c.ref.campaign for c in disk.campaigns if c.status in ("known", "candidate")]

    def begin(self):
        if self.running:
            return
        item = self.tree.currentItem()
        if not item:
            self.progress.setText("Select a mounted disk first.")
            return
        while item.parent():
            item = item.parent()
        disk = self.disks.get(item.text(0))
        if not disk or not self.campaigns(disk):
            self.progress.setText("No available campaigns on this disk.")
            return
        try:
            admin.require_admin()
            self.disk = inventory_root() / disk.name
            self.identity = mounted_disk(self.disk)
        except (OSError, ValueError) as exc:
            self.progress.setText(str(exc))
            return
        self.queue = self.campaigns(disk)
        self.total = len(self.queue)
        if QMessageBox.question(self, "Index disk", f"Index {self.total} campaigns on {disk.name} "
                                "in the background? TIFFs and existing projects will not be modified.",
                                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        self.running = True
        self.add.setEnabled(False)
        self.progress.setText("Checking existing populations…")
        self.start_worker(discover_legacy, (self.disk, self.queue.copy()), self.discovered)

    def start_worker(self, fn, args, received):
        self.worker = create_worker(fn, *args)
        self.worker.returned.connect(received)
        self.worker.errored.connect(self.failed)
        self.worker.start()

    def failed(self, exc):
        self.running = False
        self.add.setEnabled(True)
        self.progress.setText(f"Inventory stopped: {exc}")

    def discovered(self, result):
        self.matches, self.issues = result
        self.next_campaign()

    def next_campaign(self):
        if not self.queue:
            self.running = False
            self.add.setEnabled(True)
            self.progress.setText(f"Finished {self.total} campaigns." +
                                  ("\n" + "\n".join(self.issues[:10]) if self.issues else ""))
            return
        name = self.queue.pop(0)
        self.progress.setText(f"Scanning {self.total-len(self.queue)}/{self.total}: {name}")
        self.start_worker(plan_experiment, (self.disk / name,), self.scanned)

    def scanned(self, plan):
        excluded = []
        if plan.needs_review:
            dialog = ImportReview(plan, self)
            if dialog.exec_() != QDialog.Accepted or "." in (excluded := dialog.excluded()):
                self.issues.append(f"Skipped {plan.root.name}.")
                self.next_campaign()
                return
        try:
            self.issues.extend(message for _, message in plan.errors)
            publish_plan(self.disk, self.identity, plan, excluded, self.matches.get(plan.root.name, {}))
            self.refresh()
        except (ValueError, OSError) as exc:
            self.failed(exc)
            return
        self.next_campaign()
