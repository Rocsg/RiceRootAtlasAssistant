"""Confirm folder exclusions after counting importable volumes."""
from collections import Counter

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QTreeWidget,
                            QTreeWidgetItem, QVBoxLayout)


class ImportReview(QDialog):
    def __init__(self, plan, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review large import")
        layout = QVBoxLayout(self)
        label = QLabel(f"{plan.total} importable TIFF volume(s). Single slices are not counted."
                       + (" This exceeds 1,000 volumes." if plan.total > 1000 else "")
                       + "\nCheck folders to exclude their entire subtree. Folders with at least "
                         "100 direct volumes or 100 subfolders are preselected. Uncheck to keep them.")
        label.setWordWrap(True)
        layout.addWidget(label)
        tree = QTreeWidget()
        tree.setHeaderLabels(["Exclude folder", "Direct volumes", "Subfolders", "Subtree volumes"])
        layout.addWidget(tree)
        totals = Counter()
        for folder, (files, _) in plan.counts.items():
            totals[folder] += files
            for ancestor in folder.parents:
                totals[ancestor] += files
        self.items = {}
        flagged = plan.flagged
        for folder, (files, dirs) in sorted(plan.counts.items()):
            parent_item = self.items.get(folder.parent)
            item = QTreeWidgetItem(parent_item if parent_item is not None else tree,
                                   [folder.name or ". (entire import)", str(files),
                                    str(dirs), str(totals[folder])])
            self.items[folder] = item
            item.setCheckState(0, Qt.Checked if folder in flagged else Qt.Unchecked)
            if folder in flagged:
                while parent_item:
                    parent_item.setExpanded(True)
                    parent_item = parent_item.parent()
        tree.expandToDepth(0)
        tree.resizeColumnToContents(0)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        layout.addWidget(buttons)
        self.resize(760, 420)

    def excluded(self):
        checked = {p for p, item in self.items.items() if item.checkState(0) == Qt.Checked}
        return sorted(p.as_posix() for p in checked if checked.isdisjoint(p.parents))
