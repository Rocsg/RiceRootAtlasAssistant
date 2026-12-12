"""Run from the source checkout: python -m rice_root_atlas_assistant.vocabulary_editor."""
import json
import sys

from qtpy.QtCore import QIODevice, QLockFile, QSaveFile
from qtpy.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                            QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                            QVBoxLayout, QWidget)

from .vocabulary import TYPES, VALUES, VOCABULARY, match_keyword, validate
from . import admin
from .vocabulary_suggestions import suggestions


class VocabularyEditor(QWidget):
    def __init__(self, path=VOCABULARY):
        super().__init__()
        admin.require_admin()
        self.path = path
        self.original = path.read_bytes()
        doc = validate(json.loads(self.original))
        self.setWindowTitle("Keyword vocabulary editor")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Use {n} for an integer, e.g. stage {n} or {n} leaves. "
                                "Separate aliases with semicolons."))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Canonical term (English if known)", "Type",
                                              "Value", "Aliases (French or English)"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        for row in doc["entries"]:
            self.add(row)
        self.table.resizeColumnsToContents()
        self.sample = QLineEdit()
        self.sample.setPlaceholderText("Test a keyword or a full observation")
        layout.addWidget(self.sample)
        self.result = QLabel()
        layout.addWidget(self.result)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        for label, fn in [("Review suggested terms…", self.review),
                          ("Add entry", lambda: self.add()), ("Remove selected row", self.remove),
                          ("Preview match", self.preview), ("Save vocabulary", self.save)]:
            button = QPushButton(label)
            button.clicked.connect(fn)
            buttons.addWidget(button)
        self.resize(820, 380)

    def add(self, row=None):
        row = row or dict(term="", type="Observation", value="None", aliases=[])
        i = self.table.rowCount()
        self.table.insertRow(i)
        for j, choices, key in [(1, TYPES, "type"), (2, VALUES, "value")]:
            combo = QComboBox()
            combo.addItems(choices)
            combo.setCurrentText(row[key])
            self.table.setCellWidget(i, j, combo)
        for j, text in [(0, row["term"]), (3, "; ".join(row["aliases"]))]:
            self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.setCurrentCell(i, 0)

    def remove(self):
        if self.table.currentRow() >= 0:
            self.table.removeRow(self.table.currentRow())

    def review(self):
        folder = QFileDialog.getExistingDirectory(self, "Select a project, journal or inventory campaign")
        if not folder:
            return
        try:
            admin.require_admin()
            doc = self.document()
            rows = suggestions(folder, doc)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Cannot read suggestions", str(exc))
            return
        if not rows:
            self.result.setText("No unrecognized terms found in the selected journals.")
            return
        labels = [f"{term} ({count}) — {' '.join(text.split())[:100]}" for term, count, text in rows]
        selected, ok = QInputDialog.getItem(self, "Suggested terms", "Term (observations) — example:",
                                             labels, 0, False)
        if not ok:
            return
        term = rows[labels.index(selected)][0]
        targets = ["Create a new entry"] + [f"Alias of: {row['term']}" for row in doc["entries"]
                                             if row["value"] == "None"]
        target, ok = QInputDialog.getItem(self, "Review suggestion", term, targets, 0, False)
        if ok and target == targets[0]:
            self.add(dict(term=term, type="Observation", value="None", aliases=[]))
        elif ok:
            i = next(i for i, row in enumerate(doc["entries"]) if f"Alias of: {row['term']}" == target)
            self.table.item(i, 3).setText("; ".join([*doc["entries"][i]["aliases"], term]))

    def document(self):
        rows = []
        for i in range(self.table.rowCount()):
            aliases = self.table.item(i, 3).text().split(";")
            rows.append(dict(term=self.table.item(i, 0).text().strip(),
                             type=self.table.cellWidget(i, 1).currentText(),
                             value=self.table.cellWidget(i, 2).currentText(),
                             aliases=[a.strip() for a in aliases if a.strip()]))
        return validate(dict(version=1, entries=rows))

    def preview(self):
        try:
            term, kind = match_keyword(self.sample.text(), self.document())
            self.result.setText(f"{term} ({kind or 'unrecognized; kept as entered'})")
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid vocabulary", str(exc))

    def save(self):
        lock = QLockFile(str(self.path) + ".lock")
        try:
            admin.require_admin()
            content = (json.dumps(self.document(), ensure_ascii=False, indent=2) + "\n").encode()
            if not lock.tryLock(0):
                raise OSError("Cannot lock the source file. Check permissions or try again later.")
            if self.path.read_bytes() != self.original:
                raise ValueError("The vocabulary changed on disk. Reopen it before saving.")
            out = QSaveFile(str(self.path))
            if not out.open(QIODevice.WriteOnly) or out.write(content) != len(content) or not out.commit():
                raise OSError(out.errorString())
            self.original = content
            self.result.setText(f"Saved: {self.path}")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Vocabulary not saved", str(exc))


def main():
    app = QApplication(sys.argv)
    try:
        editor = VocabularyEditor()
    except (OSError, ValueError) as exc:
        QMessageBox.critical(None, "Cannot open vocabulary", str(exc))
        return 1
    editor.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
