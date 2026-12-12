import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qtpy.QtWidgets import QApplication, QMessageBox

from rice_root_atlas_assistant.vocabulary import VOCABULARY, load_vocabulary, match_keyword, validate
from rice_root_atlas_assistant.vocabulary_editor import VocabularyEditor
from rice_root_atlas_assistant.widget import Assistant
from rice_root_atlas_assistant import admin
from rice_root_atlas_assistant.vocabulary_suggestions import suggestions


class VocabularyTests(unittest.TestCase):
    def test_host_account_pairs(self):
        for host, user, allowed in [("laptop", "alice", True), ("Lab.example", "bob", True),
                                    ("laptop", "bob", False), ("other", "alice", False)]:
            with self.subTest(host=host, user=user), patch("socket.gethostname", return_value=host), \
                    patch.object(admin, "CONFIG") as config, \
                    patch("pwd.getpwuid", return_value=SimpleNamespace(pw_name=user)):
                config.read_text.return_value = '{"laptop":"alice","lab":"bob"}'
                self.assertEqual(admin.is_admin(), allowed)

    def test_no_admin_without_valid_local_config(self):
        with TemporaryDirectory() as tmp, patch.object(admin, "CONFIG", Path(tmp) / "roles.json"):
            self.assertFalse(admin.is_admin())
            admin.CONFIG.write_text("[]")
            with self.assertLogs(admin.__name__, "WARNING"):
                self.assertFalse(admin.is_admin())

    def test_review_selected_campaign_counts_observations_not_repetitions(self):
        with TemporaryDirectory() as tmp:
            campaign = Path(tmp) / "ProjDirAtlasAssistant/Example"
            for i, (plant, text) in enumerate([("projets/A", "Coudée coudée IR64"),
                                               ("populations/P/projets/B", "coudee"),
                                               ("projets/C", "5 feuilles")]):
                journal = campaign / plant / "journal"
                journal.mkdir(parents=True)
                (journal / "example.json").write_text(json.dumps(dict(action="observation", text=text)))
            rows = suggestions(campaign, load_vocabulary())
            self.assertEqual(rows[0], ["Coudée", 2, "Coudée coudée IR64"])
            self.assertNotIn("IR64", [row[0] for row in rows])
            self.assertNotIn("feuilles", [row[0] for row in rows])

    def test_whole_terms_only_and_accent_insensitive_aliases(self):
        doc = load_vocabulary()
        doc["entries"].append(dict(term="early", type="Observation", value="None", aliases=["précoce"]))
        for text, expected in [("5 FEUILLES", ("5 leaves", "Stage")),
                               ("PRÈCÔCE", ("early", "Observation")),
                               ("à 5 feuilles ?", ("à 5 feuilles ?", None))]:
            self.assertEqual(match_keyword(text, doc), expected)
        doc["entries"][0]["aliases"].append("précôce")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(doc)

    @patch.object(admin, "is_admin", lambda: True)
    def test_editor_save_preview_and_conflict(self):
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.json"
            path.write_bytes(VOCABULARY.read_bytes())
            editor = VocabularyEditor(path)
            editor.add(dict(term="stage {n}", type="Stage", value="Integer", aliases=["stade {n}"]))
            editor.sample.setText("stade 12")
            editor.preview()
            self.assertEqual(editor.result.text(), "stage 12 (Stage)")
            editor.save()
            self.assertEqual(json.loads(path.read_bytes()), editor.document())
            path.write_text("changed by another maintainer")
            with patch.object(QMessageBox, "warning") as warn:
                editor.save()
                warn.assert_called_once()
            self.assertEqual(path.read_text(), "changed by another maintainer")
            editor.close()

    def test_observations_keep_voxel_orientation_original_and_independent_events(self):
        camera = SimpleNamespace(angles=(3, 5, 7), center=(10, 20, 30), zoom=4.5)
        companion = SimpleNamespace(scene=SimpleNamespace(camera=camera))
        with TemporaryDirectory() as tmp:
            editor = SimpleNamespace(project=Path(tmp), focus=(1354, 789, 456),
                                     companion=companion, volume=True, message=lambda _: None)
            with patch("rice_root_atlas_assistant.widget.QInputDialog.getMultiLineText",
                       side_effect=[("5 FEUILLES", True), ("Ma phrase entière.", True), ("", False)]):
                for _ in range(3):
                    Assistant.add_observation(editor)
            events = {e["text"]: e for p in (Path(tmp) / "journal").iterdir()
                      for e in [json.loads(p.read_bytes())]}
            self.assertEqual(len(events), 2)
            event = events["5 FEUILLES"]
            self.assertEqual(event["xyz"], dict(x=456, y=789, z=1354))
            self.assertEqual(event["camera_3d"], dict(angles=[3, 5, 7], center=[10, 20, 30], zoom=4.5))
            self.assertEqual(event["keyword"], "5 leaves")
            self.assertEqual(events["Ma phrase entière."]["keyword"], "Ma phrase entière.")
