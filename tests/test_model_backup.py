from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from rice_root_atlas_assistant import model_backup as backup


class ModelBackupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.library = base/"library"
        self.projects = base/"SUNRICE_00_4TB"/backup.disk_inventory.PROJECTS
        self.projects.mkdir(parents=True)
        self.target = self.projects/".model-snapshots"/"latest.zip"
        self.model = self.library/"grain"/"model.pt"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"grain")
        for p in (patch.object(backup.admin, "is_admin", return_value=True),
                  patch.object(backup.disk_inventory, "inventory_root", return_value=base),
                  patch.object(backup.os.path, "ismount", return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_active_versions_only_and_verified_replacement(self):
        for i in ("1", "2"):
            version = self.library/"versions"/(i*32)
            version.mkdir(parents=True)
            (version/"version.json").write_text(json.dumps(dict(id=i*32, created=i)))
            (version/"centre.pt").write_bytes(i.encode())
        stake = self.library/"stake-models"
        active = stake/"versions"/("3"*32)
        active.mkdir(parents=True)
        (stake/"active.json").write_text(json.dumps(dict(id="3"*32)))
        for name in ("templates.npz", "version.json", "examples.npz"):
            (active/name).write_bytes(b"test")
        for value in (b"grain", b"updated"):
            self.model.write_bytes(value)
            backup.save(self.library, lambda _: None)
            with ZipFile(self.target) as archive:
                self.assertEqual(archive.read("grain/model.pt"), value)
                self.assertEqual(archive.read(f"versions/{'2'*32}/centre.pt"), b"2")
                self.assertIn(f"stake-models/versions/{'3'*32}/templates.npz", archive.namelist())
                self.assertNotIn(f"versions/{'1'*32}/centre.pt", archive.namelist())
                self.assertFalse(any("examples" in name for name in archive.namelist()))
                hashes = json.loads(archive.read("snapshot.json"))["sha256"]
                self.assertEqual(hashes, {n: sha256(archive.read(n)).hexdigest()
                                          for n in archive.namelist() if n != "snapshot.json"})

    def test_changed_model_preserves_previous_archive(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "changed"):
            backup.save(self.library, lambda _: self.model.write_bytes(b"changed"))
        self.assertEqual(self.target.read_bytes(), b"previous")
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_no_writes_when_unmounted_or_unauthorized(self):
        with patch.object(backup.os.path, "ismount", return_value=False), self.assertRaises(ValueError):
            backup.save(self.library, self.fail)
        with patch.object(backup.admin, "is_admin", return_value=False), self.assertRaises(PermissionError):
            backup.save(self.library, self.fail)
        self.assertFalse(self.target.parent.exists())
