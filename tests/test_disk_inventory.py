import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rice_root_atlas_assistant.disk_inventory import CampaignRef, PROJECTS, scan_disks


class InventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.disk = self.root / "SUNRICE_01_4TB"
        self.disk.mkdir()

    def scan(self):
        return scan_disks(self.root, mounted=lambda _: True)

    def test_only_supported_labels_are_inventoried(self):
        labels = ["SUNRICE_21_2TB", "SUNRICE_99_20TB", "SUNRICE_01_8TB",
                  "SUNRICE_01_4GB", "SUNRICE_1_4TB", "SUNRICE_001_4TB",
                  "SUNRICE_01_020TB", "SUNRICE_01_4TB_copy"]
        for label in labels:
            (self.root / label).mkdir()
        self.assertEqual([disk.name for disk in self.scan()],
                         [self.disk.name, "SUNRICE_21_2TB", "SUNRICE_99_20TB"])

    def test_compare_two_disks_without_descending_into_raw_or_changing_files(self):
        other = self.root / "SUNRICE_02_2TB"
        (other / "new").mkdir(parents=True)
        (self.disk / "known" / "specimen").mkdir(parents=True)
        (self.disk / "known/specimen/image.tif").write_bytes(b"untouched raw")
        pop = self.disk / PROJECTS / "known/populations/pop"
        pop.mkdir(parents=True)
        (pop / "population.json").write_bytes(b'{"type":"population","version":1,"plants":[]}')
        (self.disk / PROJECTS / "missing").mkdir()
        for name in ("candidate", "lost+found", "$RECYCLE.BIN", ".hidden"):
            (self.disk / name).mkdir()
        (self.root / "not-a-disk").mkdir()
        (self.disk / "alias").symlink_to(other / "new")

        def snapshot():
            return {p: p.read_bytes() if p.is_file() else None for p in self.root.rglob("*")}

        before = snapshot()
        with patch("os.scandir", wraps=os.scandir) as scandir:
            first, second = self.scan()
        self.assertFalse(any(p.is_relative_to(self.disk / "known") for (p,), _ in scandir.call_args_list))
        self.assertEqual((first.name, second.name), (self.disk.name, other.name))
        self.assertEqual((first.status, second.status), ("inventoried", "new disk"))
        self.assertEqual([(c.ref.campaign, c.status, c.populations) for c in first.campaigns], [
            ("candidate", "candidate", ()), ("known", "known", ("pop",)),
            ("missing", "raw folder unavailable", ())])
        self.assertEqual(second.campaigns[0].status, "candidate")
        self.assertEqual(self.scan(), [first, second])
        self.assertEqual(before, snapshot())

    def test_empty_mountpoint_and_unavailable_project_root(self):
        (self.disk / PROJECTS).symlink_to(self.root)
        self.assertEqual(scan_disks(self.root)[0].status, "offline")
        disk, = self.scan()
        self.assertEqual(disk.status, "inventory unavailable")
        self.assertTrue(disk.issues)

    def test_portable_reference_on_remount_and_escaping_paths(self):
        ref = CampaignRef(self.disk.name, "campagne")
        (self.disk / "campagne").mkdir()
        (self.disk / "campagne/tiff").touch()
        (self.disk / "campagne/lien").symlink_to(self.root)
        new_root = self.root / "other-mounts"
        new_root.mkdir()
        moved = self.disk.rename(new_root / self.disk.name)
        self.assertEqual(ref.resolve(new_root, relative="tiff"), moved / "campagne/tiff")
        with self.assertRaises(FileNotFoundError):
            ref.resolve(self.root)
        for invalid in ("../file", "/absolute", "lien", "C:\\outside"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ref.resolve(new_root, relative=invalid)
