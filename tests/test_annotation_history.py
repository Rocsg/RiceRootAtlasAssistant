import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from rice_root_atlas_assistant.annotation_history import HISTORY, card_annotations
from rice_root_atlas_assistant.project import MANIFEST, read_project, write_project
from rice_root_atlas_assistant.shoot_points import FIELD


class AnnotationHistoryTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.state = dict(version=2, source="a.tif", shape=[8]*3, talles=[[1]*3],
                          racines=[], brouillon=None)
        write_project(self.folder, self.state, create=True)

    def entries(self):
        return {name: (mode, day) for _, mode, day, name in card_annotations(read_project(self.folder))}

    def test_tiller_points_supersede_deprecated_z_and_t0_tracks_only_its_point(self):
        today = date.today().strftime("%d%m")
        self.state.update(junction_slot=1)
        write_project(self.folder, self.state, annotation_modes={"t0": "Gen"})
        self.assertEqual(self.entries()["T0"], ("Gen", today))
        self.state["talles"][0][0] += 1
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["T0"], ("Cor", today))
        # Simulate a pre-history project, then save an unrelated change.
        self.state["shoot_transition"] = dict(t0_zyx=[2, 1, 1], voxel_um=80., z=None)
        (self.folder / MANIFEST).write_text(json.dumps(self.state))
        write_project(self.folder, dict(self.state, wizard_offered=True))
        self.assertEqual(self.entries()["TillerStart"], ("DD", "?"))
        self.assertEqual(self.entries()["T0"], ("?", "?"))
        self.state[FIELD] = [dict(tiller_id=1, points_zyx=[[1, 1, 2]])]
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["TillerStart"], ("Man", today))

    def test_root_count_and_anatomy_dates_are_independent(self):
        today = date.today().strftime("%d%m")
        root = dict(type="R", talle=1, seed=[1]*3, path=[[1]*3, [2]*3])
        self.assertEqual(self.entries()["Nb roots"], ("X", "—"))
        self.state["brouillon"] = root
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Nb roots"], ("X", "—"))
        self.state.update(racines=[root], brouillon=None)
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Nb roots"], ("Man", today))
        self.assertEqual(self.entries()["Anatomie"], ("X", "—"))
        old = read_project(self.folder)
        old[HISTORY]["roots"]["date"] = "2024-12-03"
        (self.folder / MANIFEST).write_text(json.dumps(old))
        root.update(path=[[1]*3, [3]*3], anatomy={"1": {"radius": 4}})
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Nb roots"], ("Man", "0312"))
        self.assertEqual(self.entries()["Anatomie"], ("Gen", today))
        root.update(review=dict(stele=True, contour=True, aerenchyma=True))
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Anatomie"], ("Ver", today))
        self.state["racines"].append(dict(root, review={}))
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Anatomie"], ("Gen", today))
        self.state["racines"].clear()
        write_project(self.folder, self.state)
        self.assertEqual(self.entries()["Nb roots"], ("Man", today))
        self.assertEqual(self.entries()["Anatomie"], ("X", today))
