from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from tensorboardX.proto.event_pb2 import Event

from rice_root_atlas_assistant import tail_ranker
from rice_root_atlas_assistant.training_events import draw_three, events, scalars, second_exp, validation_names
from rice_root_atlas_assistant.wizard_profile import phase, profile_run


class TrainingEventsTests(unittest.TestCase):
    def test_summary_scalars_and_names_persist_in_event_file(self):
        messages = []
        with TemporaryDirectory() as folder:
            library = Path(folder)
            with events(library, "junction", messages.append):
                validation_names(["Specimen_03", "Specimen_07", "Specimen_11"], messages.append)
                scalars(4, training_loss=0.25, validation_loss=None)
            event_path, = library.glob("tensorboard/junction/*/events.out.tfevents.*")
            with event_path.open("rb") as stream:
                saved = []
                while header := stream.read(12):
                    length, = unpack("<Q", header[:8])
                    saved.append(Event.FromString(stream.read(length)))
                    stream.read(4)
        values = {value.tag: (event.step, value) for event in saved for value in event.summary.value}
        self.assertEqual(values["training/loss"][0], 4)
        self.assertAlmostEqual(values["training/loss"][1].simple_value, 0.25)
        self.assertIn(b"Specimen_07", values["validation/plants/text_summary"][1].tensor.string_val[0])
        self.assertNotIn("validation/loss", values)
        self.assertIn("Specimen_11", messages[-1])

    def test_draw_and_complete_root_specimen_holdout(self):
        self.assertTrue(second_exp("/data/2023-12-04_Second-exp/Atlas"))
        self.assertFalse(second_exp("/data/first_exp/Atlas"))
        plants = [f"Specimen_{i}" for i in range(5)]
        held = draw_three(plants)
        self.assertEqual(len(held), 3)
        self.assertTrue(held <= set(plants))
        self.assertEqual(draw_three(plants[:3]), set())
        with TemporaryDirectory() as folder:
            cache = Path(folder)/"stations.npz"
            np.savez(cache, stations=[[0, 0, 0], [0, 1, 0]], root_ids=["r", "r"], distances=[0, 1])
            records = [(f"{plant}/{scan}", cache) for plant in plants for scan in ("a", "b")]
            train, val = tail_ranker.station_sets(records, held_specimens=held)
        self.assertEqual({s[0].split("/")[0] for s in train}, set(plants)-held)
        self.assertEqual({s[0] for s in val}, {f"{p}/{a}" for p in held for a in ("a", "b")})
        self.assertEqual(len(val), 6)

    def test_profile_summarizes_counts_even_on_error(self):
        messages = []

        def fail():
            for _ in range(3):
                with phase("center.read"):
                    pass
            raise ValueError("unreadable")

        with self.assertRaisesRegex(ValueError, "unreadable"):
            profile_run("junction", messages.append, fail)
        self.assertRegex(messages[0], r"PROFILE junction \[interrupted\].*center.read=\d+\.\d+s/3")
