from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rice_root_atlas_assistant import junction_training as junction, stake_segformer as stake
from rice_root_atlas_assistant.training_events import TrainingDetail


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class ValidationLossTests(unittest.TestCase):
    def test_junction_validation_loss_excludes_padding(self):
        import torch

        scores = torch.tensor([.5, 1.])
        targets = torch.tensor([0., 1.])
        error, weight = junction.heatmap_error(scores, targets, torch.tensor([True, False]))
        self.assertAlmostEqual(error.item(), .25)
        self.assertEqual(weight.item(), 1.)

    def test_junction_logs_validation_loss_each_epoch(self):
        import torch

        volume = np.zeros((2, 2, 2), np.float32)
        grid = (volume, np.zeros(3), 100., np.zeros((1, 3), int))
        training_grid = (*grid[:3], np.zeros((251, 3), int))
        report = Mock()
        modes = []

        def heatmap(weights, head, inputs):
            modes.append(torch.is_grad_enabled())
            return head["out.bias"].expand(len(inputs), 1, 1, 1)

        with patch.object(junction.j, "HEAD_SHAPES", {"out.bias": (1,)}), \
                patch.object(junction.j, "PATCH", 2), \
                patch.object(junction.j, "gaussian", return_value=np.ones((1,)*3, np.float32)), \
                patch.object(junction.j, "augment_patch",
                             side_effect=lambda image, origin, point, rng: (image, point, np.ones((1,)*3, bool))), \
                patch.object(junction.j, "heatmap", side_effect=heatmap), \
                patch.object(junction.j.net, "_backend", return_value=("cpu",)), \
                patch.object(junction.j.net, "_TAIL", ()), \
                patch.object(junction, "scalars") as scalars:
            junction.fine_tune({}, [training_grid], 2, 42, np.random.default_rng(42), report,
                               lambda: None, validation=[grid])
        self.assertEqual(modes, ([True]*251 + [False])*2)
        self.assertEqual([call.args[0] for call in scalars.call_args_list], [1, 2])
        self.assertGreater(scalars.call_args_list[0].kwargs["validation_loss"],
                           scalars.call_args_list[1].kwargs["validation_loss"])
        messages = [call.args[0] for call in report.call_args_list]
        self.assertEqual([isinstance(m, TrainingDetail) for m in messages],
                         [True, True, False]*2)
        self.assertEqual(sum("validation loss:" in m for m in messages), 2)

    def test_stake_validation_uses_weighted_bce_on_valid_pixels_without_gradients(self):
        import torch

        model = torch.nn.Identity()
        example = Mock(plant=("population", "plant"))
        target = np.array([[True, False, True]])
        valid = np.array([[True, True, False]])
        scores = torch.tensor([[[2., -2., -12.]]])

        def predict(*args):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(model.training)
            return scores

        with patch.object(stake, "ready_example", return_value=(np.zeros_like(target), target, valid)) as prepare, \
                patch.object(stake, "logits", side_effect=predict):
            loss, dice = stake.evaluate(torch, model, [example], None, "cpu", lambda: None)
            prepare.assert_called_once_with(example, None)
        self.assertAlmostEqual(loss, 2.5*np.log1p(np.exp(-2)), places=6)
        self.assertEqual(dice, {example.plant: 1.})
