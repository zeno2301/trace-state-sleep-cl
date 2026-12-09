import unittest
from argparse import Namespace

import torch

from src.budget import plan_buffer
from src.buffers import LatentBuffer, RawBuffer
from src.methods import ExperienceReplay
from src.models import MLP, SimpleCNN


def allocated(obj):
    return sum(x.untyped_storage().nbytes() for x in vars(obj).values() if isinstance(x, torch.Tensor))


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.model = MLP(in_dim=2, hidden=4, n_classes=3)
        self.info = dict(kind="flat", in_dim=2, n_classes=3)

    def test_actual_raw_buffers_match_reserved(self):
        for method in ("er", "derpp"):
            cfg = Namespace(method=method, buffer_budget_bytes=100, sleep_dark=0, wake_dark=0)
            plan = plan_buffer(cfg, self.model, self.info, "cpu")
            b = RawBuffer(plan["capacity"], (2,))
            b.add(torch.zeros(1, 2), torch.zeros(1, dtype=torch.long),
                  torch.zeros(1, 3) if method == "derpp" else None)
            self.assertEqual(allocated(b), plan["reserved_tensor_bytes"])
            self.assertLessEqual(allocated(b), cfg.buffer_budget_bytes)
            self.assertGreater(plan["reserved_tensor_bytes"] + plan["bytes_per_item"], cfg.buffer_budget_bytes)

    def test_latent_with_and_without_logits(self):
        for dark in (0.0, 0.5):
            cfg = Namespace(method="adaptive", buffer_budget_bytes=200, sleep_dark=dark, wake_dark=0)
            plan = plan_buffer(cfg, self.model, self.info, "cpu")
            b = LatentBuffer(plan["capacity"], 4)
            b.add(torch.zeros(1, 4), torch.zeros(1, dtype=torch.long), task=0,
                  logits=torch.zeros(1, 3) if dark else None)
            self.assertEqual(allocated(b), plan["reserved_tensor_bytes"])
            self.assertLessEqual(allocated(b), 200)

    def test_cnn_latent_size_and_invalid_budget(self):
        info = dict(kind="image", in_dim=3072, n_classes=100)
        cfg = Namespace(method="uniform_sleep", buffer_budget_bytes=25000, sleep_dark=0, wake_dark=0)
        model = SimpleCNN(hidden=8, n_classes=100)
        plan = plan_buffer(cfg, model, info, "cpu")
        self.assertEqual(plan["fixed_tensor_bytes"], 4096 * 4)
        self.assertEqual(plan["bytes_per_item"], 4096 + 20)
        self.assertEqual(plan["capacity"], 2)
        cfg.buffer_budget_bytes = 1
        with self.assertRaises(ValueError):
            plan_buffer(cfg, model, info, "cpu")

    def test_er_freeze_flag(self):
        cfg = Namespace(freeze_encoder=True)
        method = ExperienceReplay(cfg, self.model, "cpu")
        method.before_task(0)
        self.assertTrue(self.model.fc1.weight.requires_grad)
        method.before_task(1)
        self.assertFalse(self.model.fc1.weight.requires_grad)
        self.assertTrue(self.model.fc2.weight.requires_grad)


if __name__ == "__main__":
    unittest.main()
