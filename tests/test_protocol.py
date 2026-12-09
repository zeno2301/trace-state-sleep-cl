import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, Subset

from src.data import PermutedMNIST, select_tasks, split_train_validation
from src.models import MLP
from src.methods import Adaptive, BTS, DERpp, DERppJoint, FineTune
from src.buffers import RawBuffer
from src.runner import evaluate, run_experiment


class TinyData(Dataset):
    def __init__(self, labels, forbidden=False):
        self.targets = list(labels)
        self.forbidden = forbidden

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if self.forbidden:
            raise AssertionError("test set was accessed during validation")
        y = self.targets[index]
        return torch.tensor([float(index) / 10, float(y)]), y


class ProtocolTest(unittest.TestCase):
    def test_stratified_disjoint_and_reproducible(self):
        base = TinyData([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
        tasks = [Subset(base, list(range(20))), Subset(base, list(range(20, 40)))]
        train, val, manifest = split_train_validation(tasks, 0.2, 42)
        train2, val2, manifest2 = split_train_validation(tasks, 0.2, 42)
        self.assertEqual(manifest, manifest2)
        for task, tr, va, tr2, va2 in zip(tasks, train, val, train2, val2):
            self.assertFalse(set(tr.indices) & set(va.indices))
            self.assertEqual(set(tr.indices) | set(va.indices), set(range(len(task))))
            self.assertEqual(tr.indices, tr2.indices)
            self.assertEqual(va.indices, va2.indices)
            self.assertEqual(len(va), 4)
            self.assertEqual(sorted(task[i][1] for i in va.indices),
                             sorted([task[0][1]] * 2 + [task[-1][1]] * 2))
        with self.assertRaises(ValueError):
            split_train_validation([TinyData([0, 1, 1])], 0.2, 0)

    def test_imagefolder_split_groups_duplicates_across_tasks_and_classes(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            for label in (0, 1):
                folder = Path(tmp) / str(label)
                folder.mkdir()
                for i in range(8):
                    # Pixel value 50 occurs across both classes, while 1 is a
                    # within-class duplicate in class zero.
                    pixel = 50 if i == 0 else (1 if label == 0 and i == 2 else label * 40 + i)
                    Image.new("RGB", (4, 4), (pixel, 0, 0)).save(folder / f"{i}.png")
            base = ImageFolder(tmp)
            tasks = [Subset(base, [i for i, (_, y) in enumerate(base.samples) if y == label])
                     for label in (0, 1)]
            train, val, manifest = split_train_validation(tasks, 0.25, 17)
            def pixels(parts):
                result = set()
                for subset in parts:
                    for local in subset.indices:
                        path, _ = base.samples[subset.dataset.indices[local]]
                        with Image.open(path) as img:
                            result.add(img.convert("RGB").tobytes())
                return result
            self.assertTrue(pixels(train).isdisjoint(pixels(val)))
            self.assertTrue(all(x["split_method"] == "group-decoded-rgb-sha256" for x in manifest))
            _, _, again = split_train_validation(tasks, 0.25, 17)
            self.assertEqual(manifest, again)

    def test_select_task_sequence_without_overlap(self):
        train = [TinyData([i] * 3) for i in range(4)]
        test = [TinyData([i] * 2) for i in range(4)]
        first, _, _ = select_tasks(train, test, {"n_tasks": 4}, [0, 1])
        future, future_test, info = select_tasks(train, test, {"n_tasks": 4}, [3, 2])
        self.assertTrue(set(map(id, first)).isdisjoint(map(id, future)))
        self.assertEqual([x.targets[0] for x in future], [3, 2])
        self.assertEqual([x.targets[0] for x in future_test], [3, 2])
        self.assertEqual(info["original_task_indices"], [3, 2])
        for bad in ([], [0, 0], [-1], [4]):
            with self.assertRaises(ValueError):
                select_tasks(train, test, {}, bad)

    def test_permuted_tasks_share_base_indices(self):
        base = TinyData([0] * 10 + [1] * 10)
        tasks = [PermutedMNIST(base, [0, 1]), PermutedMNIST(base, [1, 0])]
        train, val, _ = split_train_validation(tasks, 0.2, 42)
        self.assertEqual(train[0].indices, train[1].indices)
        self.assertEqual(val[0].indices, val[1].indices)

    def test_validation_runner_never_iterates_test_and_repeats_weights(self):
        tr = TinyData([0, 1] * 8)
        te = TinyData([0, 1] * 4, forbidden=True)
        info = dict(kind="flat", in_dim=2, n_classes=2, n_tasks=1)
        states = []
        def build(_info, hidden):
            model = MLP(in_dim=2, hidden=hidden, n_classes=2)
            states.append(model)
            return model
        with tempfile.TemporaryDirectory() as tmp, \
             patch("src.runner.get_tasks", return_value=([tr], [te], info)), \
             patch("src.runner.build_model", side_effect=build):
            cfg = Namespace(seed=3, cpu=True, strict_determinism=True,
                            validation_fraction=0.25, split_seed=42, eval_split="validation",
                            dataset="synthetic", method="finetune", hidden=4,
                            batch_size=4, epochs=2, lr=0.01, out_dir=tmp, tag="")
            a = run_experiment(cfg)
            b = run_experiment(cfg)
        self.assertEqual(a["metrics"], b["metrics"])
        self.assertEqual(a["acc_matrix"], b["acc_matrix"])
        self.assertEqual(a["split_manifest"], b["split_manifest"])
        self.assertTrue(a["environment"]["deterministic_algorithms"])
        self.assertFalse(a["environment"]["deterministic_warn_only"])
        for name, tensor in states[0].state_dict().items():
            self.assertTrue(torch.equal(tensor, states[1].state_dict()[name]), name)

    def test_joint_uses_all_training_tasks_and_no_cl_metrics(self):
        tr = [TinyData([0] * 8), TinyData([1] * 8)]
        te = [TinyData([0] * 4), TinyData([1] * 4)]
        info = dict(kind="flat", in_dim=2, n_classes=2, n_tasks=2)
        with tempfile.TemporaryDirectory() as tmp, patch("src.runner.get_tasks", return_value=(tr, te, info)):
            cfg = Namespace(seed=1, cpu=True, dataset="synthetic", method="joint",
                            hidden=4, batch_size=4, epochs=2, lr=0.01, out_dir=tmp, tag="")
            result = run_experiment(cfg)
        self.assertEqual(len(result["phases"]), 1)
        self.assertEqual(len(result["acc_matrix"]), 1)
        self.assertEqual(len(result["acc_matrix"][0]), 2)
        self.assertEqual([e["n"] for e in result["phases"][0]["wake"]["epochs"]], [16, 16])
        self.assertIsNone(result["metrics"]["bwt"])
        self.assertIsNone(result["metrics"]["forgetting"])

    def test_preparation_flops_are_included(self):
        class WithPrepare(FineTune):
            def before_task(self, t, loader=None):
                with torch.no_grad():
                    self.model(torch.zeros(1, 2))
        info = dict(kind="flat", in_dim=2, n_classes=2, n_tasks=1)
        tr, te = TinyData([0, 1] * 4), TinyData([0, 1] * 2)
        with tempfile.TemporaryDirectory() as tmp, \
             patch("src.runner.get_tasks", return_value=([tr], [te], info)), \
             patch("src.runner.make_method", side_effect=lambda cfg, model, device: WithPrepare(cfg, model, device)):
            cfg = Namespace(seed=1, cpu=True, dataset="synthetic", method="finetune",
                            hidden=4, batch_size=4, epochs=1, lr=0.01, out_dir=tmp, tag="")
            result = run_experiment(cfg)
        phase = result["phases"][0]
        self.assertGreater(phase["prepare"]["flops"], 0)
        self.assertEqual(result["total_flops"], phase["prepare"]["flops"] + phase["wake"]["flops"])

    def test_budget_runner_records_capacity_and_preserves_caller_config(self):
        tr = TinyData([0, 1] * 8)
        te = TinyData([0, 1] * 4, forbidden=True)
        info = dict(kind="flat", in_dim=2, n_classes=2, n_tasks=1)
        with tempfile.TemporaryDirectory() as tmp, patch("src.runner.get_tasks", return_value=([tr], [te], info)):
            cfg = Namespace(seed=3, cpu=True, strict_determinism=True,
                            validation_fraction=0.25, split_seed=42, eval_split="validation",
                            dataset="synthetic", method="derpp", hidden=4, batch_size=4,
                            epochs=1, lr=0.01, out_dir=tmp, tag="", buffer_budget_bytes=100,
                            buffer_size=500, replay_batch=4, freeze_encoder=False,
                            der_alpha=0.5, der_beta=0.5)
            result = run_experiment(cfg)
        self.assertEqual(cfg.buffer_size, 500)
        self.assertEqual(result["cfg"]["requested_buffer_size"], 500)
        self.assertEqual(result["cfg"]["buffer_size"], 6)  # 2*2 + 8 + 2*2 bytes
        self.assertEqual(result["buffer_allocated_tensor_bytes"], 96)
        self.assertLessEqual(result["buffer_allocated_tensor_bytes"], 100)
        self.assertEqual(result["buffer_budget_plan"]["capacity"], 6)

    def test_adaptive_thresholds_and_gates(self):
        controller = Adaptive.__new__(Adaptive)
        controller.cfg = Namespace(adaptive_theta=0.7, adaptive_floor=0.1)
        controller.model = MLP(in_dim=2, hidden=4, n_classes=2)
        controller.buffer = Namespace(n=100)
        controller._use_slow = False
        controller._probe_loss = None
        controller._decisions = []
        controller.current_task = 1
        with patch.object(BTS, "sleep_distribution", return_value="targeted"):
            for sat, expected in [(0.1, None), (0.11, "targeted"),
                                  (0.7, "targeted"), (0.71, None)]:
                controller._trace_history = [{"old_sat10": sat, "old_loss_mean": 0, "n_old": 5}]
                self.assertEqual(controller.sleep_distribution(), expected)
            controller.buffer.n = 1
            self.assertIsNone(controller.sleep_distribution())

    def test_evaluation_uses_global_class_argmax(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.tensor([[0.0, 2.0, 3.0]]).expand(len(x), -1)
        # If logits were masked to the first task's classes, class 1 would win.
        loader = torch.utils.data.DataLoader(TinyData([1] * 4), batch_size=2)
        self.assertEqual(evaluate(Constant(), loader, "cpu"), 0.0)

    def test_derpp_stores_pre_update_logits_and_labels(self):
        torch.manual_seed(12)
        model = MLP(in_dim=2, hidden=4, n_classes=2)
        cfg = Namespace(freeze_encoder=False, lr=0.01, epochs=1, buffer_size=4,
                        replay_batch=4, seed=0, der_alpha=0.5, der_beta=0.5)
        method = DERpp(cfg, model, "cpu")
        loader = torch.utils.data.DataLoader(TinyData([0, 1, 0, 1]), batch_size=4, shuffle=False)
        x, y = next(iter(loader))
        with torch.no_grad():
            expected_logits = model(x).to(torch.float16)
        method.wake(loader)
        self.assertTrue(torch.equal(method.buffer.logits[:4], expected_logits))
        self.assertTrue(torch.equal(method.buffer.y[:4], y))

    def test_derpp_joint_matches_single_combined_update(self):
        torch.manual_seed(19)
        model = MLP(in_dim=2, hidden=4, n_classes=2)
        reference = MLP(in_dim=2, hidden=4, n_classes=2)
        reference.load_state_dict(model.state_dict())
        cfg = Namespace(freeze_encoder=False, lr=0.01, epochs=1, buffer_size=4,
                        replay_batch=2, seed=0, der_alpha=0.5, der_beta=0.7)
        method = DERppJoint(cfg, model, "cpu")
        method.buffer = RawBuffer(4, (2,))
        xlogit = torch.tensor([[0.5, 0.2]])
        ylogit = torch.tensor([1])
        zlogit = torch.tensor([[0.3, -0.2]], dtype=torch.float16)
        method.buffer.add(xlogit, ylogit, zlogit)
        xce, yce = torch.tensor([[0.8, 0.4]]), torch.tensor([0])
        data = TinyData([0, 1])
        loader = torch.utils.data.DataLoader(data, batch_size=2, shuffle=False)
        x, y = next(iter(loader))
        opt = torch.optim.SGD(reference.parameters(), lr=cfg.lr, momentum=0.9)
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(reference(x), y)
                + cfg.der_alpha * torch.nn.functional.mse_loss(reference(xlogit), zlogit.float())
                + cfg.der_beta * torch.nn.functional.cross_entropy(reference(xce), yce))
        loss.backward()
        opt.step()
        with patch.object(method.buffer, "sample_with_logits", return_value=(xlogit, ylogit, zlogit)) as mlogit, \
             patch.object(method.buffer, "sample", return_value=(xce, yce)) as mlabel:
            method.wake(loader)
            mlogit.assert_called_once_with(2)
            mlabel.assert_called_once_with(2)
        for key, value in reference.state_dict().items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_frozen_encoder_is_unchanged_by_derpp_wake(self):
        model = MLP(in_dim=2, hidden=4, n_classes=2)
        cfg = Namespace(freeze_encoder=True, lr=0.01, epochs=1, buffer_size=10,
                        replay_batch=4, seed=0, der_alpha=0.5, der_beta=0.5)
        method = DERpp(cfg, model, "cpu")
        method.before_task(1)
        before = {name: param.detach().clone() for name, param in model.named_parameters()
                  if name.startswith("fc1.")}
        loader = torch.utils.data.DataLoader(TinyData([0, 1] * 4), batch_size=4)
        method.wake(loader)
        self.assertEqual(method.buffer.n, 8)
        # Raw buffer: 10*2 float16 inputs, 10 int64 labels, 10*2 float16 logits.
        self.assertEqual(method.allocated_buffer_tensor_bytes(), 40 + 80 + 40)
        self.assertLess(method.buffer_bytes(), method.allocated_buffer_tensor_bytes())
        for name, param in model.named_parameters():
            if name in before:
                self.assertFalse(param.requires_grad)
                self.assertTrue(torch.equal(before[name], param))


if __name__ == "__main__":
    unittest.main()
