"""GGC pipeline smoke tests on synthetic class-IL data.

Covers: full wake/sleep loop, JSON-serializable audit log, online hygiene
(the controller never sees future-task training data), both GUE modes,
rollback guard, eviction, determinism, and the no-controller-val fallback.
"""
import copy
import json
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from src.buffers import LatentBuffer
from torch.utils.data import DataLoader, Dataset

from src.methods import GGC, make_method
from src.models import MLP


class SyntheticTask(Dataset):
    def __init__(self, class_ids, n=120, in_dim=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for c in class_ids:
            xs.append(torch.randn(n, in_dim, generator=g) * 0.8 + 1.5 * c)
            ys.append(torch.full((n,), c, dtype=torch.long))
        x, y = torch.cat(xs), torch.cat(ys)
        # planted redundancy: the first example of each class, x20 copies
        dup = x[::n]
        self.x = torch.cat([x, torch.repeat_interleave(dup, 20, dim=0)])
        self.y = torch.cat([y, torch.repeat_interleave(torch.tensor(list(class_ids)), 20)])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_cfg(**over):
    base = dict(
        method="ggc", dataset="synthetic", seed=0, hidden=16,
        buffer_size=300, epochs=2, batch_size=32, lr=0.1,
        sleep_steps=60, sleep_lr=0.02, sleep_batch=32, sleep_mode="sample",
        sleep_dark=0.0, wake_dark=0.0, dark_loss="mse",
        encoder_lr_scale=0.0, freeze_encoder=False,
        wake_replay=False, wake_replay_batch=0,
        controller_val_fraction=0.1, controller_val_cap=512,
        score_lambda=0.5, score_mu=0.0, score_tau=1.0, score_eps=0.1,
        score_scope="task", score_beta=0.3, score_task_tau=1.0,
        score_mode="both",
        ggc_use_utility=1, gue_mode="virtual",
        ggc_group_size=20, ggc_virtual_steps=8, ggc_lambda_old=1.0,
        ggc_gate_tau=0.5, ggc_bg_floor=0.1, ggc_rollback_tau=0.02,
        ggc_event_tau=0.05, ggc_event_sat=0.02,
        ggc_weight_novelty=0.5, ggc_weight_coverage=0.5,
        ggc_weight_uncertainty=0.5, ggc_redundancy=0.98,
        ggc_evict_max=16, ggc_evict_loss=1.0, ggc_min_per_class=2,
        ggc_no_fallback=False,
    )
    base.update(over)
    return SimpleNamespace(**base)


def run_pipeline(cfg, controller=True, device="cpu"):
    torch.manual_seed(cfg.seed)
    info = dict(kind="flat", in_dim=16, n_classes=6, n_tasks=3)
    model = MLP(16, 16, 6).to(device)
    method = make_method(cfg, model, device)
    tasks = [SyntheticTask([2 * t, 2 * t + 1], n=120, in_dim=16, seed=10 + t)
             for t in range(3)]
    val_tasks = [SyntheticTask([2 * t, 2 * t + 1], n=24, in_dim=16, seed=20 + t)
                 for t in range(3)]
    if controller and method.name == "ggc":
        method.set_controller_val(val_tasks, device, cap=512)
    loader = lambda ds: DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    for t in range(3):
        method.before_task(t, loader(tasks[t]))
        method.wake(loader(tasks[t]))
        method.sleep()
    # final accuracy on the val tasks (sanity: finite, learned something)
    accs = []
    model.eval()
    with torch.no_grad():
        for t, ds in enumerate(val_tasks):
            x, y = torch.stack([ds[i][0] for i in range(len(ds))]), \
                   torch.tensor([ds[i][1] for i in range(len(ds))])
            accs.append(float((model(x).argmax(1) == y).float().mean()))
    return method, model, accs


class GGCSmokeTest(unittest.TestCase):
    def test_full_pipeline_and_audit_log(self):
        method, _, accs = run_pipeline(make_cfg())
        ex = method.extras()
        json.dumps(ex)  # must be serializable
        self.assertTrue(all(0.0 <= a <= 1.0 for a in accs))
        log = ex["ggc_log"]
        self.assertEqual(len(log), 3)
        for rec in log:
            self.assertIn("event", rec)
            self.assertIn("operation", rec)
        # virtual GUE must have cost FLOPs
        self.assertGreater(ex["ggc_gue_flops"], 0)
        gated = [r for r in log if r["operation"].startswith("CONSOLIDATE")]
        self.assertTrue(gated)
        for rec in gated:
            self.assertIn("gates", rec)
            for g in rec["gates"]:
                self.assertIn("gate", g)
                self.assertNotIn("idx", g)  # stripped for JSON
        # buffer survived with some items
        self.assertGreater(method.buffer.n, 0)

    def test_determinism(self):
        m1, model1, a1 = run_pipeline(make_cfg(seed=3))
        m2, model2, a2 = run_pipeline(make_cfg(seed=3))
        self.assertEqual(m1.extras()["ggc_log"], m2.extras()["ggc_log"])
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            self.assertTrue(torch.equal(p1, p2))
        self.assertEqual(a1, a2)

    def test_online_hygiene(self):
        """After task t the controller may only use data of tasks <= t."""
        torch.manual_seed(0)
        cfg = make_cfg()
        model = MLP(16, 16, 6)
        method = make_method(cfg, model, "cpu")
        tasks = [SyntheticTask([2 * t, 2 * t + 1], n=120, in_dim=16, seed=10 + t)
                 for t in range(3)]
        vals = [SyntheticTask([2 * t, 2 * t + 1], n=24, in_dim=16, seed=20 + t)
                for t in range(3)]
        method.set_controller_val(vals, "cpu", cap=512)
        loader = lambda ds: DataLoader(ds, batch_size=32, shuffle=True)
        method.before_task(0, loader(tasks[0]))
        method.wake(loader(tasks[0]))
        method.current_task = 0
        x, y = method._cv_batch(None)
        classes = set(int(v) for v in y)
        self.assertTrue(classes <= {0, 1}, f"controller saw future classes {classes}")

    def test_cosine_mode(self):
        method, _, _ = run_pipeline(make_cfg(gue_mode="cosine"))
        log = method.extras()["ggc_log"]
        gated = [r for r in log if r["operation"].startswith("CONSOLIDATE")]
        self.assertTrue(gated)
        for rec in gated:
            for g in rec["gates"]:
                self.assertIn("cosine", g.get("mode", "cosine"))
                self.assertGreaterEqual(g["gate"], -1.0 - 1e-6)
                self.assertLessEqual(g["gate"], 1.0 + 1e-6)
        # P5.2 (audit): cosine mode DOES spend real compute (two gradient
        # passes per group) — it must now be accounted in GUE FLOPs
        # (previously under-counted as 0).
        self.assertGreater(method.extras()["ggc_gue_flops"], 0)

    def test_no_controller_val_fallback(self):
        method, _, _ = run_pipeline(make_cfg(), controller=False)
        log = method.extras()["ggc_log"]
        self.assertTrue(any("no controller val" in r.get("note", "") for r in log))
        self.assertGreater(method.buffer.n, 0)

    def test_eviction(self):
        # lenient thresholds: the planted duplicates must be evicted
        method, _, _ = run_pipeline(make_cfg(
            ggc_redundancy=0.5, ggc_evict_loss=100.0, ggc_evict_max=8))
        ex = method.extras()
        self.assertGreaterEqual(ex["ggc_evicted"], 1)
        self.assertGreater(method.buffer.n, 0)

    def test_rollback_disabled(self):
        method, _, _ = run_pipeline(make_cfg(ggc_rollback_tau=-1.0))
        log = method.extras()["ggc_log"]
        self.assertFalse(any("rollback" in r for r in log))
        self.assertEqual(method.extras()["ggc_rollbacks"], 0)

    def test_utility_off(self):
        """ggc_use_utility=0: no gating -> uniform maintenance fallback."""
        method, _, _ = run_pipeline(make_cfg(ggc_use_utility=0))
        log = method.extras()["ggc_log"]
        self.assertEqual(method.extras()["ggc_gue_flops"], 0)
        ops = {r["operation"] for r in log}
        self.assertTrue(any(op.startswith(("CONSOLIDATE", "PRESERVE")) for op in ops))


class GateProbsRegressionTest(unittest.TestCase):
    """v2.0.1 regression: gate standardization + fresh-task floor.

    Pilot finding being pinned: with raw gate scores (damage=100 vs others
    ~1), the temperature on raw differences saturates to argmax and the
    fresh task starves. After the correction the fresh task keeps >= 1/K of
    the budget and no group can absorb the whole replay.
    """

    def _method_with_buffer(self, tasks, n=100, **cfg_over):
        cfg = make_cfg(**cfg_over)
        model = MLP(8, 8, 3)
        method = make_method(cfg, model, "cpu")
        g = torch.Generator().manual_seed(0)
        buf = LatentBuffer(capacity=n * len(tasks), dim=8, seed=0)
        for t in tasks:
            for _ in range(n):
                buf.add(torch.randn(1, 8, generator=g), torch.tensor([t % 3]), task=t)
        method.buffer = buf
        method.current_task = max(tasks)
        return method

    def test_fresh_floor_and_no_argmax_saturation(self):
        method = self._method_with_buffer([0, 1, 2])
        n = method.buffer.n
        fresh = torch.arange(2 * n // 3, n)
        old = torch.arange(0, n // 3)
        mid = torch.arange(n // 3, 2 * n // 3)
        accepted = [
            dict(name="damage", idx=old, gate=100.0),   # huge raw utility
            dict(name="mid", idx=mid, gate=1.0),
            dict(name="fresh", idx=fresh, gate=0.5),
        ]
        probs = method._gate_probs(accepted)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        # fresh task (1 of 3 tasks) keeps at least its 1/K share
        self.assertGreaterEqual(float(probs[fresh].sum()), 1.0 / 3.0 - 1e-9)
        # and no single group absorbs the whole replay budget
        self.assertLess(float(probs[old].sum()), 0.9)

    def test_floor_disabled(self):
        method = self._method_with_buffer([0, 1, 2], ggc_fresh_floor=0)
        n = method.buffer.n
        accepted = [
            dict(name="damage", idx=torch.arange(0, n // 3), gate=100.0),
            dict(name="fresh", idx=torch.arange(2 * n // 3, n), gate=0.5),
        ]
        probs = method._gate_probs(accepted)
        # without the floor the dominant (standardized) group still gets
        # most of the budget; fresh share may fall below 1/K
        self.assertLess(float(probs[2 * n // 3:].sum()), 1.0 / 3.0)

    def test_deterministic(self):
        m1 = self._method_with_buffer([0, 1, 2])
        m2 = self._method_with_buffer([0, 1, 2])
        n = m1.buffer.n
        accepted = [
            dict(name="damage", idx=torch.arange(0, n // 3), gate=10.0),
            dict(name="mid", idx=torch.arange(n // 3, 2 * n // 3), gate=2.0),
            dict(name="fresh", idx=torch.arange(2 * n // 3, n), gate=1.0),
        ]
        self.assertTrue(torch.equal(m1._gate_probs(accepted),
                                    m2._gate_probs(accepted)))


if __name__ == "__main__":
    unittest.main()
