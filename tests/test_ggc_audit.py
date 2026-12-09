"""GGC v2.0.2 mechanism audit (P1: math correctness, P4: rollback/eviction).

Faithful mini-protocol: controller-val holds RAW inputs (full model forward),
the buffer holds latents = model.encode(x) (replayed via the upper head), and
a 'model that needs replay' is built by breaking the upper head while keeping
the (trained, separating) encoder. Tests pin the sign conventions, the penalty
composition, the no-positive-candidates fallback, exact rollback restoration
and eviction safety. Deterministic (fixed seeds, full-batch, local RNG).
"""
import copy
import unittest

import torch
import torch.nn.functional as F
from torch.optim import SGD
from types import SimpleNamespace

from src.buffers import LatentBuffer
from src.methods import GGC, make_method
from src.models import MLP

IN_DIM = 8
HIDDEN = 16
N_CLASSES = 3


class MemDS:
    """Minimal in-memory dataset yielding (x, y); used as controller-val."""

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_cfg(**over):
    base = dict(
        method="ggc", dataset="audit", seed=0, hidden=HIDDEN,
        buffer_size=512, epochs=1, batch_size=32, lr=0.05,
        sleep_steps=50, sleep_lr=0.05, sleep_batch=32, sleep_mode="sample",
        sleep_dark=0.0, wake_dark=0.0, dark_loss="mse",
        encoder_lr_scale=0.0, freeze_encoder=False,
        wake_replay=False, wake_replay_batch=0,
        score_lambda=0.5, score_mu=0.0, score_tau=1.0, score_eps=0.1,
        score_scope="task", score_beta=0.3, score_task_tau=1.0,
        score_mode="both",
        controller_val_fraction=0.1, controller_val_cap=512,
        ggc_use_utility=1, gue_mode="virtual",
        ggc_group_size=20, ggc_virtual_steps=24, ggc_lambda_old=1.0,
        ggc_gate_tau=0.5, ggc_bg_floor=0.1, ggc_rollback_tau=0.02,
        ggc_event_tau=0.05, ggc_event_sat=0.02,
        ggc_weight_novelty=0.5, ggc_weight_coverage=0.5,
        ggc_weight_uncertainty=0.5,
        ggc_redundancy=0.98, ggc_evict_max=16, ggc_evict_loss=1.0,
        ggc_min_per_class=2, ggc_no_fallback=False, ggc_fresh_floor=1,
    )
    base.update(over)
    return SimpleNamespace(**base)


def cluster_raw(n_per_class, n_classes, in_dim, center_scale=4.0,
                noise=0.3, seed=0):
    """Well-separated one-hot-direction Gaussians in raw `in_dim` space."""
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for c in range(n_classes):
        center = torch.zeros(in_dim)
        center[c] = center_scale
        xs.append(center + torch.randn(n_per_class, in_dim, generator=g) * noise)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


def train_full(model, x, y, steps=400, lr=0.05):
    """Fit the WHOLE model on raw inputs (encoder + head)."""
    model.train()
    opt = SGD(model.parameters(), lr=lr, momentum=0.9)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return float(F.cross_entropy(model(x), y))


def break_head(model):
    """Randomize the upper head (fc2, fc3) but keep the trained encoder.
    The model is now bad (high loss) yet its latents stay separating — a
    faithful 'needs replay' state for the utility tests."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.split(".")[0] in ("fc2", "fc3"):
                p.normal_(0.0, 0.5)
                if p.dim() > 0 and "bias" in name:
                    p.zero_()
    model.eval()


def build_ggc(cfg_over=None, n_per_class=40, seed=0, breakit=True,
              capacity=None):
    cfg = make_cfg(**(cfg_over or {}))
    model = MLP(IN_DIM, HIDDEN, N_CLASSES)
    x, y = cluster_raw(n_per_class, N_CLASSES, IN_DIM, seed=seed)
    train_full(model, x, y, steps=400, lr=0.05)
    with torch.no_grad():
        z = model.encode(x)  # buffer latents from the trained encoder
    method = make_method(cfg, model, "cpu")
    cap = capacity or n_per_class * N_CLASSES
    buf = LatentBuffer(capacity=cap, dim=HIDDEN, quantize="none", seed=0)
    for i in range(len(z)):
        buf.add(z[i:i + 1], y[i:i + 1], task=int(y[i]))
    method.buffer = buf
    method.current_task = N_CLASSES - 1
    xc, yc = cluster_raw(30, N_CLASSES, IN_DIM, seed=seed + 100)
    method.set_controller_val([MemDS(xc, yc)], "cpu", cap=512)
    if breakit:
        break_head(model)
    return method, x, y, xc, yc


def group_from_buffer(method, indices, name="grp"):
    idx = torch.tensor(sorted(int(i) for i in indices), dtype=torch.long)
    labels = method.buffer.y[idx]
    return dict(name=name, idx=idx, classes={int(v) for v in labels})


def balanced_group(method, per_class=8):
    """A group spanning ALL seen classes (so the penalty complement is empty):
    isolates u (pure benefit) for the sign-convention test."""
    idxs = []
    for c in range(N_CLASSES):
        cls = [i for i in range(method.buffer.n)
               if int(method.buffer.y[i]) == c][:per_class]
        idxs += cls
    return group_from_buffer(method, idxs, "balanced")


def build_interference(cfg_over=None, n_per_class=40):
    """Overlapping-class geometry: replaying ONE class measurably degrades the
    OTHERS (c > 0), the regime where the old-task penalty must bite. The
    GLOBAL torch RNG is seeded so two calls yield identical models (needed for
    the lambda_old=1 vs 0 comparison)."""
    torch.manual_seed(1234)
    g = torch.Generator().manual_seed(0)
    centers = [(3.0, 0.0), (2.2, 1.4), (3.0, 1.6)]
    xs, ys = [], []
    for c, (cx, cy) in enumerate(centers):
        ct = torch.zeros(IN_DIM)
        ct[0], ct[1] = cx, cy
        xs.append(ct + torch.randn(n_per_class, IN_DIM, generator=g) * 0.9)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    x, y = torch.cat(xs), torch.cat(ys)
    cfg = make_cfg(ggc_virtual_steps=40, sleep_lr=0.08,
                   **(cfg_over or {}))
    model = MLP(IN_DIM, HIDDEN, N_CLASSES)
    train_full(model, x, y, steps=400, lr=0.05)
    with torch.no_grad():
        z = model.encode(x)
    method = make_method(cfg, model, "cpu")
    buf = LatentBuffer(capacity=512, dim=HIDDEN, quantize="none", seed=0)
    for i in range(len(z)):
        buf.add(z[i:i + 1], y[i:i + 1], task=int(y[i]))
    method.buffer = buf
    method.current_task = N_CLASSES - 1
    xc, yc = cluster_raw(30, N_CLASSES, IN_DIM, seed=100)
    method.set_controller_val([MemDS(xc, yc)], "cpu", cap=512)
    return method, x, y


class PositiveUtilityTest(unittest.TestCase):
    def test_positive_utility_and_sign_convention(self):
        """Broken head + a balanced (all-classes) group: replay must improve
        the group's classes (u > 0), with an empty penalty complement (c == 0)
        so gate == u > 0 (accepted). The recorded u must equal before - after
        (the fixed sign convention)."""
        method, *_ = build_ggc()
        grp = balanced_group(method)
        self.assertEqual(grp["classes"], {0, 1, 2})
        res = method._virtual_gate([grp])[0]
        self.assertGreater(res["u"], 0.0,
                           "replay of needed classes must improve them")
        self.assertEqual(res["c"], 0.0,
                         "empty complement must give zero penalty")
        self.assertGreater(res["gate"], 0.0, "beneficial group must be accepted")
        # independent recompute of the sign convention on a fresh copy
        vm = copy.deepcopy(method.model)
        vm.train()
        before = method._cv_loss(vm, grp["classes"], kind="probe_before")
        vz = method.buffer.decode(grp["idx"])
        vy = method.buffer.y[grp["idx"]]
        steps = method.cfg.ggc_virtual_steps
        opt = SGD([p for p in vm.parameters() if p.requires_grad],
                  lr=method.cfg.sleep_lr, momentum=0.9)
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(vm.upper(vz), vy).backward()
            opt.step()
        vm.eval()
        after = method._cv_loss(vm, grp["classes"], kind="probe_after")
        manual_u = before - after
        self.assertAlmostEqual(res["u"], manual_u, delta=2e-3,
                               msg="recorded u must equal before - after")

    def test_u_positive_when_improving(self):
        method, *_ = build_ggc()
        idx2 = [i for i in range(method.buffer.n)
                if int(method.buffer.y[i]) == 2][:24]
        grp = group_from_buffer(method, idx2, "class2")
        res = method._virtual_gate([grp])[0]
        self.assertGreater(res["u"], 0.0)


class OldTaskPenaltyTest(unittest.TestCase):
    def _one_class_group(self, method, label=2):
        idx = [i for i in range(method.buffer.n)
               if int(method.buffer.y[i]) == label][:24]
        return group_from_buffer(method, idx, f"class{label}")

    def test_penalty_fires_on_other_classes(self):
        """Overlapping geometry: replaying ONE class degrades the OTHER seen
        classes -> c > 0, and the gate must equal u - lam*c (direction)."""
        method, x, y = build_interference(cfg_over=dict(ggc_lambda_old=1.0))
        grp = self._one_class_group(method, 2)
        res = method._virtual_gate([grp])[0]
        self.assertGreater(res["c"], 0.0,
                           "replaying one class must raise other-class loss")
        self.assertAlmostEqual(res["gate"], res["u"] - 1.0 * res["c"],
                               delta=1e-4,
                               msg="gate must be u - lambda_old*c")

    def test_penalty_reduces_gate_vs_zero_lambda(self):
        m_lam, _, _ = build_interference(cfg_over=dict(ggc_lambda_old=1.0))
        m_nolam, _, _ = build_interference(cfg_over=dict(ggc_lambda_old=0.0))
        g_lam = m_lam._virtual_gate([self._one_class_group(m_lam, 2)])[0]
        g_nolam = m_nolam._virtual_gate([self._one_class_group(m_nolam, 2)])[0]
        self.assertGreater(g_lam["c"], 0.0)
        self.assertLess(g_lam["gate"], g_nolam["gate"],
                        "lambda_old>0 must reduce the gate vs 0")


class HarmfulGroupRejectedTest(unittest.TestCase):
    def test_corrupted_memory_is_rejected(self):
        """A group whose stored labels are corrupted (class-0 latents labeled
        1) drives replay in a harmful direction: gate must reject (gate < 0)
        and report harm (c > 0)."""
        method, x, y, _, _ = build_ggc(breakit=False, capacity=512)
        n0 = method.buffer.n
        c0_idx = [i for i in range(n0)
                  if int(method.buffer.y[i]) == 0][:24]
        for i in c0_idx:
            zc0 = method.buffer.decode(torch.tensor([i]))
            method.buffer.add(zc0, torch.tensor([1]), task=1)  # wrong label
        # buffer was not full -> corrupted entries appended at [n0, n0+24)
        corrupted = list(range(n0, method.buffer.n))
        self.assertEqual(len(corrupted), 24)
        grp = group_from_buffer(method, corrupted, "corrupted")
        self.assertEqual(grp["classes"], {1})
        res = method._virtual_gate([grp])[0]
        self.assertGreater(res["c"], 0.0,
                           "corrupted replay must harm the true classes")
        self.assertLess(res["gate"], 0.0, "the gate must reject a harmful group")


class NoPositiveCandidatesTest(unittest.TestCase):
    def test_uniform_fallback_when_all_gates_negative(self):
        method, *_ = build_ggc()
        gates = [dict(name="a", gate=-0.5), dict(name="b", gate=-1.0),
                 dict(name="c", gate=0.0)]
        accepted, probs, op, done = method._select_from_gates(gates)
        self.assertIsNone(accepted)
        self.assertIsNone(probs)  # None => UNIFORM replay, not one group
        self.assertFalse(done)
        self.assertEqual(op, "CONSOLIDATE(uniform fallback)")

    def test_preserve_when_all_gates_negative_and_no_fallback(self):
        method, *_ = build_ggc(cfg_over=dict(ggc_no_fallback=True))
        gates = [dict(name="a", gate=-0.5), dict(name="b", gate=0.0)]
        accepted, probs, op, done = method._select_from_gates(gates)
        self.assertIsNone(probs)
        self.assertTrue(done)
        self.assertEqual(op, "PRESERVE(gate rejected all)")

    def test_budget_not_concentrated_on_single_group(self):
        """One accepted group: its members share its weight plus the
        background floor; no single item may dominate the replay budget."""
        method, *_ = build_ggc()
        accepted = [dict(name="only", idx=torch.arange(0, 24), gate=1.0)]
        probs = method._gate_probs(accepted)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        self.assertLess(float(probs.max()),
                        1.0 - 0.5 * method.cfg.ggc_bg_floor)


class RollbackExactRestoreTest(unittest.TestCase):
    def test_state_exactly_restored_after_rejected_update(self):
        """Force a rollback (destructive sleep) and assert the FULL model
        state (every state_dict entry) is bit-identical to the pre-sleep
        checkpoint and the model is functionally unchanged (P4.1/P4.2)."""
        method, *_ = build_ggc(cfg_over=dict(ggc_rollback_tau=0.02,
                                             sleep_steps=5), breakit=False)
        pre = {k: v.clone() for k, v in method.model.state_dict().items()}
        # functional reference: controller-val loss before sleep
        method.current_task = N_CLASSES - 1
        pre_loss = method._cv_loss(method.model, {0, 1, 2}, kind="ref_before")

        def wreck(self, probs, steps):
            with torch.no_grad():
                for p in self.model.parameters():
                    if p.requires_grad:
                        p.add_(torch.randn_like(p) * 5.0)
        original = GGC._run_sleep_steps
        GGC._run_sleep_steps = wreck
        try:
            method.sleep()
        finally:
            GGC._run_sleep_steps = original
        ex = method.extras()
        self.assertGreaterEqual(ex["ggc_rollbacks"], 1,
                                "a destructive update must trigger rollback")
        post = method.model.state_dict()
        self.assertEqual(set(pre), set(post), "state_dict keys must match")
        for k, v in pre.items():
            self.assertTrue(torch.equal(v, post[k]),
                            f"state {k} not exactly restored after rollback")
        # functional check: the restored model must reproduce the pre-sleep
        # controller-val loss exactly (full rollback of model + training state)
        post_loss = method._cv_loss(method.model, {0, 1, 2}, kind="ref_after")
        self.assertAlmostEqual(pre_loss, post_loss, delta=0.0)
        # the train/eval flag is transient (each phase re-sets it); after
        # sleep the deterministic mode is eval. The rollback must not leave it
        # in a train state that a normal sleep would not produce.
        self.assertFalse(method.model.training)


class EvictionBoundaryProtectionTest(unittest.TestCase):
    def _build_mixed_buffer(self):
        cfg = make_cfg(ggc_redundancy=0.9, ggc_evict_max=64, ggc_evict_loss=100.0,
                       ggc_min_per_class=2)
        model = MLP(IN_DIM, HIDDEN, N_CLASSES)
        method = make_method(cfg, model, "cpu")
        buf = LatentBuffer(capacity=128, dim=HIDDEN, quantize="none", seed=0)
        g = torch.Generator().manual_seed(3)
        base0 = torch.randn(1, HIDDEN, generator=g)
        for _ in range(10):  # 10 exact duplicates (redundancy ~ 1)
            buf.add(base0, torch.tensor([0]), task=0)
        for _ in range(10):  # 10 distinct latents (low redundancy)
            buf.add(torch.randn(1, HIDDEN, generator=g), torch.tensor([1]), task=1)
        method.buffer = buf
        method.current_task = 1
        zc, yc = cluster_raw(20, 2, IN_DIM, seed=50)
        method.set_controller_val([MemDS(zc, yc)], "cpu", cap=512)
        z_all = buf.decode(torch.arange(buf.n))
        # healthy head on these latents -> low loss -> low damage
        train_upper = SGD([p for p in model.parameters() if p.requires_grad],
                          lr=0.05, momentum=0.9)
        model.train()
        yy = buf.y[:buf.n]
        for _ in range(200):
            train_upper.zero_grad()
            F.cross_entropy(model.upper(z_all), yy).backward()
            train_upper.step()
        model.eval()
        return method

    def _label_counts(self, method):
        from collections import Counter
        return dict(Counter(int(v) for v in method.buffer.y[:method.buffer.n]))

    def test_redundant_healthy_evicted_to_floor(self):
        """Redundant+healthy duplicates are evicted down to min_per_class=2;
        the non-redundant class is untouched (P4.3)."""
        method = self._build_mixed_buffer()
        n_before = method.buffer.n
        before = self._label_counts(method)
        method._after_sleep()
        after = self._label_counts(method)
        self.assertEqual(after.get(0, 0), 2,
                         "redundant class must be evicted to the per-class floor")
        self.assertEqual(after.get(1, 0), before[1],
                         "non-redundant traces must not be evicted")
        self.assertEqual(method.extras()["ggc_evicted"],
                         n_before - sum(after.values()))

    def test_class_never_below_min_per_class(self):
        """Even with a very lenient threshold, eviction must never drop a
        class below min_per_class (the v2.0.2 P4 fix)."""
        method = self._build_mixed_buffer()
        method._after_sleep()
        after = self._label_counts(method)
        for label, cnt in after.items():
            self.assertGreaterEqual(cnt, 2,
                                    f"class {label} evicted below the floor")


class CompressionToggleTest(unittest.TestCase):
    """P4: GGC WITH and WITHOUT compression (eviction)."""

    @staticmethod
    def _build(evict_max):
        cfg = make_cfg(ggc_redundancy=0.9, ggc_evict_max=evict_max,
                       ggc_evict_loss=100.0, ggc_min_per_class=2)
        model = MLP(IN_DIM, HIDDEN, N_CLASSES)
        method = make_method(cfg, model, "cpu")
        buf = LatentBuffer(capacity=128, dim=HIDDEN, quantize="none", seed=0)
        g = torch.Generator().manual_seed(3)
        base0 = torch.randn(1, HIDDEN, generator=g)
        for _ in range(10):  # 10 exact duplicates (redundancy ~ 1)
            buf.add(base0, torch.tensor([0]), task=0)
        for _ in range(10):  # 10 distinct latents (low redundancy)
            buf.add(torch.randn(1, HIDDEN, generator=g), torch.tensor([1]), task=1)
        method.buffer = buf
        method.current_task = 1
        zc, yc = cluster_raw(20, 2, IN_DIM, seed=50)
        method.set_controller_val([MemDS(zc, yc)], "cpu", cap=512)
        return method

    def test_compression_on_evicts_redundant(self):
        m = self._build(evict_max=64)
        n0 = m.buffer.n
        m._after_sleep()
        self.assertGreater(m.extras()["ggc_evicted"], 0,
                           "compression ON must evict redundant healthy traces")
        self.assertEqual(m.buffer.n, n0 - m.extras()["ggc_evicted"])

    def test_compression_off_keeps_every_trace(self):
        m = self._build(evict_max=0)
        n0 = m.buffer.n
        m._after_sleep()
        self.assertEqual(m.extras()["ggc_evicted"], 0)
        self.assertEqual(m.buffer.n, n0,
                         "compression OFF (evict_max=0) must keep every trace")


class RollbackToggleTest(unittest.TestCase):
    """P4: GGC WITH and WITHOUT the old-task rollback guard (A/B).

    Overlapping-cluster geometry: replaying class 2 measurably degrades the
    other classes. Sleep is forced (via instance-level monkeypatch) to replay
    exactly that harmful group with a positive gate; deterministic full-batch
    sleep. CV examples carry per-class task ids so the guard's old-task
    filter isolates classes 0/1 (class-2 progress cannot mask the harm)."""

    def _sleep_with_harmful_group(self, tau):
        method, x, y = build_interference(cfg_over=dict(
            ggc_rollback_tau=tau, sleep_steps=300, sleep_mode="full"))
        xc, yc = cluster_raw(30, N_CLASSES, IN_DIM, seed=100)
        method.set_controller_val(
            [MemDS(xc[yc == c], yc[yc == c]) for c in range(N_CLASSES)],
            "cpu", cap=512)
        method.current_task = N_CLASSES - 1
        idx2 = [i for i in range(method.buffer.n)
                if int(method.buffer.y[i]) == 2][:40]
        grp = group_from_buffer(method, idx2, "harmful")
        method._candidate_groups = lambda diag: [grp]
        method._virtual_gate = lambda groups: [dict(
            name="harmful", idx=grp["idx"], classes=grp["classes"],
            gate=1.0, u=1.0, c=0.5)]
        pre = method._cv_accuracy(method.model, {0, 1}, kind="ab_pre")
        method.sleep()
        post = method._cv_accuracy(method.model, {0, 1}, kind="ab_post")
        return method, pre, post

    def test_rollback_on_restores_old_accuracy(self):
        method, pre, post = self._sleep_with_harmful_group(tau=0.02)
        self.assertGreaterEqual(method.extras()["ggc_rollbacks"], 1,
                                "guard must roll back a damaging update")
        self.assertAlmostEqual(post, pre, delta=0.0,
                               msg="restored model must reproduce pre-sleep "
                                   "old-task accuracy exactly")

    def test_rollback_off_keeps_damage(self):
        method, pre, post = self._sleep_with_harmful_group(tau=-1.0)
        self.assertEqual(method.extras()["ggc_rollbacks"], 0)
        self.assertLess(post, pre,
                        "without the guard the old-task damage must persist")


if __name__ == "__main__":
    unittest.main()
