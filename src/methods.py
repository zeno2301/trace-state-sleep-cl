"""Continual learning methods.

All methods share the interface:
    before_task(t)   — prepare for task t (e.g. freeze below replay layer)
    wake(loader)     — ordinary training on the new task ("bodrstvovanie")
    sleep()          — offline consolidation phase (optional)
    buffer_bytes()   — extra memory in bytes
    extras()         — extra JSON-logged stats
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch.optim import SGD

from .buffers import LatentBuffer, RawBuffer
from .models import freeze_below_replay


def _dark_loss(cur: torch.Tensor, stored: torch.Tensor, mode: str) -> torch.Tensor:
    """Dark-target loss: 'mse' = raw-logit MSE (DER++ as published; scale ~
    logit^2 -> can swamp CE on 100-way problems); 'kl' = scale-normalized
    KL(stored || current) between predictive distributions."""
    if mode == "kl":
        return F.kl_div(F.log_softmax(cur, dim=1),
                        F.softmax(stored, dim=1), reduction="batchmean")
    return F.mse_loss(cur, stored)


class BaseMethod:
    name = "base"
    has_sleep = False

    def __init__(self, cfg, model, device):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.wake_epochs = []

    def _begin_epoch(self):
        self._epoch_loss = 0.0
        self._epoch_correct = 0
        self._epoch_count = 0

    def _record_fresh(self, logits, labels, loss):
        n = labels.numel()
        self._epoch_loss += float(loss.detach()) * n
        self._epoch_correct += int((logits.detach().argmax(1) == labels).sum())
        self._epoch_count += n

    def _end_epoch(self):
        if self._epoch_count:
            self.wake_epochs.append(dict(n=self._epoch_count,
                                         fresh_ce=self._epoch_loss / self._epoch_count,
                                         fresh_accuracy=self._epoch_correct / self._epoch_count))

    def before_task(self, t: int, loader=None) -> None:
        pass

    def _trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def wake(self, loader) -> None:
        raise NotImplementedError

    def sleep(self) -> None:
        raise NotImplementedError

    def buffer_bytes(self) -> int:
        return 0

    def allocated_buffer_tensor_bytes(self) -> int:
        """Allocated tensor storage, including unused capacity and logits.

        Excludes Python/object overhead, RNG state, allocator overhead, model and
        optimizer. Count each underlying storage only once.
        """
        buffer = getattr(self, "buffer", None)
        if buffer is None:
            return 0
        storages = {}
        for value in vars(buffer).values():
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                storages[(str(value.device), storage.data_ptr())] = storage.nbytes()
        return sum(storages.values())

    def extras(self) -> dict:
        return {}


class FineTune(BaseMethod):
    """Naive sequential fine-tuning (lower bound / catastrophic forgetting baseline)."""

    name = "finetune"

    def wake(self, loader) -> None:
        cfg = self.cfg
        opt = SGD(self._trainable(), lr=cfg.lr, momentum=0.9)
        self.model.train()
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                opt.zero_grad()
                out = self.model(x)
                loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, loss)
                loss.backward()
                opt.step()
            self._end_epoch()


class ExperienceReplay(BaseMethod):
    """Classic ER: interleave new-task batches with reservoir-sampled old raw inputs."""

    name = "er"

    def __init__(self, cfg, model, device):
        super().__init__(cfg, model, device)
        self.buffer: RawBuffer | None = None

    def before_task(self, t: int, loader=None) -> None:
        if t > 0 and bool(getattr(self.cfg, "freeze_encoder", False)):
            freeze_below_replay(self.model)

    def _ensure_buffer(self, x: torch.Tensor) -> None:
        if self.buffer is None:
            self.buffer = RawBuffer(
                self.cfg.buffer_size, tuple(x.shape[1:]), seed=self.cfg.seed
            )

    def wake(self, loader) -> None:
        cfg = self.cfg
        opt = SGD(self._trainable(), lr=cfg.lr, momentum=0.9)
        self.model.train()
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                self._ensure_buffer(x)

                # fresh step
                opt.zero_grad()
                out = self.model(x)
                loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, loss)
                loss.backward()
                opt.step()
                self.buffer.add(x, y)

                # interleaved rehearsal step (equal-size budget vs. fresh step)
                if self.buffer.n > 1:
                    rx, ry = self.buffer.sample(cfg.replay_batch)
                    rx, ry = rx.to(self.device).float(), ry.to(self.device)
                    opt.zero_grad()
                    F.cross_entropy(self.model(rx), ry).backward()
                    opt.step()
            self._end_epoch()

    def buffer_bytes(self) -> int:
        return self.buffer.nbytes() if self.buffer is not None else 0


class EWC(BaseMethod):
    """Online EWC (Kirkpatrick 2017 / Schwarz 2018): wake = CE + lambda/2 *
    sum_i F_i (theta_i - theta*_i)^2 over ALL trainable params (standard
    literature baseline; no encoder freeze — same as ER/finetune here).
    Fisher = empirical (mean squared CE-grad) computed after each task on
    that task's data; single running anchor (online EWC, gamma = 1)."""

    name = "ewc"
    has_sleep = False

    def __init__(self, cfg, model, device):
        super().__init__(cfg, model, device)
        self._fisher: dict[str, torch.Tensor] = {}
        self._ewc_on = False
        self._lambda = float(getattr(cfg, "ewc_lambda", 1000.0))

    def wake(self, loader) -> None:
        cfg = self.cfg
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        anchor = {n: p.detach().clone() for n, p in named} if self._ewc_on else {}
        opt = SGD([p for _, p in named], lr=cfg.lr, momentum=0.9)
        self.model.train()
        lam = self._lambda
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                opt.zero_grad()
                out = self.model(x)
                loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, loss)
                if self._ewc_on:
                    for n, p in named:
                        if n in self._fisher:
                            loss = loss + 0.5 * lam * (self._fisher[n] * (p - anchor[n]) ** 2).sum()
                loss.backward()
                opt.step()
            self._end_epoch()
        # empirical Fisher for the NEXT task (one pass, capped at 100 batches).
        # Restore the global RNG afterwards: the extra shuffled-epoch iteration
        # would otherwise shift every later task's data order (protocol noise).
        _rng_state = torch.random.get_rng_state()
        new_f = {n: torch.zeros_like(p) for n, p in named}
        nb = 0
        self.model.train()
        for batch in loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            opt.zero_grad()
            F.cross_entropy(self.model(x), y).backward()
            for n, p in named:
                if p.grad is not None:
                    new_f[n] += p.grad.detach() ** 2
            nb += 1
            if nb >= 100:
                break
        torch.random.set_rng_state(_rng_state)
        for n in new_f:
            new_f[n] /= max(nb, 1)
            self._fisher[n] = (self._fisher[n] + new_f[n]) if n in self._fisher else new_f[n]
        # Empirical-Fisher collapse guard: when the model is confident the raw
        # Fisher mean is ~1e-6 and any practical lambda is a no-op (measured:
        # lambda=1e5 still ~= finetune). Renormalize so mean(F)=1 globally;
        # lambda then controls the actual regularization scale.
        tot = sum(v.sum() for v in self._fisher.values())
        cnt = sum(v.numel() for v in self._fisher.values())
        if float(tot) > 0:
            scale = float(cnt) / float(tot)
            for n in self._fisher:
                self._fisher[n] = self._fisher[n] * scale
        self._ewc_on = True

    def extras(self) -> dict:
        return dict(ewc_lambda=self._lambda, fisher_tasks=len(self._fisher) > 0)


class DERpp(BaseMethod):
    """Legacy DER++-inspired variant: separate fresh and replay optimizer steps.

    A single replay batch supplies both MSE and CE terms. This differs from the
    combined objective and independent replay draws in Buzzega et al. (2020).
    See DERppJoint for an objective-aligned alternative.
    """

    name = "derpp"
    has_sleep = False

    def __init__(self, cfg, model, device):
        super().__init__(cfg, model, device)
        self.buffer: RawBuffer | None = None
        self._alpha = float(getattr(cfg, "der_alpha", 0.5))
        self._beta = float(getattr(cfg, "der_beta", 0.5))

    def before_task(self, t: int, loader=None) -> None:
        # mechanism-attribution test (--freeze-encoder, default off): does
        # DER++'s advantage over latent methods come from keeping the encoder
        # plastic (raw images allow it; latent protocols must freeze it)?
        if t > 0 and bool(getattr(self.cfg, "freeze_encoder", False)):
            freeze_below_replay(self.model)

    def _ensure_buffer(self, x: torch.Tensor) -> None:
        if self.buffer is None:
            self.buffer = RawBuffer(
                self.cfg.buffer_size, tuple(x.shape[1:]), seed=self.cfg.seed
            )

    def wake(self, loader) -> None:
        cfg = self.cfg
        opt = SGD(self._trainable(), lr=cfg.lr, momentum=0.9)
        self.model.train()
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                self._ensure_buffer(x)
                # fresh step (CE) — store this forward's logits as dark targets
                opt.zero_grad()
                out = self.model(x)
                fresh_loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, fresh_loss)
                fresh_loss.backward()
                opt.step()
                self.buffer.add(x, y, out.detach())
                # interleaved replay step: alpha*MSE + beta*CE
                if self.buffer.n > 1:
                    samp = self.buffer.sample_with_logits(cfg.replay_batch)
                    if samp is not None:
                        rx, ry, rz = samp
                        rx = rx.to(self.device).float()
                        ry = ry.to(self.device)
                        rz = rz.to(self.device).float()
                        opt.zero_grad()
                        out_r = self.model(rx)
                        loss = self._alpha * F.mse_loss(out_r, rz) + self._beta * F.cross_entropy(out_r, ry)
                        loss.backward()
                        opt.step()
            self._end_epoch()

    def buffer_bytes(self) -> int:
        b = self.buffer.nbytes() if self.buffer is not None else 0
        if self.buffer is not None and self.buffer.logits is not None:
            b += self.buffer.logits[: self.buffer.n].nelement() * self.buffer.logits.element_size()
        return b

    def extras(self) -> dict:
        return dict(der_alpha=self._alpha, der_beta=self._beta)


class DERppJoint(DERpp):
    """DER++ objective with one combined step and two independent replay draws.

    Reservoir logits are saved before the update and samples inserted after it.
    Storage precision, optimizer and evaluation protocol remain this project's
    choices, so this is not an exact reproduction of published experiments.
    """

    name = "derpp_joint"

    def wake(self, loader) -> None:
        cfg = self.cfg
        opt = SGD(self._trainable(), lr=cfg.lr, momentum=0.9)
        self.model.train()
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for x, y, *_ in loader:
                x, y = x.to(self.device), y.to(self.device)
                self._ensure_buffer(x)
                opt.zero_grad()
                out = self.model(x)
                fresh_loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, fresh_loss)
                loss = fresh_loss
                if self.buffer.n:
                    rx, _, rz = self.buffer.sample_with_logits(cfg.replay_batch)
                    cx, cy = self.buffer.sample(cfg.replay_batch)
                    pred_logits = self.model(rx.to(self.device).float())
                    pred_labels = self.model(cx.to(self.device).float())
                    loss = (loss + self._alpha * F.mse_loss(pred_logits, rz.to(self.device).float())
                            + self._beta * F.cross_entropy(pred_labels, cy.to(self.device)))
                loss.backward()
                opt.step()
                self.buffer.add(x, y, out.detach())
            self._end_epoch()


class SleepBase(BaseMethod):
    """Wake = fine-tuning with frozen encoder below the replay layer (from task 1+).
    Sleep = offline consolidation driven by a latent buffer ('hippocampal index').

    Variants differ ONLY in the sleep-phase sampling distribution over memories:
      - UniformSleep: uniform (control condition of H1)
      - BTS:  score = z(loss) + lambda*z(entropy) + mu*z(drift), p = softmax(score/tau)
    The sleep budget is cfg.sleep_steps gradient steps — identical for both.
    """

    has_sleep = True

    def __init__(self, cfg, model, device):
        super().__init__(cfg, model, device)
        self.buffer: LatentBuffer | None = None
        self.anchor_model = None  # frozen snapshot: state after previous sleep
        self._last_scores = None
        self._trace_history: list[dict] = []
        self.current_task = 0

    def before_task(self, t: int, loader=None) -> None:
        # Latent-Replay stability rule: from task 1 on, freeze everything below
        # the replay layer so stored latents stay valid. With
        # encoder_lr_scale > 0 the encoder is SLOWED instead of frozen
        # (Graffieti-style): more plasticity at the cost of mild latent aging.
        self.current_task = t
        if t > 0:
            scale = float(getattr(self.cfg, "encoder_lr_scale", 0.0))
            if scale <= 0.0:
                freeze_below_replay(self.model)
            else:
                for p in self.model.parameters():
                    p.requires_grad = True

    # ------------------------------------------------------------------ wake
    def _wake_optimizer(self):
        """Two-group SGD: upper layers at cfg.lr, encoder at cfg.lr*scale."""
        cfg = self.cfg
        scale = float(getattr(cfg, "encoder_lr_scale", 0.0))
        roots = getattr(self.model, "upper_roots", ("fc2", "fc3"))
        upper, lower = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (upper if name.split(".")[0] in roots else lower).append(p)
        if scale > 0.0 and lower:
            return SGD([
                {"params": upper, "lr": cfg.lr},
                {"params": lower, "lr": cfg.lr * scale},
            ], momentum=0.9)
        return SGD(self._trainable(), lr=cfg.lr, momentum=0.9)

    def wake(self, loader) -> None:
        cfg = self.cfg
        opt = self._wake_optimizer()
        do_replay = bool(getattr(cfg, "wake_replay", False)) and self.buffer is not None
        rb = int(getattr(cfg, "wake_replay_batch", 50))
        self.model.train()
        self.wake_epochs = []
        for _ in range(cfg.epochs):
            self._begin_epoch()
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                opt.zero_grad()
                out = self.model(x)
                fresh_loss = F.cross_entropy(out, y)
                self._record_fresh(out, y, fresh_loss)
                fresh_loss.backward()
                opt.step()
                # Latent replay DURING wake (Pellegrini): interleaved upper-only
                # step on stored latents keeps old-class rows alive so the sleep
                # phase is not solely responsible for restoration. Uniform
                # sampling for ALL sleep variants (fair H1 comparison).
                if do_replay and self.buffer.n > 0:
                    wd = float(getattr(cfg, "wake_dark", 0.0))
                    has_lg = getattr(self.buffer, "logits", None) is not None
                    if wd > 0 and has_lg:
                        out = self.buffer.sample(rb, None, with_logits=True)
                    else:
                        out = self.buffer.sample(rb, None)
                    if out is not None:
                        _, z, yb, _ = out[:4]
                        opt.zero_grad()
                        out_r = self.model.upper(z.to(self.device))
                        if wd > 0 and len(out) > 4:
                            # DER++ on latents: (1-a)*CE + a*dark-loss vs stored logits
                            loss = ((1.0 - wd) * F.cross_entropy(out_r, yb.to(self.device))
                                    + wd * _dark_loss(out_r, out[4].to(self.device).float(),
                                                      getattr(cfg, "dark_loss", "mse")))
                        else:
                            loss = F.cross_entropy(out_r, yb.to(self.device))
                        loss.backward()
                        opt.step()
            self._end_epoch()
        # hippocampal encoding pass with the SETTLED encoder (avoids stale
        # latents: mid-training features would not match the final encoder)
        dark_on = (float(getattr(cfg, "sleep_dark", 0.0)) > 0
                   or float(getattr(cfg, "wake_dark", 0.0)) > 0)
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                z = self.model.encode(x)
                self._ensure_buffer(z.shape[1])
                if dark_on:
                    # DER++-style dark targets: logits of the model that just
                    # finished learning this task, stored ONCE at insertion
                    self.buffer.add(z, y, task=self.current_task,
                                    logits=self.model.upper(z))
                else:
                    self.buffer.add(z, y, task=self.current_task)
        # Trace-state diagnostic (D1): snapshot of memory-trace health left
        # by THIS wake, measured before consolidation. Retro-analyses of the
        # consolidation-window hypothesis read these from the JSON logs.
        self._trace_history.append(self._compute_trace_stats())

    def _compute_trace_stats(self) -> dict:
        """Saturation / SNR of the trace after wake (the D1 diagnostic)."""
        if self.buffer is None or self.buffer.n == 0:
            return {}
        n = self.buffer.n
        tasks = self.buffer.task[:n]
        z = self.buffer.decode(torch.arange(n))
        y = self.buffer.y[:n]
        self.model.eval()
        with torch.no_grad():
            losses = F.cross_entropy(self.model.upper(z), y, reduction="none").cpu()
        fresh_mask = tasks == self.current_task
        old_mask = ~fresh_mask
        st: dict = {"task": int(self.current_task),
                    "n_old": int(old_mask.sum()),
                    "n_fresh": int(fresh_mask.sum())}
        if old_mask.any():
            lo = losses[old_mask]
            m = float(lo.mean())
            st.update({
                "old_loss_mean": round(m, 4),
                "old_loss_std": round(float(lo.std()), 4),
                "old_sat10": round(float((lo > 10).float().mean()), 4),
                "old_sat3": round(float((lo > 3).float().mean()), 4),
                "old_snr": round(float(lo.std() / max(m, 1e-6)), 4),
            })
            ref = self.buffer.loss_ref[:n][old_mask]
            if float(ref.max()) > 0.0:  # refs exist only after a BTS sleep
                d = (losses[old_mask] - ref).clamp_min(0)
                st.update({
                    "damage_mean": round(float(d.mean()), 4),
                    "damage_std": round(float(d.std()), 4),
                    "damage_snr": round(float(d.std() / max(float(d.mean()), 1e-6)), 4),
                })
        if fresh_mask.any():
            st["fresh_loss_mean"] = round(float(losses[fresh_mask].mean()), 4)
        return st

    def extras(self) -> dict:
        return {"trace": self._trace_history}

    def _ensure_buffer(self, dim: int) -> None:
        if self.buffer is None:
            self.buffer = LatentBuffer(
                self.cfg.buffer_size, dim, quantize="int8", seed=self.cfg.seed
            )

    # ----------------------------------------------------------------- sleep
    def sleep(self) -> None:
        cfg = self.cfg
        if self.buffer is None or self.buffer.n == 0:
            return
        probs = self.sleep_distribution()
        opt = SGD(self._trainable(), lr=cfg.sleep_lr, momentum=0.9)
        mode = getattr(cfg, "sleep_mode", "sample")
        dark = float(getattr(cfg, "sleep_dark", 0.0))
        lg_all = None
        if dark > 0 and getattr(self.buffer, "logits", None) is not None:
            n_ = self.buffer.n
            lg_all = self.buffer.logits[:n_].to(self.device).float()

        if mode == "full":
            # Full-batch consolidation: every gradient step sees the WHOLE
            # buffer, weighted by the sleep distribution (importance weights,
            # mean 1). Removes sampling noise -> stable, deterministic sleep.
            # Weights are clipped so targeting can never let a few memories
            # dominate a gradient step (prevents collapse).
            n = self.buffer.n
            z_all = self.buffer.decode(torch.arange(n)).to(self.device)
            y_all = self.buffer.y[:n].to(self.device)
            w = torch.ones(n) if probs is None else probs * n
            w = (w / w.mean()).clamp(0.2, 5.0).to(self.device)
            self.model.train()
            for _ in range(cfg.sleep_steps):
                opt.zero_grad()
                # single forward shared by CE and dark terms (the previous
                # double call cost 2x flops for the same gradient)
                logits = self.model.upper(z_all)
                ce = F.cross_entropy(logits, y_all, reduction="none")
                loss = (w * ce).mean()
                if lg_all is not None:
                    # dark-target sleep: also pull logits toward the stored
                    # (insertion-time) dark targets — DER++'s trick inside sleep
                    loss = loss + dark * _dark_loss(
                        logits, lg_all,
                        getattr(cfg, "dark_loss", "mse"))
                loss.backward()
                opt.step()
        else:
            self.model.train()
            for _ in range(cfg.sleep_steps):
                out = self.buffer.sample(cfg.sleep_batch, probs,
                                         with_logits=(lg_all is not None))
                if out is None:
                    return
                _, z, y, _ = out[:4]
                z = z.to(self.device)
                y = y.to(self.device)
                opt.zero_grad()
                # consolidation into the cortical head (latents, not raw pixels)
                logits = self.model.upper(z)
                loss = F.cross_entropy(logits, y)
                if lg_all is not None and len(out) > 4:
                    loss = loss + dark * _dark_loss(
                        logits, out[4].to(self.device).float(),
                        getattr(cfg, "dark_loss", "mse"))
                loss.backward()
                opt.step()
        # after consolidation, snapshot the model as the next drift anchor
        self.anchor_model = copy.deepcopy(self.model)
        self.anchor_model.eval()
        for p in self.anchor_model.parameters():
            p.requires_grad_(False)
        self._after_sleep()

    def _after_sleep(self) -> None:
        """Hook: refresh per-memory health references (overridden by BTS)."""

    def sleep_distribution(self) -> torch.Tensor | None:
        """Return probability vector over buffer entries, or None = uniform."""
        return None

    def buffer_bytes(self) -> int:
        return self.buffer.nbytes() if self.buffer is not None else 0


class UniformSleep(SleepBase):
    """Control: offline consolidation with uniform sampling over all memories."""

    name = "uniform_sleep"


class BTS(SleepBase):
    """Budgeted Targeted Sleep: prioritize memories by predicted forgetting risk.

    score_i = z(damage_i) + lambda * z(entropy_i) + mu * z(drift_i)
        damage_i = loss_i - loss_ref_i — how much memory i degraded SINCE the
                   last consolidation (references stored after each sleep).
                   Unlike raw loss, this isolates forgetting from intrinsic
                   example difficulty.
        entropy_i — current predictive entropy (is it confused?)
        drift_i   — ||pen_theta(z_i) - pen_anchor(z_i)||^2, anchor = state after
                    previous sleep; measures damage caused by waking on the new task
    Each term is z-scored so lambda/mu are scale-free.

    Budget scopes (--score-scope):
      task    (default) — hierarchical targeting: the budget is split across
              tasks by mean task damage (mixed with a uniform floor beta so no
              task can be starved — the fresh task included), and within each
              task memories are sampled by their own score.
      uniform — SCoRe-style strict interleaving: uniform share per task,
              targeted only within task (ablation).
      global  — softmax(score/tau) over the whole buffer (+ eps uniform floor).
              Pure risk-targeting; can starve the fresh task (ablation).
    Budget size is always cfg.sleep_steps gradient steps.
    """

    name = "bts"

    def sleep_distribution(self) -> torch.Tensor | None:
        cfg = self.cfg
        n = self.buffer.n
        losses, ents, drifts = [], [], []
        self.model.eval()
        anchor_pen = None
        if self.anchor_model is not None:
            anchor_pen = self.anchor_model.pen
        with torch.no_grad():
            step = 1024
            for s in range(0, n, step):
                idx = torch.arange(s, min(s + step, n))
                z = self.buffer.decode(idx).to(self.device)
                y = self.buffer.y[idx].to(self.device)
                logits = self.model.upper(z)
                losses.append(F.cross_entropy(logits, y, reduction="none").cpu())
                p = F.softmax(logits, dim=1)
                ents.append((-(p * (p + 1e-12).log()).sum(1)).cpu())
                if anchor_pen is not None:
                    h, h0 = self.model.pen(z), anchor_pen(z)
                    drifts.append(((h - h0) ** 2).sum(1).cpu())
        loss = torch.cat(losses)
        ent = torch.cat(ents)
        # damage = degradation since the last consolidation (0 for fresh memories)
        ref = self.buffer.loss_ref[: self.buffer.n]
        damage = (loss - ref).clamp_min(0.0)
        mode = getattr(cfg, "score_mode", "both")

        def zscore(v: torch.Tensor) -> torch.Tensor:
            s = v.std()
            if s < 1e-6:  # degenerate component (e.g. all losses ~0) -> no signal
                return torch.zeros_like(v)
            return (v - v.mean()) / s

        if mode == "loss":
            health = zscore(loss)
        elif mode == "damage":
            health = zscore(damage)
        else:  # both: absolute need + recent degradation
            health = zscore(loss) + zscore(damage)
        score = health + cfg.score_lambda * zscore(ent)
        if drifts:
            score = score + cfg.score_mu * zscore(torch.cat(drifts))
        score = score.clamp(-10.0, 10.0)

        scope = getattr(cfg, "score_scope", "task")
        if scope in ("task", "uniform"):
            probs = self._stratified_probs(score, hierarchical=(scope == "task"))
        else:
            # spontaneous background replay: mix with uniform so targeting can
            # never concentrate the whole sleep budget on a few memories
            probs = F.softmax(score / cfg.score_tau, dim=0)
            eps = getattr(cfg, "score_eps", 0.1)
            probs = (1.0 - eps) * probs + eps / n

        self._last_scores = dict(
            score_mean=round(float(score.mean()), 4),
            score_std=round(float(score.std()), 4),
            loss_mean=round(float(loss.mean()), 4),
            damage_mean=round(float(damage.mean()), 4),
            entropy_mean=round(float(ent.mean()), 4),
            prob_max=round(float(probs.max()), 5),
            prob_entropy=round(float(-(probs * (probs + 1e-12).log()).sum()), 3),
            scope=scope,
        )
        self._pending_ref = loss  # stored after the sleep pass finishes
        return probs

    def _after_sleep(self) -> None:
        """Refresh health references: post-sleep loss becomes the new baseline."""
        if self.buffer is None or self.buffer.n == 0:
            return
        losses = []
        self.model.eval()
        with torch.no_grad():
            for s in range(0, self.buffer.n, 1024):
                idx = torch.arange(s, min(s + 1024, self.buffer.n))
                z = self.buffer.decode(idx).to(self.device)
                y = self.buffer.y[idx].to(self.device)
                losses.append(
                    F.cross_entropy(self.model.upper(z), y, reduction="none").cpu()
                )
        self.buffer.set_loss_ref(torch.cat(losses))

    def _stratified_probs(
        self, score: torch.Tensor, hierarchical: bool = True
    ) -> torch.Tensor:
        """Two-level budget allocation.

        Task level: share_k = (1-beta)*softmax(mean_k(score)/tau_task) + beta/K
            — tasks that lost more since the last sleep get a bigger share,
              but the floor beta guarantees every trace keeps replay time
              (hierarchical generalization of SCoRe-style interleaving).
        Memory level: within each task, softmax(score/tau) with a uniform floor.
        The score is re-standardized within each task before the within-task
        softmax so between-task scale differences don't swamp local ranking.
        """
        cfg = self.cfg
        tasks = self.buffer.task[: self.buffer.n]
        probs = torch.zeros_like(score)
        present = torch.unique(tasks)
        K = len(present)
        delta = getattr(cfg, "score_eps", 0.1)       # within-task floor
        beta = getattr(cfg, "score_beta", 0.3)       # task-level floor
        tau_task = getattr(cfg, "score_task_tau", 1.0)

        # task-level shares (keys as plain ints — tensor keys are id-hashed)
        present = [int(k) for k in present]
        K = len(present)
        shares = {}
        if hierarchical and K > 1:
            means = torch.stack([score[tasks == k].mean() for k in present])
            std = means.std()
            if float(std) > 1e-6:
                means = (means - means.mean()) / std
            sm = F.softmax(means / tau_task, dim=0)
            for i, k in enumerate(present):
                shares[k] = float((1.0 - beta) * sm[i] + beta / K)
            # Vulnerability-aware protection of the FRESH task: its damage
            # score is ~0 (just learned) but the sleep gradient itself
            # overwrites it — damage-based targeting is blind to that.
            # Guarantee it keeps at least its interleaving share 1/K.
            fresh = int(getattr(self, "current_task", -1))
            if fresh in shares and shares[fresh] < 1.0 / K:
                deficit = 1.0 / K - shares[fresh]
                others = [k for k in shares if k != fresh]
                tot = sum(shares[k] for k in others)
                if tot > deficit > 0:
                    shares[fresh] = 1.0 / K
                    for k in others:
                        shares[k] *= (tot - deficit) / tot
        else:
            for k in present:
                shares[k] = 1.0 / K

        for k in present:
            mask = tasks == k
            s = score[mask]
            # NOTE: scores are already in GLOBAL z-units. Re-standardizing
            # within task would amplify pure noise when a task's true damage
            # spread is small (e.g. the fresh task, or uniformly damaged old
            # tasks) — empirically that made targeting worse than uniform.
            within = F.softmax((s - s.mean()) / cfg.score_tau, dim=0)
            n_k = int(mask.sum())
            within = (1.0 - delta) * within + delta / n_k
            probs[mask] = shares[k] * within
        return probs

    def extras(self) -> dict:
        out: dict = {"trace": self._trace_history}
        if self._last_scores:
            out.update(self._last_scores)
        return out


class Adaptive(BTS):
    """H3 controller: chooses the sleep policy (uniform vs targeted) and the
    encoder rule (freeze vs slow) from the measured trace state.

    Empirical rules select uniform sleep when saturation exceeds theta, is at
    or below the floor, old loss exceeds 15, there are no old traces, the
    encoder is slow, or the buffer size gate is triggered; otherwise they use
    targeted sleep. A pre-wake probe at task 1 can select a slow encoder unless
    wake replay is enabled. The thresholds are not universal guarantees.
    Decisions are logged in extras()['decisions'] for the audit trail.
    """

    name = "adaptive"
    STALL_TAU = 0.45  # fallback D2: post-wake fresh_loss stall
    PROBE_TAU = 1.0   # pre-wake linear-probe loss (calibrated by probes; MNIST)

    def __init__(self, cfg, model, device):
        super().__init__(cfg, model, device)
        self._use_slow = False
        self._probed = False
        self._probe_loss = None
        self._decisions: list[dict] = []

    # ----------------------------------------------------------- encoder rule
    def before_task(self, t: int, loader=None) -> None:
        # D2 pre-wake probe (fix for the one-task-delay): at the first
        # transition, measure how separable the NEW task is under the CURRENT
        # encoder with a temporary head fit. High loss -> features inadequate
        # (Domain-IL signature) -> use the slow encoder from THIS task on.
        if t == 1 and loader is not None and not self._probed:
            self._probed = True
            self._probe_and_decide(loader)
        saved = getattr(self.cfg, "encoder_lr_scale", 0.0)
        self.cfg.encoder_lr_scale = 0.1 if self._use_slow else 0.0
        try:
            super().before_task(t, loader)
        finally:
            self.cfg.encoder_lr_scale = saved

    def _probe_and_decide(self, loader) -> None:
        """Linear-probe separability of task 1 under the current encoder.

        The probe batch is drawn with a LOCAL generator so the probe never
        touches the global RNG stream — otherwise the wake data order shifts
        and, in the chaotic harsh-wake regime, protocol-identical controllers
        diverge by seed noise (observed: 0.53 vs 0.65 for the same policy).
        """
        g = torch.Generator().manual_seed(20261127)
        n = len(loader.dataset)
        idx = torch.randperm(n, generator=g)[:256]
        sample = [loader.dataset[int(i)] for i in idx]
        x = torch.stack([torch.as_tensor(s[0]) for s in sample]).to(self.device)
        y = torch.tensor([int(s[1]) for s in sample], device=self.device)
        self.model.eval()
        with torch.no_grad():
            z = self.model.encode(x)
        roots = getattr(self.model, "upper_roots", ("fc2", "fc3"))
        upper = [p for n, p in self.model.named_parameters()
                 if n.split(".")[0] in roots]
        saved = [p.detach().clone() for p in upper]
        opt = SGD(upper, lr=self.cfg.lr, momentum=0.9)
        self.model.train()
        for _ in range(150):  # fit a temporary head on cached features
            opt.zero_grad()
            F.cross_entropy(self.model.upper(z), y).backward()
            opt.step()
        with torch.no_grad():
            self._probe_loss = float(F.cross_entropy(self.model.upper(z), y))
            for p, s in zip(upper, saved):
                p.copy_(s)  # restore: the probe must not leak into training
        if self._probe_loss > type(self).PROBE_TAU:
            if bool(getattr(self.cfg, "wake_replay", False)):
                return  # protocol rule: frozen encoder under interleaved
                # wake-replay (Pellegrini) — replayed latents must stay valid;
                # the probe is logged but not acted on in this protocol.
            self._use_slow = True

    def wake(self, loader) -> None:
        super().wake(loader)
        # NOTE: the old post-wake stall fallback (fresh_loss > STALL_TAU) was
        # REMOVED: it was calibrated on MNIST (fresh 0.21/0.52) and misfires on
        # split_cifar100 where fresh_loss is always ~1.5-2 (100-class problem),
        # forcing 'slow' despite a correct probe -> latent aging -> collapse.
        # The pre-wake probe is now the sole D2 signal.

    # ----------------------------------------------------------- sleep rule
    def sleep_distribution(self):
        tr = self._trace_history[-1] if self._trace_history else {}
        sat = float(tr.get("old_sat10", 0.0))
        lm = float(tr.get("old_loss_mean", 0.0))
        n_old = int(tr.get("n_old", 0))
        # v1.1: no old traces yet (task 0) -> nothing to prioritize, uniform
        # v1.2: encoder moving (slow) -> stored latents are aging; damage
        #   scores chase stale traces (measured: targeted+slow 0.716 <
        #   uniform+slow 0.738 on permuted) -> fall back to uniform
        # theta calibrated on the 5-seed transition cells (§3.2): gain
        # zero-crossing sat10 ≈ 0.65 (0.637 -> bts +0.015; 0.745 -> uniform
        # +0.118). Below theta targeting is allowed, above it is banned.
        theta = float(getattr(self.cfg, "adaptive_theta", 0.65))
        floor = float(getattr(self.cfg, "adaptive_floor", 0.05))
        use_uniform = (n_old == 0) or (sat > theta) or (lm > 15.0) or self._use_slow
        # v1.4 sample-size gate: targeted scoring needs enough exemplars per
        # class in the buffer; with <10/class (split_cifar100: 500/100=5) it
        # ranks pure noise and destabilizes sleep (collapse 0.0167 observed).
        # MNIST split (>=50/class) and permuted (100/class) never trip it ->
        # all documented MNIST results are unchanged by this gate.
        _lines = [m for m in self.model.modules() if isinstance(m, torch.nn.Linear)]
        _nc = int(_lines[-1].out_features) if _lines else 0
        if _nc and self.buffer is not None and self.buffer.n < 10 * _nc:
            use_uniform = True
        # v1.5 deep-gentle floor: the trace NEVER burned (sat <= 0.05 — happens
        # under wake-replay and on permuted) -> there is nothing for targeting
        # to repair, and z-scoring the near-uniform losses amplifies noise
        # (measured: MNIST+wr uniform 0.8599 vs targeted 0.8450; permuted
        # uniform+slow 0.7384 vs targeted+slow 0.7163). Every documented
        # split-MNIST run has per-task sat >= 0.17 -> this floor never fires
        # there in the recorded runs. This is an empirical rule, not a guarantee.
        if sat <= floor:
            use_uniform = True
        self._decisions.append(dict(
            task=int(self.current_task),
            sat10=round(sat, 4), loss_mean=round(lm, 4),
            sleep_policy="uniform" if use_uniform else "targeted",
            encoder="slow" if self._use_slow else "freeze",
            fresh_loss=tr.get("fresh_loss_mean"),
            probe_loss=round(self._probe_loss, 4) if self._probe_loss is not None else None,
        ))
        if use_uniform:
            return None
        return super().sleep_distribution()

    def extras(self) -> dict:
        out = super().extras()
        out["decisions"] = self._decisions
        return out


def make_method(cfg, model, device):
    registry = {
        "finetune": FineTune,
        "joint": FineTune,
        "er": ExperienceReplay,
        "ewc": EWC,
        "derpp": DERpp,
        "derpp_joint": DERppJoint,
        "uniform_sleep": UniformSleep,
        "bts": BTS,
        "adaptive": Adaptive,
    }
    if cfg.method not in registry:
        raise ValueError(f"unknown method: {cfg.method}")
    return registry[cfg.method](cfg, model, device)
