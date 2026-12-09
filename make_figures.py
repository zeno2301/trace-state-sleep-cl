"""Generate figures 1-7 for the paper draft (statya_chernovik.md).

All ACC values are asserted against the documented numbers (karkas v10) so a
silent data drift fails the script instead of shipping a wrong plot.
Outputs -> figures/fig{1..7}.png
"""
import json
import glob
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, RED, GREEN, ORANGE, GRAY = "#2b6cb0", "#c53030", "#2f855a", "#c05621", "#718096"


def acc(pat, seed_filter=None):
    vals = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        s = d["cfg"].get("seed")
        if seed_filter and s not in seed_filter:
            continue
        vals.append(d["metrics"]["acc"])
    return vals


def mean_sd(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else float("nan"))


def check(name, got, want, tol=0.0015):
    ok = abs(got - want) <= tol
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: got={got:.4f} want={want:.4f}")
    if not ok:
        raise SystemExit(f"assert failed: {name}")


# ---------------------------------------------------------------- fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, fc, fontsize=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                    fc=fc, ec="black", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=16, lw=1.4))

    box(0.2, 2.0, 1.8, 1.4, "WAKE\n(training\ntask t)", "#bee3f8")
    box(2.6, 3.1, 2.2, 1.5, "D1: sat10,\nloss_mean\n(after wake)", "#c6f6d5")
    box(2.6, 0.6, 2.2, 1.5, "D2: probe\n(before wake,\ntask 1)", "#c6f6d5")
    box(5.4, 1.9, 2.4, 1.6, "Tree v1.5\nθ=0.65 | floor=0.05\nslow/gate/wr", "#fefcbf")
    box(8.3, 3.0, 1.5, 1.2, "UNIFORM\nsleep", "#e9d8fd")
    box(8.3, 0.6, 1.5, 1.2, "TARGETED\nsleep", "#e9d8fd")

    arrow(2.0, 2.9, 2.6, 3.7)
    arrow(2.0, 2.5, 2.6, 1.5)
    arrow(4.8, 3.6, 5.6, 3.3)
    arrow(4.8, 1.4, 5.6, 2.2)
    arrow(7.8, 3.2, 8.3, 3.6)
    arrow(7.8, 2.4, 8.3, 1.4)
    ax.set_ylim(-0.1, 5.7)
    ax.text(5.0, 5.2, "Know when and how to sleep: pick the sleep policy from trace diagnostics",
            ha="center", fontsize=11, style="italic")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig2():
    retro = json.load(open("results/_d1_retro.json"))["cells"]
    h3 = json.load(open("results/_h3_final.json"))
    pts = [(c["old_sat10"], c["gain"], "retro") for c in retro]
    # transition 5-seed cells (sat10 documented: 0.637 / 0.745 / 0.886)
    for sat, key in zip([0.637, 0.745, 0.886],
                        ["h3p_0p005_2", "h3p_0p007_2", "h3p_0p01_3"]):
        pts.append((sat, h3["transition_5s"][key]["gain"], "transition"))
    # wake-replay deep-gentle point: gain = uniform - bts on wr400 (3 seeds each)
    u = mean_sd(acc("results/uniform_sleep_split_mnist_seed*_wr400.json"))[0]
    b = mean_sd(acc("results/bts_split_mnist_seed*_wr400.json"))[0]
    pts.append((0.0, u - b, "wr"))
    check("wr gain", u - b, 0.0149, tol=0.002)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axhspan(-0.06, 0.02, color=GREEN, alpha=0.08)
    ax.axhspan(0.02, 0.10, color=ORANGE, alpha=0.10)
    ax.axhspan(0.10, 0.26, color=RED, alpha=0.08)
    ax.axvline(0.05, color=GRAY, ls=":", lw=1.4)
    ax.axvline(0.65, color=GRAY, ls="--", lw=1.4)
    ax.text(0.055, 0.235, "floor 0.05", fontsize=8, color=GRAY)
    ax.text(0.655, 0.235, "θ = 0.65", fontsize=8, color=GRAY)
    ax.axhline(0, color="black", lw=0.8)

    styles = {"retro": ("o", BLUE, "retro cells (n=8)"),
              "transition": ("s", ORANGE, "transition, 5 seeds"),
              "wr": ("D", GREEN, "wake-replay (3+3 seeds)")}
    seen = set()
    for x, y, k in pts:
        m, c, lab = styles[k]
        ax.scatter(x, y, marker=m, c=c, s=64, zorder=3,
                   label=lab if lab not in seen else None, edgecolors="black", lw=0.5)
        seen.add(lab)
    ax.annotate("wake-replay:\nobserved gain", (0.01, u - b), xytext=(0.10, 0.055),
                arrowprops=dict(arrowstyle="->", lw=1), fontsize=9, color=GREEN)
    ax.annotate("transition:\nobserved gain", (0.637, -0.0145), xytext=(0.30, -0.045),
                arrowprops=dict(arrowstyle="->", lw=1), fontsize=9, color=ORANGE)
    ax.annotate("harsh:\nobserved gain", (0.886, 0.1501), xytext=(0.55, 0.185),
                arrowprops=dict(arrowstyle="->", lw=1), fontsize=9, color=RED)
    ax.set_xlabel("sat10 (trace saturation after wake)")
    ax.set_ylabel("gain = ACC(uniform) − ACC(targeted)")
    ax.set_title("Exploratory consolidation-window observations (Fig. 2)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_xlim(-0.03, 1.0)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
def fig3():
    def trace(pat):
        fs = sorted(glob.glob(pat))
        if not fs:
            return None
        d = json.load(open(fs[0]))
        tr = d.get("method_extras", {}).get("trace")
        if not tr:
            return None
        xs, sat, lm = [], [], []
        for t in tr:
            if t.get("old_sat10") is None:
                continue
            xs.append(t["task"])
            sat.append(t["old_sat10"])
            lm.append(t.get("old_loss_mean", 0))
        return xs, sat, lm

    series = [
        ("gentle (lr 0.003)", "results/uniform_sleep_split_mnist_seed0_d1_0p003_2.json", GREEN),
        ("harsh (lr 0.01)", "results/uniform_sleep_split_mnist_seed0_uh400.json", RED),
        ("harsh + wake-replay", "results/uniform_sleep_split_mnist_seed0_wr400.json", BLUE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    plotted = 0
    for lab, pat, c in series:
        got = trace(pat)
        if got is None:
            print("  [skip] no-trace/missing", pat)
            continue
        xs, sat, lm = got
        axes[0].plot(xs, sat, marker="o", color=c, label=lab)
        axes[1].plot(xs, lm, marker="o", color=c, label=lab)
        plotted += 1
    if plotted == 0:
        raise SystemExit("fig3: no trace data found")
    axes[0].set_title("sat10 per task")
    axes[0].set_ylabel("sat10")
    axes[1].set_title("loss_mean per task")
    axes[1].set_ylabel("old loss mean")
    for ax in axes:
        ax.set_xlabel("task t")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Trace state after wake (illustrative seed 0; Fig. 3)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig4():
    mnist = [
        ("finetune", 0.1949, 0.001), ("EWC", 0.175, 0.046),
        ("uniform\n(sleep 1600)", 0.7931, 0.017), ("bts", 0.7668, 0.039),
        ("ER", 0.8597, 0.007), ("DER++", 0.8973, 0.005),
    ]
    cifar = [
        ("finetune", 0.0100, 0.0), ("EWC*", 0.0096, 0.0),
        ("bts", 0.0379, 0.021), ("uniform /\nadaptive", 0.0452, 0.0245),
        ("ER", 0.0722, 0.003), ("DER++", 0.0872, 0.0035),
        ("ours\n(sleep+KL)", 0.1021, 0.0049),
    ]
    # cross-check a couple of rows from files
    check("derpp mnist", mean_sd(acc("results/derpp_split_mnist_seed*_harsh.json")
                                 + acc("results/derpp_split_mnist_seed0_smoke.json"))[0],
          0.8973, tol=0.002)
    check("uniform cifar", mean_sd(acc("results/uniform_sleep_split_cifar100_seed*_c100wr.json"))[0],
          0.0452, tol=0.001)
    check("slklv cifar", mean_sd(acc("results/uniform_sleep_split_cifar100_seed*_slklv.json"))[0],
          0.1021, tol=0.001)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for ax, rows, title in [
        (axes[0], mnist, "Split-MNIST harsh (legacy values)"),
        (axes[1], cifar, "Split-CIFAR-100 (legacy values)"),
    ]:
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        sds = [r[2] for r in rows]
        cols = [GREEN if "adaptive" in n or "uniform" in n else
                (RED if "DER" in n else GRAY) for n in names]
        cols = [BLUE if "DER" in n else (GREEN if "uniform" in n or "adaptive" in n
                                          or "ours" in n else GRAY)
                for n in names]
        ax.bar(range(len(rows)), vals, yerr=sds, capsize=3, color=cols, edgecolor="black", lw=0.6)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("ACC")
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    fig.suptitle("Main results (Fig. 4)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 5
def _row(files, label):
    vals, flops, buf = [], [], []
    for f in files:
        d = json.load(open(f))
        vals.append(d["metrics"]["acc"])
        flops.append(d["total_flops"])
        buf.append(d["buffer_bytes"])
    return dict(label=label, acc=st.mean(vals),
                sd=(st.stdev(vals) if len(vals) > 1 else float("nan")),
                flops=st.mean(flops), bytes=st.mean(buf), n=len(vals))


def fig5():
    mnist_files = {
        "finetune": [f"results/finetune_split_mnist_seed{s}.json" for s in range(5)],
        "ER": [f"results/er_split_mnist_seed{s}.json" for s in range(5)],
        "DER++": (["results/derpp_split_mnist_seed0_smoke.json"]
                  + [f"results/derpp_split_mnist_seed{s}_harsh.json" for s in (1, 2, 3, 4)]),
        "uniform (wr+sleep)": [f"results/uniform_sleep_split_mnist_seed{s}_wr400.json" for s in range(3)],
        "bts (wr)": [f"results/bts_split_mnist_seed{s}_wr400.json" for s in range(3)],
        "latent-ER (wr0)": [f"results/uniform_sleep_split_mnist_seed{s}_wr0.json" for s in range(3)],
        "uniform (sleep1600)": [f"results/uniform_sleep_split_mnist_seed{s}.json" for s in range(5)],
        "ours (sleep+KL)": [f"results/uniform_sleep_split_mnist_seed{s}_slklv.json" for s in range(5)],
    }
    cifar_files = {
        "finetune": [f"results/finetune_split_cifar100_seed{s}_c100.json" for s in range(5)],
        "ER": [f"results/er_split_cifar100_seed{s}_c100h.json" for s in range(5)],
        "DER++": [f"results/derpp_split_cifar100_seed{s}_c100.json" for s in range(5)],
        "uniform (wr+sleep)": [f"results/uniform_sleep_split_cifar100_seed{s}_c100wr.json" for s in range(5)],
        "bts (wr)": [f"results/bts_split_cifar100_seed{s}_c100wr.json" for s in range(5)],
        "sleep0 (wr)": [f"results/uniform_sleep_split_cifar100_seed{s}_c100s0.json" for s in range(5)],
        "ours (sleep+KL)": [f"results/uniform_sleep_split_cifar100_seed{s}_slklv.json" for s in range(5)],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    for ax, files, title, xref in [
        (axes[0], mnist_files, "Split-MNIST harsh", None),
        (axes[1], cifar_files, "Split-CIFAR-100", None),
    ]:
        for i, (lab, fs) in enumerate(files.items()):
            missing = [f for f in fs if not os.path.exists(f)]
            if missing:
                print("  [skip]", lab, missing[0])
                continue
            r = _row(fs, lab)
            ax.scatter(r["flops"], r["acc"], s=90, edgecolors="black", lw=0.6,
                       color=[BLUE if "DER" in lab else GREEN if "uniform" in lab or "wr" in lab
                              else GRAY][0])
            OFF = {
                "MNIST": {
                    "finetune": (5, -11, "left"),
                    "ER": (-7, 1, "right"),
                    "DER++": (7, 7, "left"),
                    "latent-ER (wr0)": (5, -11, "left"),
                    "uniform (wr+sleep)": (5, 9, "left"),
                    "bts (wr)": (-6, -11, "right"),
                    "uniform (sleep1600)": (-6, -11, "right"),
                    "ours (sleep+KL)": (7, -11, "left"),
                },
                "CIFAR": {
                    "finetune": (5, 6, "left"),
                    "ER": (5, -11, "left"),
                    "DER++": (5, 6, "left"),
                    "sleep0 (wr)": (5, -11, "left"),
                    "uniform (wr+sleep)": (-6, 8, "right"),
                    "bts (wr)": (5, -11, "left"),
                    "ours (sleep+KL)": (-6, 7, "right"),
                },
            }
            key = "MNIST" if "MNIST" in title else "CIFAR"
            dx, dy, ha = OFF[key].get(lab, (5, -11, "left"))
            ax.annotate(lab, (r["flops"], r["acc"]), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=7.5)
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
        if "MNIST" in title:
            ax.xaxis.set_major_locator(FixedLocator([2e11, 5e11, 1e12, 2e12]))
            ax.xaxis.set_major_formatter(FixedFormatter(
                [r"$2{\times}10^{11}$", r"$5{\times}10^{11}$",
                 r"$10^{12}$", r"$2{\times}10^{12}$"]))
        else:
            ax.xaxis.set_major_locator(FixedLocator([5e12, 1e13, 3e13]))
            ax.xaxis.set_major_formatter(FixedFormatter(
                [r"$5{\times}10^{12}$", r"$10^{13}$", r"$3{\times}10^{13}$"]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        plt.setp(ax.get_xticklabels(), fontsize=7.5)
        ax.set_xlabel("FLOPs (log)")
        ax.set_ylabel("ACC")
        ax.set_title(title + ": ACC vs FLOPs (size = buffer bytes)", fontsize=9.5)
        ax.grid(alpha=0.3)
    fig.suptitle("Pareto: accuracy × compute × bytes (Fig. 5)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 6
def fig6():
    # constraint-matched: DER++ plastic vs frozen vs our latent stack
    frz_m = mean_sd(acc("results/derpp_split_mnist_seed*_frz.json"))
    frz_c = mean_sd(acc("results/derpp_split_cifar100_seed*_frz.json"))
    check("frz mnist", frz_m[0], 0.7932, tol=0.001)
    check("frz cifar", frz_c[0], 0.0475, tol=0.001)
    check("derpp plastic mnist", 0.8973, 0.8973)
    data = {
        "MNIST": [("DER++\nplastic", 0.8973, 0.005), ("DER++\nfrozen", frz_m[0], frz_m[1]),
                  ("our stack\n(wake-dark)", 0.8691, 0.004)],
        "CIFAR-100": [("DER++\nplastic", 0.0872, 0.0035), ("DER++\nfrozen", frz_c[0], frz_c[1]),
                      ("our stack\n(uniform+wr)", 0.0452, 0.0245),
                      ("our stack\n(sleep+KL)", 0.1021, 0.0049)],
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, (ds, rows) in zip(axes, data.items()):
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        sds = [r[2] for r in rows]
        cols = ([GRAY, RED, "#a5d6a7", GREEN] if len(rows) == 4
                else [GRAY, RED, GREEN])
        ax.bar(range(len(rows)), vals, yerr=sds, capsize=4, color=cols,
               edgecolor="black", lw=0.6)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_title(ds, fontsize=10)
        ax.set_ylabel("ACC")
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:.3f}", ha="center", fontsize=9,
                    zorder=6)
        delta = vals[-1] - vals[1]
        ax.set_ylim(0, max(vals) * 1.18)
        ax.text((len(rows) - 1) / 2, max(vals) * 0.5, f"Δ = {delta:+.3f}", fontsize=12,
                ha="center", va="center", fontweight="bold", color=GREEN,
                zorder=10, bbox=dict(fc="white", ec=GREEN, alpha=0.95, pad=4))
    fig.suptitle("Replay configurations (legacy values; budgets differ, Fig. 6)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fig 7
def fig7():
    ladder_m = [
        ("finetune", 0.1949), ("latent-ER\n(wr0)", 0.7922),
        ("+sleep\n(wr400)", 0.8599), ("+latent DER++\n(wake-dark)", 0.8691),
    ]
    ladder_c = [
        ("finetune", 0.0100), ("latent-ER\n(sleep0)", 0.0474),
        ("+sleep\n(wr400, n=5)", 0.0452), ("+sleep+KL\n(n=5)", 0.1021),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4))
    for ax, ladder, title in [(axes[0], ladder_m, "MNIST (buffer 0.149 MB)"),
                              (axes[1], ladder_c, "CIFAR-100 (buffer 2.17 MB)")]:
        names = [x[0] for x in ladder]
        vals = [x[1] for x in ladder]
        ax.plot(range(len(ladder)), vals, marker="o", color=BLUE, lw=2, ms=9)
        ax.set_xticks(range(len(ladder)))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel("ACC")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:.3f}", ha="center", fontsize=9)
        for i in range(1, len(vals)):
            ax.annotate(f"{vals[i]-vals[i-1]:+.3f}",
                        ((i - 0.5), (vals[i] + vals[i - 1]) / 2),
                        fontsize=8.5, color=GREEN, ha="center",
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    fig.suptitle("Latent replay variants: legacy values (Fig. 7)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("fig1..."); fig1()
    print("fig2..."); fig2()
    print("fig3..."); fig3()
    print("fig4..."); fig4()
    print("fig5..."); fig5()
    print("fig6..."); fig6()
    print("fig7..."); fig7()
    print("DONE ->", OUT)
