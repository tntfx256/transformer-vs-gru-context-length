"""Summarise the strengthening experiments (run_strengthen.py).

Reads results/strengthen_sweep_ptb.json, strengthen_ptb.json, strengthen_wt103.json (whatever
exists) and the 800-step course-report summary (../paper/data/summary.json).
Writes ../paper/data/strengthen_summary.json, strengthen_tables.md and figures
../paper/figures/s_*.png.

Statistics: mean, sample SD and 95% Student-t interval over seeds (n=3, df=2); paired
differences use the same seed. Planned comparisons get a paired t-test p-value and a Holm
correction over the whole planned family (listed in PLANNED).
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

PROJECT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
PAPER = PROJECT.parent / "paper"
FIG, DATA = PAPER / "figures", PAPER / "data"
SHORT = {"gru_2l": "GRU-2L", "gru_2l_nd": "GRU-2L-ND", "gru_1l": "GRU-1L", "tf_sin": "TF-Sin",
         "tf_alibi": "TF-ALiBi", "tf_nope": "TF-NoPE", "tf_rope": "TF-RoPE"}
COLORS = {"gru_2l": "#16a34a", "gru_2l_nd": "#65a30d", "gru_1l": "#7c3aed", "tf_sin": "#dc2626",
          "tf_alibi": "#0284c7", "tf_nope": "#d97706", "tf_rope": "#db2777"}
ARCHS = list(SHORT)
EVAL_LENS = [64, 128, 256, 512, 1024]
BUCKETS = [(1, 64), (65, 128), (129, 256), (257, 512), (513, 1024)]
# planned comparisons (a, b): difference a - b in test perplexity at the training length, per L and dataset
PLANNED = [("tf_alibi", "gru_2l"), ("gru_1l", "gru_2l"), ("tf_alibi", "gru_1l"), ("gru_2l_nd", "gru_2l"), ("tf_rope", "tf_alibi")]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text())["runs"] if p.exists() else []


def desc(v):
    n, m = len(v), st.mean(v)
    sd = st.stdev(v) if n > 1 else 0.0
    half = sps.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 2), "sd": round(sd, 2), "ci95": [round(m - half, 2), round(m + half, 2)]}


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    s = desc(d)
    if len(d) > 1 and st.stdev(d) > 0:
        s["p"] = float(sps.ttest_1samp(d, 0.0).pvalue)
    return s


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def by_key(runs):
    d = {}
    for r in runs:
        if "test_by_eval_len" in r:
            d.setdefault((r["arch"], r["train_len"]), {})[r["seed"]] = r
    return d


def bucket_ppl(pos_nll, lo, hi):
    seg = pos_nll[lo - 1:hi]
    return math.exp(sum(seg) / len(seg))


def summarise(runs, name):
    g = by_key(runs)
    lens = sorted({L for _, L in g})
    out = {"test_ppl": {}, "paired": {}, "beyond_L": {}, "buckets": {}, "convergence": {}, "params": {}}
    for (a, L), seeds in sorted(g.items()):
        ss = sorted(seeds)
        for le in EVAL_LENS:
            out["test_ppl"][f"{a}|{L}|{le}"] = desc([seeds[s]["test_by_eval_len"][str(le)]["ppl"] for s in ss])
        pos = [seeds[s]["test_by_eval_len"]["1024"].get("pos_nll") for s in ss]
        if all(pos):
            out["buckets"][f"{a}|{L}"] = [round(st.mean(bucket_ppl(p, lo, hi) for p in pos), 2) for lo, hi in BUCKETS]
            # positions beyond the training length vs the last half of the trained range, same windows
            ratios = [100 * (bucket_ppl(p, L + 1, 1024) / bucket_ppl(p, L // 2 + 1, L) - 1) for p in pos]
            out["beyond_L"][f"{a}|{L}"] = desc(ratios)
        out["convergence"][f"{a}|{L}"] = {
            "stop_reasons": sorted({seeds[s]["stop_reason"] for s in ss}),
            "steps": [seeds[s]["steps"] for s in ss], "best_step": [seeds[s]["best_step"] for s in ss],
            "lr": seeds[ss[0]]["lr"], "dropout": seeds[ss[0]]["dropout"],
            "train_minutes": round(sum(seeds[s]["train_time_sec"] for s in ss) / 60, 1),
        }
        out["params"][a] = seeds[ss[0]]["params"]
    for a, b in PLANNED:
        for L in lens:
            if (a, L) in g and (b, L) in g:
                common = sorted(set(g[(a, L)]) & set(g[(b, L)]))
                for le in (L, 1024):
                    out["paired"][f"{a}-{b}|{L}|{le}"] = paired(
                        [g[(a, L)][s]["test_by_eval_len"][str(le)]["ppl"] for s in common],
                        [g[(b, L)][s]["test_by_eval_len"][str(le)]["ppl"] for s in common])
    out["n_runs"] = len(runs)
    out["train_minutes"] = round(sum(r["train_time_sec"] for r in runs) / 60, 1)
    return out


def fmt(s):
    return f"{s['mean']:.1f} ± {s['sd']:.1f}"


def ci(s):
    return f"{s['mean']:+.1f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}]"


def tables(summ, sweep, old):
    T = []
    if sweep:
        T.append("### Learning-rate and dropout sweep (PTB, L=128, seed 42; best validation perplexity)\n")
        grid = sorted({(r["dropout"], r["lr"]) for r in sweep})
        T.append("| Model | " + " | ".join(f"lr {lr:g}, do {do}" for do, lr in grid) + " | Selected |")
        T.append("|---|" + "---:|" * (len(grid) + 1))
        for a in ARCHS:
            rs = {(r["dropout"], r["lr"]): r for r in sweep if r["arch"] == a}
            if not rs:
                continue
            best = min(rs.values(), key=lambda r: r["best_val_ppl"])
            cells = [(f"{rs[k]['best_val_ppl']:.1f}" + ("*" if rs[k]["stop_reason"] != "plateau" else "")) if k in rs else "—" for k in grid]
            T.append(f"| {SHORT[a]} | " + " | ".join(cells) + f" | lr {best['lr']:g}, do {best['dropout']} |")
        T.append("\nCell: best validation perplexity; * = stopped at the step limit or diverged, not at a plateau; — = not run.\n")
    for name, s in summ.items():
        lens = sorted({int(k.split("|")[1]) for k in s["test_ppl"]})
        T.append(f"### {name}: test perplexity (mean ± SD over 3 seeds)" + (", converged runs" if name == "PTB" else ", 6,000 steps") + "\n")
        T.append("| Model | Train L | " + " | ".join(f"Test {le}" for le in EVAL_LENS) + " | Beyond L vs last half of L |")
        T.append("|---|---:|" + "---:|" * (len(EVAL_LENS) + 1))
        for L in lens:
            for a in ARCHS:
                if f"{a}|{L}|{L}" not in s["test_ppl"]:
                    continue
                b = s["beyond_L"].get(f"{a}|{L}")
                T.append(f"| {SHORT[a]} | {L} | " + " | ".join(fmt(s["test_ppl"][f"{a}|{L}|{le}"]) for le in EVAL_LENS)
                         + (f" | {b['mean']:+.1f}% |" if b else " | — |"))
        T.append("")
        T.append(f"### {name}: perplexity by position in 1,024-token test windows (mean of 3 seeds)\n")
        T.append("| Model | Train L | " + " | ".join(f"{lo}-{hi}" for lo, hi in BUCKETS) + " |")
        T.append("|---|---:|" + "---:|" * len(BUCKETS))
        for L in lens:
            for a in ARCHS:
                if f"{a}|{L}" in s["buckets"]:
                    T.append(f"| {SHORT[a]} | {L} | " + " | ".join(f"{x:.1f}" for x in s["buckets"][f"{a}|{L}"]) + " |")
        T.append("")
        T.append(f"### {name}: planned paired comparisons (difference in test perplexity, mean [95% CI]; p paired t, Holm over the family)\n")
        T.append("| Comparison | Train L | At test = L | p (Holm) | At test = 1024 | p (Holm) |")
        T.append("|---|---:|---:|---:|---:|---:|")
        for a, b in PLANNED:
            for L in lens:
                k1, k2 = f"{a}-{b}|{L}|{L}", f"{a}-{b}|{L}|1024"
                if k1 in s["paired"]:
                    p1, p2 = s["paired"][k1], s["paired"][k2]
                    T.append(f"| {SHORT[a]} − {SHORT[b]} | {L} | {ci(p1)} | {p1.get('p_holm', float('nan')):.3g} | {ci(p2)} | {p2.get('p_holm', float('nan')):.3g} |")
        T.append("")
        T.append(f"### {name}: convergence (learning rate and dropout from the sweep; steps of 4,096 tokens)\n")
        T.append("| Model | Train L | lr | dropout | Stop | Steps run (per seed) | Best at step | Train min (3 seeds) |")
        T.append("|---|---:|---:|---:|---|---|---|---:|")
        for L in lens:
            for a in ARCHS:
                c = s["convergence"].get(f"{a}|{L}")
                if c:
                    T.append(f"| {SHORT[a]} | {L} | {c['lr']:g} | {c['dropout']} | {', '.join(c['stop_reasons'])} | "
                             f"{', '.join(map(str, c['steps']))} | {', '.join(map(str, c['best_step']))} | {c['train_minutes']} |")
        T.append("")
    if old and "PTB" in summ:
        s = summ["PTB"]
        T.append("### PTB: 800-step budget (course report, seeds 42-44) vs converged (seeds 43-45), test at L\n")
        T.append("| Quantity | Train L | 800 steps | Converged |")
        T.append("|---|---:|---:|---:|")
        o = old["ptb"]
        for L in (64, 256):
            for a in ("gru_2l", "gru_1l", "tf_sin", "tf_alibi", "tf_nope"):
                if f"{a}|{L}|{L}" in o["test_ppl"] and f"{a}|{L}|{L}" in s["test_ppl"]:
                    T.append(f"| {SHORT[a]} perplexity | {L} | {fmt(o['test_ppl'][f'{a}|{L}|{L}'])} | {fmt(s['test_ppl'][f'{a}|{L}|{L}'])} |")
            for a, b, ok in (("gru_1l", "gru_2l", "paired_vs_gru_2l"), ("tf_alibi", "gru_2l", "paired_vs_gru_2l"), ("tf_alibi", "gru_1l", "paired_vs_gru_1l")):
                po, pn = o[ok].get(f"{a}|{L}|{L}"), s["paired"].get(f"{a}-{b}|{L}|{L}")
                if po and pn:
                    T.append(f"| {SHORT[a]} − {SHORT[b]} | {L} | {ci(po)} | {ci(pn)} |")
            for a in ("tf_sin", "tf_alibi", "gru_1l"):
                ro = o["extrapolation_ratio_1024"].get(f"{a}|{L}")
                if ro and f"{a}|{L}|1024" in s["test_ppl"]:
                    rn = 100 * (s["test_ppl"][f"{a}|{L}|1024"]["mean"] / s["test_ppl"][f"{a}|{L}|{L}"]["mean"] - 1)
                    T.append(f"| {SHORT[a]} change at 1,024 vs L | {L} | {ro['mean']:+.1f}% | {rn:+.1f}% |")
        T.append("")
    return "\n".join(T) + "\n"


def fig_budget(summ, old, path):
    """Test perplexity at the training length relative to GRU-2L, same model set, under three regimes."""
    import numpy as np
    archs = ["gru_1l", "tf_sin", "tf_alibi"]
    regimes = []
    if old:
        regimes.append(("PTB, 800 steps", lambda a, L: old["ptb"]["test_ppl"][f"{a}|{L}|{L}"]["mean"]))
    for n, lab in (("PTB", "PTB, converged"), ("WikiText-103 (BPE)", "WikiText-103, 6,000 steps")):
        if n in summ:
            regimes.append((lab, lambda a, L, n=n: summ[n]["test_ppl"][f"{a}|{L}|{L}"]["mean"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    w = 0.8 / len(archs)
    for ax, L in zip(axes, (64, 256)):
        for i, a in enumerate(archs):
            ys = [100 * (f(a, L) / f("gru_2l", L) - 1) for _, f in regimes]
            ax.bar(np.arange(len(regimes)) + (i - 1) * w, ys, w, color=COLORS[a], label=SHORT[a])
        ax.axhline(0, color="#16a34a", lw=1.4)
        ax.set_xticks(range(len(regimes)), [r[0].replace(", ", ",\n") for r in regimes], fontsize=8.5)
        ax.set_title(f"Trained and tested on {L}-token windows", fontsize=10)
    axes[0].set_ylabel("Test perplexity vs GRU-2L (%)")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_positions(s, L, path, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    import numpy as np
    for a in ARCHS:
        if f"{a}|{L}" not in s["buckets"]:
            continue
        # mean per-position NLL over seeds, smoothed in log-spaced bins
        g = by_key(s["_runs"])[(a, L)]
        pos = np.mean([np.array(r["test_by_eval_len"]["1024"]["pos_nll"]) for r in g.values()], axis=0)
        edges = np.unique(np.round(np.geomspace(1, 1024, 40)).astype(int))
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            xs.append(math.sqrt(lo * hi))
            ys.append(math.exp(pos[lo - 1:hi - 1].mean()))
        ax.plot(xs, ys, color=COLORS[a], lw=1.8, label=SHORT[a])
    ax.axvline(L, color="#64748b", ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
    ax.set_xlabel("Position in the test window (tokens of context + 1)")
    ax.set_ylabel("Test perplexity at that position")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    sweep = load("strengthen_sweep_ptb.json")
    summ = {}
    # selected setting per model = lowest sweep validation perplexity; PTB runs at an earlier selection are ignored
    sel = {a: min((r for r in sweep if r["arch"] == a), key=lambda r: r["best_val_ppl"]) for a in {r["arch"] for r in sweep}}
    for name, f in (("PTB", "strengthen_ptb.json"), ("WikiText-103 (BPE)", "strengthen_wt103.json")):
        runs = load(f)
        if name == "PTB" and sel:
            runs = [r for r in runs if (r["lr"], r["dropout"]) == (sel[r["arch"]]["lr"], sel[r["arch"]]["dropout"])]
        if runs:
            summ[name] = summarise(runs, name)
            summ[name]["_runs"] = runs
    # Holm over all planned comparisons at test = L and test = 1024, across datasets
    pv = {f"{n}#{k}": v["p"] for n, s in summ.items() for k, v in s["paired"].items() if "p" in v}
    for k, v in holm(pv).items():
        n, kk = k.split("#")
        summ[n]["paired"][kk]["p_holm"] = v
    old_p = DATA / "summary.json"
    old = json.loads(old_p.read_text()) if old_p.exists() else None
    (DATA / "strengthen_tables.md").write_text(tables(summ, sweep, old))
    for n, s in summ.items():
        tag = "ptb" if n == "PTB" else "wt103"
        for L in (64, 256):
            if any(k.endswith(f"|{L}") for k in s["buckets"]):
                fig_positions(s, L, FIG / f"s_{tag}_positions_L{L}.png", f"{n}, trained on {L}-token windows" + (" (converged)" if n == "PTB" else " (6,000 steps)"))
    fig_budget(summ, old, FIG / "s_budget.png")
    out = {n: {k: v for k, v in s.items() if k != "_runs"} for n, s in summ.items()}
    out["sweep"] = [{k: r[k] for k in ("arch", "lr", "dropout", "best_val_ppl", "best_step", "steps", "stop_reason", "train_time_sec")} for r in sweep]
    out["holm_family_size"] = len(pv)
    (DATA / "strengthen_summary.json").write_text(json.dumps(out, indent=1))
    print((DATA / "strengthen_tables.md").read_text())


if __name__ == "__main__":
    main()
