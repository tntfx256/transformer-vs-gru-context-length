"""Slide figures for the Sprint B talk, drawn from paper/data/summary.json (run analyze_sprint_b.py first).

Writes ../presentation/src/assets/fig*.png at slide size (8 x 5 in, larger fonts than the paper figures).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = pathlib.Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
SUMMARY = ROOT / "paper/data/summary.json"
OUT = ROOT / "presentation/src/assets"

ARCHS = ["gru_2l", "gru_1l", "tf_sin", "tf_alibi", "tf_nope"]
LABELS = {
    "gru_2l": "GRU, 2 layers",
    "gru_1l": "GRU, 1 wide layer",
    "tf_sin": "Transformer + Sinusoidal",
    "tf_alibi": "Transformer + ALiBi",
    "tf_nope": "Transformer, NoPE",
}
COLORS = {"gru_2l": "#16a34a", "gru_1l": "#7c3aed", "tf_sin": "#dc2626", "tf_alibi": "#0284c7", "tf_nope": "#d97706"}
MARKERS = {"gru_2l": "o", "gru_1l": "v", "tf_sin": "s", "tf_alibi": "^", "tf_nope": "D"}
TRAIN = [64, 128, 256, 512]
EVAL = [64, 128, 256, 512, 1024]


def line(ax, a, xs, ms, sds, **kw):
    ax.errorbar(xs, ms, yerr=sds, label=LABELS[a], color=COLORS[a], marker=MARKERS[a], ms=7, capsize=4, **kw)


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def extrapolation(block, tl, title, name, ylim=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for a in ARCHS:
        if f"{a}|{tl}|{tl}" not in block["test_ppl"]:
            continue
        s = [block["test_ppl"][f"{a}|{tl}|{le}"] for le in EVAL]
        line(ax, a, EVAL, [x["mean"] for x in s], [x["sd"] for x in s], lw=2.4)
    ax.axvline(tl, color="#64748b", ls="--", lw=1.2)
    log2_axis(ax, EVAL)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Test window length (tokens)")
    ax.set_ylabel("Test perplexity (lower is better)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=11)
    save(fig, name)


def main():
    d = json.loads(SUMMARY.read_text())
    ptb, wt2, split = d["ptb"], d["wt2"], d["split_10x50"]
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

    # in-distribution perplexity by training length (PTB)
    fig, ax = plt.subplots(figsize=(8, 5))
    for a in ARCHS:
        tls = [tl for tl in TRAIN if f"{a}|{tl}|{tl}" in ptb["test_ppl"]]
        s = [ptb["test_ppl"][f"{a}|{tl}|{tl}"] for tl in tls]
        sparse = len(tls) < len(TRAIN)
        lbl_kw = {"ls": "--", "lw": 1.8} if sparse else {"lw": 2.4}
        line(ax, a, tls, [x["mean"] for x in s], [x["sd"] for x in s], **lbl_kw)
    log2_axis(ax, TRAIN)
    ax.set_xlabel("Training window = test window (tokens)")
    ax.set_ylabel("Test perplexity (lower is better)")
    ax.set_title("PTB, same budget at every length (4,096 tokens x 800 steps)")
    ax.legend(frameon=False, fontsize=11)
    save(fig, "fig2_train_length.png")

    extrapolation(ptb, 64, "PTB, trained on 64-token windows, tested up to 1,024", "fig1_extrapolation.png")
    extrapolation(wt2, 64, "WikiText-2, trained on 64-token windows, tested up to 1,024", "fig5_wt2_extrapolation.png")

    # where inside a 256-token window (trained at 64)
    fig, ax = plt.subplots(figsize=(8, 5))
    qlabels = ["1-64", "65-128", "129-192", "193-256"]
    for a in ARCHS:
        q = ptb["quartiles_eval256"][f"{a}|64"]
        ax.plot(qlabels, q, label=LABELS[a], color=COLORS[a], marker=MARKERS[a], lw=2.4, ms=7)
    ax.axvspan(-0.3, 0.3, color="#94a3b8", alpha=0.15)
    ax.set_xlabel("Token positions inside a 256-token test window")
    ax.set_ylabel("Perplexity at those positions")
    ax.set_title("PTB, trained at 64: where in the window do models fail?")
    ax.legend(frameon=False, fontsize=11)
    save(fig, "fig3_position_quartiles.png")

    # training throughput
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.16
    for i, a in enumerate(ARCHS):
        xs, vals = [], []
        for j, tl in enumerate(TRAIN):
            t = ptb["throughput"].get(f"{a}|{tl}")
            if t:
                xs.append(j + (i - 2) * width)
                vals.append(t["mean"] / 1000)
        ax.bar(xs, vals, width, label=LABELS[a], color=COLORS[a])
    ax.set_xticks(range(len(TRAIN)), [str(x) for x in TRAIN])
    ax.set_xlabel("Training window length (tokens)")
    ax.set_ylabel("Training speed (thousand tokens / s)")
    ax.set_title("PTB training speed, Apple M4 Pro (MPS)")
    ax.set_ylim(0, 150)
    ax.legend(frameon=False, fontsize=10.5, ncol=2, loc="upper left")
    save(fig, "fig4_throughput.png")

    # 10 x 50/50 split: difference from GRU-2L with Nadeau-Bengio corrected 95% CI
    fig, ax = plt.subplots(figsize=(8, 5))
    others = ["gru_1l", "tf_alibi", "tf_nope", "tf_sin"]
    for k, a in enumerate(others):
        p = split["paired_vs_gru_2l"][a]
        lo, hi = p["ci95_nadeau_bengio"]
        ax.errorbar(p["mean"], k, xerr=[[p["mean"] - lo], [hi - p["mean"]]], fmt=MARKERS[a], color=COLORS[a],
                    ms=10, capsize=6, lw=2.4)
        ax.text(max(hi, 0) + 3, k, f"{p['mean']:+.1f}  [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=12)
    ax.axvline(0, color=COLORS["gru_2l"], ls="--", lw=1.8)
    ax.text(1.5, -0.45, "GRU, 2 layers = 0 (reference)", color=COLORS["gru_2l"], fontsize=12, va="center", ha="left")
    ax.set_yticks(range(len(others)), [LABELS[a] for a in others])
    ax.set_ylim(-0.6, len(others) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(-50, 105)
    ax.set_xlabel("Test perplexity minus GRU, 2 layers (negative = better)")
    ax.set_title("PTB, 10 random 50/50 splits (corrected 95% CI)")
    save(fig, "fig6_split.png")

    print("Wrote", sorted(p.name for p in OUT.glob("fig*.png")))


if __name__ == "__main__":
    main()
