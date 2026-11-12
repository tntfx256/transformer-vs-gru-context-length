"""Summarise every Sprint B result file into one JSON, Markdown tables and figures for the report.

Reads (whatever exists):
  results/sprint_b_ptb_const_step.json   main PTB grid (4 models x 4 train lengths x 3 seeds)
  results/sprint_b_gru_ablation.json     1-layer wide GRU (PTB, train lengths 64-512)
  results/sprint_b_wt2_const_step.json   WikiText-2 replication (train lengths 64 and 256)
  results/sprint_b_split_10x50.json      10 x repeated 50/50 split of the PTB training text
Writes:
  ../paper/data/summary.json, ../paper/data/tables.md, ../paper/figures/*.png

Uncertainty: mean, sample SD and a two-sided 95% Student-t interval over seeds (n=3, t=4.303)
or over splits (n=10, t=2.262). Paired differences use the same seed or split for both models.
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
PAPER = PROJECT.parent / "paper"
FIG = PAPER / "figures"
DATA = PAPER / "data"

# two-sided 95% Student-t critical values keyed by degrees of freedom (n - 1)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 8: 2.306, 9: 2.262, 10: 2.228}
LABELS = {
    "gru_2l": "GRU, 2 layers (h=365)",
    "gru_1l": "GRU, 1 layer (h=574)",
    "tf_sin": "Transformer + sinusoidal",
    "tf_alibi": "Transformer + ALiBi",
    "tf_nope": "Transformer, NoPE",
}
SHORT = {"gru_2l": "GRU-2L", "gru_1l": "GRU-1L", "tf_sin": "TF-Sin", "tf_alibi": "TF-ALiBi", "tf_nope": "TF-NoPE"}
COLORS = {"gru_2l": "#16a34a", "gru_1l": "#7c3aed", "tf_sin": "#dc2626", "tf_alibi": "#0284c7", "tf_nope": "#d97706"}
MARKERS = {"gru_2l": "o", "gru_1l": "v", "tf_sin": "s", "tf_alibi": "^", "tf_nope": "D"}
EVAL_LENS = [64, 128, 256, 512, 1024]


def stats(values: list[float]) -> dict:
    n = len(values)
    m = st.mean(values)
    sd = st.stdev(values) if n > 1 else 0.0
    if n > 1 and (n - 1) not in T975:
        raise ValueError(f"no t value for df={n - 1}")
    half = T975[n - 1] * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 2), "sd": round(sd, 2), "ci95": [round(m - half, 2), round(m + half, 2)]}


def load(name: str) -> dict | None:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def grid(runs: list[dict]) -> dict:
    """(arch, train_len, eval_len) -> {seed: ppl}; also throughput, quartiles, params."""
    ppl = defaultdict(dict)
    tput = defaultdict(list)
    quart = defaultdict(list)
    params = {}
    time_s = 0.0
    for r in runs:
        a, tl, s = r["arch"], r["train_len"], r["seed"]
        params[a] = r["params"]
        tput[(a, tl)].append(r["train_tokens_per_sec"])
        time_s += r["train_time_sec"]
        for le, m in r["test_by_eval_len"].items():
            ppl[(a, tl, int(le))][s] = m["ppl"]
        if "256" in r["test_by_eval_len"]:
            quart[(a, tl)].append(r["test_by_eval_len"]["256"]["quartile_ppl"])
    return {"ppl": ppl, "tput": tput, "quart": quart, "params": params, "time_s": time_s}


def summarise_grid(g: dict, archs: list[str], train_lens: list[int], ref: str = "gru_2l") -> dict:
    out = {"test_ppl": {}, "paired_vs_" + ref: {}, "extrapolation_ratio_1024": {}, "throughput": {}, "quartiles_eval256": {}}
    for a in archs:
        for tl in train_lens:
            if (a, tl, tl) not in g["ppl"]:
                continue
            for le in EVAL_LENS:
                d = g["ppl"].get((a, tl, le))
                if d:
                    out["test_ppl"][f"{a}|{tl}|{le}"] = stats(list(d.values()))
                    rd = g["ppl"].get((ref, tl, le))
                    if a != ref and rd and set(rd) == set(d):
                        out["paired_vs_" + ref][f"{a}|{tl}|{le}"] = stats([d[s] - rd[s] for s in sorted(d)])
            d_in, d_far = g["ppl"][(a, tl, tl)], g["ppl"].get((a, tl, 1024))
            if d_far:
                out["extrapolation_ratio_1024"][f"{a}|{tl}"] = stats([100 * (d_far[s] / d_in[s] - 1) for s in sorted(d_in)])
            out["throughput"][f"{a}|{tl}"] = stats(g["tput"][(a, tl)])
            if g["quart"].get((a, tl)):
                qs = g["quart"][(a, tl)]
                out["quartiles_eval256"][f"{a}|{tl}"] = [round(st.mean(q[i] for q in qs), 2) for i in range(4)]
    out["params"] = g["params"]
    out["train_minutes"] = round(g["time_s"] / 60, 1)
    return out


def fmt(s: dict) -> str:
    return f"{s['mean']:.1f} ± {s['sd']:.1f}"


def md_table(summary: dict, archs: list[str], train_lens: list[int], title: str) -> str:
    lines = [f"### {title}", "", "| Model | Train L | " + " | ".join(f"Test {le}" for le in EVAL_LENS) + " | Change 1024 vs own L |",
             "|---|---:|" + "---:|" * (len(EVAL_LENS) + 1)]
    for tl in train_lens:
        for a in archs:
            if f"{a}|{tl}|{tl}" not in summary["test_ppl"]:
                continue
            cells = [fmt(summary["test_ppl"][f"{a}|{tl}|{le}"]) if f"{a}|{tl}|{le}" in summary["test_ppl"] else "—" for le in EVAL_LENS]
            r = summary["extrapolation_ratio_1024"].get(f"{a}|{tl}")
            tail = f" | {r['mean']:+.1f}% |" if r else " | — |"
            lines.append(f"| {SHORT[a]} | {tl} | " + " | ".join(cells) + tail)
    return "\n".join(lines) + "\n"


def ci(s: dict) -> str:
    return f"{s['mean']:+.1f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}]"


def paired_table(summary: dict, archs: list[str], train_lens: list[int], name: str) -> str:
    lines = [f"### {name}: paired differences in test perplexity (mean [95% CI]; negative = lower perplexity than the reference)", "",
             "| Model | Train L | vs GRU-2L at test=L | vs GRU-2L at test=1024 | vs GRU-1L at test=L | vs GRU-1L at test=1024 |", "|---|---:|---:|---:|---:|---:|"]
    p2, p1 = summary.get("paired_vs_gru_2l", {}), summary.get("paired_vs_gru_1l", {})
    for tl in train_lens:
        for a in archs:
            if f"{a}|{tl}|{tl}" not in summary["test_ppl"]:
                continue
            cells = []
            for p in (p2, p1):
                for le in (tl, 1024):
                    s = p.get(f"{a}|{tl}|{le}")
                    cells.append(ci(s) if s else "—")
            lines.append(f"| {SHORT[a]} | {tl} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def extra_tables(summary: dict, archs: list[str], train_lens: list[int]) -> str:
    lines = ["### PTB training throughput (tokens/s, mean ± SD)", "", "| Model | " + " | ".join(f"L={tl}" for tl in train_lens) + " |",
             "|---|" + "---:|" * len(train_lens)]
    for a in archs:
        cells = [f"{summary['throughput'][f'{a}|{tl}']['mean']:,.0f} ± {summary['throughput'][f'{a}|{tl}']['sd']:,.0f}"
                 if f"{a}|{tl}" in summary["throughput"] else "—" for tl in train_lens]
        lines.append(f"| {SHORT[a]} | " + " | ".join(cells) + " |")
    lines += ["", "### PTB perplexity by quarter of a 256-token test window (models trained at L=64; mean of 3 seeds)", "",
              "| Model | Positions 1-64 | 65-128 | 129-192 | 193-256 |", "|---|---:|---:|---:|---:|"]
    for a in archs:
        q = summary["quartiles_eval256"].get(f"{a}|64")
        if q:
            lines.append(f"| {SHORT[a]} | " + " | ".join(f"{x:.1f}" for x in q) + " |")
    lines += ["", "### Parameter counts (PTB vocabulary)", "", "| Model | Total | Non-embedding | Embedding |", "|---|---:|---:|---:|"]
    for a in archs:
        p = summary["params"].get(a)
        if p:
            lines.append(f"| {SHORT[a]} | {p['total_params']:,} | {p['non_embedding_params']:,} | {p['embedding_params']:,} |")
    return "\n".join(lines) + "\n"


def fig_extrapolation(g, archs, tl, path, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for a in archs:
        if (a, tl, tl) not in g["ppl"]:
            continue
        ms = [stats(list(g["ppl"][(a, tl, le)].values())) for le in EVAL_LENS]
        ax.errorbar(EVAL_LENS, [m["mean"] for m in ms], yerr=[m["sd"] for m in ms], label=LABELS[a],
                    color=COLORS[a], marker=MARKERS[a], lw=2, ms=6, capsize=3)
    ax.axvline(tl, color="#64748b", ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(EVAL_LENS, [str(x) for x in EVAL_LENS])
    ax.set_xlabel("Test window length (tokens)")
    ax.set_ylabel("Test perplexity (lower is better)")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out: dict = {"uncertainty": "mean, sample SD, two-sided 95% Student-t interval; paired differences on the same seed/split"}
    tables = []

    ptb = load("sprint_b_ptb_const_step.json")
    abl = load("sprint_b_gru_ablation.json")
    runs = list(ptb["runs"]) + (list(abl["runs"]) if abl else [])
    g = grid(runs)
    archs = ["gru_2l", "gru_1l", "tf_sin", "tf_alibi", "tf_nope"]
    out["ptb"] = summarise_grid(g, archs, [64, 128, 256, 512])
    out["ptb"]["budget"] = {"tokens_per_step": ptb["tokens_per_step"], "steps": ptb["total_steps"]}
    out["ptb"]["n_runs"] = len(runs)
    out["ptb"]["paired_vs_gru_1l"] = summarise_grid(g, archs, [64, 128, 256, 512], ref="gru_1l")["paired_vs_gru_1l"]
    tables.append(md_table(out["ptb"], archs, [64, 128, 256, 512], "PTB test perplexity (mean ± SD over 3 seeds)"))
    tables.append(paired_table(out["ptb"], archs, [64, 128, 256, 512], "PTB"))
    ns = summarise_grid(g, ["tf_sin", "tf_nope"], [64, 128, 256, 512], ref="tf_sin")["paired_vs_tf_sin"]
    out["ptb"]["nope_minus_sin"] = ns
    tables.append("### PTB: TF-NoPE minus TF-Sin (paired, mean [95% CI])\n\n| Train L | at test=L | at test=1024 |\n|---:|---:|---:|\n"
                  + "\n".join(f"| {tl} | {ci(ns[f'tf_nope|{tl}|{tl}'])} | {ci(ns[f'tf_nope|{tl}|1024'])} |" for tl in [64, 128, 256, 512]) + "\n")
    tables.append(extra_tables(out["ptb"], archs, [64, 128, 256, 512]))
    fig_extrapolation(g, archs, 64, FIG / "ptb_extrapolation_L64.png", "PTB, trained on 64-token windows")
    fig_extrapolation(g, archs, 256, FIG / "ptb_extrapolation_L256.png", "PTB, trained on 256-token windows")

    # in-distribution vs train length
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for a in archs:
        tls = [tl for tl in [64, 128, 256, 512] if (a, tl, tl) in g["ppl"]]
        ms = [stats(list(g["ppl"][(a, tl, tl)].values())) for tl in tls]
        sparse = len(tls) < 4
        ax.errorbar(tls, [m["mean"] for m in ms], yerr=[m["sd"] for m in ms],
                    label=LABELS[a] + (" (only 64, 256)" if sparse else ""), color=COLORS[a],
                    marker=MARKERS[a], lw=1.2 if sparse else 2, ls="--" if sparse else "-", ms=6, capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512], ["64", "128", "256", "512"])
    ax.set_xlabel("Training window = test window (tokens)")
    ax.set_ylabel("Test perplexity")
    ax.set_title("PTB, same budget at every length (4,096 tokens x 800 steps)", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "ptb_train_length.png", dpi=200)
    plt.close(fig)

    # quartiles
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for a in archs:
        q = out["ptb"]["quartiles_eval256"].get(f"{a}|64")
        if q:
            ax.plot(["1-64", "65-128", "129-192", "193-256"], q, label=LABELS[a], color=COLORS[a], marker=MARKERS[a], lw=2, ms=6)
    ax.set_xlabel("Token positions inside a 256-token test window (trained at 64)")
    ax.set_ylabel("Perplexity at those positions")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "ptb_position_quartiles.png", dpi=200)
    plt.close(fig)

    wt2 = load("sprint_b_wt2_const_step.json")
    if wt2 and wt2["runs"]:
        gw = grid(wt2["runs"])
        wa = [a for a in archs if any(r["arch"] == a for r in wt2["runs"])]
        out["wt2"] = summarise_grid(gw, wa, [64, 256])
        out["wt2"]["n_runs"] = len(wt2["runs"])
        if "gru_1l" in wa:
            out["wt2"]["paired_vs_gru_1l"] = summarise_grid(gw, wa, [64, 256], ref="gru_1l")["paired_vs_gru_1l"]
        tables.append(md_table(out["wt2"], wa, [64, 256], "WikiText-2 test perplexity (mean ± SD over seeds)"))
        tables.append(paired_table(out["wt2"], wa, [64, 256], "WikiText-2"))
        if ("gru_2l", 64, 64) in gw["ppl"]:
            fig_extrapolation(gw, wa, 64, FIG / "wt2_extrapolation_L64.png", "WikiText-2, trained on 64-token windows")

    sp = load("sprint_b_split_10x50.json")
    if sp and sp["runs"]:
        by = defaultdict(dict)
        for r in sp["runs"]:
            by[r["arch"]][r["split_idx"]] = r["test_by_eval_len"][str(sp["seq_len"])]["ppl"]
        out["split_10x50"] = {"seq_len": sp["seq_len"], "steps": sp["steps_per_split"], "protocol": sp["runs"][0]["split_protocol"],
                              "test_ppl": {a: stats(list(v.values())) for a, v in by.items()}, "paired_vs_gru_2l": {}, "wins_vs_gru_2l": {}}
        ref = by.get("gru_2l", {})
        for a, v in by.items():
            common = sorted(set(v) & set(ref))
            if a != "gru_2l" and common:
                diffs = [v[i] - ref[i] for i in common]
                out["split_10x50"]["paired_vs_gru_2l"][a] = stats(diffs)
                out["split_10x50"]["wins_vs_gru_2l"][a] = f"{sum(d < 0 for d in diffs)}/{len(diffs)}"
        lines = ["### 10 x 50/50 split of the PTB training text (L=128)", "", "| Model | Splits | Mean ± SD | 95% CI | Paired diff vs GRU-2L (95% CI) | Corrected 95% CI (Nadeau-Bengio) | Splits better than GRU-2L |", "|---|---:|---:|---:|---:|---:|---:|"]
        prot = out["split_10x50"]["protocol"]
        ratio = prot["test_blocks"] / prot["train_blocks"]
        out["split_10x50"]["nb_test_train_ratio"] = round(ratio, 4)

        def nb(s: dict) -> list[float]:
            # Nadeau & Bengio (2003) corrected resampled t: var * (1/J + n_test/n_train)
            half = T975[s["n"] - 1] * s["sd"] * math.sqrt(1 / s["n"] + ratio)
            return [round(s["mean"] - half, 2), round(s["mean"] + half, 2)]

        for a in out["split_10x50"]["paired_vs_gru_2l"]:
            out["split_10x50"]["paired_vs_gru_2l"][a]["ci95_nadeau_bengio"] = nb(out["split_10x50"]["paired_vs_gru_2l"][a])
        for a in archs:
            if a in out["split_10x50"]["test_ppl"]:
                s = out["split_10x50"]["test_ppl"][a]
                p = out["split_10x50"]["paired_vs_gru_2l"].get(a)
                lines.append(f"| {SHORT[a]} | {s['n']} | {fmt(s)} | [{s['ci95'][0]:.1f}, {s['ci95'][1]:.1f}] | "
                             + (f"{p['mean']:+.1f} [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}]" if p else "—") + " | "
                             + (f"[{p['ci95_nadeau_bengio'][0]:+.1f}, {p['ci95_nadeau_bengio'][1]:+.1f}]" if p else "—") + " | "
                             + out["split_10x50"]["wins_vs_gru_2l"].get(a, "—") + " |")
        tables.append("\n".join(lines) + "\n")
        if "gru_1l" in by and "tf_alibi" in by:
            common = sorted(set(by["gru_1l"]) & set(by["tf_alibi"]))
            d = [by["tf_alibi"][i] - by["gru_1l"][i] for i in common]
            out["split_10x50"]["alibi_minus_gru_1l"] = stats(d)
            out["split_10x50"]["alibi_minus_gru_1l"]["ci95_nadeau_bengio"] = nb(out["split_10x50"]["alibi_minus_gru_1l"])
            out["split_10x50"]["alibi_better_than_gru_1l"] = f"{sum(x < 0 for x in d)}/{len(d)}"
            s = out["split_10x50"]["alibi_minus_gru_1l"]
            tables.append(f"10x50/50: TF-ALiBi − GRU-1L = {s['mean']:+.2f}, naive 95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}], "
                          f"corrected [{s['ci95_nadeau_bengio'][0]:+.2f}, {s['ci95_nadeau_bengio'][1]:+.2f}], ALiBi better on {out['split_10x50']['alibi_better_than_gru_1l']} splits\n")
        out["split_10x50"]["train_minutes"] = round(sum(r["train_time_sec"] for r in sp["runs"]) / 60, 1)
        out["split_10x50"]["n_runs"] = len(sp["runs"])

    # compute record
    lines = ["### Compute (training wall-clock, Apple M4 Pro, MPS)", "", "| Experiment | Runs | Training minutes |", "|---|---:|---:|"]
    lines.append(f"| PTB grid + GRU-1L ablation | {out['ptb']['n_runs']} | {out['ptb']['train_minutes']} |")
    if "wt2" in out:
        lines.append(f"| WikiText-2 | {out['wt2']['n_runs']} | {out['wt2']['train_minutes']} |")
    if "split_10x50" in out:
        lines.append(f"| 10x50/50 split | {out['split_10x50']['n_runs']} | {out['split_10x50']['train_minutes']} |")
    tables.append("\n".join(lines) + "\n")

    (DATA / "summary.json").write_text(json.dumps(out, indent=2))
    (DATA / "tables.md").write_text("\n".join(tables))
    print("wrote", DATA / "summary.json", DATA / "tables.md", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
