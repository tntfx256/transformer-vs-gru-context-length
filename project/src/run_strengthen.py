"""Experiments added after the course report to answer reviewer objections (November 2026).

  sweep  : PTB, L_train = 128, seed 42. Learning rate {3e-4, 1e-3, 3e-3} x dropout {0.2, 0.4}
           for every model, trained to convergence (plateau schedule below), then extended on
           lr {1e-4..3e-2} x dropout {0, 0.2, 0.4, 0.6} until no neighbour of the best setting is
           unevaluated. Selects one (lr, dropout) per model on validation perplexity. Seed 42 is
           not reused afterwards.
  ptb    : PTB, L_train in {64, 256}, seeds 43/44/45, each model at its selected setting,
           trained to convergence. Test windows 64..1024 plus the per-position loss over
           1,024-token windows.
  wt103  : WikiText-103 with a 9,998-entry BPE vocabulary (prepare_wt103.py), L_train in
           {64, 256}, seeds 43/44/45, fixed 6,000 steps (under one pass over the training text),
           PTB-selected learning rate, dropout 0.

Training to convergence: 4,096 tokens per step, AdamW, linear warm-up over 200 steps, then a
constant learning rate that is halved whenever validation perplexity (checked every 250 steps)
does not improve; training stops after 3 consecutive checks without improvement or at
12,000 steps. The checkpoint with the lowest validation perplexity is kept and evaluated.
Models: gru_2l, gru_2l_nd (2-layer GRU without dropout between its layers), gru_1l, tf_sin,
tf_alibi, tf_nope, tf_rope; all within 0.06% of 4.14 M parameters on a 9,998-entry vocabulary.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import CompactGRULM, CompactTransformerLM, count_parameters
from run_baseline import ContiguousSequenceDataset, load_corpus

PROJECT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
CKPT = PROJECT / "checkpoints"
ARCHS = ["gru_2l", "gru_2l_nd", "gru_1l", "tf_sin", "tf_alibi", "tf_nope", "tf_rope"]
EVAL_LENS = [64, 128, 256, 512, 1024]
TOKENS_PER_STEP = 4096


def build_lm(arch: str, vocab_size: int, dropout: float):
    if arch == "gru_2l":
        return CompactGRULM(vocab_size, d_embed=256, d_hidden=365, n_layers=2, dropout=dropout)
    if arch == "gru_2l_nd":
        return CompactGRULM(vocab_size, d_embed=256, d_hidden=365, n_layers=2, dropout=dropout, inter_layer_dropout=0.0)
    if arch == "gru_1l":
        return CompactGRULM(vocab_size, d_embed=256, d_hidden=574, n_layers=1, dropout=dropout)
    pe = {"tf_sin": "sinusoidal", "tf_alibi": "alibi", "tf_nope": "nope", "tf_rope": "rope"}[arch]
    return CompactTransformerLM(vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding=pe)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, ids: torch.Tensor, seq_len: int, dev, per_position: bool = False, max_windows: int | None = None) -> dict:
    """Non-overlapping windows of seq_len tokens, each from an empty context; last partial window dropped."""
    model.eval()
    ds = ContiguousSequenceDataset(ids, seq_len)
    inputs, targets = ds.inputs, ds.targets
    if max_windows is not None:
        inputs, targets = inputs[:max_windows], targets[:max_windows]
    bs = max(1, 16384 // seq_len)
    total, n = 0.0, 0
    pos_sum = torch.zeros(seq_len, dtype=torch.float64)
    for i in range(0, inputs.size(0), bs):
        x, y = inputs[i:i + bs].to(dev), targets[i:i + bs].to(dev)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(x.size(0), seq_len)
        total += loss.sum().item()
        n += loss.numel()
        if per_position:
            pos_sum += loss.sum(dim=0).cpu().double()
    nll = total / n
    out = {"nll": round(nll, 5), "ppl": round(math.exp(nll), 2), "tokens": n}
    if per_position:
        out["pos_nll"] = [round(v, 4) for v in (pos_sum / inputs.size(0)).tolist()]
    return out


def train(arch, vocab_size, train_ids, valid_ids, test_ids, train_len, lr, dropout, seed, *,
          mode="plateau", fixed_steps=6000, max_steps=12000, eval_every=250, patience=3,
          val_max_windows=None, save_as: str | None = None, full_eval=True) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    model = build_lm(arch, vocab_size, dropout).to(dev)
    pinfo = count_parameters(model)
    ds = ContiguousSequenceDataset(train_ids, train_len)
    bs = TOKENS_PER_STEP // train_len
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(ds.inputs, ds.targets), batch_size=bs, shuffle=True, drop_last=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = 200
    cur_lr = lr
    steps_total = max_steps if mode == "plateau" else fixed_steps

    def set_lr(step):
        if mode == "plateau":
            v = lr * (step + 1) / warmup if step < warmup else cur_lr
        else:  # fixed budget: warm-up then cosine to 10% (as in the course report)
            prog = (step - warmup) / max(1, steps_total - warmup)
            v = lr * (step + 1) / warmup if step < warmup else lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for gr in opt.param_groups:
            gr["lr"] = v

    best, best_step, best_state, bad, history = float("inf"), 0, None, 0, []
    step, t0, stop = 0, time.perf_counter(), None
    while stop is None:
        for xb, yb in loader:
            model.train()
            set_lr(step)
            xb, yb = xb.to(dev), yb.to(dev)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if not math.isfinite(loss.item()):
                stop = "non_finite_loss"
                break
            if step % eval_every == 0 or step == steps_total:
                v = evaluate(model, valid_ids, train_len, dev, max_windows=val_max_windows)["ppl"]
                history.append({"step": step, "val_ppl": v, "lr": round(opt.param_groups[0]["lr"], 7)})
                if v < best - 1e-3:
                    best, best_step, bad = v, step, 0
                    best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if mode == "plateau" and step >= warmup:
                        cur_lr *= 0.5
                if mode == "plateau" and bad >= patience:
                    stop = "plateau"
            if step >= steps_total and stop is None:
                stop = "max_steps"
            if stop:
                break
    if dev.type == "mps":
        torch.mps.synchronize()
    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    res = {
        "arch": arch, "train_len": train_len, "seed": seed, "lr": lr, "dropout": dropout, "mode": mode,
        "params": pinfo, "steps": step, "best_step": best_step, "stop_reason": stop,
        "best_val_ppl": best, "train_time_sec": round(train_time, 1),
        "train_tokens_per_sec": round(step * TOKENS_PER_STEP / train_time, 1), "history": history,
    }
    if full_eval and best_state is not None:
        res["test_by_eval_len"] = {str(le): evaluate(model, test_ids, le, dev, per_position=(le == 1024)) for le in EVAL_LENS}
    if save_as and best_state is not None:
        CKPT.mkdir(exist_ok=True)
        torch.save(best_state, CKPT / f"{save_as}.pt")
    return res


def load_runs(path):
    return json.loads(path.read_text())["runs"] if path.exists() else []


def save_runs(path, meta, runs):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**meta, "runs": runs}))
    tmp.replace(path)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def summary_line(r):
    t = r.get("test_by_eval_len", {})
    tl = str(r["train_len"])
    return (f"{r['arch']:9s} L={r['train_len']:3d} seed={r['seed']} lr={r['lr']:.0e} do={r['dropout']} steps={r['steps']} "
            f"best@{r['best_step']} ({r['stop_reason']}) val={r['best_val_ppl']:.2f} "
            f"test@L={t.get(tl, {}).get('ppl', float('nan')):.2f} test@1024={t.get('1024', {}).get('ppl', float('nan')):.2f} "
            f"time={r['train_time_sec']:.0f}s")


LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
DO_GRID = [0.0, 0.2, 0.4, 0.6]


def run_sweep(archs):
    """Initial grid lr {3e-4, 1e-3, 3e-3} x dropout {0.2, 0.4}; then, while the best setting has an
    unevaluated neighbour on LR_GRID x DO_GRID (one step in lr, dropout or both), evaluate those
    neighbours, so the selected setting is never on the edge of what was searched."""
    path = RESULTS / "strengthen_sweep_ptb.json"
    vocab, tr, va, te = load_corpus(PROJECT / "data", "ptb")
    runs = load_runs(path)

    def run(arch, lr, dropout):
        r = train(arch, len(vocab), tr, va, te, 128, lr, dropout, 42, full_eval=False)
        runs.append(r)
        save_runs(path, {"dataset": "ptb", "train_len": 128, "seed": 42, "tokens_per_step": TOKENS_PER_STEP}, runs)
        log("[sweep] " + summary_line(r))

    for arch in archs:
        done = lambda: {(r["lr"], r["dropout"]) for r in runs if r["arch"] == arch}
        for dropout in (0.2, 0.4):
            for lr in (3e-4, 1e-3, 3e-3):
                if (lr, dropout) not in done():
                    run(arch, lr, dropout)
        while True:
            b = min((r for r in runs if r["arch"] == arch), key=lambda r: r["best_val_ppl"])
            i, j = LR_GRID.index(b["lr"]), DO_GRID.index(b["dropout"])
            todo = [(LR_GRID[a], DO_GRID[c]) for a in (i - 1, i, i + 1) for c in (j - 1, j, j + 1)
                    if 0 <= a < len(LR_GRID) and 0 <= c < len(DO_GRID) and (LR_GRID[a], DO_GRID[c]) not in done()]
            if not todo:
                break
            for lr, dropout in todo:
                run(arch, lr, dropout)


def selected(arch) -> tuple[float, float]:
    runs = [r for r in load_runs(RESULTS / "strengthen_sweep_ptb.json") if r["arch"] == arch]
    if len(runs) < 6:
        raise RuntimeError(f"sweep incomplete for {arch}: {len(runs)}/6")
    # every neighbour of the selected setting must have been evaluated (run_sweep guarantees it)
    b = min(runs, key=lambda r: r["best_val_ppl"])
    return b["lr"], b["dropout"]


def run_ptb(archs, seeds, lens):
    path = RESULTS / "strengthen_ptb.json"
    vocab, tr, va, te = load_corpus(PROJECT / "data", "ptb")
    runs = load_runs(path)
    # a run counts as done only at the currently selected (lr, dropout); runs at an earlier selection stay in
    # the file and are ignored by analyze_strengthen.py
    done = {(r["arch"], r["train_len"], r["seed"], r["lr"], r["dropout"]) for r in runs}
    for L in lens:
        for arch in archs:
            lr, do = selected(arch)
            for s in seeds:
                if (arch, L, s, lr, do) in done:
                    continue
                r = train(arch, len(vocab), tr, va, te, L, lr, do, s, save_as=f"ptb_{arch}_L{L}_s{s}")
                runs.append(r)
                save_runs(path, {"dataset": "ptb", "tokens_per_step": TOKENS_PER_STEP}, runs)
                log("[ptb] " + summary_line(r))


def run_wt103(archs, seeds, lens, steps):
    path = RESULTS / "strengthen_wt103.json"
    d = PROJECT / "data" / "wt103_bpe"
    meta = json.loads((d / "meta.json").read_text())
    tr, va, te = (torch.from_numpy(np.load(d / f"{s}.npy").astype(np.int64)) for s in ("train", "valid", "test"))
    runs = load_runs(path)
    done = {(r["arch"], r["train_len"], r["seed"]) for r in runs}
    for L in lens:
        for arch in archs:
            # WikiText-103 rule, fixed before any WikiText-103 run: the PTB-selected learning rate and no
            # dropout, since 6,000 steps cover under a fifth of one pass and no text is seen twice
            lr, do = selected(arch)[0], 0.0
            for s in seeds:
                if (arch, L, s) in done:
                    continue
                r = train(arch, meta["vocab_size"], tr, va, te, L, lr, do, s, mode="fixed", fixed_steps=steps,
                          eval_every=1000, val_max_windows=None)
                runs.append(r)
                save_runs(path, {"dataset": "wikitext103_bpe", "vocab_size": meta["vocab_size"], "tokens_per_step": TOKENS_PER_STEP, "steps": steps}, runs)
                log("[wt103] " + summary_line(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["sweep", "ptb", "wt103"])
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45])
    ap.add_argument("--lens", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    if a.part == "sweep":
        run_sweep(a.archs)
    elif a.part == "ptb":
        run_ptb(a.archs, a.seeds, a.lens)
    else:
        run_wt103(a.archs, a.seeds, a.lens, a.steps)


if __name__ == "__main__":
    main()
