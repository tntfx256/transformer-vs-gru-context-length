"""
Sprint B Controlled Experiment Runner
Implements:
  1. ptb_const_step  : Constant 4,096 tokens/step across L_train in {64, 128, 256, 512}, 3 seeds
  2. wt2_const_step  : WikiText-2 constant 4,096 tokens/step at L_train in {64, 256}, 3 seeds
  3. gru_ablation    : 1-layer (1x574) vs 2-layer (2x365) GRU at matched ~1.58M non-emb params, 3 seeds
  4. split_10x50     : Dr. Gunes's 10x repeated 50/50 split protocol on PTB (L_train=128)
  5. kv_recall       : Synthetic key-value associative recall across distractor lengths [32..512]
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
from run_baseline import ContiguousSequenceDataset, Vocab, evaluate, load_corpus
from kv_recall import run_kv_experiment


def build_lm(arch: str, vocab_size: int, dropout: float = 0.2):
    if arch == "gru_2l":
        return CompactGRULM(vocab_size, d_embed=256, d_hidden=365, n_layers=2, dropout=dropout)
    if arch == "gru_1l":
        return CompactGRULM(vocab_size, d_embed=256, d_hidden=574, n_layers=1, dropout=dropout)
    if arch == "tf_sin":
        return CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="sinusoidal"
        )
    if arch == "tf_alibi":
        return CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="alibi"
        )
    if arch == "tf_nope":
        return CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="nope"
        )
    raise ValueError(f"Unknown arch: {arch}")


def train_const_steps(
    arch: str,
    vocab_size: int,
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    valid_ids: torch.Tensor,
    test_ids: torch.Tensor,
    train_len: int,
    eval_lengths: list[int],
    tokens_per_step: int = 4096,
    total_steps: int = 900,
    lr: float = 1e-3,
    seed: int = 42,
    device_str: str = "mps",
    eval_split_chunks: tuple[torch.Tensor, torch.Tensor] | None = None,
    val_split_chunks: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict:
    if eval_split_chunks is not None and val_split_chunks is None:
        raise ValueError("A separate validation split is required; never select on the test split")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str == "mps" and torch.backends.mps.is_available()) else "cpu")

    batch_size = max(1, tokens_per_step // train_len)
    model = build_lm(arch, vocab_size, dropout=0.2).to(device)
    pinfo = count_parameters(model)

    ds = TensorDataset(train_inputs, train_targets)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("Training dataset has fewer examples than one batch")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = min(100, total_steps // 5)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_ppl = float("inf")
    best_state = None
    history = []

    t0 = time.perf_counter()
    step = 0
    total_tokens = 0
    eval_every = max(1, total_steps // 4)

    while step < total_steps:
        for xb, yb in loader:
            if step >= total_steps:
                break
            model.train()
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            total_tokens += yb.numel()

            if step % eval_every == 0 or step == total_steps:
                if val_split_chunks is not None:
                    val_metrics = evaluate_chunks(
                        model, val_split_chunks[0], val_split_chunks[1], batch_size=max(8, batch_size), device=device
                    )
                else:
                    val_metrics = evaluate(model, valid_ids, train_len, batch_size=max(8, batch_size), device=device)
                history.append({"step": step, "val_ppl": val_metrics["ppl"]})
                if val_metrics["ppl"] < best_val_ppl:
                    best_val_ppl = val_metrics["ppl"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if torch.backends.mps.is_available() and device.type == "mps":
        torch.mps.synchronize()
    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    eval_results = {}
    if eval_split_chunks is not None:
        eval_results[str(train_len)] = evaluate_chunks(
            model, eval_split_chunks[0], eval_split_chunks[1], batch_size=max(8, batch_size), device=device
        )
    else:
        for L_eval in eval_lengths:
            eval_results[str(L_eval)] = evaluate(
                model, test_ids, seq_len=L_eval, batch_size=max(8, min(32, batch_size * 2)), device=device
            )

    return {
        "arch": arch,
        "train_len": train_len,
        "batch_size": batch_size,
        "tokens_per_step": batch_size * train_len,
        "total_steps": total_steps,
        "total_train_tokens": total_tokens,
        "seed": seed,
        "params": pinfo,
        "train_time_sec": round(train_time, 2),
        "train_tokens_per_sec": round(total_tokens / max(train_time, 1e-6), 1),
        "best_val_ppl": best_val_ppl,
        "history": history,
        "test_by_eval_len": eval_results,
    }


@torch.no_grad()
def evaluate_chunks(
    model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor, batch_size: int, device: torch.device
) -> dict:
    model.eval()
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    seq_len = inputs.size(1)
    pos_loss_sum = torch.zeros(seq_len, dtype=torch.float64)
    pos_counts = 0

    t0 = time.perf_counter()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss_mat = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none").view(
            xb.size(0), seq_len
        )
        total_loss += loss_mat.sum().item()
        total_tokens += loss_mat.numel()
        pos_loss_sum += loss_mat.sum(dim=0).cpu().to(torch.float64)
        pos_counts += xb.size(0)

    elapsed = time.perf_counter() - t0
    avg_nll = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_nll, 20.0))
    pos_nll = (pos_loss_sum / max(1, pos_counts)).numpy()
    q = max(1, seq_len // 4)
    quartiles = [float(math.exp(min(float(pos_nll[i * q : (i + 1) * q].mean()), 20.0))) for i in range(4)]
    return {
        "nll": round(avg_nll, 4),
        "ppl": round(ppl, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "quartile_ppl": [round(v, 2) for v in quartiles],
    }


def save_json(path: pathlib.Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_existing(path: pathlib.Path) -> list[dict]:
    if path.exists():
        try:
            return json.loads(path.read_text()).get("runs", [])
        except Exception:
            return []
    return []


def run_ptb_const_step(project_root: pathlib.Path, seeds: list[int], total_steps: int):
    out_path = project_root / "results/sprint_b_ptb_const_step.json"
    vocab, train_ids, valid_ids, test_ids = load_corpus(project_root / "data", "ptb")
    runs = load_existing(out_path)
    if any(r.get("total_steps") != total_steps for r in runs):
        raise ValueError(f"Existing results in {out_path} use a different step budget; choose a separate file")
    done_keys = {(r["arch"], r["train_len"], r["seed"]) for r in runs}

    archs = ["gru_2l", "tf_sin", "tf_alibi", "tf_nope"]
    train_lengths = [64, 128, 256, 512]
    eval_lengths = [64, 128, 256, 512, 1024]

    for L in train_lengths:
        ds = ContiguousSequenceDataset(train_ids, L)
        for arch in archs:
            for seed in seeds:
                if (arch, L, seed) in done_keys:
                    continue
                res = train_const_steps(
                    arch, len(vocab), ds.inputs, ds.targets, valid_ids, test_ids,
                    train_len=L, eval_lengths=eval_lengths, total_steps=total_steps, seed=seed,
                )
                print(
                    f"[PTB-CS] {arch:8s} L={L:3d} seed={seed} time={res['train_time_sec']:5.1f}s "
                    f"val={res['best_val_ppl']:6.2f} test@{L}={res['test_by_eval_len'][str(L)]['ppl']:6.2f} "
                    f"test@512={res['test_by_eval_len']['512']['ppl']:6.2f}",
                    flush=True,
                )
                runs.append(res)
                save_json(out_path, {"dataset": "ptb", "vocab_size": len(vocab), "tokens_per_step": 4096, "total_steps": total_steps, "runs": runs})


def run_wt2_const_step(project_root: pathlib.Path, seeds: list[int], total_steps: int):
    out_path = project_root / "results/sprint_b_wt2_const_step.json"
    vocab, train_ids, valid_ids, test_ids = load_corpus(project_root / "data", "wikitext2")
    runs = load_existing(out_path)
    if any(r.get("total_steps") != total_steps for r in runs):
        raise ValueError(f"Existing results in {out_path} use a different step budget; choose a separate file")
    done_keys = {(r["arch"], r["train_len"], r["seed"]) for r in runs}

    # gru_1l added 12 Nov 2026 after the PTB ablation showed it beating gru_2l (post hoc addition).
    archs = ["gru_2l", "gru_1l", "tf_sin", "tf_alibi", "tf_nope"]
    train_lengths = [64, 256]
    eval_lengths = [64, 128, 256, 512, 1024]

    for L in train_lengths:
        ds = ContiguousSequenceDataset(train_ids, L)
        for arch in archs:
            for seed in seeds:
                if (arch, L, seed) in done_keys:
                    continue
                res = train_const_steps(
                    arch, len(vocab), ds.inputs, ds.targets, valid_ids, test_ids,
                    train_len=L, eval_lengths=eval_lengths, total_steps=total_steps, seed=seed,
                )
                print(
                    f"[WT2-CS] {arch:8s} L={L:3d} seed={seed} time={res['train_time_sec']:5.1f}s "
                    f"val={res['best_val_ppl']:6.2f} test@{L}={res['test_by_eval_len'][str(L)]['ppl']:6.2f} "
                    f"test@512={res['test_by_eval_len']['512']['ppl']:6.2f}",
                    flush=True,
                )
                runs.append(res)
                save_json(out_path, {"dataset": "wikitext2", "vocab_size": len(vocab), "tokens_per_step": 4096, "total_steps": total_steps, "runs": runs})


def run_gru_ablation(project_root: pathlib.Path, seeds: list[int], total_steps: int):
    out_path = project_root / "results/sprint_b_gru_ablation.json"
    vocab, train_ids, valid_ids, test_ids = load_corpus(project_root / "data", "ptb")
    runs = load_existing(out_path)
    if any(r.get("total_steps") != total_steps for r in runs):
        raise ValueError(f"Existing results in {out_path} use a different step budget; choose a separate file")
    done_keys = {(r["arch"], r["train_len"], r["seed"]) for r in runs}

    for L in [64, 128, 256, 512]:
        ds = ContiguousSequenceDataset(train_ids, L)
        for arch in ["gru_1l"]:
            for seed in seeds:
                if (arch, L, seed) in done_keys:
                    continue
                res = train_const_steps(
                    arch, len(vocab), ds.inputs, ds.targets, valid_ids, test_ids,
                    train_len=L, eval_lengths=[64, 128, 256, 512, 1024], total_steps=total_steps, seed=seed,
                )
                print(
                    f"[GRU-1L] L={L:3d} seed={seed} time={res['train_time_sec']:5.1f}s "
                    f"val={res['best_val_ppl']:6.2f} test@{L}={res['test_by_eval_len'][str(L)]['ppl']:6.2f}",
                    flush=True,
                )
                runs.append(res)
                save_json(out_path, {"dataset": "ptb", "vocab_size": len(vocab), "tokens_per_step": 4096, "total_steps": total_steps, "runs": runs})


def run_split_10x50(project_root: pathlib.Path, n_splits: int = 10, split_steps: int = 450):
    """Dr. Ali Gunes 10 x 50/50 split protocol on PTB chunks (L=128)."""
    out_path = project_root / "results/sprint_b_split_10x50.json"
    # Exploratory repeated splits use the original training corpus only; the
    # standard validation/test sets remain untouched. Blocks have L+1 tokens
    # so neighboring examples share no token even at their boundaries.
    raw = (project_root / "data/ptb.train.txt").read_text(encoding="utf-8")
    tokens = [tok for line in raw.splitlines() if line.strip() for tok in line.strip().split() + ["<eos>"]]
    L = 128
    blocks = [tokens[i:i + L + 1] for i in range(0, len(tokens) - L, L + 1)]
    n_chunks = len(blocks)
    half = n_chunks // 2

    runs = load_existing(out_path)
    if any("split_protocol" not in r or r.get("total_steps") != split_steps for r in runs):
        raise ValueError(f"Existing results in {out_path} use a different split protocol or budget")
    done_keys = {(r["arch"], r["split_idx"]) for r in runs}
    # gru_1l added 12 Nov 2026 after the PTB ablation (post hoc addition).
    archs = ["gru_2l", "gru_1l", "tf_sin", "tf_alibi", "tf_nope"]

    for split_idx in range(n_splits):
        rng = np.random.default_rng(1000 + split_idx)
        perm = torch.from_numpy(rng.permutation(n_chunks))
        train_half, te_idx = perm[:half].tolist(), perm[half:2 * half].tolist()
        val_count = max(1, len(train_half) // 10)
        val_idx, tr_idx = train_half[:val_count], train_half[val_count:]
        vocab = Vocab([token for idx in tr_idx for token in blocks[idx]])
        def encode_blocks(indices):
            arr = torch.stack([vocab.encode(blocks[idx]) for idx in indices])
            return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()
        tr_in, tr_tg = encode_blocks(tr_idx)
        va_in, va_tg = encode_blocks(val_idx)
        te_in, te_tg = encode_blocks(te_idx)
        valid_ids = test_ids = torch.empty(0, dtype=torch.long)
        assert set(tr_idx).isdisjoint(val_idx) and set(tr_idx).isdisjoint(te_idx) and set(val_idx).isdisjoint(te_idx)

        for arch in archs:
            if (arch, split_idx) in done_keys:
                continue
            res = train_const_steps(
                arch, len(vocab), tr_in, tr_tg, valid_ids, test_ids,
                train_len=L, eval_lengths=[L], total_steps=split_steps, seed=42 + split_idx,
                eval_split_chunks=(te_in, te_tg), val_split_chunks=(va_in, va_tg),
            )
            res["split_idx"] = split_idx
            res["split_protocol"] = {"corpus": "ptb_train_only", "train_blocks": len(tr_idx), "validation_blocks": len(val_idx), "test_blocks": len(te_idx), "vocab_from": "training_blocks_only", "block_stride": L + 1}
            print(
                f"[50/50 #{split_idx:02d}] {arch:8s} time={res['train_time_sec']:4.1f}s "
                f"test_50_ppl={res['test_by_eval_len'][str(L)]['ppl']:6.2f}",
                flush=True,
            )
            runs.append(res)
            save_json(out_path, {"dataset": "ptb_train_only_50_50", "seq_len": L, "n_splits": n_splits, "steps_per_split": split_steps, "runs": runs})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="all", choices=["all", "ptb", "wt2", "gru1l", "split50", "kv"])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--split-steps", type=int, default=450)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parent.parent

    if args.part in ("all", "kv"):
        kv_out = project_root / "results/sprint_b_kv_recall.json"
        if kv_out.exists():
            raise FileExistsError(f"Refusing to overwrite existing exploratory results: {kv_out}")
        kv_runs = run_kv_experiment(seeds=args.seeds)
        save_json(kv_out, {"task": "associative_kv_recall", "runs": kv_runs})
    if args.part in ("all", "ptb"):
        run_ptb_const_step(project_root, seeds=args.seeds, total_steps=args.steps)
    if args.part in ("all", "wt2"):
        run_wt2_const_step(project_root, seeds=args.seeds, total_steps=args.steps)
    if args.part in ("all", "gru1l"):
        run_gru_ablation(project_root, seeds=args.seeds, total_steps=args.steps)
    if args.part in ("all", "split50"):
        run_split_10x50(project_root, n_splits=10, split_steps=args.split_steps)


if __name__ == "__main__":
    main()
