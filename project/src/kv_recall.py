"""
Synthetic Multi-Query Associative Key-Value Recall Probe (MQAR)
Tests fixed-state capacity (Jelassi et al., 2024; Ben-Kish et al., 2025) and
positional-encoding distance generalization (Kazemnejad et al., 2023; Nevermann & Gros, 2026)
under matched non-embedding parameter budgets (~1.58M params).
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from models import CompactGRULM, CompactTransformerLM, count_parameters

VOCAB_SIZE = 256
N_KEYS = 64        # 0 .. 63
N_VALS = 64        # 64 .. 127
FILLER_LO = 128    # 128 .. 255
FILLER_HI = 256


def sample_kv_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int = 6,
    n_queries: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized MQAR batch generator of sequence length `seq_len`.
    Layout: [k0, v0, ..., k_{p-1}, v_{p-1}, filler..., qk0, qv0, ..., qk_{q-1}, qv_{q-1}]
    Loss/accuracy are evaluated strictly at the `n_queries` positions where `qk_i` predicts `qv_i`.
    """
    prefix_len = 2 * n_pairs
    tail_len = 2 * n_queries
    n_fill = seq_len - prefix_len - tail_len
    assert n_fill >= 1, f"seq_len={seq_len} too small for n_pairs={n_pairs}, n_queries={n_queries}"
    if rng is None:
        rng = np.random.default_rng()

    # Sample distinct keys per row via argsort of random floats
    rand_scores = rng.random((batch_size, N_KEYS))
    keys = np.argpartition(rand_scores, n_pairs, axis=1)[:, :n_pairs]
    vals = rng.integers(N_KEYS, N_KEYS + N_VALS, size=(batch_size, n_pairs), dtype=np.int64)

    # Pick n_queries distinct indices from [0..n_pairs-1] per row
    q_scores = rng.random((batch_size, n_pairs))
    q_sel = np.argpartition(q_scores, n_queries, axis=1)[:, :n_queries]
    row_idx = np.arange(batch_size)[:, None]
    q_keys = keys[row_idx, q_sel]
    q_vals = vals[row_idx, q_sel]

    seq = np.empty((batch_size, seq_len), dtype=np.int64)
    seq[:, 0:prefix_len:2] = keys
    seq[:, 1:prefix_len:2] = vals
    seq[:, prefix_len : prefix_len + n_fill] = rng.integers(
        FILLER_LO, FILLER_HI, size=(batch_size, n_fill), dtype=np.int64
    )
    tail_start = prefix_len + n_fill
    seq[:, tail_start::2] = q_keys
    seq[:, tail_start + 1 :: 2] = q_vals

    query_positions = np.arange(tail_start, seq_len, 2, dtype=np.int64)
    return torch.from_numpy(seq), torch.from_numpy(q_vals), torch.from_numpy(query_positions)


def build_kv_model(arch: str, dropout: float = 0.0):
    if arch == "gru_2l":
        return CompactGRULM(VOCAB_SIZE, d_embed=256, d_hidden=365, n_layers=2, dropout=dropout)
    if arch == "gru_1l":
        return CompactGRULM(VOCAB_SIZE, d_embed=256, d_hidden=574, n_layers=1, dropout=dropout)
    if arch == "tf_sin":
        m = CompactTransformerLM(
            VOCAB_SIZE, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="sinusoidal"
        )
    elif arch == "tf_alibi":
        m = CompactTransformerLM(
            VOCAB_SIZE, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="alibi"
        )
    elif arch == "tf_nope":
        m = CompactTransformerLM(
            VOCAB_SIZE, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=dropout, pos_encoding="nope"
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")
    # Match post-sqrt(d_model) embedding scale (~0.32) to PTB's V=10,000 scale (~0.22)
    torch.nn.init.normal_(m.tok_emb.weight, std=0.02)
    return m


@torch.no_grad()
def eval_kv_recall(
    model: torch.nn.Module,
    seq_len: int,
    n_pairs: int = 6,
    n_queries: int = 4,
    n_samples: int = 512,
    batch_size: int = 64,
    seed: int = 999,
    device: torch.device | None = None,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed + seq_len)
    correct = 0
    total = 0
    for _ in range(max(1, n_samples // batch_size)):
        xb, yb, qpos = sample_kv_batch(batch_size, seq_len=seq_len, n_pairs=n_pairs, n_queries=n_queries, rng=rng)
        xb = xb.to(device)
        yb = yb.to(device)
        qpos = qpos.to(device)
        logits = model(xb)[:, qpos, :]  # (B, Q, V)
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        total += yb.numel()
    return round(correct / max(1, total), 4)


def run_kv_experiment(
    archs: list[str] = ["gru_1l", "gru_2l", "tf_sin", "tf_alibi", "tf_nope"],
    seeds: list[int] = [42, 43, 44],
    train_len: int = 64,
    eval_lengths: list[int] = [32, 64, 128, 256, 512],
    n_pairs: int = 6,
    n_queries: int = 4,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1e-3,
    device_str: str = "mps",
) -> list[dict]:
    device = torch.device(device_str if (device_str == "mps" and torch.backends.mps.is_available()) else "cpu")
    results = []

    for arch in archs:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed * 1009 + 7)
            model = build_kv_model(arch, dropout=0.0).to(device)
            pinfo = count_parameters(model)

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            warmup = 100

            def lr_lambda(step: int) -> float:
                if step < warmup:
                    return float(step + 1) / float(warmup)
                prog = (step - warmup) / max(1, steps - warmup)
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

            best_val = -1.0
            best_state = None
            t0 = time.perf_counter()

            model.train()
            for step in range(1, steps + 1):
                xb, yb, qpos = sample_kv_batch(
                    batch_size, seq_len=train_len, n_pairs=n_pairs, n_queries=n_queries, rng=rng
                )
                xb = xb.to(device)
                yb = yb.to(device)
                qpos = qpos.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)[:, qpos, :]  # (B, Q, V)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                if step % 150 == 0 or step == steps:
                    val_acc = eval_kv_recall(
                        model, seq_len=train_len, n_pairs=n_pairs, n_queries=n_queries,
                        n_samples=256, seed=777, device=device,
                    )
                    if val_acc > best_val:
                        best_val = val_acc
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    model.train()

            if torch.backends.mps.is_available() and device.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            if best_state is not None:
                model.load_state_dict(best_state)

            eval_acc = {
                str(L): eval_kv_recall(
                    model, seq_len=L, n_pairs=n_pairs, n_queries=n_queries,
                    n_samples=512, seed=9000, device=device,
                )
                for L in eval_lengths
            }
            print(
                f"[KV] arch={arch:8s} seed={seed} time={dt:5.1f}s best_val@{train_len}={best_val:.3f} "
                + " ".join(f"@{L}={eval_acc[str(L)]:.3f}" for L in eval_lengths),
                flush=True,
            )
            results.append(
                {
                    "arch": arch,
                    "seed": seed,
                    "train_len": train_len,
                    "n_pairs": n_pairs,
                    "n_queries": n_queries,
                    "steps": steps,
                    "params": pinfo,
                    "train_time_sec": round(dt, 2),
                    "best_val_acc": best_val,
                    "eval_acc_by_len": eval_acc,
                }
            )
    return results
