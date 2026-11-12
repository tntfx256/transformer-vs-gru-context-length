"""
Sprint A Baseline & Context-Length Evaluation Script
Course: Advanced Artificial Intelligence (3000004032)
Question: How does context length affect a compact Transformer relative to a GRU
          language model at matched parameter count?
"""

import argparse
import json
import math
import pathlib
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import CompactGRULM, CompactTransformerLM, count_parameters


class Vocab:
    def __init__(self, tokens: list[str], max_vocab: int = 10000):
        counts = Counter(tokens)
        specials = ["<unk>", "<eos>"]
        most_common = [w for w, _ in counts.most_common(max_vocab - len(specials)) if w not in specials]
        self.itos = specials + most_common
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.unk_idx = self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> torch.Tensor:
        return torch.tensor([self.stoi.get(t, self.unk_idx) for t in tokens], dtype=torch.long)


def load_corpus(data_dir: pathlib.Path, dataset: str = "ptb", max_vocab: int = 10000):
    if dataset == "ptb":
        files = ("ptb.train.txt", "ptb.valid.txt", "ptb.test.txt")
    elif dataset == "wikitext2":
        files = ("wt2_train.txt", "wt2_valid.txt", "wt2_test.txt")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    splits = []
    for fname in files:
        text = (data_dir / fname).read_text(encoding="utf-8")
        lines = [line.strip().split() + ["<eos>"] for line in text.splitlines() if line.strip()]
        flat = [tok for line in lines for tok in line]
        splits.append(flat)

    vocab = Vocab(splits[0], max_vocab=max_vocab)
    train_ids = vocab.encode(splits[0])
    valid_ids = vocab.encode(splits[1])
    test_ids = vocab.encode(splits[2])
    return vocab, train_ids, valid_ids, test_ids


class ContiguousSequenceDataset(Dataset):
    """Non-overlapping contiguous chunks of length L (+1 for shifted target)."""

    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        n_chunks = (len(token_ids) - 1) // seq_len
        usable = n_chunks * seq_len
        self.inputs = token_ids[:usable].view(n_chunks, seq_len)
        self.targets = token_ids[1 : usable + 1].view(n_chunks, seq_len)

    def __len__(self) -> int:
        return self.inputs.size(0)

    def __getitem__(self, idx: int):
        return self.inputs[idx], self.targets[idx]


@torch.no_grad()
def evaluate(model: nn.Module, token_ids: torch.Tensor, seq_len: int, batch_size: int, device: torch.device):
    model.eval()
    ds = ContiguousSequenceDataset(token_ids, seq_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    total_tokens = 0
    pos_loss_sum = torch.zeros(seq_len, dtype=torch.float64)
    pos_counts = 0

    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)  # (B, L, V)
        loss_matrix = F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), reduction="none"
        ).view(x.size(0), seq_len)

        total_loss += loss_matrix.sum().item()
        total_tokens += loss_matrix.numel()
        pos_loss_sum += loss_matrix.sum(dim=0).cpu().to(torch.float64)
        pos_counts += x.size(0)

    elapsed = time.perf_counter() - t0
    avg_nll = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_nll, 20.0))

    # Positionwise perplexity across 4 quartiles of the context window
    pos_nll = (pos_loss_sum / max(1, pos_counts)).numpy()
    q = max(1, seq_len // 4)
    quartiles_ppl = [
        float(math.exp(min(float(pos_nll[i * q : (i + 1) * q].mean()), 20.0))) for i in range(4)
    ]

    return {
        "nll": round(avg_nll, 4),
        "ppl": round(ppl, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "quartile_ppl": [round(v, 2) for v in quartiles_ppl],
    }


def train_and_evaluate_one(
    arch: str,
    vocab_size: int,
    train_ids: torch.Tensor,
    valid_ids: torch.Tensor,
    test_ids: torch.Tensor,
    train_len: int = 128,
    eval_lengths: list[int] = [64, 128, 256, 512],
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device_str: str = "mps",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str == "mps" and torch.backends.mps.is_available()) else "cpu")

    if arch == "gru_2l":
        model = CompactGRULM(vocab_size, d_embed=256, d_hidden=365, n_layers=2, dropout=0.2)
    elif arch == "gru_1l":
        model = CompactGRULM(vocab_size, d_embed=256, d_hidden=574, n_layers=1, dropout=0.2)
    elif arch == "tf_sin":
        model = CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=0.2, pos_encoding="sinusoidal"
        )
    elif arch == "tf_alibi":
        model = CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=0.2, pos_encoding="alibi"
        )
    elif arch == "tf_nope":
        model = CompactTransformerLM(
            vocab_size, d_model=256, n_heads=4, n_layers=2, d_ff=1024, dropout=0.2, pos_encoding="nope"
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")

    param_info = count_parameters(model)
    model.to(device)

    train_ds = ContiguousSequenceDataset(train_ids, train_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))

    best_val_ppl = float("inf")
    best_state = None
    history = []

    t_start = time.perf_counter()
    total_train_tokens = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_tokens = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            n_tok = y.numel()
            ep_loss += loss.item() * n_tok
            ep_tokens += n_tok
            total_train_tokens += n_tok

        val_metrics = evaluate(model, valid_ids, train_len, batch_size=batch_size, device=device)
        train_ppl = math.exp(min(ep_loss / ep_tokens, 20.0))
        history.append(
            {
                "epoch": epoch,
                "train_ppl": round(train_ppl, 2),
                "val_ppl": val_metrics["ppl"],
            }
        )
        if val_metrics["ppl"] < best_val_ppl:
            best_val_ppl = val_metrics["ppl"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate across context lengths (in-distribution L=train_len and extrapolation L > train_len)
    eval_results = {}
    for L_eval in eval_lengths:
        eval_results[str(L_eval)] = evaluate(
            model, test_ids, seq_len=L_eval, batch_size=max(8, batch_size // 2), device=device
        )

    return {
        "arch": arch,
        "train_len": train_len,
        "epochs": epochs,
        "seed": seed,
        "params": param_info,
        "train_time_sec": round(train_time, 2),
        "train_tokens_per_sec": round(total_train_tokens / max(train_time, 1e-6), 1),
        "best_val_ppl": best_val_ppl,
        "history": history,
        "test_by_eval_len": eval_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ptb", choices=["ptb", "wikitext2"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-lengths", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--eval-lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    parser.add_argument("--archs", nargs="+", default=["gru_2l", "tf_sin", "tf_alibi", "tf_nope"])
    parser.add_argument("--out", default="results/sprint_a_baseline.json")
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parent.parent
    vocab, train_ids, valid_ids, test_ids = load_corpus(project_root / "data", dataset=args.dataset)
    print(
        f"Loaded {args.dataset}: vocab={len(vocab)}, train={len(train_ids)}, valid={len(valid_ids)}, test={len(test_ids)}"
    )

    all_runs = []
    for train_len in args.train_lengths:
        for arch in args.archs:
            print(f"\n--- Running arch={arch} | train_len={train_len} | epochs={args.epochs} ---")
            res = train_and_evaluate_one(
                arch=arch,
                vocab_size=len(vocab),
                train_ids=train_ids,
                valid_ids=valid_ids,
                test_ids=test_ids,
                train_len=train_len,
                eval_lengths=args.eval_lengths,
                epochs=args.epochs,
            )
            print(
                f"Done {arch} (L_train={train_len}): time={res['train_time_sec']}s, "
                f"val_ppl={res['best_val_ppl']}, test@{train_len}={res['test_by_eval_len'][str(train_len)]['ppl']}, "
                f"test@512={res['test_by_eval_len']['512']['ppl']}"
            )
            all_runs.append(res)

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dataset": args.dataset, "runs": all_runs}, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
