"""Perturbation test: changing tokens at positions >= 10 must not change logits at positions < 10."""
import json
import torch
from pathlib import Path
from run_strengthen import ARCHS, build_lm


def main():
    torch.manual_seed(0)
    out = {}
    for arch in ARCHS:
        m = build_lm(arch, 9998, 0.0).eval()
        x = torch.randint(0, 9998, (2, 128))
        y = x.clone()
        y[:, 10:] = torch.randint(0, 9998, (2, 118))
        with torch.no_grad():
            a, b = m(x), m(y)
        a = a[0] if isinstance(a, tuple) else a
        b = b[0] if isinstance(b, tuple) else b
        out[arch] = float((a[:, :10] - b[:, :10]).abs().max())
        print(f"{arch:10s} max |diff| at t<10: {out[arch]:.3g}")
    json.dump(out, open(Path(__file__).resolve().parent.parent / "results" / "causality_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
