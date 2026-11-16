# Compact Transformer vs. GRU Across Context Lengths (Sprint A baseline and Sprint B experiments)

**Course:** Advanced Artificial Intelligence (`3000004032`, Group 1) — Atlas University  
**Student:** Hossein Babaei  
**Instructor:** Dr. Öğr. Üyesi Ali Güneş  
**Textbook Reference:** *Dive into Deep Learning* (D2L), Online Edition 1.0.3 (PyTorch track), Sections `9.3`, `9.7`, `10.2`, `11.5–11.7`

---

## 1. Overview

This repository contains the Sprint A baseline, the Sprint B experiments behind the final report (`../paper/report.md`) and the scripts that build its tables and figures, for the research question:

> **How does context length affect a compact Transformer relative to a GRU language model at matched parameter count?**

### Key Architectural & Methodological Properties
1. **Exact Parameter Matching (< 0.05% difference):**
   - With a 9,998-entry vocabulary (`<unk>`, `<eos>` and the 9,996 most frequent PTB training words; WikiText-2 is cut to the same size) and embedding dimension $d_{\text{model}} = d_{\text{embed}} = 256$ with tied input/output embeddings:
     - **2-Layer Causal Transformer (`tf_sin`, `tf_alibi`, `tf_nope`):** `4,139,520` trainable parameters (`1,580,032` non-embedding).
     - **2-Layer GRU (`gru_2l`, $d_{\text{hidden}} = 365$):** `4,137,421` trainable parameters (`1,577,933` non-embedding) — within **0.051%** (`2,099` parameters) of the Transformer.
     - **1-Layer GRU (`gru_1l`, $d_{\text{hidden}} = 574$):** `4,139,904` trainable parameters (`1,580,416` non-embedding) — within **0.009%** (`384` parameters) for depth-vs-width ablation.
2. **Causal Mask Verification (Course M6 Requirement):**
   - Perturbing tokens at sequence positions $t \ge 10$ produces **`0.0` maximum absolute logit difference** at positions $t < 10$ for both `CompactTransformerLM` and `CompactGRULM`.
3. **Positional Encoding Extension & Ablation:**
   - Compares D2L Section `11.6` **Sinusoidal** positional encoding (`tf_sin`), **ALiBi** linear attention biases (`tf_alibi`, Press et al., ICLR 2022, `arXiv:2108.12409`), and **NoPE** (`tf_nope`, no explicit positional encoding) against the recurrent **GRU** (`gru_2l`) across both in-distribution context lengths ($L_{\text{eval}} = L_{\text{train}}$) and length extrapolation ($L_{\text{eval}} > L_{\text{train}}$ up to $L = 1024$).

---

## 2. Repository Structure

Following the course M5/M6 and Sprint A layout guidelines:

```text
project/
├── README.md                        # Setup, commands, and baseline summary
├── requirements.txt                 # Pinned Python dependencies (torch, numpy, matplotlib)
├── .gitignore                       # Excludes .venv/, data/, and checkpoints
├── configs/
│   └── sprint_a.json                # Exact model hyperparameters & protocol spec
├── src/
│   ├── models.py                    # CompactTransformerLM & CompactGRULM (D2L 10.2, 11.6, 11.7)
│   ├── run_baseline.py              # Training, length-extrapolation, & quartile-PPL probe
│   ├── run_sprint_b.py              # Sprint B: constant-step PTB / WikiText-2 grids, GRU-1L ablation, 10 x 50/50 split
│   ├── analyze_sprint_b.py          # Summary JSON, Markdown tables and figures for the report
│   └── make_deck_figures.py         # Slide-size figures for the talk from the same summary JSON
└── results/
    ├── sprint_a_baseline.json       # Verified 12-run Sprint A baseline metrics on PTB
    └── sprint_b_*.json, sprint_b_*.log  # Sprint B raw results and logs
```

*(Raw corpora in `data/` and the virtual environment `.venv/` are kept out of version control per course instructions.)*

---

## 3. Reproducing the Environment & Baseline

### Hardware & Environment Used
- **Machine:** Apple M4 Pro, 24 GB Unified Memory (`macOS 27.0.1`)
- **Runtime:** Python `3.13.13`, PyTorch `2.15.0` (`mps` Metal Performance Shaders backend), NumPy `2.5.4`

### Setup
```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### Running the Sprint A Baseline Matrix
```bash
.venv/bin/python src/run_baseline.py \
  --dataset ptb \
  --epochs 5 \
  --train-lengths 64 128 256 \
  --eval-lengths 64 128 256 512 1024 \
  --archs gru_2l tf_sin tf_alibi tf_nope \
  --out results/sprint_a_baseline.json
```

---

## 4. Summary of Sprint A Baseline Results (`results/sprint_a_baseline.json`)

Trained for 5 epochs per configuration on Word Penn Treebank (`seed = 42`, `batch_size = 64`, `lr = 1e-3`, AdamW + cosine annealing):

| Architecture | Non-Emb Params | $L_{\text{train}}$ | Train Speed (tok/s) | Val PPL ($L_{\text{train}}$) | Test PPL @ $L=64$ | Test PPL @ $L=128$ | Test PPL @ $L=256$ | Test PPL @ $L=512$ | Test PPL @ $L=1024$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gru_2l` (D2L 10.2) | 1,577,933 | 64 | 64,695 | 150.97 | 143.33 | 141.45 | 140.46 | 139.72 | 139.53 |
| `tf_sin` (D2L 11.6) | 1,580,032 | 64 | 118,560 | 156.59 | 148.47 | **177.47** | **216.71** | **263.35** | **351.33** |
| `tf_alibi` (Extension) | 1,580,032 | 64 | 108,869 | **137.28** | **129.75** | **127.45** | **126.49** | **126.08** | **126.34** |
| `tf_nope` (Ablation) | 1,580,032 | 64 | 95,455 | 160.19 | 151.13 | 153.91 | 158.67 | 164.67 | 173.61 |
| `gru_2l` (D2L 10.2) | 1,577,933 | 128 | 53,989 | 185.49 | 178.06 | 176.40 | 175.46 | 174.74 | 174.56 |
| `tf_sin` (D2L 11.6) | 1,580,032 | 128 | 96,346 | 218.04 | 206.25 | 205.11 | **225.55** | **254.90** | **314.61** |
| `tf_alibi` (Extension) | 1,580,032 | 128 | 84,400 | **159.90** | **154.39** | **151.88** | **150.68** | **150.08** | **150.13** |
| `tf_nope` (Ablation) | 1,580,032 | 128 | 100,503 | 186.42 | 174.84 | 175.93 | 178.79 | 182.54 | 189.11 |
| `gru_2l` (D2L 10.2) | 1,577,933 | 256 | 41,668 | 242.73 | 233.52 | 232.08 | 231.28 | 230.60 | 230.42 |
| `tf_sin` (D2L 11.6) | 1,580,032 | 256 | 88,497 | 337.47 | 325.07 | 320.22 | 317.78 | **338.97** | **383.82** |
| `tf_alibi` (Extension) | 1,580,032 | 256 | 84,420 | **211.68** | **204.68** | **202.16** | **201.15** | **200.45** | **200.36** |
| `tf_nope` (Ablation) | 1,580,032 | 256 | 71,923 | 235.86 | 221.94 | 221.55 | 222.61 | 224.20 | 227.75 |

---

## 5. Sprint B: commands that produced the final report

All Sprint B runs use a constant budget of 800 optimizer steps × 4,096 tokens per step (batch = 4,096 / L windows), seeds 42, 43, 44. The script's `--steps` default is 900; the report runs used `--steps 800` explicitly. Run from `src/`:

```bash
cd src
../.venv/bin/python run_sprint_b.py --part ptb     --steps 800   # 4 models x L in {64,128,256,512} x 3 seeds -> results/sprint_b_ptb_const_step.json
../.venv/bin/python run_sprint_b.py --part gru1l   --steps 800   # 1-layer GRU (h=574), L in {64,...,512} -> results/sprint_b_gru_ablation.json
../.venv/bin/python run_sprint_b.py --part wt2     --steps 800   # WikiText-2, 5 models x L in {64,256}    -> results/sprint_b_wt2_const_step.json
../.venv/bin/python run_sprint_b.py --part split50 --split-steps 450  # 10 x 50/50 split of PTB train, L=128 -> results/sprint_b_split_10x50.json
../.venv/bin/python analyze_sprint_b.py   # -> ../../paper/data/summary.json, tables.md, ../../paper/figures/*.png
../../paper/build.sh                      # report.md -> report.html -> report.pdf (needs pandoc and Google Chrome)
../.venv/bin/python make_deck_figures.py  # -> ../../presentation/src/assets/fig*.png (slide figures, same summary.json)
```

The talk is built in `presentation/` with `pnpm build` (single offline HTML in `dist/`) and `pnpm pdf` (dark and light PDFs in `out/`).

A part skips runs already in its JSON file, so an interrupted part can be restarted. Logs of each part are in `results/sprint_b_*.log`. `--part kv` (a key-value recall probe, `results/sprint_b_kv_recall.json`) was found invalid in review and is not used in the report.

---

## 6. Additional experiments

Added after the course report: training to convergence, a learning-rate × dropout sweep, a GRU-2L control without inter-layer dropout (`gru_2l_nd`), RoPE (`tf_rope`), per-position loss over 1,024-token windows, and WikiText-103 with a 9,998-entry byte-level BPE vocabulary. Extra packages (`scipy`, `tokenizers`, `pyarrow`) are in `requirements.txt`. Run from `project/`:

```bash
.venv/bin/python src/prepare_wt103.py          # download WikiText-103 (raw) from Hugging Face, train BPE-9,998 -> data/wt103_bpe/
.venv/bin/python -u src/run_strengthen.py sweep  # PTB, L=128, seed 42: lr {3e-4,1e-3,3e-3} x dropout {0.2,0.4}, then neighbours of the best on lr {1e-4..3e-2} x dropout {0,0.2,0.4,0.6} until none is untried -> results/strengthen_sweep_ptb.json
.venv/bin/python -u src/run_strengthen.py ptb    # PTB, L in {64,256}, seeds 43-45, selected setting per model -> results/strengthen_ptb.json, checkpoints/
.venv/bin/python -u src/run_strengthen.py wt103 --archs gru_2l gru_1l tf_sin tf_alibi tf_rope  # 6,000 steps, PTB-selected lr, dropout 0 -> results/strengthen_wt103.json
(cd src && ../.venv/bin/python check_causality.py)  # perturbation test, all 7 models -> results/causality_check.json
.venv/bin/python src/analyze_strengthen.py     # -> ../paper/data/strengthen_summary.json, strengthen_tables.md, ../paper/figures/s_*.png
```

Training to convergence: 200 warm-up steps, then a constant learning rate halved whenever validation perplexity (every 250 steps) does not improve; stop after 3 checks without improvement or at 12,000 steps; the best checkpoint is evaluated. Each part skips runs already in its JSON file. Logs: `results/strengthen_*.log`.
