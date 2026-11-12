# Compact Transformer vs. GRU across context lengths

Final project for Advanced Artificial Intelligence (3000004032, Group 1), Atlas University, Fall 2026.
Student: Hossein Babaei. Instructor: Dr. Öğr. Üyesi Ali Güneş.

> **How does context length affect a compact Transformer relative to a GRU language model at matched parameter count?**

Two-layer Transformers with sinusoidal, ALiBi and no positional encoding are compared with 2-layer and 1-layer GRUs of the same size (about 4.14 M parameters) on Penn Treebank and WikiText-2, trained at 64–512 tokens and tested at up to 1,024 tokens: 140 runs in total, plus a 12-run pilot.

## Contents

| Path | What it holds |
|---|---|
| [`paper/report.md`](paper/report.md) | The final report (also [`report.pdf`](paper/report.pdf) and `report.html`); `paper/data/` holds the summary JSON and tables every number is taken from, `paper/figures/` the figures |
| [`project/`](project/README.md) | Models, training and analysis scripts, the pilot config, and the raw results and logs of every run |
| [`presentation/`](presentation/) | Source of the class presentation (React, shadcn/ui, Tailwind, Vite) |
| [`assignments/`](assignments/) | The built presentation (`presentation.html`, dark and light PDFs) and its speaker script |

## Reproducing

1. **Environment** (Python 3.13, PyTorch 2.15; the runs used an Apple M4 Pro with the MPS backend):

   ```bash
   cd project
   uv venv .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   ```

2. **Data.** The corpora are not redistributed here. The runs used these files, byte-identical to the sources below:

   ```bash
   mkdir -p data
   for s in train valid test; do
     curl -fL -o data/ptb.$s.txt https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.$s.txt
     curl -fL -o data/wt2_$s.txt https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/$s.txt
   done
   ```

3. **Experiments and analysis:** the exact commands are in [`project/README.md`](project/README.md) §3 (pilot) and §5 (the runs in the report).
4. **Report:** `paper/build.sh` (needs pandoc and Google Chrome).
5. **Presentation:** in `presentation/`, `pnpm install`, then `pnpm build` (one offline HTML file in `dist/`) and `pnpm pdf` (dark and light PDFs in `out/`).
