---
title: "Context Length in Compact Language Models: A Parameter-Matched Comparison of GRUs and Transformers with Sinusoidal, ALiBi and No Positional Encoding"
subtitle: "Advanced Artificial Intelligence (3000004032, Group 1), final project report"
author: "Hossein Babaei, MSc Computer Engineering, Atlas University. Instructor: Dr. Öğr. Üyesi Ali Güneş"
date: "November 2026"
---

## Abstract

We ask how training and evaluation context length affect a compact causal Transformer relative to a GRU language model when both have the same number of parameters (4.14 M total, 1.58 M excluding the tied embedding).
The baseline pair is a 2-layer GRU and a 2-layer Transformer with the sinusoidal encoding of D2L §11.6; the extension replaces that encoding with ALiBi attention biases, and the ablations remove positional information altogether (NoPE) and trade GRU depth for width (one layer of 574 units instead of two of 365).
Every model trains for the same 800 steps of 4,096 tokens, so a longer window means fewer sequences per step rather than fewer updates.
On Penn Treebank (3 seeds × 4 training lengths, tested from 64 to 1,024 tokens), ALiBi has lower test perplexity than the 2-layer GRU at every training length (paired difference −16.6 to −26.0) and extrapolates as well as the GRU, while the sinusoidal Transformer degrades by 85.5 % when a model trained on 64 tokens is tested on 1,024.
The ablation changed our conclusion: the 1-layer wide GRU is 21.6 to 24.5 perplexity points better than the 2-layer GRU at every training length, beats ALiBi at a 64-token window by 5.0 (95 % CI 4.1 to 6.0), is marginally ahead at 128 and shows no detectable difference from it at 256 and 512 tokens, though it trains at a third to 60 % of ALiBi's speed.
On WikiText-2 the same ordering holds: ALiBi and the wide GRU, which cannot be told apart at the training length, both beat the 2-layer GRU by about 9 to 12 points, and the sinusoidal Transformer degrades by 56.6 % from 64 to 1,024 tokens.
All runs are short (about 3.5 passes over the training text) and the learning rate was not tuned, so the results compare architectures under one small fixed budget, not at convergence.

## 1. Question

**Research question.** How does context length affect a compact Transformer relative to a GRU language model at matched parameter count?
The topic is the instructor's suggested question 4 for this course, approved in class on 5 November 2026.
We make it concrete in three parts:

1. *In-distribution.* When the training and test windows are equal, $L \in \{64, 128, 256, 512\}$, which model has the lowest test perplexity, and how does the gap change with $L$?
2. *Extrapolation.* When a model trained on $L_\text{train}$ tokens is tested on windows up to 1,024 tokens, which models keep their perplexity and which degrade, and where in the window does the degradation occur?
3. *Ablation.* How much of the Transformer's behaviour comes from its position signal (sinusoidal vs ALiBi vs none), and how much of the GRU's comes from depth versus width?

The project proposal stated three hypotheses before the main runs: ALiBi would have lower perplexity than the 2-layer GRU at training lengths 64, 128 and 256, and the sinusoidal Transformer would need more updates to match the GRU on longer windows (H1); the sinusoidal Transformer would degrade under extrapolation, mainly in the last quarters of the window, while the GRU and ALiBi would stay stable or improve (H2); NoPE would be competitive in-distribution but lag ALiBi, and the depth/width ablation would show whether recurrent depth helps (H3). Length 512 was added after the proposal.

## 2. Related work

**Position information and length extrapolation.**
Press, Smith and Lewis [1] replace position embeddings with a fixed, head-specific linear penalty on attention scores proportional to query–key distance (ALiBi).
They report that existing position methods do not extrapolate efficiently, and that a 1.3 B-parameter ALiBi model trained on 1,024 tokens and tested on 2,048 matches the perplexity of a sinusoidal model trained on 2,048.
Haviv et al. [2] show that causal language models without any explicit position encoding remain competitive, and conjecture that the causal mask lets a model infer how many tokens precede it.
Kazemnejad et al. [3] compare five encodings, including ALiBi and NoPE, on reasoning tasks and find NoPE generalises to longer inputs better than the explicit schemes.
These studies examine Transformers only, at scales from tens of millions to billions of parameters; none compares them with a parameter-matched recurrent model.

**Recurrent versus attention models.**
Jelassi et al. [4] prove that a two-layer Transformer can copy strings of exponential length, whereas models with a fixed-size state are limited by that state, and confirm the gap empirically on copying and retrieval.
Oren et al. [5] describe decoder-only Transformers as recurrent networks with an unbounded multi-vector state, which a GRU (a single fixed vector) lacks.
Ben-Kish et al. [6] find that large recurrent language models under-use long contexts and that processing only the most relevant chunk can improve them.
Liu et al. [7] show that models use information at the start and end of a long context better than in the middle; we borrow the idea of measuring performance by position within the window.

**Small-scale comparisons.**
Mucllari et al. [8] combine a short-segment Transformer with a recurrent memory vector and evaluate on word-level PTB and WikiText-103 against a plain Transformer.
Wang, Cingillioglu and Pert [9] propose a log-depth recurrent model and compare it with ALiBi and sinusoidal Transformers, including on PTB, reporting robust length extrapolation and performance approaching ALiBi.
Neither includes a standard GRU at matched size across several training lengths, which is the comparison this report makes.

## 3. Methods

### 3.1 Models

All five models share a tied 256-dimensional input/output embedding over a 9,998-entry vocabulary (2,559,488 parameters).
Table 1 lists the parameter counts.

*Transformers* (D2L §11.7 [10]) are pre-LayerNorm causal decoders with 2 layers, $d_\text{model}=256$, 4 heads, a 1,024-unit GELU feed-forward layer, a final LayerNorm, Xavier-uniform initialisation and token embeddings scaled by $\sqrt{d_\text{model}}$.
They differ only in position information:

- **TF-Sin** (baseline) adds the fixed sinusoidal encoding of D2L §11.6, $P_{i,2j}=\sin(i/10000^{2j/d})$, $P_{i,2j+1}=\cos(i/10000^{2j/d})$, to the embeddings.
- **TF-ALiBi** (extension) adds no position vector; instead head $h$ adds $-m_h\,(i-j)$ to the score of query $i$ and key $j \le i$, with the geometric slopes $m_h \in \{2^{-2}, 2^{-4}, 2^{-6}, 2^{-8}\}$ of [1]. The bias adds no parameters.
- **TF-NoPE** (ablation) has neither; only the causal mask carries order.

*GRUs* (D2L §10.2 [10], PyTorch `nn.GRU`) feed the embedding into the recurrent layers, project the top layer's output at every position to 256 dimensions, apply LayerNorm and reuse the embedding matrix as the output layer.
Recurrent weights get orthogonal initialisation and other matrices Xavier-uniform.
**GRU-2L** (baseline) has 2 layers of 365 units; **GRU-1L** (ablation) has one layer of 574 units.
Hidden sizes were chosen to match the Transformer's parameter count: GRU-2L has 2,099 fewer parameters (0.05 % of the total), GRU-1L 384 more (0.01 %).

Table: **Table 1.** Parameter counts on the PTB vocabulary.

| Model | Total | Non-embedding |
|---|---:|---:|
| GRU-2L (2 × 365) | 4,137,421 | 1,577,933 |
| GRU-1L (1 × 574) | 4,139,904 | 1,580,416 |
| TF-Sin / TF-ALiBi / TF-NoPE | 4,139,520 | 1,580,032 |

**Why ALiBi is the extension.** The textbook Transformer cannot use positions it never saw in training, which makes extrapolation the expected failure of the baseline. ALiBi is the smallest change that targets that failure: it changes one line of the attention score, adds no parameters, and its published claim is exactly about extrapolation [1]. It also has a recency bias, which resembles the GRU's, so it tests whether that bias rather than recurrence explains any GRU advantage.

### 3.2 Data

**Penn Treebank** (PTB) [11, 12], in the preprocessed word-level version of Zaremba et al. [12]: 929,589 / 73,760 / 82,430 tokens (train / validation / test) including an end-of-sentence token. The vocabulary has 9,998 entries: `<unk>`, `<eos>` and the 9,996 most frequent training words, so two words seen once in training also map to `<unk>`.
Our copies are byte-identical (SHA-256) to the files in the `wojzaremba/lstm` repository.
**WikiText-2** [13]: 2,075,677 / 216,347 / 244,102 tokens with end-of-line tokens; we build the vocabulary the same way (9,998 entries) so the parameter count is the same as on PTB, and map the rest to `<unk>` (12.4 % of test tokens, against 5.8 % on PTB).
Our copies are byte-identical to the files in the `pytorch/examples` repository.
Perplexities on WikiText-2 are therefore not comparable with published WikiText-2 results, which use the full vocabulary (33,277 distinct words in the training text).

### 3.3 Training protocol

Each run trains for **800 optimiser steps of 4,096 tokens** each: the batch holds $4096/L$ windows of $L$ tokens (64 windows at $L=64$, 8 at $L=512$).
This *constant-step* budget is a change from the pilot runs, where a fixed number of epochs gave a model trained on 256-token windows a quarter of the updates of one trained on 64 (§6).
Training windows are consecutive non-overlapping chunks of the training text, shuffled each pass.
800 steps cover the PTB training text 3.5 times and WikiText-2 1.6 times.

All models use the same settings: AdamW [14] with learning rate $10^{-3}$ and weight decay 0.01, gradient-norm clipping at 1.0, dropout 0.2 (on the embeddings in every model; on attention weights, residual and feed-forward paths in the Transformers; on the GRU outputs and, for GRU-2L only, between the two layers), linear warm-up over 100 steps followed by cosine decay to 10 % of the peak.
None of these values was tuned.
Validation perplexity on the official validation split, at the training length, is measured four times per run (every 200 steps); the checkpoint with the lowest value is kept.

### 3.4 Evaluation

The kept checkpoint is evaluated once on the official test split, cut into non-overlapping windows of $L_\text{eval} \in \{64, 128, 256, 512, 1024\}$ tokens; the final partial window is dropped, so each length scores a slightly different subset (at least 99.4 % of test tokens).
Every window starts from an empty context: no hidden state or attention cache carries across windows, for either model family.
We report perplexity, $\exp$ of the mean token-level cross-entropy.
To locate degradation we also average the loss over each quarter of the window positions.
Throughput is training tokens per second over the training loop on an Apple M4 Pro GPU (MPS backend), including the four validation passes.

### 3.5 Experiments

- **E1, PTB grid.** 4 Transformer/GRU-2L models × $L_\text{train} \in \{64, 128, 256, 512\}$ × 3 seeds (48 runs).
- **E2, GRU depth/width ablation.** GRU-1L at $L_\text{train} \in \{64, 128, 256, 512\}$ × 3 seeds on PTB (12 runs). This ablation was planned in the proposal; the runs at 128 and 512 were added after the others had been analysed.
- **E3, WikiText-2.** All five models at $L_\text{train} \in \{64, 256\}$ × 3 seeds (30 runs).
- **E4, repeated 50/50 split.** Following the evaluation protocol presented in the 5 November lecture, the PTB *training* text is cut into 7,206 blocks of 129 tokens, randomly permuted, and split in half 10 times; one half is the test set and the other half is split 90/10 into training and validation (3,243 / 360 / 3,603 blocks). The vocabulary is built from the training blocks only, the three sets are checked to be disjoint, and the official test split is not used. The lecture's protocol uses the two halves for training and testing; we take the validation set from the training half so that checkpoint selection never sees the test half. All five models train for 450 steps at $L=128$ on each split (warm-up 90 steps, validation every 112 steps and at step 450; 50 runs). Each split builds its own vocabulary, so embedding sizes may differ slightly from Table 1. The permutation of split $k$ uses seed $1000+k$ and its training runs seed $42+k$.

Adding GRU-1L to E3 and E4 was decided after seeing its PTB results; those two parts of the GRU-1L evidence are **post hoc**.

### 3.6 Uncertainty

Seeds 42, 43 and 44 change initialisation, dropout masks and batch order; the data split is fixed.
For each configuration we report the mean and sample standard deviation over seeds.
Model comparisons are **paired**: we subtract the two models' test perplexities for the same seed (or split) and give the mean difference with a two-sided 95 % Student-$t$ interval ($t_{0.975,2}=4.303$ for 3 seeds, $t_{0.975,9}=2.262$ for 10 splits).
The 10 random splits share data, so their differences are correlated and the plain $t$ interval is too narrow; for E4 we also report the corrected resampled interval of Nadeau and Bengio [15], which inflates the variance by the factor $(1/J + n_\text{test}/n_\text{train})$ with $J=10$ and $n_\text{test}/n_\text{train}$ = 3,603 / 3,243 ≈ 1.11 (training blocks excluding validation).
Three seeds give wide intervals for anything but large effects; we read a difference as supported only when its interval excludes zero, and we did not correct for the number of comparisons.

## 4. Results

### 4.1 In-distribution: matched training and test length (E1, E2)

Table: **Table 2.** PTB test perplexity, mean ± SD over 3 seeds, training window = test window. Lower is better; bold marks the lowest at that length.

| Model | L = 64 | L = 128 | L = 256 | L = 512 |
|---|---:|---:|---:|---:|
| GRU-2L | 157.1 ± 0.5 | 157.1 ± 0.3 | 159.3 ± 0.5 | 161.9 ± 1.0 |
| GRU-1L | **135.5 ± 0.4** | **134.8 ± 0.6** | **135.5 ± 0.5** | 137.4 ± 0.6 |
| TF-Sin | 159.2 ± 1.1 | 166.9 ± 1.2 | 179.8 ± 1.9 | 196.0 ± 1.5 |
| TF-ALiBi | 140.5 ± 0.1 | 137.0 ± 0.5 | 136.1 ± 0.0 | **135.9 ± 0.7** |
| TF-NoPE | 159.5 ± 0.8 | 162.7 ± 0.4 | 167.2 ± 0.2 | 172.1 ± 0.7 |

![PTB test perplexity when training and test windows are equal, under the same 800-step budget. Error bars: SD over 3 seeds.](figures/ptb_train_length.png){width=56%}

ALiBi beats the 2-layer GRU at every length, by a margin that grows with the window: paired differences of −16.6 [−18.2, −15.1] at 64 tokens, −20.0 [−21.7, −18.4] at 128, −23.2 [−24.5, −21.8] at 256 and −26.0 [−26.7, −25.3] at 512.
H1's first part is supported, and it extends to 512.
The sinusoidal Transformer cannot be told apart from GRU-2L at 64 tokens (+2.1 [−0.0, +4.3]) but falls behind as the window grows (+9.9, +20.5 and +34.1 at 128, 256 and 512; all intervals exclude zero). Whether more updates would close that gap, as H1's second part says, was not tested: every model had the same 800 steps.
NoPE cannot be told apart from the sinusoidal model at 64 tokens (paired +0.3 [−4.3, +5.0]) and is better than it at longer windows (−4.2 [−7.8, −0.6] at 128, −23.9 [−29.3, −18.5] at 512), but trails GRU-2L at 128 tokens and beyond (+5.7, +8.0, +10.2).

**Depth versus width.** The ablation reverses what the earlier class presentation suggested.
With the same parameter count, one wide GRU layer beats two narrow ones at every length: by 21.6 [19.4, 23.9] at 64 tokens, 22.3 [21.6, 23.0] at 128, 23.8 [21.4, 26.2] at 256 and 24.5 [22.1, 26.9] at 512.
It also beats ALiBi at 64 tokens (ALiBi − GRU-1L = +5.0 [+4.1, +6.0]), is ahead at 128 by a margin at the edge of our criterion (+2.3 [+0.0, +4.5]) and cannot be told apart from it at 256 (+0.6 [−0.5, +1.7]) or 512 (−1.4 [−3.3, +0.4]).
"ALiBi is best at every length", the conclusion we presented in class from E1 alone, holds only against the 2-layer GRU.
Two caveats limit how far this can be read: the 2-layer GRU also applies dropout between its layers, which the 1-layer model has no place for, so depth and regularisation are confounded; and no run had converged (§5).

**Speed.** The Transformers process about 80,000–106,000 tokens/s at 64–256 tokens and 62,000–88,000 at 512 (Table 3).
GRU throughput falls as the window grows, because its steps are sequential: GRU-2L drops from 43,107 to 12,186 tokens/s, and ALiBi is 2.2 times faster at 64 tokens and 5.1 times faster at 512.
GRU-1L is faster than GRU-2L (51,089 to 19,924 tokens/s) but runs at 53–61 % of ALiBi's speed at 64–128 tokens and about a third at 256–512.
Timings come from one shared laptop and vary between seeds (Table 3 gives the SD); they are indicative only.

Table: **Table 3.** Training throughput on PTB, thousand tokens/s, mean ± SD over 3 seeds.

| Model | L = 64 | L = 128 | L = 256 | L = 512 |
|---|---:|---:|---:|---:|
| GRU-2L | 43.1 ± 3.6 | 41.4 ± 0.9 | 22.7 ± 0.6 | 12.2 ± 0.3 |
| GRU-1L | 51.1 ± 11.1 | 55.7 ± 1.6 | 30.0 ± 0.8 | 19.9 ± 2.0 |
| TF-Sin | 80.3 ± 3.2 | 87.5 ± 6.5 | 105.7 ± 1.0 | 88.0 ± 4.0 |
| TF-ALiBi | 96.4 ± 4.5 | 90.7 ± 8.5 | 89.5 ± 12.5 | 62.0 ± 9.7 |
| TF-NoPE | 97.6 ± 4.1 | 83.3 ± 2.3 | 79.9 ± 0.3 | 63.7 ± 2.6 |

### 4.2 Extrapolation to longer test windows (E1, E2)

![PTB test perplexity of models trained on 64-token windows, tested on windows of 64 to 1,024 tokens. Error bars: SD over 3 seeds.](figures/ptb_extrapolation_L64.png){width=56%}

Both GRUs and ALiBi improve slightly on longer test windows, by 2.1–2.5 % at 1,024 tokens (Figure 2; every length is in Table A1); the sinusoidal Transformer's perplexity rises by 85.5 % and NoPE's by 13.3 %.
The same pattern holds for every training length, shrinking as the training window approaches 1,024: trained on 512 tokens, TF-Sin rises by 9.1 % and NoPE by 2.9 %, while the GRU and ALiBi change by less than 0.3 %.
H2's main prediction is supported; its predicted location is not (see below).
A longer test window gives the average token more preceding context, which should *lower* perplexity; the small improvements of the GRUs and ALiBi are consistent with that, and so the degradation of TF-Sin and NoPE is a lower bound on their extrapolation cost.

**Where the degradation happens.** Splitting a 256-token test window into quarters (Figure 3) shows that TF-Sin trained on 64 tokens keeps its in-distribution perplexity on positions 1–64 (160.1) and degrades as soon as it reaches positions it never saw: 226.8 on positions 65–128 and 254.8 on 193–256. H2 placed the damage in the last two quarters; it starts in the second.
NoPE degrades less (160.4 to 172.5, then about 167).
The GRUs and ALiBi have their highest perplexity on the first two quarters, where context is shortest, and their lowest on the last two.

![PTB perplexity by position within a 256-token test window, for models trained on 64-token windows (mean of 3 seeds).](figures/ptb_position_quartiles.png){width=54%}

**Training on longer windows.** Comparing models at the same 1,024-token test window isolates the effect of the training length.
ALiBi barely changes (137.4, 135.1, 135.0 and 135.6 for training windows of 64, 128, 256 and 512), the sinusoidal model improves strongly (295.4 to 213.7), consistent with its having seen more positions in training, and both GRUs get *worse* (GRU-2L 153.8, 155.1, 158.3, 161.7; GRU-1L 132.1, 132.9, 134.6, 137.2).
Under a constant token budget, training either GRU on longer windows did not help it use long context; we did not test why (longer back-propagation through time and fewer windows per batch are both candidates).

### 4.3 WikiText-2 (E3)

Table: **Table 4.** WikiText-2 test perplexity, mean ± SD over 3 seeds, at the training length and at 1,024 tokens.

| Model | Train 64: test 64 | test 1,024 | Train 256: test 256 | test 1,024 |
|---|---:|---:|---:|---:|
| GRU-2L | 110.5 ± 0.8 | 107.5 ± 0.8 | 110.8 ± 1.4 | 109.9 ± 1.4 |
| GRU-1L | 100.5 ± 0.4 | 97.4 ± 0.4 | 100.2 ± 0.1 | 99.3 ± 0.1 |
| TF-Sin | 114.8 ± 0.0 | 179.7 ± 15.4 | 128.2 ± 2.7 | 153.8 ± 1.7 |
| TF-ALiBi | 101.7 ± 0.2 | 98.7 ± 0.2 | 98.6 ± 0.9 | 97.5 ± 0.9 |
| TF-NoPE | 114.0 ± 0.4 | 128.6 ± 1.5 | 119.1 ± 0.7 | 123.1 ± 0.8 |

The PTB picture repeats on a second corpus with twice the training text (1.6 passes in 800 steps).
ALiBi beats GRU-2L at both lengths (−8.8 [−10.7, −7.0] at 64 tokens, −12.2 [−17.9, −6.4] at 256), and the wide GRU again beats the deep one (−10.1 [−13.1, −7.0] and −10.6 [−14.3, −6.9]).
ALiBi and GRU-1L cannot be told apart at either training length (ALiBi − GRU-1L: +1.2 [−0.1, +2.5] at 64, −1.6 [−3.6, +0.5] at 256).
Trained on 64 tokens and tested on 1,024, the sinusoidal Transformer's perplexity rises by 56.6 % and NoPE's by 12.8 %, while both GRUs and ALiBi improve by about 3 %.
One difference from PTB: here the sinusoidal Transformer and NoPE are already worse than GRU-2L at 64 tokens (+4.2 [+2.1, +6.3] and +3.5 [+1.9, +5.1]).

### 4.4 Repeated 50/50 split (E4)

Table: **Table 5.** Repeated 50/50 split of the PTB training text, $L=128$, 10 splits. Paired differences are against GRU-2L on the same split; the corrected interval is that of Nadeau and Bengio [15].

| Model | Test perplexity, mean ± SD | vs GRU-2L, naive 95 % CI | corrected 95 % CI | Splits better than GRU-2L |
|---|---:|---:|---:|---:|
| GRU-2L | 220.0 ± 2.2 | — | — | — |
| GRU-1L | 181.7 ± 1.1 | −38.3 [−39.7, −37.0] | [−43.0, −33.6] | 10/10 |
| TF-Sin | 252.1 ± 4.2 | +32.1 [+29.1, +35.2] | [+21.5, +42.8] | 0/10 |
| TF-ALiBi | 192.4 ± 1.9 | −27.6 [−28.4, −26.8] | [−30.5, −24.7] | 10/10 |
| TF-NoPE | 214.8 ± 1.9 | −5.2 [−5.9, −4.4] | [−7.8, −2.5] | 10/10 |

With about 0.42 M training tokens and 450 steps, perplexities are much higher than in E1, but the ranking of the main comparison is unchanged: ALiBi beats GRU-2L on all 10 splits, and its advantage survives the correction.
The wide GRU is the best model here by a clear margin: ALiBi − GRU-1L is +10.7 (naive [+9.9, +11.5], corrected [+7.9, +13.5]), and GRU-1L wins on all 10 splits. Because GRU-1L was added to E4 after E2, this is post hoc evidence.
Two results differ from E1. NoPE is slightly better than GRU-2L here (−5.2, corrected [−7.8, −2.5]), whereas on the official PTB split at 128 tokens it was worse (+5.7). The sinusoidal model is worse than GRU-2L on every split.
In 40 of 50 runs the best validation came at the last check (step 450); in the other 10 it came at step 448, so these runs had not converged either.

### 4.5 Negative and null results

- GRU depth did not help (H3's ablation): the 2-layer GRU was the worse GRU in every comparison (§4.1), and training either GRU on longer windows made it worse at every test length (§4.2).
- The sinusoidal Transformer was never better than GRU-2L.
- NoPE did not reproduce the competitive in-distribution performance reported at larger scale [2], so the first half of H3 fails: it could not be told apart from TF-Sin at 64 tokens and was worse than GRU-2L at every longer window. It did lag ALiBi everywhere, as H3 predicted.
- A synthetic key–value recall probe intended to test the fixed-state limit of [4] was piloted but discarded before any comparison: a review found that the task could be solved by shortcuts and that the probe's initialisation differed from the language models'. No result from it is reported.

## 5. Limitations

**Short training.** Every one of the 60 PTB runs reached its best validation perplexity at the final check (step 800), so none had converged, and absolute perplexities are far above published PTB results.
The comparisons hold for this budget only; a model that learns faster early (ALiBi, GRU-1L) is favoured, and rankings at convergence may differ.

**No tuning.** All models share a learning rate of $10^{-3}$. The proposal promised a three-point learning-rate grid per model; it was not run. Architectures that prefer a different rate are disadvantaged by an unknown amount.

**Depth/width confound.** GRU-2L has inter-layer dropout that GRU-1L cannot have, so the ablation compares depth and regularisation together.

**Context per token.** Perplexity over longer test windows mixes extrapolation with the extra context each token receives. A matched-position comparison (scoring only the last positions of each window with a fixed amount of context) would separate the two; the quarter analysis only approximates it.

**Small scale and few seeds.** Three seeds, 4 M-parameter models and two small English corpora. Seeds vary initialisation and batch order, not data, and intervals are not corrected for multiple comparisons. Results may not transfer to larger models, subword vocabularies or other languages.

**Throughput.** Measured on one shared laptop GPU; PyTorch's MPS GRU may be slower than optimised kernels.

**Deviations from the proposal.** Seeds 42/43/44 instead of 42/1337/2026; 800 constant steps instead of 15 epochs; no learning-rate grid; WikiText-2 at two training lengths instead of four; GRU-1L added to E3 and E4 after seeing E2 (post hoc); the key–value probe dropped; E4 blocks split at random, not as contiguous halves.

## 6. Protocol history and compute

**Pilot.** The first baseline (12 runs, one seed, 5 epochs at a fixed batch of 64 windows) confounded window length with the number of updates: at 256 tokens a model got 56 updates per epoch instead of 226. The constant-step budget removes that confound. Pilot results are not compared here.

**Model selection and evaluation.** No hyperparameter was selected on any data; the validation split was used only to keep the best of four checkpoints, and test splits only for the final numbers. In E4 the test half of each split was never seen during training or checkpoint selection.

**Failed runs.** No training run crashed or produced a non-finite loss; every completed run is reported. The discarded key–value probe is described in §4.5.

**Compute.** All runs used one Apple M4 Pro laptop (PyTorch MPS backend). Training wall-clock time (including the periodic validation passes, excluding final testing) was 72.1 minutes for the 60 PTB runs (E1, E2), 32.3 for the 30 WikiText-2 runs and 23.6 for the 50 split runs: 128.0 minutes for the 140 runs reported here, plus 3.4 minutes for 5 runs of the discarded key–value probe and 12.0 minutes for the 12 pilot runs.

## 7. Ethical considerations

The datasets are public research corpora. PTB text comes from *Wall Street Journal* articles distributed by the Linguistic Data Consortium under licence [11]; we used the widely redistributed preprocessed version of [12] and do not redistribute it. WikiText-2 is Wikipedia text under a Creative Commons Attribution-ShareAlike licence [13]. Neither contains data we collected from people. Both reflect the topics, period and demographics of their sources, and the trained models would reproduce those biases; they are far too small to be deployed or misused and were not released as products. Training took about 2 hours (§6).

## 8. Contribution statement and AI assistance

**Inherited.** The GRU follows D2L §10.2 using PyTorch's `nn.GRU`; the sinusoidal encoding and the decoder block follow D2L §11.6–11.7 [10]; the ALiBi slope function is identical to the one in the authors' MIT-licensed code [1]; datasets as in §3.2.

**This project.** Choosing the question; parameter matching between the model families; the ALiBi and NoPE variants of the attention layer; the constant-step protocol; the evaluation over test lengths and window positions; the repeated-split protocol with a training-only vocabulary; the analysis and uncertainty code; all experiments.
The code is in `project/src/` (`models.py`, `run_baseline.py`, `run_sprint_b.py`, `analyze_sprint_b.py`); raw results are in `project/results/`, and every result in this report is taken from `paper/data/summary.json` and `paper/data/tables.md`, which the analysis script generates from the raw files.
`project/README.md` gives the environment (Python 3.13, PyTorch 2.15, `requirements.txt`), the exact command for each experiment and the build command for this report.

**AI assistance.** An AI assistant (JAI, a large-language-model agent) was used throughout the project: it wrote and ran the experiment and analysis scripts, checked the references against arXiv, Crossref, PMLR and the ACL Anthology, and drafted this report. The question, the choice of extension and ablations, and the final text are the author's responsibility; every result in the report was copied from the generated tables and checked against them by a separate review pass.

## References

[1] O. Press, N. A. Smith, M. Lewis. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. ICLR 2022. arXiv:2108.12409.

[2] A. Haviv, O. Ram, O. Press, P. Izsak, O. Levy. Transformer Language Models without Positional Encodings Still Learn Positional Information. Findings of EMNLP 2022. arXiv:2203.16634.

[3] A. Kazemnejad, I. Padhi, K. Natesan Ramamurthy, P. Das, S. Reddy. The Impact of Positional Encoding on Length Generalization in Transformers. NeurIPS 2023. arXiv:2305.19466.

[4] S. Jelassi, D. Brandfonbrener, S. M. Kakade, E. Malach. Repeat After Me: Transformers are Better than State Space Models at Copying. ICML 2024, PMLR 235:21502–21521. arXiv:2402.01032.

[5] M. Oren, M. Hassid, N. Yarden, Y. Adi, R. Schwartz. Transformers are Multi-State RNNs. arXiv:2401.06104, 2024.

[6] A. Ben-Kish, I. Zimerman, M. J. Mirza, L. Wolf, J. Glass. Overflow Prevention Enhances Long-Context Recurrent LLMs. arXiv:2505.07793, 2025.

[7] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang. Lost in the Middle: How Language Models Use Long Contexts. TACL 12:157–173, 2024. doi:10.1162/tacl_a_00638.

[8] E. Mucllari, Z. Daniels, D. Zhang, Q. Ye. Compact Recurrent Transformer with Persistent Memory. arXiv:2505.00929, 2025.

[9] Y. Wang, N. Cingillioglu, C. Pert. Log-Depth Recurrent Language Modeling. arXiv:2609.28212, 2026.

[10] A. Zhang, Z. C. Lipton, M. Li, A. J. Smola. Dive into Deep Learning, online edition 1.0.3, §10.2, §11.6, §11.7. https://d2l.ai. arXiv:2106.11342.

[11] M. P. Marcus, B. Santorini, M. A. Marcinkiewicz. Building a Large Annotated Corpus of English: The Penn Treebank. Computational Linguistics 19(2):313–330, 1993.

[12] W. Zaremba, I. Sutskever, O. Vinyals. Recurrent Neural Network Regularization. arXiv:1409.2329, 2014.

[13] S. Merity, C. Xiong, J. Bradbury, R. Socher. Pointer Sentinel Mixture Models. arXiv:1609.07843, 2016.

[14] I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019. arXiv:1711.05101.

[15] C. Nadeau, Y. Bengio. Inference for the Generalization Error. Machine Learning 52(3):239–281, 2003. doi:10.1023/A:1024068626366.

## Appendix A. Full PTB results

Table: **Table A1.** PTB test perplexity (mean ± SD over 3 seeds) for every training and test window, and the change from the training length to 1,024 tokens. Generated by `analyze_sprint_b.py` (`paper/data/tables.md`), which also holds the paired differences, throughput and the E3/E4 tables.

| Model | Train L | Test 64 | Test 128 | Test 256 | Test 512 | Test 1024 | Change at 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU-2L | 64 | 157.1 ± 0.5 | 155.5 ± 0.6 | 154.6 ± 0.6 | 154.0 ± 0.6 | 153.8 ± 0.6 | −2.1% |
| GRU-1L | 64 | 135.5 ± 0.4 | 133.8 ± 0.4 | 132.9 ± 0.4 | 132.3 ± 0.5 | 132.1 ± 0.5 | −2.5% |
| TF-Sin | 64 | 159.2 ± 1.1 | 186.2 ± 1.9 | 216.9 ± 8.1 | 250.4 ± 16.8 | 295.4 ± 19.3 | +85.5% |
| TF-ALiBi | 64 | 140.5 ± 0.1 | 138.4 ± 0.1 | 137.5 ± 0.1 | 137.1 ± 0.2 | 137.4 ± 0.2 | −2.2% |
| TF-NoPE | 64 | 159.5 ± 0.8 | 162.3 ± 0.8 | 166.8 ± 0.9 | 172.3 ± 1.0 | 180.8 ± 1.1 | +13.3% |
| GRU-2L | 128 | 159.0 ± 0.3 | 157.1 ± 0.3 | 156.1 ± 0.3 | 155.3 ± 0.3 | 155.1 ± 0.3 | −1.2% |
| GRU-1L | 128 | 136.7 ± 0.6 | 134.8 ± 0.6 | 133.8 ± 0.6 | 133.1 ± 0.6 | 132.9 ± 0.6 | −1.4% |
| TF-Sin | 128 | 168.9 ± 1.1 | 166.9 ± 1.2 | 190.8 ± 1.3 | 217.7 ± 7.6 | 263.0 ± 10.4 | +57.5% |
| TF-ALiBi | 128 | 139.9 ± 0.6 | 137.0 ± 0.5 | 135.8 ± 0.5 | 135.1 ± 0.5 | 135.1 ± 0.5 | −1.4% |
| TF-NoPE | 128 | 161.8 ± 0.3 | 162.7 ± 0.4 | 165.8 ± 0.3 | 170.3 ± 0.3 | 178.0 ± 0.6 | +9.3% |
| GRU-2L | 256 | 162.6 ± 0.6 | 160.4 ± 0.5 | 159.3 ± 0.5 | 158.5 ± 0.5 | 158.3 ± 0.5 | −0.6% |
| GRU-1L | 256 | 138.6 ± 0.4 | 136.6 ± 0.5 | 135.5 ± 0.5 | 134.7 ± 0.5 | 134.6 ± 0.5 | −0.7% |
| TF-Sin | 256 | 182.3 ± 1.6 | 180.4 ± 1.6 | 179.8 ± 1.9 | 200.7 ± 3.0 | 234.6 ± 9.2 | +30.5% |
| TF-ALiBi | 256 | 141.3 ± 0.0 | 137.8 ± 0.1 | 136.1 ± 0.0 | 135.2 ± 0.1 | 135.0 ± 0.1 | −0.8% |
| TF-NoPE | 256 | 165.8 ± 0.3 | 165.2 ± 0.4 | 167.2 ± 0.2 | 170.5 ± 0.1 | 177.1 ± 0.3 | +5.9% |
| GRU-2L | 512 | 166.2 ± 0.9 | 164.0 ± 1.0 | 162.7 ± 1.0 | 161.9 ± 1.0 | 161.7 ± 1.0 | −0.1% |
| GRU-1L | 512 | 141.2 ± 0.5 | 139.2 ± 0.6 | 138.1 ± 0.6 | 137.4 ± 0.6 | 137.2 ± 0.6 | −0.1% |
| TF-Sin | 512 | 198.7 ± 1.3 | 196.9 ± 1.4 | 196.2 ± 1.4 | 196.0 ± 1.5 | 213.7 ± 0.3 | +9.1% |
| TF-ALiBi | 512 | 143.2 ± 0.8 | 139.1 ± 0.8 | 137.1 ± 0.8 | 135.9 ± 0.7 | 135.6 ± 0.7 | −0.2% |
| TF-NoPE | 512 | 171.0 ± 0.8 | 169.2 ± 0.8 | 170.1 ± 0.8 | 172.1 ± 0.7 | 177.1 ± 0.5 | +2.9% |
