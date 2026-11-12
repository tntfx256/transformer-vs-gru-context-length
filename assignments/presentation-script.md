# Speaker script — Small Transformer vs. GRU (Advanced AI)

Matches `presentation.html` (16 slides). Every number comes from `paper/data/tables.md`, the same source as the project report. About 1,800 words, roughly 13–14 minutes at a calm pace.

## Title slide

Good afternoon. My name is Hossein Babaei. My project compares two kinds of language models at the same small size: a Transformer and a GRU. The question is simple: which one predicts the next word better, and does the answer depend on how the Transformer encodes word order?

The picture on the right shows the difference. The GRU reads one word at a time and carries one running memory. The Transformer looks back at every earlier word directly, but it needs a separate signal to know the order of those words.

## 1. The Research Question

At the same small size, about 4.14 million parameters, does a Transformer beat a GRU at next-word prediction? And does the way the Transformer encodes word order decide the result, especially on text longer than it was trained on?

Why does this matter? Most published results come from very large models. They do not tell us what happens with small, cheap models, the kind that run on edge devices or on a student's laptop. And in real use, inputs are often longer than the training window; a model should not break when that happens.

I measure perplexity: how surprised the model is by the next word, lower is better. I train on windows from 64 to 512 words and test on windows from 64 up to 1,024. I do this on two datasets and on ten random data splits, and I also measure training speed.

## 2. Five Models, One Size

There are five models. Two are GRUs. The baseline GRU has two layers of 365 units. It reads one word at a time and keeps a fixed-size memory. The second GRU is an ablation: the same parameters spent on one wider layer of 574 units, to see whether depth or width helps more.

The other three are the same Transformer; only the word-order method changes. Sinusoidal encoding is the textbook method: each position gets a fixed address, and positions past the training window were never seen. ALiBi uses no addresses; attention to a word gets a penalty that grows with distance. NoPE has no position signal at all; order can only come from the causal mask.

All five have 4.14 million parameters, and outside the word embeddings the GRUs are within 0.13 percent of the Transformers. So the only real difference is how each model handles the past.

## 3. What Earlier Work Did

Press and colleagues introduced ALiBi in 2022 and showed that large Transformers trained on 1,024 words can handle 2,048, but without a recurrent baseline. Haviv and colleagues showed that Transformers without a position signal still work well. Kazemnejad and colleagues found NoPE generalises best to longer inputs, but on reasoning and maths tasks, not real text.

Wang and colleagues compared a new recurrent model with ALiBi, but at one training length and without a standard GRU. Mucllari and colleagues combined a Transformer and a GRU into one model. Jelassi and colleagues showed that Transformers copy long text better than fixed-memory models.

So the gap is this: nobody has compared a standard GRU and three Transformer variants at the same small size, on the same text, across several training lengths, and then tested them on longer text.

## 4. Experimental Setup

I use Penn Treebank and WikiText-2, both at word level, with a 9,998-entry vocabulary, and their standard train, validation and test splits. I keep the best checkpoint on validation and report test numbers. All models share the same optimiser, learning rate, dropout and schedule, and nothing was tuned.

The training budget is the key point. Every run takes 800 steps of 4,096 words. A longer window means fewer windows per step, not fewer updates.

On Penn Treebank I train at 64, 128, 256 and 512 words and test from 64 to 1,024, with three seeds: 60 runs. On WikiText-2, all five models at 64 and 256, three seeds: 30 runs. And following the method from our fifth of November lecture, ten random 50-50 splits of the Penn Treebank training text, 50 shorter runs at 128 words. In total 140 runs, about two hours on one laptop.

## 5. Result 1: Same Length in Training and Test

First, training and testing at the same length. Lower is better; each point is the mean of three seeds.

ALiBi, in blue, beats the two-layer GRU at every length: 140.5 against 157.1 at 64 words, and 135.9 against 161.9 at 512.

The surprise is the wide one-layer GRU, the purple line. It is the best model at 64 words, 135.5, and slightly ahead of ALiBi at 128, though that margin is at the edge of what three seeds can show. At 256 and 512 it is level with ALiBi, with no detectable difference.

The sinusoidal Transformer, in red, gets worse as the window grows, from 159.2 to 196.0. NoPE, in orange, drifts upward too, from 159.5 to 172.1.

## 6. Result 2: Test on Longer Text Than Training

Second, text longer than training. All models are trained on 64-word windows and tested up to 1,024 words, sixteen times longer. The last column is the change in perplexity from 64 to 1,024 words: green means the model got better on the longer text, red means worse. Bold is the best score in each column.

Both GRUs and ALiBi stay stable and even improve slightly: the two-layer GRU from 157.1 to 153.8, the wide GRU from 135.5 to 132.1, ALiBi from 140.5 to 137.4. NoPE gets 13 percent worse. The sinusoidal Transformer nearly doubles, from 159.2 to 295.4, 86 percent worse.

So it is not "Transformer versus GRU" that decides whether a model survives longer text. It is the word-order method.

## 7. Result 3: Where Inside the Window It Breaks

Where does it break? Trained on 64, tested on 256-word windows split into four quarters. The grey area is the positions seen in training.

The sinusoidal Transformer is fine in the first quarter, about 160. Right after position 64 it fails: 227, then 240, then 255. The failure starts exactly where the unseen positions start.

ALiBi and both GRUs get better later in the window, because they have more context: ALiBi from 142 to 132, the wide GRU from 136 to 129, the two-layer GRU from 158 to 151. NoPE jumps once after position 64, from 160 to 173, and then stays roughly flat.

## 8. Result 4: Training Speed

A GRU must process words one after another; a Transformer processes the whole window in parallel. On the same laptop GPU, ALiBi trains 2.2 times faster than the two-layer GRU at 64 words and 5.1 times faster at 512. The wide GRU is faster than the two-layer one, but still runs at about half of ALiBi's speed at 64 and 128 words and a third at 256 and 512. These are timings on one machine, so the exact gap is indicative.

## 9. Result 5: A Second Dataset, WikiText-2

Does the ranking hold on a second corpus? Yes. Trained at 64 and tested at 1,024: both GRUs and ALiBi improve by about 3 percent, NoPE gets 13 percent worse, and the sinusoidal Transformer gets 57 percent worse, from 114.8 to 179.7.

ALiBi, 101.7, and the wide GRU, 100.5, cannot be told apart at the training length, and both beat the two-layer GRU by 9 to 12 points. One difference from Penn Treebank: here the sinusoidal Transformer and NoPE are already worse than the two-layer GRU at 64 words.

## 10. Result 6: Ten Random 50/50 Splits

Is the ranking stable across different data? I split the Penn Treebank training text in half ten times; one half is for testing and is never seen during training or checkpoint choice. The plot shows each model's difference from the two-layer GRU, with the Nadeau and Bengio corrected interval, which accounts for the overlap between splits.

ALiBi beats the two-layer GRU on all ten splits, by 27.6 points. The sinusoidal Transformer loses on all ten, by 32.1. NoPE is slightly ahead here, by 5.2. And the wide GRU is the best model on all ten splits, 10.7 points ahead of ALiBi, with a corrected interval of 7.9 to 13.5.

## 11. What the Results Say

Three conclusions.

First, the encoding decides. "Transformer or GRU?" is the wrong question on its own. With ALiBi, the Transformer handles sixteen-times-longer text; with the textbook sinusoidal encoding, it never beats even the two-layer GRU.

Second, width beat depth. Spending the GRU's parameters on one wide layer gained 22 to 25 points on Penn Treebank, and the wide GRU matches or beats ALiBi in accuracy in every test I ran.

Third, speed is ALiBi's edge. At similar accuracy, ALiBi trains about 1.6 to 3 times faster than the wide GRU, and it adds no parameters.

Behind all of this is recency bias: the models that cope with long text, both GRUs and ALiBi, favour nearby words by design. NoPE has no such bias, and it drifts.

## 12. Limitations

The runs are short: every Penn Treebank run was still improving at step 800, about three and a half passes over the data, so rankings at convergence may differ. All models share one learning rate; the planned per-model grid was not run. And the scale is small: 4 million parameters, three seeds, two small English corpora.

There are also caveats on the comparisons. The two-layer GRU has dropout between its layers, which a one-layer GRU cannot have, so depth and regularisation are mixed. I added the wide GRU to WikiText-2 and the splits after seeing its Penn Treebank result, so that part is post hoc. And a longer test window gives every word more context, so part of the gain at 1,024 words is that, not true length skill.

## 13. Done and Still Open

Three experiments from my plan are done: WikiText-2, the one-layer versus two-layer GRU, and the ten random splits. Three remain open: a matched-position evaluation to separate length skill from extra context; a key–value memory test, because my pilot could be solved by shortcuts and I dropped it; and a learning-rate grid with longer training, to see whether the rankings hold at convergence. The project report covers all 140 runs.

## 14. Conclusion

To conclude. At 4.14 million parameters, a Transformer with ALiBi beats a two-layer GRU of the same size at every training length and trains two to five times faster. A wide one-layer GRU matches or beats ALiBi in accuracy, but trains about 1.6 to 3 times slower. And the textbook sinusoidal Transformer never beats the two-layer GRU, and on Penn Treebank it nearly doubles its perplexity on text sixteen times longer. So for small models, how word order is encoded matters as much as the architecture itself.

Thank you. I am happy to take your questions.

## References slide

(Leave it on screen during questions; nothing to say.)
