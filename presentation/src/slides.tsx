/*
 * Advanced Artificial Intelligence (3000004032) — 15-minute project presentation.
 * Numbers: paper/data/tables.md and paper/data/summary.json (project/src/analyze_sprint_b.py);
 * figures: project/src/make_deck_figures.py. Same numbers as paper/report.md.
 */
import type { ReactNode } from "react"
import { Deck } from "./deck/Deck"
import {
  Bullets,
  Callout,
  ClosingSlide,
  DataTable,
  Figure,
  FigureSlide,
  Grid,
  Panel,
  ReferencesSlide,
  Slide,
  StatRow,
  TitleSlide,
} from "./deck/components"
import fig1 from "./assets/fig1_extrapolation.png"
import fig2 from "./assets/fig2_train_length.png"
import fig3 from "./assets/fig3_position_quartiles.png"
import fig4 from "./assets/fig4_throughput.png"
import fig5 from "./assets/fig5_wt2_extrapolation.png"
import fig6 from "./assets/fig6_split.png"

const GRU = "#16a34a"
const GRU1 = "#7c3aed"
const SIN = "#dc2626"
const ALIBI = "#0284c7"
const NOPE = "#d97706"

/** Change in perplexity on longer text: lower is better, so a fall is green and a rise is red. */
function Better({ children }: { children: ReactNode }) {
  return <span className="font-semibold text-chart-1">{children}</span>
}
function Worse({ children }: { children: ReactNode }) {
  return <span className="font-semibold text-chart-2">{children}</span>
}

function MemoryDiagram() {
  const words = ["the", "cat", "sat", "on", "the"]
  const x = (i: number) => 20 + i * 100
  const box = (y: number, color: string) =>
    words.map((w, i) => (
      <g key={`${y}-${i}`}>
        <rect
          x={x(i)}
          y={y}
          width="64"
          height="40"
          rx="8"
          fill={i === 4 ? color : "var(--card)"}
          fillOpacity={i === 4 ? 0.2 : 1}
          stroke={color}
          strokeWidth="2.5"
        />
        <text x={x(i) + 32} y={y + 26} fontSize="17" textAnchor="middle" fill="var(--foreground)">
          {w}
        </text>
      </g>
    ))
  return (
    <figure className="flex h-full w-full flex-col justify-center gap-3 rounded-xl border bg-card p-7">
      <svg viewBox="0 0 520 400" className="w-full" fontFamily="'IBM Plex Sans Condensed', sans-serif">
        <text x="20" y="34" fontSize="20" fill="var(--muted-foreground)">
          GRU: one word at a time, one running memory
        </text>
        {[0, 1, 2, 3].map((i) => (
          <line key={i} x1={x(i) + 64} y1="80" x2={x(i + 1)} y2="80" stroke={GRU} strokeWidth="3" />
        ))}
        {box(60, GRU)}
        <text x="20" y="196" fontSize="20" fill="var(--muted-foreground)">
          Transformer: looks back at every earlier word
        </text>
        {[0, 1, 2, 3].map((i) => (
          <path
            key={i}
            d={`M${x(i) + 32} 300 Q ${(x(i) + 32 + 452) / 2} ${170 + i * 30} 452 300`}
            fill="none"
            stroke={ALIBI}
            strokeWidth="2.5"
          />
        ))}
        {box(300, ALIBI)}
        <text x="260" y="382" fontSize="18" textAnchor="middle" fill="var(--muted-foreground)">
          …but it needs a separate signal for word order
        </text>
      </svg>
      <figcaption className="text-center text-[17px] text-muted-foreground">
        Two ways to remember the past while predicting the next word
      </figcaption>
    </figure>
  )
}

export default function Slides() {
  return (
    <Deck storageKey="aai-presentation-theme">
      <TitleSlide
        badge="Atlas University • MSc Computer Engineering"
        title="Small Transformer vs. GRU: Does Word-Order Encoding Decide Who Wins on Longer Text?"
        subtitle="A Parameter-Matched Study of Context Length at 4.14M Parameters"
        details={[
          ["Author", "Hossein Babaei"],
          ["Course", "Advanced Artificial Intelligence (3000004032)"],
          ["Instructor", "Dr. Öğr. Üyesi Ali Güneş"],
          ["Academic Term", "Fall 2026-2027"],
        ]}
        visual={<MemoryDiagram />}
      />

      <Slide title="The Research Question" section="Question & Motivation">
        <Callout>
          At the <strong>same small size (≈4.14M parameters)</strong>, does a Transformer beat a GRU at next-word prediction — and
          does the <strong>way the Transformer encodes word order</strong> decide the outcome, especially on text{" "}
          <strong>longer than it was trained on</strong>?
        </Callout>
        <Grid cols={2}>
          <Panel title="Why it matters">
            <Bullets
              items={[
                <>
                  Big-model results do not tell us what happens on <strong>small, cheap models</strong> (edge devices, student
                  budgets).
                </>,
                <>
                  Real inputs are often <strong>longer than the training window</strong>; a model must not break when that happens.
                </>,
              ]}
            />
          </Panel>
          <Panel title="What we measure">
            <Bullets
              items={[
                <>
                  <strong>Perplexity</strong>: how surprised the model is by the next word (lower is better).
                </>,
                <>
                  Tested on windows from <strong>64 to 1,024 words</strong>, trained on 64 to 512.
                </>,
                <>
                  On <strong>two datasets</strong> and <strong>10 random data splits</strong>.
                </>,
                <>
                  Training <strong>speed</strong> on the same laptop GPU.
                </>,
              ]}
            />
          </Panel>
        </Grid>
      </Slide>

      <Slide title="Five Models, One Size" section="Background">
        <Grid cols={2}>
          <Panel title="GRU, 2 layers × 365 (baseline)" accent={GRU}>
            Reads one word at a time and keeps a <strong>fixed-size running memory</strong>. Word order is built in, but everything
            must fit in that memory.
          </Panel>
          <Panel title="GRU, 1 wide layer × 574 (ablation)" accent={GRU1}>
            The same parameters spent on <strong>one wider memory</strong> instead of two stacked ones: does depth or width
            help more?
          </Panel>
        </Grid>
        <Grid cols={3}>
          <Panel title="Transformer + Sinusoidal" accent={SIN}>
            The textbook choice: each position gets a <strong>fixed “address”</strong>, never seen past the training window.
          </Panel>
          <Panel title="Transformer + ALiBi" accent={ALIBI}>
            No addresses. Attention to a word gets a <strong>penalty that grows with distance</strong>.
          </Panel>
          <Panel title="Transformer, NoPE" accent={NOPE}>
            <strong>No position signal at all.</strong> Order can only be inferred from the causal mask.
          </Panel>
        </Grid>
        <Callout>
          All five have <strong>4.14M parameters</strong>. Outside the shared word embeddings, the GRUs (1,577,933 and 1,580,416)
          are within <strong>0.13%</strong> of the Transformers (1,580,032). Only the way they handle the past differs.
        </Callout>
      </Slide>

      <Slide title="What Earlier Work Did" section="Related Work & Gap">
        <DataTable
          size="sm"
          head={["Study", "What it found", "What it left open"]}
          rows={[
            [
              "Press et al., ICLR 2022 (ALiBi)",
              "ALiBi lets large Transformers (up to 1.3B parameters) trained on 1,024 words handle 2,048",
              "Transformers only; no recurrent baseline",
            ],
            [
              "Haviv et al., EMNLP Findings 2022",
              "Transformers with no position signal stay competitive with standard ones",
              "No GRU; no long-text comparison against one",
            ],
            [
              "Kazemnejad et al., NeurIPS 2023",
              "On reasoning and maths tasks, NoPE generalises to longer inputs best",
              "Synthetic tasks, not word-level text",
            ],
            [
              "Wang, Cingillioglu & Pert, arXiv 2026",
              "A new tree-shaped recurrent model nearly matches ALiBi Transformers",
              "One training length (512); no standard GRU, no NoPE",
            ],
            [
              "Mucllari et al., arXiv 2025",
              "A Transformer + GRU hybrid beats a plain Transformer on PTB",
              "Very short windows (17–70); no stand-alone GRU",
            ],
            [
              "Jelassi et al., ICML 2024",
              "Transformers copy long text better than fixed-memory recurrent models",
              "Copying tasks; larger models",
            ],
          ]}
        />
        <Callout>
          <strong>Gap:</strong> no one has put a standard GRU and three Transformer variants at the <strong>same small size</strong>,
          on the <strong>same text</strong>, across <strong>several training lengths</strong> and tested them on longer text.
        </Callout>
      </Slide>

      <Slide title="Experimental Setup" section="Method">
        <Grid cols={2}>
          <Panel title="Data and models">
            <Bullets
              items={[
                <>
                  <strong>Penn Treebank</strong> and <strong>WikiText-2</strong>, word level, 9,998-entry vocabulary, standard
                  train / validation / test splits.
                </>,
                "Transformers: 2 layers, width 256, 4 heads. GRUs: 2 × 365 or 1 × 574.",
                "Same optimiser, learning rate, dropout and schedule for all; nothing tuned.",
                <>
                  Best checkpoint chosen on <strong>validation</strong>; numbers reported on <strong>test</strong>.
                </>,
              ]}
            />
          </Panel>
          <Panel title="A fair training budget">
            <Bullets
              items={[
                <>
                  <strong>800 steps × 4,096 words</strong> per run: longer windows mean fewer windows per step, not fewer
                  updates.
                </>,
                <>
                  <strong>PTB:</strong> train at 64, 128, 256, 512; test at 64 … 1,024; 3 seeds (60 runs).
                </>,
                <>
                  <strong>WikiText-2:</strong> train at 64 and 256, all five models, 3 seeds (30 runs).
                </>,
                <>
                  <strong>10 random 50/50 splits</strong> of the PTB training text (5 Nov lecture): 50 shorter runs at 128.
                </>,
              ]}
            />
          </Panel>
        </Grid>
        <StatRow
          stats={[
            { value: "4.14M", label: "parameters per model" },
            { value: "140", label: "training runs" },
            { value: "16×", label: "longest test vs. training window" },
            { value: "128 min", label: "on one laptop (Apple M4 Pro)" },
          ]}
        />
      </Slide>

      <FigureSlide
        title="Result 1: Same Length in Training and Test"
        section="Results"
        figure={
          <Figure
            src={fig2}
            alt="Test perplexity by training length"
            caption="PTB, mean of 3 seeds ± 1 SD (most bars are smaller than the markers)"
          />
        }
      >
        <Panel title="What we see">
          <Bullets
            items={[
              <>
                <strong>ALiBi beats the 2-layer GRU at every length</strong>: 140.5 vs. 157.1 at 64 words, 135.9 vs. 161.9 at 512.
              </>,
              <>
                <strong>The wide 1-layer GRU is best at 64</strong> (135.5), marginally ahead at 128 (134.8), and level with ALiBi
                at 256 and 512 (no detectable difference).
              </>,
              <>
                <strong>Sinusoidal gets worse as windows grow</strong>: 159.2 → 196.0. NoPE drifts too: 159.5 → 172.1.
              </>,
            ]}
          />
        </Panel>
      </FigureSlide>

      <FigureSlide
        title="Result 2: Test on Longer Text Than Training"
        section="Results"
        figure={<Figure src={fig1} alt="Extrapolation from 64-word training" caption="PTB, trained on 64-word windows; mean of 3 seeds ± 1 SD" />}
      >
        <Panel title="Trained on 64, tested on 1,024">
          <DataTable
            head={["Model", "@64", "@1,024", "Change"]}
            align={["left", "right", "right", "right"]}
            rows={[
              ["GRU, 2 layers", "157.1", "153.8", <Better key="c">−2%</Better>],
              ["GRU, 1 wide layer", <strong key="g">135.5</strong>, <strong key="h">132.1</strong>, <Better key="c">−3%</Better>],
              ["Sinusoidal", "159.2", "295.4", <Worse key="c">+86%</Worse>],
              ["ALiBi", "140.5", "137.4", <Better key="c">−2%</Better>],
              ["NoPE", "159.5", "180.8", <Worse key="c">+13%</Worse>],
            ]}
          />
          <p className="mt-5 text-[22px] text-muted-foreground">
            The <strong>word-order method</strong>, not “Transformer vs. GRU”, decides whether a model survives longer text.
          </p>
        </Panel>
      </FigureSlide>

      <FigureSlide
        title="Result 3: Where Inside the Window It Breaks"
        section="Results"
        figure={
          <Figure
            src={fig3}
            alt="Perplexity by position quartile"
            caption="Trained on 64, tested on 256-word windows split into four quarters; shaded = positions seen in training"
          />
        }
      >
        <Panel title="Reading the plot">
          <Bullets
            items={[
              <>
                <strong>Sinusoidal is fine on the first 64 words</strong> (160) and fails right after: 227 → 240 → 255. The failure
                starts exactly at the unseen positions.
              </>,
              <>
                <strong>ALiBi and both GRUs improve</strong> later in the window (more context helps them): ALiBi 142 → 132, wide
                GRU 136 → 129, 2-layer GRU 158 → 151.
              </>,
              <>
                <strong>NoPE</strong> jumps once past 64 words (160 → 173) and then stays roughly flat.
              </>,
            ]}
          />
        </Panel>
      </FigureSlide>

      <FigureSlide
        title="Result 4: Training Speed"
        section="Results"
        figure={<Figure src={fig4} alt="Training throughput" caption="PTB, mean training speed over 3 seeds, same laptop GPU (PyTorch MPS)" />}
      >
        <Panel title="Why it matters at small scale">
          <Bullets
            items={[
              <>
                A GRU must process words <strong>one after another</strong>; Transformers process a window{" "}
                <strong>in parallel</strong>.
              </>,
              <>
                ALiBi trains <strong>2.2× faster</strong> than the 2-layer GRU at 64 words and <strong>5.1× faster</strong> at
                512.
              </>,
              <>
                The wide GRU is faster than the 2-layer one but still runs at about <strong>half</strong> of ALiBi’s speed at 64–128
                and <strong>a third</strong> at 256–512.
              </>,
              "Single-machine timings: the size of the gap is indicative, not exact.",
            ]}
          />
        </Panel>
      </FigureSlide>

      <FigureSlide
        title="Result 5: A Second Dataset, WikiText-2"
        section="Results"
        figure={<Figure src={fig5} alt="WikiText-2 extrapolation from 64-word training" caption="WikiText-2, trained on 64-word windows; mean of 3 seeds ± 1 SD" />}
      >
        <Panel title="The same ranking">
          <DataTable
            head={["Model", "@64", "@1,024", "Change"]}
            align={["left", "right", "right", "right"]}
            rows={[
              ["GRU, 2 layers", "110.5", "107.5", <Better key="c">−3%</Better>],
              ["GRU, 1 wide layer", <strong key="g">100.5</strong>, <strong key="h">97.4</strong>, <Better key="c">−3%</Better>],
              ["Sinusoidal", "114.8", "179.7", <Worse key="c">+57%</Worse>],
              ["ALiBi", "101.7", "98.7", <Better key="c">−3%</Better>],
              ["NoPE", "114.0", "128.6", <Worse key="c">+13%</Worse>],
            ]}
          />
          <p className="mt-5 text-[22px] text-muted-foreground">
            ALiBi and the wide GRU cannot be told apart at the training length; both beat the 2-layer GRU by 9–12 points.
          </p>
        </Panel>
      </FigureSlide>

      <FigureSlide
        title="Result 6: Ten Random 50/50 Splits"
        section="Results"
        figure={
          <Figure
            src={fig6}
            alt="Difference from the 2-layer GRU over 10 splits"
            caption="PTB training text, 10 random 50/50 splits, trained at 128; paired difference with Nadeau–Bengio corrected 95% CI"
          />
        }
      >
        <Panel title="Is the ranking stable?">
          <Bullets
            items={[
              <>
                The method from the <strong>5 Nov lecture</strong>: 10 random halves for training and testing, test half never
                seen in training or checkpoint choice.
              </>,
              <>
                ALiBi beats the 2-layer GRU on <strong>10 of 10</strong> splits (−27.6); Sinusoidal loses on all 10 (+32.1).
              </>,
              <>
                The <strong>wide GRU is best on all 10</strong>: 10.7 points ahead of ALiBi (corrected CI 7.9 to 13.5).
              </>,
              "The corrected interval accounts for the overlap between splits.",
            ]}
          />
        </Panel>
      </FigureSlide>

      <Slide title="What the Results Say" section="Discussion">
        <Grid cols={3}>
          <Panel title="1. Encoding decides" accent={SIN}>
            “Transformer vs. GRU” is the wrong question on its own. With ALiBi the Transformer handles 16× longer text; with
            textbook sinusoidal it never beats even the 2-layer GRU.
          </Panel>
          <Panel title="2. Width beat depth" accent={GRU1}>
            Spending the GRU’s parameters on one wide layer gained 22–25 points on PTB. The wide GRU matches or beats ALiBi in
            accuracy on every test we ran.
          </Panel>
          <Panel title="3. Speed is ALiBi’s edge" accent={ALIBI}>
            At similar accuracy, ALiBi trains about 1.6–3× faster than the wide GRU and adds no parameters to the Transformer.
          </Panel>
        </Grid>
        <Callout>
          <strong>Recency bias helps:</strong> the models that cope with long text, both GRUs and ALiBi, favour nearby words by
          design. NoPE has no such bias and drifts on longer windows.
        </Callout>
      </Slide>

      <Slide title="Limitations" section="Discussion">
        <Grid cols={2}>
          <Panel title="What these numbers are not">
            <Bullets
              items={[
                <>
                  <strong>Not converged:</strong> every PTB run was still improving at step 800 (≈3.5 passes over the data).
                  Rankings at convergence may differ.
                </>,
                <>
                  <strong>One learning rate</strong> for all models; the planned per-model grid was not run.
                </>,
                <>
                  <strong>Small scale:</strong> 4M parameters, 3 seeds, two small English corpora.
                </>,
              ]}
            />
          </Panel>
          <Panel title="Caveats on the comparisons">
            <Bullets
              items={[
                <>
                  The 2-layer GRU has dropout between its layers; the 1-layer GRU cannot, so <strong>depth and regularisation</strong>{" "}
                  are mixed.
                </>,
                <>
                  The wide GRU was added to WikiText-2 and the splits <strong>after</strong> its PTB result (post hoc).
                </>,
                <>
                  Longer test windows give every word more context; part of the gain at 1,024 is that, not true length skill.
                </>,
              ]}
            />
          </Panel>
        </Grid>
      </Slide>

      <Slide title="Done and Still Open" section="Plan">
        <DataTable
          head={["Experiment", "Status", "Answer"]}
          rows={[
            [<strong key="1">WikiText-2, same protocol</strong>, "Done (30 runs)", "Same ranking on a second corpus."],
            [<strong key="2">1-layer vs. 2-layer GRU at equal size</strong>, "Done", "Width wins by 22–25 points on PTB."],
            [<strong key="3">10 × repeated 50/50 split</strong>, "Done (50 runs)", "ALiBi and the wide GRU beat the 2-layer GRU on 10 of 10."],
            [<strong key="4">Matched-position evaluation</strong>, "Open", "Separate length skill from extra context."],
            [<strong key="5">Key–value memory test</strong>, "Open", "Pilot dropped as invalid; needs a task without shortcuts."],
            [<strong key="6">Learning-rate grid, longer training</strong>, "Open", "Do rankings hold at convergence?"],
          ]}
        />
        <Callout>
          <strong>Written up:</strong> the project report (8 pages plus references and appendix) with all 140 runs.
        </Callout>
      </Slide>

      <ClosingSlide
        points={[
          <>
            At <strong>4.14M parameters</strong>, a Transformer with <strong>ALiBi</strong> beats a 2-layer GRU of the same size
            at every training length and trains 2–5× faster.
          </>,
          <>
            A <strong>wide 1-layer GRU</strong> matches or beats ALiBi in accuracy, but trains about 1.6–3× slower.
          </>,
          <>
            The <strong>textbook sinusoidal</strong> Transformer never beats the 2-layer GRU and nearly doubles its PTB perplexity on
            16× longer text: <strong>how word order is encoded matters as much as the architecture</strong>.
          </>,
        ]}
        contact="Hossein Babaei"
      />

      <ReferencesSlide
        refs={[
          <>
            Press, O., Smith, N. A., &amp; Lewis, M. (2022). Train Short, Test Long: Attention with Linear Biases Enables Input
            Length Extrapolation. <em>ICLR 2022</em>. arXiv:2108.12409.
          </>,
          <>
            Haviv, A., Ram, O., Press, O., Izsak, P., &amp; Levy, O. (2022). Transformer Language Models without Positional
            Encodings Still Learn Positional Information. <em>Findings of EMNLP 2022</em>. arXiv:2203.16634.
          </>,
          <>
            Kazemnejad, A., Padhi, I., Natesan Ramamurthy, K., Das, P., &amp; Reddy, S. (2023). The Impact of Positional Encoding on
            Length Generalization in Transformers. <em>NeurIPS 2023</em>. arXiv:2305.19466.
          </>,
          "Wang, Y., Cingillioglu, N., & Pert, C. (2026). Log-Depth Recurrent Language Modeling. arXiv:2609.28212.",
          "Mucllari, E., Daniels, Z., Zhang, D., & Ye, Q. (2025). Compact Recurrent Transformer with Persistent Memory. arXiv:2505.00929.",
          <>
            Jelassi, S., Brandfonbrener, D., Kakade, S. M., &amp; Malach, E. (2024). Repeat After Me: Transformers are Better than
            State Space Models at Copying. <em>ICML 2024</em>. arXiv:2402.01032.
          </>,
          <>
            Zhang, A., Lipton, Z. C., Li, M., &amp; Smola, A. J. <em>Dive into Deep Learning</em>, v1.0.3 (GRU and Transformer
            chapters). d2l.ai.
          </>,
          <>
            Merity, S., Xiong, C., Bradbury, J., &amp; Socher, R. (2016). Pointer Sentinel Mixture Models. arXiv:1609.07843.
          </>,
          <>
            Nadeau, C., &amp; Bengio, Y. (2003). Inference for the Generalization Error. <em>Machine Learning</em>, 52(3),
            239–281.
          </>,
          <>
            Marcus, M. P., Santorini, B., &amp; Marcinkiewicz, M. A. (1993). Building a Large Annotated Corpus of English: The Penn
            Treebank. <em>Computational Linguistics</em>, 19(2).
          </>,
        ]}
      />
    </Deck>
  )
}
