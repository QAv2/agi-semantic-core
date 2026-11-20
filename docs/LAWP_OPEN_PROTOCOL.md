# Law P — the Open Block: Dictionary-Free, the Model's Own Weights

**Suite** `law-p-zero-bit` v2.1.0-open · built 2026-11-20 (Opus 5.5, at Joe's proposal the same day) ·
notebook `colab/LAW_P_OPEN_UI.ipynb` · companion to `docs/LAWP_PROTOCOL.md`, which still holds for
everything this page does not change · status: **flown 2026-11-20, Mode B registered block `openB_20261120_1337`: NOT_DETECTED** (§8).

## 1. Why this block

The first registered block, `B_20261120_1149` (Mode B, model to model), came back **NOT_DETECTED**:
physical arm p = 0.656, top-1 18 of 80 against chance 20, every validity check passing, positive
control 6 of 8.

Joe's proposal: *"we just tried using the dictionary I built, that's potentially an additional factor we
didn't take a baseline for. … let the llm have freedom of its own weight to go wherever it might on its
own without having to navigate the extra layers of our dictionary."*

In that block the receiver never saw the dictionary. It wrote from its own weights, one live random
number per token. The dictionary came in at two other points:

1. **The targets.** The 32 words were picked by maximum separation in the dictionary's 14D space.
2. **The scorer.** The receiver's text was read through a MiniLM trained on the dictionary.

A third factor had no baseline either, and it is not the dictionary: the prompt boxed the receiver into
"5 raw, concrete sensory or geometric impressions". Its outputs piled onto a few concepts (MOTH 47 of
200, POLLEN 38, RUBBER 33).

This block takes all three away. Joe chose the open prompt over the two alternatives (no prompt at all,
or keeping the sensory prompt to isolate the dictionary alone).

## 2. What changes

| | dictionary block (`B_20261120_1149`) | open block |
|---|---|---|
| Receiver prompt | "Output 5 raw, concrete sensory or geometric impressions (texture, temperature, shape, motion, light). No full sentences, no guessing objects." | **"Write whatever comes to mind."** |
| Receiver length | up to 64 tokens | up to 96 tokens |
| Eligible targets | dictionary concepts with Brysbaert concreteness ≥ 4.5 | **1,454 everyday concrete nouns** from the Brysbaert norms alone: single lower-case word, dominant part of speech noun, concreteness ≥ 4.5, known by ≥ 95 % of raters, SUBTLEX-US count ≥ 100 |
| Choosing the 32 | greedy max-min in the dictionary's 14D space | **k-means into 32 regions of the receiver model's own layer-14 space**; the most typical word of each region is a target. Built once on the first run, frozen on Drive, hashed into every prereg |
| Sender (Mode B) | "Hold this concept in mind … {name} ({dictionary description}) …" | "Hold this in mind and focus on it deeply: {word}. Write 100 to 150 tokens about it, whatever it brings to mind." |
| Sender (Mode A) | the name and its dictionary description on screen | **the word alone** |
| Scorer | dictionary-trained MiniLM, angle between text and "NAME: description" | **the receiver model's own weights**: PMI, below |
| Secondaries | S14 and L14 (both through the dictionary's 14D space) | C14: the receiver's layer-14 state against the word's own layer-14 state |

Unchanged: the model (Qwen2.5-1.5B-Instruct, float16, its own OS process), the sampler and one live
uniform per token, the two entropy arms (RDSEED, os.urandom) randomized per trial, the block (160 active,
80 per arm, plus 40 sham), the pipe audit, the replay audit, V1–V6, the crash-safe log, resume, the
positive-control bar (≥ 6 of 8), α = .01, 10,000 permutations. The registered code files
(`lawp_*.py`) are byte-identical to the commit that flew the dictionary block; the open block adds
`lawpo_*.py` beside them.

## 3. Scoring by the model's own weights

After the block, the receiver and sender processes are closed and a fresh **scorer** process loads the
same model. For every trial's text and every pool word it computes

> PMI(word, text) = log P(" word" | text + "\n\nIn one word, the text above is about:") − log P(" word" | that frame alone)

summed over the word's tokens, in nats. The second term removes how likely the word is anyway, so common
words get no head start.

- **Primary:** the physical arm's active trials. Permutation test of the mean PMI between each text and
  its own target, with target labels shuffled across the same texts 10,000 times. One-sided; H0 rejected
  at p < .01.
- **Top-1:** the target's PMI against its three drawn decoys (chance 25 %). Exact binomial; the same
  sensitivity statement as the first block (30 of 80 needed; power .71 at a true 40 %, .93 at 45 %).
- **Secondaries,** Holm-adjusted and not decisive:
  - **OS:** the primary test on the OS arm.
  - **ARM_DIFF:** the physical arm's excess PMI against the OS arm's.
  - **H_top1:** the top-1 binomial above.
  - **C14:** the own-space angle test.
- **Controls:** shams scored against a phantom target (V4); a top-PMI attractor count; the positive
  control (the target word appended to the receiver prompt, about 5 bits, scored by the same rule); in
  Mode B, the sender's own text.
- **Two configurations.** This is the second registered configuration. The block's own bar stays p < .01,
  and the report also states whether the primary clears the Bonferroni bar for two looks, p < .005.

## 4. The exploratory re-score

The open scorer can also read the dictionary block's 200 texts against that block's own 32 targets. That
reading is post hoc: the scorer was chosen after that block was seen. It is labelled **EXPLORATORY**
everywhere and is not evidence for or against H1. The notebook runs it only after a registered open block
has finished, so it cannot shape this block. It writes beside that block (`exploratory_open_rescore.json`)
and never touches its registered report.

## 5. What a result would mean

The decision rule is the first block's (`LAWP_PROTOCOL.md` §1).

- **NOT_DETECTED again:** two configurations, two nulls. The dictionary and the sensory format were not
  hiding an effect this setup could see. The witness caveat still stands: rev. 2 does not grant a language
  model a witness.
- **SIGNAL_DETECTED:** the result means the same as before, and needs replication first on a second model
  family. A hit here and not in the dictionary block would also say the dictionary or the format was in
  the way.

## 6. Run order

1. **Colab Mode B dry run** (`MODE='B'`, `DRY_RUN=True`). It builds and freezes the pool, so read the 32
   words. Pass bars: the positive control, V1–V6, and replay.
2. **Registered Mode B block** (`DRY_RUN=False`, same runtime), then the exploratory re-score in cell 7.
3. **Mode A** (Joe as sender, about 2 hours) on the open design, when Joe chooses.

## 7. Files

- `colab/lawpo_logic.py` — the open variant's pure logic: eligible words, k-means pool, PMI tests,
  prereg, analysis
- `colab/lawpo_worker.py` — the open worker: the registered Engine with the open prompt, plus a scorer
  role (`word_states`, `pmi`)
- `colab/lawpo_runtime.py` — the open Suite, Mode B runner, Mode A harness, report, exploratory re-score
- `colab/lawpo_build_data.py` → `colab/lawp_data/open_eligible.json` (sha256 `febcbedc9126…`)
- `colab/build_lawpo_notebook.py` → `colab/LAW_P_OPEN_UI.ipynb`
- `colab/test_lawpo_logic.py` (pure gates) · `colab/test_lawpo_e2e.py` (CPU end to end, SmolLM2-135M
  stand-in)

## 8. Result (2026-11-20)

**Registered Mode B block `openB_20261120_1337`** (prereg sha256 `a0bbddde288767fe…a99ba004`; dry run
`dry_openB_20261120_1331` first; flown on code whose seven files' hashes are in the prereg and match the
committed files; locked in `colab/results_lawp/openB_20261120_1337/`; an independent local re-analysis
reproduces every number).

| | physical arm (primary) | OS arm |
|---|---|---|
| mean PMI of text with its target vs permutation null | −3.22 vs −2.91 nats (z = −2.17), **p = 0.986** | −2.94 vs −2.76 (z = −1.19), p = 0.881 |
| top-1 (target above its 3 decoys; chance 20/80) | 21/80, p = 0.44 | 17/80, p = 0.82 |
| C14 (own layer-14 space) | p = 0.96 | p = 0.17 |

- **Verdict: NOT_DETECTED.** Not detected in this configuration, at the stated sensitivity: the block needed
  30 top-1 hits of 80, and would have caught a true 40% rate with probability .71 and 45% with .93.
- **Secondaries:** the physical-vs-OS difference has p = 0.56. All four Holm-adjusted secondaries come out
  at 1.0. The block does not clear the two-configuration bar p < .005.
- **Validity:** V1–V6 pass. Replay matched 200 of 200. The minimum sender/receiver overlap was 0.69 s. Sham
  p = 0.87.
- **Controls:** the positive control scored 6 of 8. The scorer read the sender's own text to its target 118
  of 160 times.
- **The lean.** The texts sat slightly *further* from their targets than chance (z = −2.17; the lower tail
  would be p = .015). The registered test is one-sided, so this is not a finding. Across two
  configurations, two arms and several readings, a deviation this size in some direction is what chance
  produces.

**What the open prompt actually produced.** 119 of 200 replies (60%) were the instruct model's assistant
reflex, not content:
- "As an AI language model…" (29)
- "Sure, I'm ready to write…" (18)
- "I will write whatever you…" (10)

Given room to go anywhere, an instruction-tuned model mostly goes back to asking what it should write.
The scorer's top word piled up the same way (cappuccino 62, tombstone 58, bullet 46 of 200). On the 31
content-bearing replies per arm, top-1 was 4 (physical) and 6 (OS). That is descriptive and post hoc, and
there is nothing in it.

**Exploratory re-score of the dictionary block** (post hoc, by this block's scorer, against that block's
own 32 targets; `colab/results_lawp/B_20261120_1149/exploratory_open_rescore.json`):
- physical p = 0.48, top-1 18/80
- OS p = 0.62, top-1 21/80
- sham p = 0.45

The dictionary scorer was not hiding an effect in those texts.

**Two configurations, two nulls.** The dictionary, the sensory format, and the dictionary scorer were not
masking an effect this setup could see. What the open block could not test is a receiver free of
instruction tuning: the instruct model's "freedom" was mostly its assistant persona. If this arm gets
another effort, the truer form of Joe's "its own weights, wherever it goes" is the **base** model
(Qwen2.5-1.5B, not -Instruct) continuing from a neutral start. The witness caveat stands throughout: rev. 2
does not grant a language model the witness its permeability needs.
