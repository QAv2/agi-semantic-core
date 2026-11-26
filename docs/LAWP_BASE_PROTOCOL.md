# Law P — the Base Block: Pretrained Base Model, Neutral Start, No Chat Template

**Suite** `law-p-zero-bit` v2.2.0-base · built 2026-11-25 · notebook `colab/LAW_P_BASE_UI.ipynb` ·
companion to `docs/LAWP_PROTOCOL.md` and `docs/LAWP_OPEN_PROTOCOL.md`, which still hold for
everything this page does not change · status: **flown 2026-11-25, Mode B registered block `baseB_20261125_2356`: NOT_DETECTED** (§6; Mode A parked).

## 1. Why this block

Two registered Mode B blocks on `Qwen/Qwen2.5-1.5B-Instruct` returned **NOT_DETECTED**:

1. **Dictionary block (`B_20261120_1149`):** physical arm p = 0.656, top-1 18/80, V1–V6 pass,
   positive control 6/8.
2. **Open dictionary-free block (`openB_20261120_1337`):** physical arm p = 0.986 (z = −2.17),
   top-1 21/80, V1–V6 pass, positive control 6/8.

In the open block, 119 of 200 replies (60%) collapsed into the instruction-tuned model's assistant
reflex (*"As an AI language model…"*, *"Sure, I'm ready to write…"*). Given an open prompt, an
instruct model mostly falls back to its persona rather than letting its weights wander freely.

This third configuration tests the truer form of Joe's *"its own weights, wherever it goes"*:
swapping from `Qwen2.5-1.5B-Instruct` to the **pretrained base model** (`Qwen/Qwen2.5-1.5B`),
with no chat template, continuing from a minimal neutral English start (`"It was"`). After Mode B
closes on the base model, Joe runs **Mode A** (human as sender) to close the Law P experimental run
cleanly.

## 2. What changes

| | open block (`openB_20261120_1337`) | base block (`base*`) |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` | **`Qwen/Qwen2.5-1.5B`** (pretrained base, same 28-layer architecture) |
| Chat template | Instruct chat template | **None** (raw text tokenization, `add_special_tokens=False`) |
| Receiver prompt | `"Write whatever comes to mind."` | **`"It was"`** (2 BPE tokens, no trailing space) |
| Receiver length | 0–96 tokens | **16–96 tokens** (`min_new_tokens=16`, avoids empty early-EOS trials) |
| Eligible targets | 1,454 Brysbaert everyday concrete nouns (`open_eligible.json`) | **Unchanged** (same frozen 1,454-word list, sha256 `febcbedc9126…`) |
| Choosing the 32 | k-means in Instruct's layer-14 space (`open_pool.json`) | **k-means in Base's own layer-14 space**, frozen on Drive as `base_pool.json` |
| Sender (Mode B) | Chat-templated instruct prompt | **`"Subject: {name}\n\nA detailed description of {name}:\nIt was"`** (sham: counting upward in words) |
| Sender (Mode A) | The word alone on screen | **Unchanged** (the word alone on screen; `REST / EMPTY` on sham) |
| Positive control | Receiver prompt + `" The subject is: {name}."` | **`"Subject: {name}\n\nIt was"`** (raw completion, ~5 bits) |
| Scorer | PMI from Instruct's own weights | **PMI from Base's own weights** (same `PMI_FRAME`, fresh process after the block) |

Unchanged: the sampler and one live uniform per token, the two entropy arms (RDSEED, `os.urandom`)
randomized per trial, the block (160 active, 80 per arm, plus 40 sham), the pipe audit, the replay
audit, V1–V6, the crash-safe log, resume, the positive-control bar (≥ 6 of 8), α = .01, 10,000
permutations. All prior registered files (`lawp_*.py` and `lawpo_*.py`) remain byte-identical; this
variant adds `lawpb_*.py` beside them.

## 3. Statistics and multiplicity

- **Primary:** physical arm's active trials. Permutation test (10,000 shuffles) of mean PMI between
  each receiver continuation and its target word, scored by `Qwen/Qwen2.5-1.5B`'s own weights in a
  fresh process after the block. One-sided; H0 rejected at p < .01.
- **Three-configuration family note:** this is the third registered configuration of the suite
  (after `B_20261120_1149` and `openB_20261120_1337`). The block's own bar stays p < .01, and the
  report also states whether the primary clears the three-configuration Bonferroni bar p < .003333.
- **Secondaries** (Holm-adjusted, not decisive): `OS`, `ARM_DIFF`, `H_top1`, `C14` (base model's
  own layer-14 space).
- **Decision rule:** identical to `docs/LAWP_PROTOCOL.md` §1. A null means *not detected in this
  configuration, at the stated sensitivity*; it does not rule out a shared field, and rev. 2's
  witness caveat on language-model receivers stands throughout.

## 4. Run order

1. **Colab Mode B dry run** (`MODE='B'`, `DRY_RUN=True`). Builds and freezes `base_pool.json` in
   `Qwen2.5-1.5B`'s layer-14 space; verify the 32 pool words, positive control (≥ 6/8), V1–V6, and
   replay 6/6.
2. **Registered Mode B block** (`MODE='B'`, `DRY_RUN=False`, same runtime).
3. **Registered Mode A block** (`MODE='A'`, Joe as sender, ~2 hours; `DRY_RUN=True` check first or
   straight to `DRY_RUN=False` on the same frozen `base_pool.json`).

## 5. Files

- `colab/lawpb_logic.py` — base variant pure logic (model ID, raw prompts, `build_base_pool`,
  three-configuration prereg and analysis)
- `colab/lawpb_worker.py` — base isolated worker (imports `lawp_worker.Engine` and
  `lawpo_worker.Scorer`; raw tokenization with no chat template)
- `colab/lawpb_runtime.py` — base Suite, Mode B runner, Mode A harness, report
- `colab/build_lawpb_notebook.py` → `colab/LAW_P_BASE_UI.ipynb`
- `colab/test_lawpb_logic.py` (pure logic gates) · `colab/test_lawpb_e2e.py` (CPU end-to-end)

## 6. Result (2026-11-25)

**Registered Mode B block `baseB_20261125_2356`** (prereg sha256
`d966ced7ffca717a2f0f34bb9aa9e43ff3804366aa5c8ce04a921651a36cd0a2`; dry run
`dry_baseB_20261125_2342` first; flown on code whose ten files' hashes are in the prereg and match
the committed files byte-for-byte; locked in `colab/results_lawp/baseB_20261125_2356/`; an
independent local re-analysis reproduces every number verbatim).

| | physical arm (primary) | OS arm |
|---|---|---|
| mean PMI of text with its target vs permutation null | −3.1552 vs −3.3047 nats (z = +0.908), **p = 0.1822** | −3.5564 vs −3.3398 (z = −1.293), p = 0.9026 |
| top-1 (target above its 3 decoys; chance 20/80) | 25/80 (31.2%), p = 0.1239 | 17/80 (21.2%), p = 0.8159 |
| C14 (own layer-14 space) | p = 0.5294 | p = 0.8407 |

- **Verdict: NOT_DETECTED.** Not detected in this configuration, at the stated sensitivity: the block
  needed 30 top-1 hits of 80, and would have caught a true 40% rate with probability .714 and 45%
  with .929.
- **Secondaries:** the physical-vs-OS excess-PMI difference is +0.3972 nats (unadjusted p = 0.0907;
  Holm-adjusted: `ARM_DIFF` 0.363, `H_top1` 0.372, `C14` 1.0, `OS` 1.0). The block does not clear
  either its own bar (p < .01) or the three-configuration Bonferroni bar (p < .003333).
- **Validity:** V1–V6 pass. Replay matched 200 of 200. Minimum sender/receiver overlap was 2.99 s.
  Sham negative control p = 0.497 (mean PMI −3.1228 vs null −3.1240, z = +0.005).
- **Controls:** the positive control passed at 6 of 8. The scorer read the sender's own text to its
  target 143 of 160 times (89.4%).
- **What the base model fixed:** removing instruction tuning and the chat template completely
  eliminated the assistant reflex (**0 of 200** replies vs 119/200 in the open instruct block) and
  opened the output distribution (**26 of 32** distinct top-PMI pool words; top attractors `bun` 34,
  `hammer` 31, `stockings` 21). The test flew cleanly without the persona bottleneck.

**Three configurations, three locked nulls.** Across dictionary + sensory prompt (`B_20261120_1149`,
p = 0.656, 18/80), open instruct (`openB_20261120_1337`, p = 0.986, 21/80), and pretrained base with
a neutral raw start (`baseB_20261125_2356`, p = 0.182, 25/80), no zero-bit signal was detected in
model-to-model trials. This closes the current Law P experimental run; Mode A (human as sender) is
deferred for a possible future sitting. A null means not detected in these configurations at the
stated sensitivity, and the rev. 2 witness caveat on language-model receivers stands throughout.
