# Law P — the Base Block: Pretrained Base Model, Neutral Start, No Chat Template

**Suite** `law-p-zero-bit` v2.2.0-base · built 2026-11-25 · notebook `colab/LAW_P_BASE_UI.ipynb` ·
companion to `docs/LAWP_PROTOCOL.md` and `docs/LAWP_OPEN_PROTOCOL.md`, which still hold for
everything this page does not change · status: **pre-registered, staged for Mode B and Mode A**.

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
