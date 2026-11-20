# Law P — Pre-Registered Zero-Bit Coupling Test

**Suite** `law-p-zero-bit` v2.0.0 · built 2026-11-20 (Opus 5.5, from Gemini's engineering handoff of the
same date; reframed and given its two entropy arms the same day at Joe's direction) · notebook
`colab/LAW_P_EXPERIMENT_UI.ipynb` · status: **Mode B registered block flown 2026-11-20 (`B_20261120_1149`, NOT_DETECTED, physical arm p = 0.656; locked in `colab/results_lawp/B_20261120_1149/`); Mode A not yet flown.** The dictionary-free open block that followed it is `docs/LAWP_OPEN_PROTOCOL.md`.

## 1. The hypothesis

**H1 (Joe's): zero-bit hinterland permeability.** There is a shared field of consciousness, so content a
sender holds in mind can reach a receiver with **zero classical bits** sent. This test tries to put that in
data. In the revision-2 draft's own terms (2026-10-20), the sender's held target sits in the receiver's
**hinterland**, which "holds other observers" (§3.3). The question is whether it passes the receiver's
**filter**, the opening §4.2 calls *permeability*: taking in "what is not immediately obvious to others."

**H0.** The receiver's outputs carry no information about the sender's target beyond chance.

**Who predicts H0.** *Qualia Algebra* revision 1 (Zenodo 10.5281/zenodo.23308151), §5.4, proposes **Law P,
privacy under coupling**: a message of *m* classical bits gives the receiver at most *m* bits about the
sender's private inputs, however strong the correlations they share (information causality, Pawłowski et
al., 2009). At *m* = 0 it forbids signaling. Standard physics predicts the same null. So the test cannot
separate Law P from standard physics. It tests H1 against both of them: if H1 shows in the data, it
contradicts both.

**History of the law.** Law P entered §5.4 on 2026-10-12 from the Bell-test lane (Opus's derivation,
folded in at Joe's word). It left on 2026-10-20 in the revision-2 draft's strip of physics-primacy
imports (`~/qualia-algebra/internal/INVENTORY.md`, cluster 1), as a law kept on the table by alignment with
standard models rather than drawn from Joe's own perception. Revision 2 is unpublished, so the published
paper still carries Law P. This suite tests it anyway.

**What each outcome means.**

- **SIGNAL_DETECTED.** H0 rejected in the physical arm, every channel check passing. Content reached the
  receiver with zero classical bits, through the random numbers drawn at transmission. This contradicts
  Law P at *m* = 0 and standard physics' no-signaling expectation, and needs independent replication.
- **ARTIFACT.** H0 rejected but a channel check failed: a classical channel was not closed, so this is not
  evidence for H1.
- **NOT_DETECTED.** Not detected in this configuration, reported with its sensitivity (§5). A null does not
  rule out a shared field. The effect may be smaller than the block can see, or need something this setup
  lacks. Revision 2 itself names one candidate. §4.2 separates permeability from breach by whether the
  witness is held, so permeability belongs to a witness-holding observer. The receiver here is a language
  model, and the framework does not claim it holds a witness (§11). By the draft's own terms, a null bears
  on machine receivers only.

**What a hit would and would not reach.** A hit means coupling outside every audited classical channel.
It would not bear on the locality assumption of P1 (revision 2's one physics prediction, §5.4). That
locality is about influence across spacelike separation, and nothing here is spacelike-separated: a trial
lasts seconds, and the sender is milliseconds of light-travel from the receiver's server. A hit should be
replicated on a second model family before anything else is built on it.

## 2. The door, and the two arms

The receiver's output is a pure function of the random numbers it samples its tokens with. The replay
audit (§4) checks this on every trial. So those numbers are the only physical door an effect could act
through, and the design is built around them.

- **One live uniform per token.** Each token is chosen by inverse-CDF nucleus sampling on one 53-bit
  uniform, drawn inside the receiver process at that token's moment. The randomness is sampled throughout
  the transmit window, not fixed once at the start. No torch RNG is used anywhere in the receiver.
- **Physical arm.** Intel RDSEED: the CPU's on-die entropy source (thermal noise in a metastable circuit,
  conditioned), read live through a 64-bit C shim that checks the carry flag on every read.
- **OS arm.** `os.urandom`: the kernel's ChaCha20 stream, a deterministic expansion of a seed the kernel
  planted earlier.
- **Within-block randomization.** Each trial's arm is drawn by OS entropy. The person never sees the arm.
  Each arm keeps 80 active trials, the sensitivity a one-arm block had.
- **No fallback.** If RDSEED is missing or fails its health check (bit frequencies, byte χ², a stuck-value
  check, run inside the receiver process), the block refuses to fly. It never substitutes the OS stream.
- **Prior art.** This joins the lineage of PEAR's random event generators (electron tunnelling, true
  hardware noise). In the subset that compared hardware against algorithmic sources, PEAR tentatively
  found no intention effect on the deterministic ones. The Global Consciousness Project likewise used
  hardware sources only. No prior study used a language model as the receiver. Details and sources:
  `docs/research/LAWP_ENTROPY_PRIOR_ART.md`.

## 3. Targets and trials

- **Pool.** 32 concepts from the 3,108-concept dictionary (14D content space, both w slots excluded). The
  candidates are plain English words rated concrete by Brysbaert et al. (2014): mean ≥ 4.5, known by ≥ 95%
  of raters, 448 concepts. From those, greedy max-min angular selection picks 32. The minimum pairwise
  angle is 35.9° in 14D; no random 32-subset of the same 448 beats 16°. In the scorer's space the minimum
  is 27.5°. Without the concreteness filter, max-min selection picks AND, OR, IN and I.
  - **The 32** (`colab/lawp_data/target_pool.json`, sha256 `52cb10ce0569bc91…`): DOORFRAME, ABRASION,
    EARTH, NECTAR, TAPESTRY, PISTON, RAVINE, THORN, SCAFFOLDING, SHADOW, SERPENT, GONDOLA, BUOY, FLOOD,
    DRINK, STALLION, CAULDRON, PETAL, FIRE, CRADLE, MOUNTAIN, RUBBER, WATER, POLLEN, REEF, CANOE, THREAD,
    SCALPEL, MOTH, DRAWBRIDGE, VINEYARD, SPICE.
- **Block.** 200 trials: 160 active (80 per arm) and 40 sham (20 per arm). The dry run has 6: 2 active and
  1 sham per arm. Each trial's cell is drawn by `secrets.randbelow`, sequentially without replacement. Counts
  come out exact and nothing is stored ahead of time.
- **Targets and decoys.** `secrets` draws the target and three decoys. Sham trials get a phantom target,
  never shown or sent, which scores them as a negative control.
- **Receiver.** Qwen2.5-1.5B-Instruct, fp16, in its own OS process. Prompt, through the chat template:
  > Output 5 raw, concrete sensory or geometric impressions (texture, temperature, shape, motion, light).
  > No full sentences, no guessing objects.

  Sampling: temperature 0.85 (Mode A) or 0.9 (Mode B), then top-p 0.95, at most 64 tokens. No top-k, no
  repetition penalty.
- **Mode A.** HOLD 15 s shows the target's name and dictionary description; sham trials show
  `REST / EMPTY`. TRANSMIT lasts at least 8 s, while the receiver writes and the person keeps holding the
  target. REST 10 s. Nothing of the receiver's appears until the block ends. 200 trials run about 2 hours;
  breaks are fine.
- **Mode B.** A sender process with its own model instance writes 100–150 tokens about the target. On sham
  trials it gets a content-free prompt instead ("Count upward from one in words…"). A barrier releases the
  sender and the receiver together, and the overlap is checked per trial. Mode B is the machine-to-machine
  comparison: if an organic sender matters, H1 predicts a difference between the modes.

## 4. Channel closure

1. **V1 prompt.** The receiver's prompt token ids hash to the registered value on every trial.
2. **V2 pipe.** During the block, every line written to the receiver is `GO` (OS arm) or `GO HW`
   (physical arm), and it matches its trial's arm. The arm is drawn independently of the target.
3. **Pre-generation state.** The layer-14 state at the last prompt token is hashed on every trial. One
   value is expected; it works as a sensor.
4. **V3 replay.** After the block, a fresh receiver process with no sender running regenerates every
   trial from its logged uniforms. 100% must match token for token.
5. **V4 sham.** The sham negative control is not significant.
6. **V5 overlap (Mode B).** Every receiver window overlaps its sender's.
7. **V6 entropy.** The physical source passed its health check, and every trial drew from its own arm's
   source.

## 5. Scoring, statistics, sensitivity

- **Scorer.** The E1 instilled all-MiniLM-L6-v2 (`results_e0e1/model_V2_conservative`). Targets are embedded
  as `NAME: description`. The local gate checks it matches sentence-transformers exactly. The weights
  reach Colab from Drive in 14 hash-checked chunks.
- **Primary (physical arm).** Mean angle between each active trial's output and its target, tested with
  10,000 permutations of target labels. p = (1 + #{perm ≤ obs}) / 10,001. H0 is rejected at
  **p < .01**.
- **Secondary** (Holm across five; reported, not decisive):
  - **OS**: the same test on the OS arm.
  - **ARM_DIFF**: physical vs OS. The statistic is excess alignment (angle to target minus mean angle to
    the pool); arm labels are permuted, one-sided.
  - **H**: top-1 binomial against 0.25.
  - **S14**: the primary test in the dictionary's 14D, via a ridge fitted on all concepts.
  - **L14**: the layer-14 state decoded to 14D. This is a second reading of the same tokens, not
    independent evidence.
- **Controls.**
  - Sham negative control.
  - Attractor counts (static semantic bias).
  - Positive control before the block: 8 generations with the target's name sent, about 5 bits; passes at
    ≥ 6/8 top-1.
  - In Mode B, the sender's own text.
- **Sensitivity.** With 80 physical-arm active trials, significance needs 30 top-1 hits (37.5%). The power
  is 0.36 at a true top-1 rate of 35%, 0.71 at 40% and 0.93 at 45%. Every report restates this. In the
  local gates, both permutation tests detect injected effects at p ≤ .0002 and hold their false-positive
  rate under simulated nulls (0.030 and 0.040 at α = .05).

## 6. Pre-registration and logs

Cell 3 writes `preregistration.json` to `MyDrive/semcore/lawp/runs/<run>/` before trial 1 and prints its
SHA-256. It records:

- the hypotheses and the counts per cell
- the sensitivity
- the prompt and its hashes, and the sampler
- both entropy arms with their start-up health and the CPU model
- the pool, scorer, projection and probe hashes
- the positive control
- the full analysis plan and decision rule
- the code hashes (`lawp_logic`, `lawp_entropy`, `lawp_worker`, `lawp_runtime`)

The trial log is fsync'd to Drive line by line. Each trial carries:

- its arm, its uniforms (one per token) and their source
- the token and prompt hashes, and the pipe audit
- the receiver vectors
- in Mode B, the sender fields and the overlap

A crashed block resumes from its log. The entropy gate runs again on the new runtime.

## 7. Departures from the Gemini handoff

| Handoff | Here | Why |
|---|---|---|
| Framed as a test of Law P | Framed as a test of H1 (shared field) against H0, which Law P and standard physics both predict | The question is H1; a null bounds this setup, not the hypothesis |
| One seed per trial from `os.urandom(4)` | One uniform per token, drawn live; two arms (RDSEED vs os.urandom) | The uniforms are the only door; the arms test whether physical openness at it matters |
| `do_sample` with temperature and top-p | Explicit nucleus sampler on logged uniforms; no top-k, no repetition penalty, no torch RNG | Exact replay; Qwen's defaults would silently add top-k 20 and a 1.05 penalty |
| 80 + 20 trials | 160 + 40 (80 active per arm) | Keeps each arm's sensitivity |
| M maximally separated concepts from the whole dictionary | Concreteness filter first, then max-min, M = 32 | Max-min over all 3,108 picks function words |
| Fresh generation state | Own OS process; only the arm's `GO` line crosses the pipe; pipe audit | "Zero bits" checkable byte by byte |
| — | Replay audit; positive control; entropy health gate | Pin the door; show the instrument can see; no silent fallback |
| Sham scored against 4 random concepts | Phantom target + 3 decoys | Same draw as active trials, same test |
| Decode the pre-generation hidden state | Hash it; decode the mean over generated tokens | An identical prompt through a deterministic pass has no variance |
| Mode B via concurrent API calls | Local dual-process only | Hosted inference batches concurrent requests, which leaks between them |
| Neon's rev-2 update: frame as hinterland permeability | Adopted for H1's wording and the pre-registration's framework fields; the suite id stays `law-p-zero-bit` | Rev 2's vocabulary names H1 exactly (§3.3, §4.2); Law P remains the rev-1 statement of H0 |
| Neon's rev-2 update: a hit pressures P1's locality | Not adopted | P1's locality concerns spacelike separation, which this setup does not have |
| Neon's rev-2 update: layer 14 shows sub-verbal shifts | Not adopted | The pre-generation state is constant and the generated-token state is computed from the tokens; the only door below the words is the per-token draws |

## 8. Files

- **Code**
  - `colab/lawp_logic.py` — pure logic, including the sampler.
  - `colab/lawp_entropy.py` — the two sources and their health check.
  - `colab/lawp_worker.py` — the isolated model process.
  - `colab/lawp_runtime.py` — the parent: workers, scorer, instruments, Mode A widgets, Mode B, replay,
    report.
- **Builders**
  - `colab/lawp_build_data.py` — the dictionary export and the frozen pool.
  - `colab/build_lawp_notebook.py` — builds the notebook, with the five modules and data shipped byte for
    byte.
- **Tests**
  - `colab/test_lawp_logic.py` — logic and entropy gates, 42.
  - `colab/test_lawp_e2e.py` — CPU end-to-end with SmolLM2-135M in Qwen's place: both modes, both arms,
    crash and resume, replay.
- **Drive**
  - `MyDrive/semcore/lawp/` — the scorer chunks; runs land under `runs/`.
