# Law P two-arm design: prior-art check on randomness sources

Scope: the four questions in the brief. Bounded sweep, about 20 minutes. Items I could not verify are marked **unverified**. Inference is marked **(inference)**.

## Answer first

- **PEAR used a true hardware source.** Its main REG used electron tunnelling in solid-state junctions. A subset of PEAR experiments compared true and algorithmic pseudorandom sources. The authors tentatively reported no intention effect on the deterministic sources. The effect sizes for that subset are **unverified**.
- **The Global Consciousness Project used hardware sources only** (PEAR, Orion, MicroREG units). Its own pages describe them as Zener/quantum-tunnelling noise sources.
- **Bösch, Steinkamp and Boller (2006)** found a very small overall effect in a 380-study pool, with publication bias offered as the most parsimonious explanation. I did not read the full text, so I have no verified effect size.
- **The closest modern test is Maier and Dechamps (2018).** It used a commercial QRNG (ID Quantique Quantis). Its pre-registered Study 2 found strong evidence for the null (BF01 = 11.07 as quoted).
- **Intel RDSEED is an SP 800-90B-assessed entropy path**, but the evidence I found is in NIST CMVP public-use documents for specific Intel parts, not in a general Intel spec. Google's security bulletin GCP-2025-058 reports silent 16- and 32-bit RDSEED failures on AMD Zen 5 (Turin). That is relevant if Colab assigns a Zen 5 VM.
- **ANU QRNG: the rate limit and key terms are unverified.** The official docs and the main site both failed to load for me, so I cannot confirm the current API or its limits.
- **I found no study using a language model as the receiver in a psi or micro-PK design.** The nearest work is a 2025 LLM precognition forced-choice study, which is not a receiver test.

## 1. PEAR and the Global Consciousness Project

### 1a. PEAR random sources

- PEAR's REG used electron tunnelling in solid-state junctions: "This quantum process is exploited to produce fundamentally unpredictable bit sequences." A diode or transistor under reverse bias produces a fluctuating voltage, which is sampled and converted to bits. Source: Psi Encyclopedia, PEAR article, https://psi-encyclopedia.spr.ac.uk/articles/princeton-engineering-anomalies-research-pear (fetched this session).
- A subset of PEAR REG experiments compared true random sources with algorithmic pseudorandom sources. The same article says they "tentatively concluded that the deterministic sources were not susceptible to the effects of intention." It gives no names, dates or effect sizes for that subset. It also notes that other researchers have reported some mind-machine effects with pseudorandom sources, and that "the question is not settled." Same source.
- The consortium replication (Jahn et al., 2000) ran across three labs (PEAR, Giessen, Freiburg) with PEAR software and REGs. The Psi Encyclopedia reports "positive but non-significant trends" at all three labs and says "this large experiment failed to replicate" on the primary measure. Same source.
- Calibration data reportedly show the sources conform to theory in control conditions. Source: https://noosphere.princeton.edu/reg.html (sympathetic to PEAR, self-published). Not independently checked.
- A CIA reading-room document covers PEAR and an SRI pseudorandom experiment and may give the direct comparison: https://www.cia.gov/readingroom/node/371055. **Unverified.** I did not open it.

### 1b. Global Consciousness Project (EGG network)

- Device types: PEAR, Orion, MicroREG. The Orion unit uses two independent analogue Zener-diode noise sources, and two of its source types use quantum tunnelling. Source: https://noosphere.princeton.edu/reg.html and https://noosphere.princeton.edu/software.html (search excerpts; the project's own pages).
- Each site records a trial (sum of 200 bits) once per second, with clocks synced to network time. Same source.
- Network size has changed over time, from about 40 (2001) to 60-70 nodes after 2004 per the project's own pages. Wikipedia cites about 70. https://en.wikipedia.org/wiki/Global_Consciousness_Project
- Critiques by independent researchers (Carroll, Larsen) focus on data selection and interpretation. Source: the Wikipedia article. **Unverified** beyond that summary.
- I found no GCP study that compares a pseudorandom source with its hardware source.

### 1c. Bösch, Steinkamp and Boller (2006)

- Title: "Examining Psychokinesis: The Interaction of Human Intention With Random Number Generators, A Meta-Analysis," *Psychological Bulletin* 132(4): 497-523. https://pubmed.ncbi.nlm.nih.gov/16822162/
- Scope: 380 studies. Result: a significant but very small overall effect. A Monte Carlo analysis showed that the small effect, the sample-size relation and the heterogeneity could be produced by publication bias. The authors kept that as the most parsimonious explanation in their reply. Sources: the PubMed abstract and secondary descriptions (zenodo copy: https://zenodo.org/record/996283). **Effect size: unverified.** I did not read the full text.
- Commentary: Radin, Nelson, Dobyns and Houtkooper (2006) argued that the authors assumed effect size is independent of sample size. Kugel's later critique argues for serious coding and selection errors. Sources: the abstract and the JSE listing (https://journalofscientificexploration.org/index.php/jse/article/view/31/211). **Unverified** in detail.

### 1d. Micro-PK with quantum vs pseudo RNG: Maier, Dechamps and Pflitsch (2018)

- Title: "Intentional Observer Effects on Quantum Randomness: A Bayesian Analysis Reveals Evidence Against Micro-Psychokinesis," *Frontiers in Psychology* 9:379. https://www.frontiersin.org/articles/10.3389/fpsyg.2018.00379/full (fetched).
- QRNG: ID Quantique Quantis-v10.10.08, connected by USB to a web server. Same source.
- Study 1: "strong evidence supporting micro-PK" (BF10 = 66.7). Study 2 is described as "a pre-registered, high-quality replication of Study 1," with "strong evidence for the null effect (BF01 = 11.07)." Same source. The page text I read gives BF01 = 10.07 for the study's own dataset (12,571 participants) and concludes that "micro-PK was not existent in the data." The 10.07 vs 11.07 figures differ in my read; I flag that as a discrepancy to check against the paper.
- The 2018 paper cites Jahn et al. (2000), a 227-participant, 2-million-trial replication that also failed to confirm the originals. Same source.
- A 2022 pre-registered Journal of Scientific Exploration follow-up by Maier and Dechamps found no replication of an earlier psi finding. Source: https://doaj.org/article/56fa6548e0e745229b73ec6c344b84e9 (search excerpt, **unverified** in detail).
- **Schmidt and Radin micro-PK QRNG work: not found.** The search returned nothing for them. I did not search further.
- I did not find a published study that directly compares QRNG against PRNG as the target of micro-PK in the same design. **(inference: no such head-to-head turned up in this sweep.)**

## 2. Intel RDSEED

### 2a. Physical basis and standards status

- Intel's RDSEED draws from an on-die analogue noise source conditioned by a cryptographic conditioner. The NIST CMVP public-use documents (PUDs) describe the boundary as covering the noise source, health tests and conditioner, with RDSEED as the only path to the output. The raw noise is not exposed. Example: E305 PUD, https://csrc.nist.gov/CSRC/media/projects/cryptographic-module-validation-program/documents/entropy/E305_PublicUse.pdf (search excerpt, **not fetched**).
- The PUDs describe an AES-CBC-MAC conditioner behind a CTR-DRBG, and an RBG3-style (XOR) construction in later revisions. **(inference: these are per-part details, not a single Intel spec.)**
- PUDs for individual Intel parts (E305 Ice Lake era, E365 Sierra Forest) report SP 800-90B conformance for that source. The versions differ (May 2023 Rev 0.3.4 through September 2026). **Not verified against Intel's own documentation.**

### 2b. Failure behaviour (CF flag)

- Per E305: CF=0 means no random value was available. Ten back-to-back failures are treated as an error. CF=1 means a value was delivered. E365 says software must check CF before using the result. Source: the same PUD excerpts (not fetched in full).
- I did not find explicit depletion-handling guidance beyond the CF retry and error behaviour. Intel's SDM is the authoritative reference; I did not open it. **Unverified.**

### 2c. Known defect on AMD Zen 5 (relevant if the VM is AMD)

- Google's security bulletin GCP-2025-058 (published 2025-10-20) says the 16- and 32-bit forms of RDSEED "can silently fail" under "certain system load conditions" on AMD Zen 5 (Turin). The 64-bit form is "unaffected." The page does not mention the CF flag. https://docs.cloud.google.com/compute/docs/security-bulletins (fetched).
- Per the bulletin, 64-bit Linux kernels use the 64-bit form, so /dev/random is unaffected. **(inference: the design should use the 64-bit form and check CF anyway.)**

### 2d. Availability in GCE / Colab VMs

- **Not verified.** The search returned no documentation of CPU flag exposure in Compute Engine or Colab. Checking `/proc/cpuinfo` inside the Colab VM is the direct test. Note: this sandbox's CPU does expose the rdseed flag (`grep -o -w rdseed /proc/cpuinfo` returned it), but that says nothing about Colab.
- Colab can assign different CPU platforms across sessions. **(inference)** The design should log the vendor string and whether the 16/32-bit forms are used, and should use 64-bit RDSEED only.

## 3. Live QRNG services over HTTPS (2025-2026)

- **ANU Quantum Random Numbers Server.** Official API documentation page: https://qrng.anu.edu.au/contact/api-documentation. **Could not read it:** the connection was refused. The main site https://quantumnumbers.anu.edu.au loaded only a title with no content, so I could not confirm the base URL, auth, limits or buffering. **Unverified.**
- A third-party catalogue says a free API key is issued self-serve after registration and sent as an `x-api-key` header. https://apis.io/providers/anu/ (**unverified**, third-party). The same source names a rate-limit category but gives no numbers.
- The official FAQ asks users not to script bulk downloads of blocks, with an example of ten thousand per second. Source: https://qrng.anu.edu.au/contact/faq (search excerpt, **unverified** in detail).
- The legacy service is scheduled to be scaled back and retired. Same documentation (**unverified**).
- Whether the ANU server generates per request or serves buffered blocks: **unverified.** Check the live documentation before relying on it.
- Other providers (for example, AWS has a QRNG marketplace listing, https://aws.amazon.com/marketplace/pp/B09SFWPDRJ) were not assessed.

## 4. Prior LLM-as-receiver experiments

- Amorim Boyle (2025), a 100-trial double-blind five-card precognition study with ChatGPT-4.1-mini: 32/100 hits, against 20 expected, exact binomial p = .005. The author says pseudo-random predictability and fluctuation remain possible explanations and calls for replication with open-source random generators and preregistration. https://journalofscientificexploration.org/index.php/jse/article/view/3739 (search excerpt, **not fetched**). This is a precognition test, not a receiver test, so it only partly bears on the question.
- Tom Lee (2026), an independent essay surveying claims that AI systems do psi or remote viewing. It finds no checkable public claim yet, and notes that a model asked to "pick and hide" a target regenerates a story consistent with later impressions. It recommends hash-commit tooling. This is a preprint-style essay, not peer-reviewed. Source found through search, **not fetched**.
- No study found that uses an LLM's sampling randomness as the target of micro-PK, or a seed-based design. **(inference: a null result within a short sweep, not proof of absence.)**

## Open questions

1. Get the full text of Bösch et al. (2006) for the effect size, and the PEAR pseudorandom-subset numbers (the CIA document or the PEAR technical reports).
2. Resolve the 10.07 vs 11.07 BF01 discrepancy in Maier and Dechamps (2018) against the paper itself.
3. Read Intel's SDM entry for RDSEED (CF semantics) and the CMVP PUD for the Colab CPU model, once the VM's CPU is known.
4. Check ANU API documentation from a reachable network: base URL, key handling, limits, and whether bits are live or buffered.
5. Decide whether a 64-bit-only RDSEED arm is enough, given the Zen 5 defect, and log the CPU vendor per trial.

## Implications for our design

- **Hardware arm.** PEAR's own experiments and the GCP both used hardware noise, so the hardware arm matches the literature's source type. The two arms still differ in more than the source (the hardware arm pays latency and failure modes), so log timing and CF outcomes to test that confound.
- **Use 64-bit RDSEED only**, check CF on every call, and record the CPU vendor per session. Zen 5 is a known silent-failure case, so an AMD VM needs its own check.
- **The pseudorandom arm is the right null**, since PEAR's subset found no effect for deterministic sources. That is a single-lab, unverified result, so it does not license treating PRNG as a guaranteed null.
- **Pre-register the BF or equivalent analysis and a null-leaning default.** Maier and Dechamps' Study 2 shows a pre-registered replication can flip an apparent effect to a null.
- **Hash-commit the target and the random draws** before the trial, as Tom Lee recommends for LLM tests, so post-hoc story-fitting cannot pass as a hit.
- **Do not assume ANU QRNG is usable** until its live docs are read. The GCP/Colab path and the RDSEED path are the cheaper routes.
- **The LLM receiver question is open.** No prior receiver-design study turned up, so the design is novel. Treat it as exploratory until a pre-registered replication.

## Sources (fetched this session unless marked)

- https://www.frontiersin.org/articles/10.3389/fpsyg.2018.00379/full (fetched)
- https://psi-encyclopedia.spr.ac.uk/articles/princeton-engineering-anomalies-research-pear (fetched)
- https://docs.cloud.google.com/compute/docs/security-bulletins (fetched, GCP-2025-058)
- https://pubmed.ncbi.nlm.nih.gov/16822162/ (search excerpt)
- https://noosphere.princeton.edu/reg.html (search excerpt)
- https://www.cia.gov/readingroom/node/371055 (search link, not opened)
- https://csrc.nist.gov/CSRC/media/projects/cryptographic-module-validation-program/documents/entropy/E305_PublicUse.pdf (search link, not opened)
- https://apis.io/providers/anu/ (search excerpt, third-party)
- https://qrng.anu.edu.au/contact/api-documentation (connection refused)
- https://journalofscientificexploration.org/index.php/jse/article/view/3739 (search excerpt)
