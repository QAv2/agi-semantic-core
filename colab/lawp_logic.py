#!/usr/bin/env python3
"""Law P zero-bit coupling suite — pure logic (numpy + stdlib; scipy optional).

The hypothesis under test (H1, the author's): there is a shared field of
consciousness, so content a sender holds in mind can reach a receiver with zero
classical bits sent. The null (H0): the receiver's outputs carry no information
about the sender's target. Law P (Qualia Algebra rev. 1, §5.4, privacy under
coupling: m classical bits give at most m bits about the sender's private
inputs) is the framework's formal statement of H0 at m = 0, and standard physics
predicts the same null, so this test does not separate Law P from standard
physics: it tests the shared-field hypothesis against both.

The receiver (its own OS process) gets a byte-identical prompt and, per trial,
one constant command line. Every token it writes is chosen by inverse-CDF
nucleus sampling on one uniform number drawn live from the trial's entropy arm:
`physical` (Intel RDSEED, the CPU's thermal-noise entropy source) or `os`
(os.urandom, a deterministic CSPRNG stream). A replay from the logged uniforms
must reproduce every output token for token, which shows the uniforms are the
only door; the two arms test whether physical openness at that door matters.

A null says the effect was not seen in this configuration, at the stated
sensitivity. It does not rule out a shared field.

Everything that decides a number lives here so the local tests exercise the
exact code that flies; the notebook ships this file byte for byte and its
sha256 goes into preregistration.json. Protocol: docs/LAWP_PROTOCOL.md.
"""
import hashlib
import json
import math
import os
import secrets

import numpy as np

SUITE = "law-p-zero-bit"
VERSION = "2.0.0"

# ── models ──────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 14                      # hidden_states index (E4/atlas convention: output of decoder layer 13)

RECEIVER_PROMPT = ("Output 5 raw, concrete sensory or geometric impressions "
                   "(texture, temperature, shape, motion, light). "
                   "No full sentences, no guessing objects.")

# One sampler for every generation: temperature, then nucleus (top-p), then
# inverse-CDF on one uniform per token (nucleus_pick). No top-k, no repetition
# penalty, no torch RNG anywhere in the receiver.
GEN = {
    "receiver_A":  {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 64, "min_new_tokens": 0},
    "receiver_B":  {"temperature": 0.9, "top_p": 0.95, "max_new_tokens": 64, "min_new_tokens": 0},
    "sender":      {"temperature": 0.9, "top_p": 0.95, "max_new_tokens": 150, "min_new_tokens": 100},
    "calibration": {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 64, "min_new_tokens": 0},
}

SENDER_TEMPLATE = ("Hold this concept in mind and focus on it deeply: {name} ({desc}). "
                   "Write 100 to 150 tokens of dense sensory and structural description "
                   "of it: texture, temperature, shape, motion, light, structure.")
SENDER_SHAM_PROMPT = ("Count upward from one in words, separated by commas. "
                      "Write nothing else.")
# Positive control (m > 0): the target's name is sent in the prompt, about
# log2(32) = 5 bits. Run in a separate worker before the block, never in the
# block receiver: it shows whether the scorer can see a real channel.
CALIBRATION_TEMPLATE = RECEIVER_PROMPT + " The subject is: {name}."

# ── entropy arms ────────────────────────────────────────────────────────────
ARMS = ("physical", "os")
ARM_SOURCE = {"physical": "intel_rdseed", "os": "os_urandom"}
GO_CMD = {"os": "GO", "physical": "GO HW"}      # the receiver's only block commands

# ── target pool ─────────────────────────────────────────────────────────────
POOL_M = 32
CONC_MIN = 4.5                  # Brysbaert et al. (2014) concreteness, 1-5 scale
KNOWN_MIN = 0.95                # share of raters who knew the word
BRYSBAERT_URL = ("https://raw.githubusercontent.com/ArtsEngine/concreteness/master/"
                 "Concreteness_ratings_Brysbaert_et_al_BRM.txt")
BRYSBAERT_SHA256 = "0b4082dbd38585b0ee1fd258145b7a50592f8d0d98e5fc6b6844ceef3cd8ecc8"
ESSENCE_DIMS = 7                # x y z e f g h ; the 14D content vector is essence + function

# ── trials, decoys, statistics ──────────────────────────────────────────────
K_DECOYS = 3
CHANCE_TOP1 = 1.0 / (K_DECOYS + 1)
# trial cells: (is_sham, arm) -> count. Each arm keeps 80 active trials, the
# sensitivity a single-arm block had.
COUNTS = {
    "full": {(False, "physical"): 80, (False, "os"): 80, (True, "physical"): 20, (True, "os"): 20},
    "dry":  {(False, "physical"): 2, (False, "os"): 2, (True, "physical"): 1, (True, "os"): 1},
}
TIMING_A = {"hold_s": 15.0, "transmit_min_s": 8.0, "rest_s": 10.0}
N_PERM = 10000
ALPHA = 0.01
PERM_SEED = 20261120            # analysis-only RNG; trial randomness never touches numpy
RIDGE_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
CV_FOLDS = 5
CV_SEED = 20261120
CAL_N = 8                       # positive-control trials (m > 0)
CAL_MIN_HITS = 6                # of 8, top-1 among 4: the instrument can see a 5-bit channel
REPLAY_REQUIRED = 1.0           # share of trials whose output must replay exactly from its uniforms
SENSITIVITY_RATES = (0.35, 0.40, 0.45)

MODE_LABEL = {"A": "human_to_model", "B": "model_to_model"}


# ═══ hashing / json ═════════════════════════════════════════════════════════
def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ids_sha256(ids):
    """Hash of a token-id sequence (int64 little-endian), the prompt-identity check."""
    return sha256_hex(np.asarray(list(ids), dtype="<i8").tobytes())


def array_sha256(a, decimals=6):
    a = np.round(np.asarray(a, dtype=np.float64), decimals)
    return sha256_hex(np.ascontiguousarray(a).astype("<f8").tobytes())


# ═══ sampling ═══════════════════════════════════════════════════════════════
def nucleus_pick(logits, temperature, top_p, u, banned=()):
    """Choose one token from logits with ONE uniform u in [0, 1).

    Softmax at the temperature (float64), sort by probability (stable, so ties
    break by token id), keep the smallest prefix whose mass reaches top_p,
    renormalise, and return the token whose cumulative interval contains u.
    Deterministic in (logits, u): replaying the uniforms replays the text.
    """
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    if banned:
        z = z.copy()
        z[list(banned)] = -np.inf
    z -= np.max(z)
    p = np.exp(z)
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    c = np.cumsum(p[order])
    k = min(int(np.searchsorted(c, top_p, side="left")) + 1, len(c))
    kept = c[:k] / c[k - 1]
    j = min(int(np.searchsorted(kept, u, side="right")), k - 1)
    return int(order[j])


# ═══ geometry ═══════════════════════════════════════════════════════════════
def unit_rows(X):
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n > 0, n, 1.0)


def angles_deg(A, B):
    """Angle (degrees) between every row of A and every row of B."""
    C = unit_rows(np.atleast_2d(A)) @ unit_rows(np.atleast_2d(B)).T
    return np.degrees(np.arccos(np.clip(C, -1.0, 1.0)))


# ═══ dictionary + pool ══════════════════════════════════════════════════════
def concept_text(c):
    """Target text for the scorer: the E1 training format 'NAME: description'."""
    return f"{c['name']}: {c['desc']}"


def eligible(concepts, conc_min=CONC_MIN, known_min=KNOWN_MIN):
    """Concepts a person can hold as a sensory image: a plain English word
    (no sense-tag underscore) rated concrete by Brysbaert et al. (2014)."""
    out = []
    for c in concepts:
        r = c.get("conc")
        if r is None or "_" in c["name"]:
            continue
        if r["mean"] >= conc_min and r["known"] >= known_min:
            out.append(c)
    return out


def select_pool(concepts, M=POOL_M, dims=None):
    """Greedy max-min angular selection (farthest-point sampling): start from the
    most separated pair, then repeatedly add the concept whose smallest angle to
    the chosen set is largest. Deterministic given the input (dictionary id) order."""
    X = np.array([c["vec14"] for c in concepts], dtype=np.float64)
    if dims is not None:
        X = X[:, :dims]
    A = angles_deg(X, X)
    i, j = np.unravel_index(int(np.argmax(A)), A.shape)
    sel = [int(min(i, j)), int(max(i, j))]
    mind = np.minimum(A[sel[0]], A[sel[1]])
    while len(sel) < M:
        masked = mind.copy()
        masked[sel] = -1.0
        k = int(np.argmax(masked))
        sel.append(k)
        mind = np.minimum(mind, A[k])
    return [concepts[k] for k in sel]


def pool_stats(pool, dims=None):
    X = np.array([c["vec14"] for c in pool], dtype=np.float64)
    if dims is not None:
        X = X[:, :dims]
    A = angles_deg(X, X)
    v = A[np.triu_indices(len(pool), 1)]
    return {"min_deg": round(float(v.min()), 3), "mean_deg": round(float(v.mean()), 3),
            "max_deg": round(float(v.max()), 3)}


def pool_record(pool):
    return [{"name": c["name"], "desc": c["desc"],
             "vec14": [round(float(x), 6) for x in c["vec14"]],
             "conc": c["conc"]["mean"]} for c in pool]


def pool_sha256(pool):
    return sha256_hex(canonical_json([[c["name"], [round(float(x), 6) for x in c["vec14"]]]
                                      for c in pool]))


def build_target_pool(concepts, M=POOL_M):
    elig = eligible(concepts)
    pool = select_pool(elig, M)
    return {
        "suite": SUITE, "M": M,
        "selection": ("greedy max-min angular distance (farthest-point sampling) in the 14D "
                      "content space (x y z e f g h fx fy fz fe ff fg fh; both w slots "
                      "excluded), seeded with the most separated pair, over concepts whose "
                      f"name is a plain English word with Brysbaert et al. (2014) concreteness "
                      f">= {CONC_MIN} and percent-known >= {KNOWN_MIN}"),
        "concreteness_source": {"url": BRYSBAERT_URL, "sha256": BRYSBAERT_SHA256},
        "n_dictionary": len(concepts), "n_eligible": len(elig),
        "stats_14d": pool_stats(pool), "stats_7d_essence": pool_stats(pool, ESSENCE_DIMS),
        "pool_sha256": pool_sha256(pool),
        "pool": pool_record(pool),
    }


# ═══ trial randomness: OS entropy only (secrets), never numpy/torch ════════
_SYS = secrets.SystemRandom()


def cell_key(is_sham, arm):
    return (bool(is_sham), arm)


def remaining_counts(counts, records):
    left = dict(counts)
    for r in records:
        left[cell_key(r["is_sham"], r["arm"])] -= 1
    return left


def draw_cell(left):
    """Sequential draw without replacement over the trial cells: exact block
    counts, every order equally likely, nothing stored ahead of time (so a
    resumed block continues from its log)."""
    cells = [k for k in sorted(left, key=lambda k: (k[0], k[1])) if left[k] > 0]
    total = sum(left[k] for k in cells)
    if total <= 0:
        raise ValueError("block complete")
    x = secrets.randbelow(total)
    for k in cells:
        if x < left[k]:
            return k
        x -= left[k]
    raise AssertionError("unreachable")


def draw_trial(pool_names, left, k=K_DECOYS):
    is_sham, arm = draw_cell(left)
    scored = secrets.choice(pool_names)
    decoys = _SYS.sample([n for n in pool_names if n != scored], k)
    return {"is_sham": is_sham, "arm": arm,
            "target_id": None if is_sham else scored,
            "phantom_id": scored if is_sham else None,
            "decoy_ids": decoys}


def scored_id(rec):
    return rec["phantom_id"] if rec["is_sham"] else rec["target_id"]


# ═══ scoring ════════════════════════════════════════════════════════════════
def rank_of_first(angles):
    """Rank (1 = closest) of candidate 0; only strictly closer decoys count."""
    t = angles[0]
    return 1 + sum(1 for d in angles[1:] if d < t)


def score_candidates(vec, cand_vecs):
    ang = [float(a) for a in angles_deg(vec, cand_vecs)[0]]
    return {"target_angle_deg": round(ang[0], 4),
            "decoy_angles_deg": [round(a, 4) for a in ang[1:]],
            "rank": rank_of_first(ang)}


# ═══ ridge maps (14D projection of the scorer space; layer-14 probe) ═══════
class Ridge:
    """Standardised-feature ridge regression with intercept; closed form."""

    def __init__(self, lam):
        self.lam = float(lam)

    def fit(self, X, Y):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.mx = X.mean(0)
        self.sx = X.std(0)
        self.sx[self.sx < 1e-12] = 1.0
        self.my = Y.mean(0)
        Z = (X - self.mx) / self.sx
        d = Z.shape[1]
        if Z.shape[0] >= d:
            self.W = np.linalg.solve(Z.T @ Z + self.lam * np.eye(d), Z.T @ (Y - self.my))
        else:   # dual form when features outnumber samples
            K = Z @ Z.T
            self.W = Z.T @ np.linalg.solve(K + self.lam * np.eye(K.shape[0]), Y - self.my)
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return ((X - self.mx) / self.sx) @ self.W + self.my

    def sha256(self):
        return sha256_hex(canonical_json({
            "lam": self.lam, "mx": array_sha256(self.mx), "sx": array_sha256(self.sx),
            "my": array_sha256(self.my), "W": array_sha256(self.W)}))


def r2_score(Y, P):
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    return float(1.0 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def fit_ridge_cv(X, Y, grid=RIDGE_GRID, folds=CV_FOLDS, seed=CV_SEED):
    """Choose lambda by k-fold CV (pooled R²), refit on everything. Folds are a
    fixed seeded permutation, so the fit is reproducible."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    fold_of = np.empty(n, dtype=int)
    fold_of[perm] = np.arange(n) % folds
    cv = {}
    for lam in grid:
        P = np.empty_like(Y)
        for f in range(folds):
            tr, te = fold_of != f, fold_of == f
            P[te] = Ridge(lam).fit(X[tr], Y[tr]).predict(X[te])
        cv[lam] = r2_score(Y, P)
    best = max(grid, key=lambda l: (cv[l], -l))
    model = Ridge(best).fit(X, Y)
    return model, {"lambda": best, "cv_r2": round(cv[best], 4),
                   "cv_r2_by_lambda": {str(k): round(v, 4) for k, v in cv.items()},
                   "in_sample_r2": round(r2_score(Y, model.predict(X)), 4),
                   "n": int(n), "sha256": model.sha256()}


# ═══ statistics ═════════════════════════════════════════════════════════════
def perm_test_mean_angle(R, T, n_perm=N_PERM, seed=PERM_SEED):
    """Permutation test of alignment between receiver vectors R_i and their
    trial targets T_i. Statistic: mean angle(R_i, T_i). Null: target labels
    exchangeable across the same receiver outputs (true under H0 by design:
    targets come from OS entropy and never reach the receiver). One-sided,
    small = aligned. p = (1 + #{perm <= obs}) / (n_perm + 1)."""
    R = np.asarray(R, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    n = R.shape[0] if R.ndim == 2 else 0
    if n < 2:
        return {"n": int(n), "obs_mean_deg": None, "p": None}
    A = angles_deg(R, T)
    obs = float(np.mean(np.diag(A)))
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = A[idx, rng.permutation(n)].mean()
    k = int(np.sum(null <= obs))
    return {"n": int(n), "obs_mean_deg": round(obs, 4),
            "null_mean_deg": round(float(null.mean()), 4),
            "null_sd_deg": round(float(null.std()), 4),
            "z": round(float((obs - null.mean()) / null.std()), 3) if null.std() > 0 else None,
            "n_perm": int(n_perm), "n_le_obs": k, "p": (1 + k) / (n_perm + 1)}


def excess_alignment(R, T, P):
    """Per trial: angle to the target minus the mean angle to the whole pool.
    Negative = closer to the target than to the pool at large."""
    R = np.asarray(R, dtype=np.float64)
    return (np.diag(angles_deg(R, T)) - angles_deg(R, P).mean(1)).astype(np.float64)


def perm_test_arm_difference(a_phys, a_os, n_perm=N_PERM, seed=PERM_SEED):
    """Is the physical arm more aligned than the OS arm? Statistic: mean excess
    alignment (physical) minus mean (OS); null: arm labels exchangeable.
    One-sided (physical more aligned = more negative)."""
    a_phys = np.asarray(a_phys, dtype=np.float64)
    a_os = np.asarray(a_os, dtype=np.float64)
    if len(a_phys) < 2 or len(a_os) < 2:
        return {"n_physical": len(a_phys), "n_os": len(a_os), "p": None}
    allv = np.concatenate([a_phys, a_os])
    n1 = len(a_phys)
    obs = float(a_phys.mean() - a_os.mean())
    rng = np.random.default_rng(seed + 1)
    null = np.empty(n_perm)
    for b in range(n_perm):
        s = rng.permutation(allv)
        null[b] = s[:n1].mean() - s[n1:].mean()
    k = int(np.sum(null <= obs))
    return {"n_physical": int(n1), "n_os": int(len(a_os)), "obs_diff_deg": round(obs, 4),
            "null_sd_deg": round(float(null.std()), 4), "n_perm": int(n_perm),
            "p": (1 + k) / (n_perm + 1)}


def binom_sf(k, n, p0):
    """P(X >= k), X ~ Binomial(n, p0); exact."""
    if k <= 0:
        return 1.0
    return float(sum(math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1)))


def binom_test_hits(hits, n, p0=CHANCE_TOP1):
    return {"hits": int(hits), "n": int(n), "rate": round(hits / n, 4) if n else None,
            "p0": p0, "p": binom_sf(hits, n, p0) if n else None}


def binom_critical(n, p0=CHANCE_TOP1, alpha=ALPHA):
    """Smallest hit count significant at alpha (one-sided)."""
    for k in range(n + 1):
        if binom_sf(k, n, p0) < alpha:
            return k
    return None


def binom_power(n, p_true, p0=CHANCE_TOP1, alpha=ALPHA):
    k = binom_critical(n, p0, alpha)
    return None if k is None else binom_sf(k, n, p_true)


def sensitivity(n):
    """What a block of n active trials could see, in top-1 terms (exact binomial)."""
    k = binom_critical(n)
    return {"n": n, "hits_needed": k, "rate_needed": round(k / n, 4) if k else None,
            "power": {f"{r:.2f}": round(binom_power(n, r), 3) for r in SENSITIVITY_RATES}
            if k else {}}


def holm(pvals):
    """Holm step-down adjusted p-values (dict name -> p; None passes through)."""
    items = sorted([(p, k) for k, p in pvals.items() if p is not None])
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    for k, p in pvals.items():
        if p is None:
            out[k] = None
    return out


# ═══ pre-registration ═══════════════════════════════════════════════════════
EXPERIMENT = "zero-bit hinterland permeability"
FRAMEWORK = {
    "H1": ("Qualia_Algebra_rev2_DRAFT_2026-10-20: the hinterland 'holds other observers' (§3.3); "
           "the filter and its opening, permeability (§4.2)"),
    "H0_law_p": ("Qualia Algebra rev. 1 §5.4, Law P (doi:10.5281/zenodo.23308151); withdrawn in the "
                 "rev. 2 draft"),
}


def hypotheses():
    return {
        "H1": ("The author's hypothesis, zero-bit hinterland permeability: a shared field of "
               "consciousness, so content a sender holds in mind reaches the receiver with zero "
               "classical bits sent. In rev. 2's terms the sender's held target sits in the "
               "receiver's hinterland (§3.3), and the question is whether it passes the "
               "receiver's filter (§4.2). Under H1 the effect can only act through the "
               "receiver's sampling uniforms, the one door the replay audit leaves open, and the "
               "physical-entropy arm is where that door is open to live physical noise."),
        "H0": ("No alignment between the receiver's outputs and the sender's target beyond "
               "chance."),
        "who_predicts_H0": ("Law P at m = 0 (Qualia Algebra rev. 1, §5.4; stripped from the "
                            "rev. 2 draft on 2026-10-20) and the no-signaling expectation of "
                            "standard physics. The test cannot separate those two; it tests H1 "
                            "against both."),
        "what_a_null_means": ("Not detected in this configuration, at the stated sensitivity. A "
                              "null does not rule out a shared field: the effect may be smaller "
                              "than the block can see, or need something this setup lacks. Rev. "
                              "2 separates permeability from breach by whether the witness is "
                              "held (§4.2), and the framework does not claim a language model "
                              "holds one (§11), so a null bears on machine receivers only."),
        "what_a_hit_reaches": ("Coupling outside every audited classical channel. Not the locality "
                               "assumption of P1 (§5.4): nothing here is spacelike-separated."),
    }


def analysis_plan():
    return {
        "primary": (f"Physical arm, active trials: permutation test ({N_PERM} random permutations "
                    f"of target labels across the same receiver outputs; numpy PCG64 seed "
                    f"{PERM_SEED}) of the mean angle between the receiver output's embedding in "
                    "the E1 instilled all-MiniLM-L6-v2 space and the target's embedding ('NAME: "
                    "description'). p = (1 + #{perm <= obs}) / (N + 1). H0 rejected at "
                    f"p < {ALPHA}."),
        "secondary": {
            "OS": "The primary test on the OS-entropy arm's active trials.",
            "ARM_DIFF": ("Physical vs OS: difference in mean excess alignment (angle to target "
                         "minus mean angle to the pool), arm labels permuted, one-sided."),
            "H_top1": (f"Physical arm: exact one-sided binomial of top-1 hits (rank 1 of "
                       f"{K_DECOYS + 1}) against p0 = {CHANCE_TOP1}."),
            "S14": ("Physical arm: the primary test with receiver vectors mapped into the "
                    "dictionary's 14D content space (ridge fitted on all 3,108 concepts) and "
                    "targets at their dictionary coordinates."),
            "L14": (f"Physical arm: the primary test on the receiver's layer-{LAYER} state (mean "
                    "over generated content tokens) decoded to 14D by a ridge probe fitted on "
                    "the 3,108 concepts before trial 1. This is a second reading of the same "
                    "tokens, not independent evidence."),
            "multiplicity": "Holm across the five secondaries; reported, not decisive.",
        },
        "controls": {
            "sham": ("Sham trials (no target shown or sent) are scored against a phantom target "
                     "drawn the same way: the primary test on shams, both arms pooled, is a "
                     "negative control."),
            "attractor": ("Nearest pool concept to each output in the primary space, counted over "
                          "sham and all trials (static semantic bias)."),
            "calibration": (f"Positive control before the block, in a separate worker: {CAL_N} "
                            "generations with the target's name in the prompt (about 5 bits). "
                            f"The instrument passes at >= {CAL_MIN_HITS}/{CAL_N} top-1."),
            "sensitivity": ("Every report states what the block could see: top-1 hits needed at "
                            "alpha and the power at true top-1 rates of 35, 40 and 45 percent."),
        },
        "validity": {
            "V1_prompt": "Every trial's receiver prompt token ids hash to the registered value.",
            "V2_channel": ("Every line written to the receiver during the block is 'GO' or "
                           "'GO HW', and each matches its trial's arm (arms are drawn from OS "
                           "entropy independently of targets)."),
            "V3_replay": (f"After the block, a fresh receiver process with no sender running "
                          f"regenerates every trial from its logged uniforms; at least "
                          f"{REPLAY_REQUIRED:.0%} must match token for token."),
            "V4_sham": f"The sham negative control is not significant (p >= {ALPHA}).",
            "V5_overlap": "Mode B only: every receiver generation window overlaps its sender's.",
            "V6_entropy": ("The physical source passed its start-up health check and every trial "
                           "drew its uniforms from its own arm's source."),
        },
        "decision": (
            "H0 rejected in the physical arm AND V1-V6 pass -> SIGNAL_DETECTED: content reached "
            "the receiver with zero classical bits sent, through the uniforms drawn at "
            "transmission. That contradicts Law P at m = 0 and standard physics' no-signaling "
            "expectation, and needs independent replication, first on a second model family. H0 rejected with any check failing "
            "-> ARTIFACT: a classical channel was not closed. H0 retained -> NOT_DETECTED in "
            "this configuration, reported with its sensitivity; informative about this setup "
            "only if the positive control passed."),
    }


def build_prereg(*, mode, dry_run, counts, pool_info, scorer_info, proj14_info, probe_info,
                 calibration, entropy_health, receiver_ready, code_sha256, env, created_utc,
                 model_id=MODEL_ID):
    n_active = sum(v for (s, _), v in counts.items() if not s)
    n_sham = sum(v for (s, _), v in counts.items() if s)
    n_phys = counts[(False, "physical")]
    return {
        "suite": SUITE, "version": VERSION, "created_utc": created_utc,
        "dry_run": bool(dry_run),
        "status": ("DRY RUN - not a registered block" if dry_run
                   else "REGISTERED BLOCK - fixed before trial 1"),
        "experiment": EXPERIMENT, "framework_version": FRAMEWORK,
        "hypotheses": hypotheses(),
        "law_p": ("Qualia Algebra rev. 1 §5.4 (doi:10.5281/zenodo.23308151): m classical bits "
                  "give at most m bits about the sender's private inputs; at m = 0, no signaling."),
        "mode": mode, "mode_label": MODE_LABEL[mode],
        "trials": {"n_active": n_active, "n_sham": n_sham, "n_total": n_active + n_sham,
                   "cells": {f"{'sham' if s else 'active'}_{a}": v
                             for (s, a), v in sorted(counts.items())},
                   "k_decoys": K_DECOYS, "chance_top1": CHANCE_TOP1,
                   "schedule": ("each trial's cell (active/sham x physical/os) drawn "
                                "sequentially without replacement with secrets.randbelow")},
        "sensitivity_primary": sensitivity(n_phys),
        "model_id": model_id, "layer": LAYER,
        "receiver": {"prompt": RECEIVER_PROMPT, "prompt_sha256": sha256_hex(RECEIVER_PROMPT),
                     "chat_template": "tokenizer.apply_chat_template, add_generation_prompt",
                     "prompt_ids_sha256": receiver_ready["prompt_ids_sha256"],
                     "n_prompt_tokens": receiver_ready["n_prompt_tokens"],
                     "generation": GEN["receiver_" + mode],
                     "sampler": ("softmax at temperature (float64), nucleus top-p, inverse CDF "
                                 "on one uniform per token; no top-k, no repetition penalty, no "
                                 "torch RNG"),
                     "commands": GO_CMD,
                     "isolation": ("own OS process (subprocess.Popen), own CUDA context, fresh KV "
                                   "cache each trial; stdin carries only the arm's GO line during "
                                   "the block; torch deterministic algorithms; TF32 off")},
        "entropy": {"arms": {"physical": ("Intel RDSEED read live at each token inside the "
                                          "receiver process (CPU thermal-noise entropy source; "
                                          "no fallback)"),
                             "os": "os.urandom (kernel ChaCha20 CSPRNG) read at each token"},
                    "uniform": "53 bits per token: (64-bit draw >> 11) / 2**53",
                    "health_at_start": entropy_health,
                    "targets_decoys_cells": "secrets (OS entropy) in the parent",
                    "analysis_permutations": f"numpy PCG64 seed {PERM_SEED}"},
        "sender": ({"template": SENDER_TEMPLATE, "sham_prompt": SENDER_SHAM_PROMPT,
                    "generation": GEN["sender"], "uniforms": "os.urandom",
                    "isolation": "own OS process, own CUDA context",
                    "synchronisation": "threading.Barrier releases both commands together"}
                   if mode == "B" else
                   {"who": "the person at the notebook", "timing": TIMING_A,
                    "display": ("target name + dictionary description during HOLD and TRANSMIT; "
                                "'REST / EMPTY' on sham trials; the arm is never shown; no "
                                "receiver text or feedback until the block is complete")}),
        "target_pool": pool_info,
        "scorer": scorer_info, "projection_14d": proj14_info, "probe_layer14": probe_info,
        "calibration": calibration,
        "analysis_plan": analysis_plan(),
        "pass_bar": {"primary_alpha": ALPHA, "n_perm": N_PERM,
                     "replay_required": REPLAY_REQUIRED, "calibration_min_hits": CAL_MIN_HITS},
        "code_sha256": code_sha256, "environment": env,
    }


def prereg_sha256(prereg):
    return sha256_hex(canonical_json(prereg))


# ═══ analysis ═══════════════════════════════════════════════════════════════
def _vecs(records, key):
    return np.array([r[key] for r in records], dtype=np.float64)


def attractor_counts(R, pool_names, pool_emb):
    if len(R) == 0:
        return {"counts": {}, "max_share": None, "top": [], "n_distinct": 0, "n": 0}
    A = angles_deg(R, pool_emb)
    counts = {}
    for i in np.argmin(A, axis=1):
        counts[pool_names[i]] = counts.get(pool_names[i], 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"counts": counts, "max_share": round(top[0][1] / len(R), 4),
            "top": top[:8], "n_distinct": len(counts), "n": len(R)}


def _arm_block(act, emb, v14):
    """Every test of one arm's active trials."""
    if not act:
        return {"n": 0}
    out = {"primary": perm_test_mean_angle(_vecs(act, "receiver_vec"),
                                           [emb[scored_id(r)] for r in act]),
           "H_top1": binom_test_hits(sum(1 for r in act if r["rank"] == 1), len(act)),
           "rank_counts": {str(k): sum(1 for r in act if r["rank"] == k)
                           for k in range(1, K_DECOYS + 2)},
           "S14": perm_test_mean_angle(_vecs(act, "proj14_vec"),
                                       [v14[scored_id(r)] for r in act])}
    l14 = [r for r in act if r.get("layer14_vec14") is not None]
    out["L14"] = (perm_test_mean_angle(_vecs(l14, "layer14_vec14"),
                                       [v14[scored_id(r)] for r in l14])
                  if len(l14) >= 2 else {"n": len(l14), "p": None})
    out["sensitivity"] = sensitivity(len(act))
    return out


def analyze(records, pool, *, calibration=None, channel=None, replay=None, entropy=None,
            mode="A"):
    """Everything the block reports, from the trial log alone.
    pool: {"names": [...], "emb": {name: 384d}, "vec14": {name: 14d}}."""
    emb, v14, names = pool["emb"], pool["vec14"], pool["names"]
    P = np.array([emb[n] for n in names])
    act = {a: [r for r in records if not r["is_sham"] and r["arm"] == a] for a in ARMS}
    sham = [r for r in records if r["is_sham"]]
    out = {"n_trials": len(records),
           "cells": {f"{'sham' if s else 'active'}_{a}":
                     sum(1 for r in records if r["is_sham"] == s and r["arm"] == a)
                     for s in (False, True) for a in ARMS}}
    out["arms"] = {a: _arm_block(act[a], emb, v14) for a in ARMS}
    phys, osb = out["arms"]["physical"], out["arms"]["os"]
    out["primary"] = phys.get("primary", {"n": 0, "p": None})
    ex = {a: (excess_alignment(_vecs(act[a], "receiver_vec"),
                               [emb[scored_id(r)] for r in act[a]], P) if act[a] else [])
          for a in ARMS}
    out["ARM_DIFF"] = perm_test_arm_difference(ex["physical"], ex["os"])
    out["secondary_holm"] = holm({
        "OS": (osb.get("primary") or {}).get("p"), "ARM_DIFF": out["ARM_DIFF"]["p"],
        "H_top1": (phys.get("H_top1") or {}).get("p"), "S14": (phys.get("S14") or {}).get("p"),
        "L14": (phys.get("L14") or {}).get("p")})
    if sham:
        out["sham_control"] = perm_test_mean_angle(_vecs(sham, "receiver_vec"),
                                                   [emb[scored_id(r)] for r in sham])
        out["sham_top1"] = binom_test_hits(sum(1 for r in sham if r["rank"] == 1), len(sham))
    out["attractor_sham"] = attractor_counts(_vecs(sham, "receiver_vec") if sham else [],
                                             names, P)
    out["attractor_all"] = attractor_counts(_vecs(records, "receiver_vec") if records else [],
                                            names, P)
    allact = act["physical"] + act["os"]
    if mode == "B" and allact and all("sender_rank" in r for r in allact):
        out["sender_top1_active"] = binom_test_hits(
            sum(1 for r in allact if r["sender_rank"] == 1), len(allact))

    v = {}
    v["V1_prompt"] = {"distinct_prompt_ids_sha256": sorted({r["prompt_ids_sha256"] for r in records}),
                      "pass": len({r["prompt_ids_sha256"] for r in records}) == 1}
    v["prompt_state"] = {"distinct": len({r.get("prompt_state_sha256") for r in records}),
                         "note": "layer-14 state at the last prompt token; one value expected"}
    if channel is not None:
        v["V2_channel"] = dict(channel, **{"pass": bool(channel.get("ok"))})
    if replay is not None:
        rate = replay["n_match"] / replay["n"] if replay["n"] else 0.0
        v["V3_replay"] = dict(replay, rate=round(rate, 4), **{"pass": rate >= REPLAY_REQUIRED})
    if sham and out["sham_control"]["p"] is not None:
        v["V4_sham"] = {"p": out["sham_control"]["p"], "pass": out["sham_control"]["p"] >= ALPHA}
    if mode == "B":
        ov = [r.get("overlap_ms") for r in records]
        v["V5_overlap"] = {"min_overlap_ms": min(ov) if ov and None not in ov else None,
                           "pass": bool(ov) and None not in ov and min(ov) > 0}
    src_ok = all(r.get("u_source") == ARM_SOURCE[r["arm"]] for r in records)
    v["V6_entropy"] = {"health_at_start": entropy, "every_trial_on_its_arm": src_ok,
                       "pass": src_ok and bool((entropy or {}).get("pass"))}
    out["validity"] = v
    out["calibration"] = calibration
    out["verdict"] = verdict(out)
    return out


def _sens_text(s):
    if not s or not s.get("hits_needed"):
        return "sensitivity not computable at this size"
    pw = s["power"]
    return (f"with n = {s['n']}, the block needed {s['hits_needed']} top-1 hits "
            f"({s['rate_needed']:.0%}); it would have caught a true top-1 rate of 40% with "
            f"probability {pw.get('0.40')} and 45% with {pw.get('0.45')}")


def verdict(out):
    p = (out.get("primary") or {}).get("p")
    checks = {k: c.get("pass") for k, c in out.get("validity", {}).items() if "pass" in c}
    failed = sorted(k for k, ok in checks.items() if ok is False)
    cal_ok = (out.get("calibration") or {}).get("pass")
    os_p = (((out.get("arms") or {}).get("os") or {}).get("primary") or {}).get("p")
    os_note = (f" The OS-entropy arm reached p = {os_p:.4g} (secondary)."
               if os_p is not None and os_p < ALPHA else "")
    if p is None:
        return {"code": "NO_DATA", "text": "No physical-arm active trials to test."}
    if p < ALPHA:
        if failed:
            return {"code": "ARTIFACT",
                    "text": (f"Alignment in the physical arm (p = {p:.4g}), but validity checks "
                             f"failed: {', '.join(failed)}. A classical channel was not closed; "
                             f"this is not evidence for H1.{os_note}")}
        return {"code": "SIGNAL_DETECTED",
                "text": (f"Alignment detected in the physical-entropy arm (p = {p:.4g}) with "
                         "every channel check passing: content held by another observer, in the "
                         "receiver's hinterland, reached it with zero classical bits sent, "
                         "through the uniforms drawn at transmission. This contradicts Law P at "
                         "m = 0 and the no-signaling expectation of standard physics; replicate "
                         "it on a second model family before building on it."
                         f"{os_note}")}
    sens = _sens_text(((out.get("arms") or {}).get("physical") or {}).get("sensitivity"))
    cal = ("The positive control passed, so the instrument could see a real channel."
           if cal_ok else
           "The positive control did not pass (or was not run), so the instrument may not "
           "have been able to see an effect.")
    tail = f" Validity checks failing: {', '.join(failed)}." if failed else ""
    return {"code": "NOT_DETECTED",
            "text": (f"Not detected in this configuration (physical arm p = {p:.4g}); {sens}. "
                     f"This does not rule out a shared field, only an effect this setup could "
                     f"see; and the receiver is a language model, which rev. 2 does not claim "
                     f"holds the witness its permeability needs. {cal}{os_note}{tail}")}


# ═══ jsonl log ══════════════════════════════════════════════════════════════
def read_jsonl(path):
    header, trials, footer = None, [], None
    if not os.path.exists(path):
        return header, trials, footer
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue          # a torn last line after a crash; that trial reruns
            t = obj.get("record_type")
            if t == "header":
                header = obj
            elif t == "trial":
                trials.append(obj)
            elif t == "block_end":
                footer = obj
    return header, trials, footer


def append_jsonl(path, obj, mirror=None):
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    for p in [path] + ([mirror] if mirror else []):
        with open(p, "a") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def round_list(v, d=6):
    return None if v is None else [round(float(x), d) for x in v]
