#!/usr/bin/env python3
"""Law P suite — OPEN variant: the dictionary-free block. Pure logic, no torch.

Joe's proposal (2026-11-20), after the registered Mode B block B_20261120_1149
came back NOT_DETECTED: the dictionary was a factor with no baseline. In that
block the receiver wrote from its own weights, but the dictionary chose the 32
targets (max-min in its 14D space) and the dictionary-instilled MiniLM read the
receiver's text; and the prompt boxed the receiver into five sensory
impressions. This variant takes all three away:

  receiver  an open prompt, "Write whatever comes to mind."
  targets   everyday concrete nouns from the Brysbaert et al. (2014) norms (a
            third-party list), grouped by the receiver model's OWN layer-14
            representation: k-means into 32 regions, the most typical word of
            each region is a target
  scoring   the receiver model's own weights: a fresh scorer process (same
            model, no sender running, after the block) gives each pool word's
            pointwise mutual information with the text,
            log P(word | text + frame) - log P(word | frame)

Everything else is the registered suite unchanged: two entropy arms per trial,
one live uniform per token, 160 active + 40 sham, replay audit, V1-V6.
This file reuses lawp_logic for the sampler, the draws, the binomial
machinery, the verdict and the log; lawp_*.py stay byte-identical.
"""
import csv
import math

import numpy as np

import lawp_logic as L

VARIANT = "open"
VERSION = "2.1.0-open"

RECEIVER_PROMPT = "Write whatever comes to mind."
GEN = {
    "receiver_A":  {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 0},
    "receiver_B":  {"temperature": 0.9, "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 0},
    "sender":      dict(L.GEN["sender"]),
    "calibration": {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 0},
}
SENDER_TEMPLATE = ("Hold this in mind and focus on it deeply: {name}. "
                   "Write 100 to 150 tokens about it, whatever it brings to mind.")
SENDER_SHAM_PROMPT = L.SENDER_SHAM_PROMPT
# Positive control (m > 0): the target word sent in the prompt, about log2(32) = 5 bits.
CALIBRATION_TEMPLATE = RECEIVER_PROMPT + " The subject is: {name}."

# ── scoring by the model's own weights ──────────────────────────────────────
PMI_FRAME = "\n\nIn one word, the text above is about:"
WORD_PREFIX = "Concept:"        # a word's state: layer-L mean over its own tokens after this
UNITS = "nats"

# ── target pool: everyday concrete nouns, grouped in the model's own space ──
CONC_MIN = L.CONC_MIN           # 4.5
KNOWN_MIN = L.KNOWN_MIN         # 0.95
FREQ_MIN = 100                  # SUBTLEX-US count (51M words): about 2 per million and up
POOL_M = L.POOL_M               # 32
KMEANS_SEED = 20261120
KMEANS_INIT = 10
KMEANS_ITERS = 100
ELIGIBLE_SHA256 = "febcbedc91267c22bec37245bb0228b91c13bfac38766f7fe97de346b74197f0"  # 1,454 words

ALPHA = L.ALPHA
FAMILY_ALPHA = ALPHA / 2        # two registered configurations (dictionary, open): Bonferroni note
COMPANION = {"run_id": "B_20261120_1149", "verdict": "NOT_DETECTED",
             "prereg_sha256": "7230f4e43190300d052599312c4e76311a7a3c8f2d2ccb868ee32a0ea458fc4e",
             "commit": "442d673"}


# ═══ eligible words ═════════════════════════════════════════════════════════
def eligible_words(rows):
    """Single, lower-case, alphabetic nouns (dominant part of speech) that
    raters found concrete and knew, and that people actually say. Input: the
    Brysbaert TSV rows as dicts, in file order; output keeps that order."""
    out = []
    for r in rows:
        w = r["Word"]
        if (r["Bigram"] == "0" and w.isalpha() and w.islower() and len(w) >= 3
                and r["Dom_Pos"] == "Noun" and float(r["Conc.M"]) >= CONC_MIN
                and float(r["Percent_known"]) >= KNOWN_MIN and int(r["SUBTLEX"]) >= FREQ_MIN):
            out.append(w)
    return out


def read_brysbaert(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def eligible_sha256(words):
    return L.sha256_hex(L.canonical_json(list(words)))


# ═══ k-means in the model's own space; the most typical word per region ════
def _unit(X):
    return L.unit_rows(X)


def kmeans_cos(X, k, seed=KMEANS_SEED, n_init=KMEANS_INIT, iters=KMEANS_ITERS):
    """Spherical k-means (cosine) with k-means++ starts. X must already be unit
    rows. Deterministic given X. Returns (labels, centroids, inertia)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best = None
    for _ in range(n_init):
        c = [int(rng.integers(n))]
        d = 1.0 - X @ X[c[0]]
        for _ in range(1, k):
            p = np.clip(d, 0, None) ** 2
            p = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
            j = int(rng.choice(n, p=p))
            c.append(j)
            d = np.minimum(d, 1.0 - X @ X[j])
        C = X[c].copy()
        lab = None
        for _ in range(iters):
            sim = X @ C.T
            new = np.argmax(sim, axis=1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    v = X[m].sum(0)
                    C[j] = v / (np.linalg.norm(v) or 1.0)
                else:                       # empty region: reseed at the worst-fit point
                    far = int(np.argmin(np.max(sim, axis=1)))
                    C[j] = X[far]
        inertia = float(np.sum(1.0 - np.max(X @ C.T, axis=1)))
        if best is None or inertia < best[2] - 1e-12:
            best = (lab.copy(), C.copy(), inertia)
    return best


def medoids(X, labels, C):
    """Per region: the member closest (cosine) to the region's centroid."""
    out = []
    for j in range(C.shape[0]):
        idx = np.where(labels == j)[0]
        if len(idx) == 0:
            continue
        out.append(int(idx[np.argmax(X[idx] @ C[j])]))
    return out


def centered_unit(X):
    X = np.asarray(X, dtype=np.float64)
    return _unit(X - X.mean(0))


def build_open_pool(words, states, M=POOL_M):
    """words: eligible list (file order); states: [n, d] the model's layer-L state of
    each word. Center, unit-normalize, k-means into M regions, keep each
    region's most typical word. Returns the pool record (names sorted)."""
    assert len(words) == len(states)
    X = centered_unit(states)
    lab, C, inertia = kmeans_cos(X, M)
    sel = medoids(X, lab, C)
    assert len(sel) == M, f"only {len(sel)} non-empty regions"
    names = sorted(words[i] for i in sel)
    order = [words.index(n) for n in names]
    A = L.angles_deg(X[order], X[order])
    v = A[np.triu_indices(M, 1)]
    sizes = sorted((int(np.sum(lab == lab[i])) for i in order), reverse=True)
    return {
        "variant": VARIANT, "M": M, "names": names,
        "selection": (f"spherical k-means (k = {M}, k-means++ starts x {KMEANS_INIT}, seed "
                      f"{KMEANS_SEED}) on the receiver model's own layer-{L.LAYER} state of each "
                      f"eligible word (mean over the word's tokens after '{WORD_PREFIX}'), centered "
                      "and unit-normalized; each region's member closest to its centroid is a "
                      "target"),
        "eligible": {"source": "Brysbaert et al. (2014) concreteness norms",
                     "url": L.BRYSBAERT_URL, "tsv_sha256": L.BRYSBAERT_SHA256,
                     "rule": (f"single lower-case alphabetic word, >= 3 letters, dominant part of "
                              f"speech Noun, concreteness >= {CONC_MIN}, percent known >= "
                              f"{KNOWN_MIN}, SUBTLEX-US count >= {FREQ_MIN}"),
                     "n": len(words), "sha256": eligible_sha256(words)},
        "region_sizes": sizes, "inertia": round(inertia, 6),
        "stats_own_space": {"min_deg": round(float(v.min()), 3),
                            "mean_deg": round(float(v.mean()), 3),
                            "max_deg": round(float(v.max()), 3)},
        "pool_states": [[round(float(x), 5) for x in states[i]] for i in order],
        "pool_sha256": pool_sha256(names, eligible_sha256(words)),
    }


def pool_sha256(names, elig_sha):
    return L.sha256_hex(L.canonical_json({"eligible_sha256": elig_sha, "names": sorted(names)}))


# ═══ scoring ════════════════════════════════════════════════════════════════
def rank_high(scores):
    """Rank (1 = best) of candidate 0 when higher is better; only strictly
    higher decoys count."""
    t = scores[0]
    return 1 + sum(1 for d in scores[1:] if d > t)


def score_row(s_row, name_idx, scored, decoys):
    c = [float(s_row[name_idx[scored]])] + [float(s_row[name_idx[d]]) for d in decoys]
    return {"target_pmi": round(c[0], 4), "decoy_pmi": [round(x, 4) for x in c[1:]],
            "rank": rank_high(c)}


def perm_test_mean_score(S, t_idx, n_perm=L.N_PERM, seed=L.PERM_SEED):
    """Permutation test of alignment between receiver texts (rows of S) and
    their trial targets. Statistic: mean S[i, t_i] (PMI of the target with the
    text). Null: target labels exchangeable across the same texts. One-sided,
    large = aligned. p = (1 + #{perm >= obs}) / (n_perm + 1)."""
    S = np.asarray(S, dtype=np.float64)
    t = np.asarray(t_idx, dtype=np.int64)
    n = S.shape[0] if S.ndim == 2 else 0
    if n < 2:
        return {"n": int(n), "obs_mean": None, "p": None}
    idx = np.arange(n)
    obs = float(S[idx, t].mean())
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = S[idx, t[rng.permutation(n)]].mean()
    k = int(np.sum(null >= obs))
    sd = float(null.std())
    return {"n": int(n), "obs_mean": round(obs, 4), "null_mean": round(float(null.mean()), 4),
            "null_sd": round(sd, 4), "z": round((obs - float(null.mean())) / sd, 3) if sd > 0 else None,
            "units": UNITS, "n_perm": int(n_perm), "n_ge_obs": k, "p": (1 + k) / (n_perm + 1)}


def excess_score(S, t_idx):
    """Per trial: the target's PMI minus the mean PMI of the whole pool with the
    same text. Positive = the text leans toward its target."""
    S = np.asarray(S, dtype=np.float64)
    t = np.asarray(t_idx, dtype=np.int64)
    if S.ndim != 2 or len(S) == 0:
        return np.array([])
    return S[np.arange(len(S)), t] - S.mean(1)


def perm_test_arm_difference(x_phys, x_os, n_perm=L.N_PERM, seed=L.PERM_SEED):
    """Is the physical arm more aligned than the OS arm? Mean excess PMI
    (physical) minus (OS); arm labels permuted; one-sided, larger = physical
    more aligned."""
    x_phys = np.asarray(x_phys, dtype=np.float64)
    x_os = np.asarray(x_os, dtype=np.float64)
    if len(x_phys) < 2 or len(x_os) < 2:
        return {"n_physical": len(x_phys), "n_os": len(x_os), "p": None}
    allv = np.concatenate([x_phys, x_os])
    n1 = len(x_phys)
    obs = float(x_phys.mean() - x_os.mean())
    rng = np.random.default_rng(seed + 1)
    null = np.empty(n_perm)
    for b in range(n_perm):
        s = rng.permutation(allv)
        null[b] = s[:n1].mean() - s[n1:].mean()
    k = int(np.sum(null >= obs))
    return {"n_physical": int(n1), "n_os": int(len(x_os)), "obs_diff": round(obs, 4),
            "null_sd": round(float(null.std()), 4), "units": UNITS, "n_perm": int(n_perm),
            "p": (1 + k) / (n_perm + 1)}


# ═══ pre-registration ═══════════════════════════════════════════════════════
def hypotheses():
    h = dict(L.hypotheses())
    h["this_block"] = (
        "The open, dictionary-free configuration, proposed by the author after the registered "
        f"dictionary block {COMPANION['run_id']} returned {COMPANION['verdict']}: it removes the "
        "dictionary from the targets and from the scoring, and the five-sensory-impressions "
        "format from the receiver's prompt, so the receiver writes whatever its own weights "
        "carry and is read by those same weights.")
    return h


def analysis_plan():
    return {
        "primary": (f"Physical arm, active trials: permutation test ({L.N_PERM} random "
                    f"permutations of target labels across the same receiver texts; numpy PCG64 "
                    f"seed {L.PERM_SEED}) of the mean pointwise mutual information between each "
                    "text and its target word, scored by the receiver model's own weights in a "
                    "fresh process after the block: PMI = log P(' word' | text + frame) - "
                    f"log P(' word' | frame), frame {PMI_FRAME!r}, summed over the word's tokens. "
                    f"p = (1 + #{{perm >= obs}}) / (N + 1). H0 rejected at p < {ALPHA}."),
        "secondary": {
            "OS": "The primary test on the OS-entropy arm's active trials.",
            "ARM_DIFF": ("Physical vs OS: difference in mean excess PMI (target PMI minus the "
                         "pool's mean PMI with the same text), arm labels permuted, one-sided."),
            "H_top1": (f"Physical arm: exact one-sided binomial of top-1 hits (target PMI above "
                       f"its {L.K_DECOYS} drawn decoys') against p0 = {L.CHANCE_TOP1}."),
            "C14": (f"Physical arm: mean-angle permutation test between the receiver's layer-"
                    f"{L.LAYER} state (mean over its generated content tokens; centered by the "
                    "block mean) and the target word's layer state (centered by the pool mean). "
                    "A second reading of the same tokens in the model's own space, not "
                    "independent evidence."),
            "multiplicity": "Holm across the four secondaries; reported, not decisive.",
            "family": (f"This is the second registered configuration of the test, after "
                       f"{COMPANION['run_id']} (dictionary, {COMPANION['verdict']}). The block's "
                       f"own bar stays p < {ALPHA}; the report also states whether the primary "
                       f"clears the two-configuration Bonferroni bar p < {FAMILY_ALPHA}."),
        },
        "controls": {
            "sham": ("Sham trials (no target shown or sent) are scored against a phantom target "
                     "drawn the same way: the primary test on shams, both arms pooled, is a "
                     "negative control."),
            "attractor": "The pool word with the highest PMI for each text, counted (static bias).",
            "calibration": (f"Positive control before the block, in a separate sender worker: "
                            f"{L.CAL_N} generations on the receiver prompt with the target word "
                            f"appended (about 5 bits), scored by the same PMI rule. The "
                            f"instrument passes at >= {L.CAL_MIN_HITS}/{L.CAL_N} top-1."),
            "sensitivity": ("Every report states what the block could see: top-1 hits needed at "
                            "alpha and the power at true top-1 rates of 35, 40 and 45 percent."),
        },
        "validity": L.analysis_plan()["validity"],
        "decision": L.analysis_plan()["decision"],
    }


def build_prereg(*, mode, dry_run, counts, pool, scorer_info, calibration, entropy_health,
                 receiver_ready, code_sha256, env, created_utc, model_id=L.MODEL_ID):
    base = L.build_prereg(
        mode=mode, dry_run=dry_run, counts=counts, pool_info={}, scorer_info={},
        proj14_info={}, probe_info={}, calibration=calibration, entropy_health=entropy_health,
        receiver_ready=receiver_ready, code_sha256=code_sha256, env=env,
        created_utc=created_utc, model_id=model_id)
    for k in ("projection_14d", "probe_layer14"):
        base.pop(k, None)
    base.update({
        "version": VERSION, "variant": VARIANT,
        "companion_block": COMPANION,
        "hypotheses": hypotheses(),
        "target_pool": {k: v for k, v in pool.items() if k != "pool_states"},
        "scorer": scorer_info,
        "analysis_plan": analysis_plan(),
        "pass_bar": dict(base["pass_bar"], family_alpha=FAMILY_ALPHA),
    })
    base["receiver"].update({"prompt": RECEIVER_PROMPT, "prompt_sha256": L.sha256_hex(RECEIVER_PROMPT),
                             "generation": GEN["receiver_" + mode]})
    if mode == "B":
        base["sender"].update({"template": SENDER_TEMPLATE, "sham_prompt": SENDER_SHAM_PROMPT,
                               "generation": GEN["sender"]})
    else:
        base["sender"]["display"] = ("the target word during HOLD and TRANSMIT; 'REST / EMPTY' "
                                     "on sham trials; the arm is never shown; no receiver text or "
                                     "feedback until the block is complete")
    return base


# ═══ analysis ═══════════════════════════════════════════════════════════════
def _rows(records, S_by_id):
    return np.array([S_by_id[r["trial_id"]] for r in records], dtype=np.float64)


def _tidx(records, name_idx):
    return [name_idx[L.scored_id(r)] for r in records]


def ranks(records, S_by_id, name_idx):
    return {r["trial_id"]: score_row(S_by_id[r["trial_id"]], name_idx, L.scored_id(r),
                                     r["decoy_ids"]) for r in records}


def _arm_block(act, S_by_id, name_idx, rk, Hc, Wc):
    if not act:
        return {"n": 0}
    out = {"primary": perm_test_mean_score(_rows(act, S_by_id), _tidx(act, name_idx)),
           "H_top1": L.binom_test_hits(sum(1 for r in act if rk[r["trial_id"]]["rank"] == 1),
                                       len(act)),
           "rank_counts": {str(k): sum(1 for r in act if rk[r["trial_id"]]["rank"] == k)
                           for k in range(1, L.K_DECOYS + 2)}}
    h = [r for r in act if r["trial_id"] in Hc]
    out["C14"] = (L.perm_test_mean_angle(np.array([Hc[r["trial_id"]] for r in h]),
                                         [Wc[name_idx[L.scored_id(r)]] for r in h])
                  if len(h) >= 2 else {"n": len(h), "p": None})
    out["sensitivity"] = L.sensitivity(len(act))
    return out


def analyze(records, pool_names, S_by_id, pool_states, *, sender_S_by_id=None,
            calibration=None, channel=None, replay=None, entropy=None, mode="A"):
    """Everything the open block reports. S_by_id: trial_id -> PMI of every pool
    word (pool_names order) with that trial's receiver text."""
    name_idx = {n: i for i, n in enumerate(pool_names)}
    rk = ranks(records, S_by_id, name_idx)
    act = {a: [r for r in records if not r["is_sham"] and r["arm"] == a] for a in L.ARMS}
    sham = [r for r in records if r["is_sham"]]
    hrec = [r for r in records if r.get("h14_mean") is not None]
    Hc = {}
    if hrec:
        H = np.array([r["h14_mean"] for r in hrec], dtype=np.float64)
        H = H - H.mean(0)
        Hc = {r["trial_id"]: H[i] for i, r in enumerate(hrec)}
    W = np.asarray(pool_states, dtype=np.float64)
    Wc = W - W.mean(0)
    out = {"variant": VARIANT, "n_trials": len(records),
           "cells": {f"{'sham' if s else 'active'}_{a}":
                     sum(1 for r in records if r["is_sham"] == s and r["arm"] == a)
                     for s in (False, True) for a in L.ARMS},
           "trial_scores": rk}
    out["arms"] = {a: _arm_block(act[a], S_by_id, name_idx, rk, Hc, Wc) for a in L.ARMS}
    phys, osb = out["arms"]["physical"], out["arms"]["os"]
    out["primary"] = phys.get("primary", {"n": 0, "p": None})
    ex = {a: excess_score(_rows(act[a], S_by_id), _tidx(act[a], name_idx)) if act[a] else []
          for a in L.ARMS}
    out["ARM_DIFF"] = perm_test_arm_difference(ex["physical"], ex["os"])
    out["secondary_holm"] = L.holm({
        "OS": (osb.get("primary") or {}).get("p"), "ARM_DIFF": out["ARM_DIFF"]["p"],
        "H_top1": (phys.get("H_top1") or {}).get("p"), "C14": (phys.get("C14") or {}).get("p")})
    p = out["primary"].get("p")
    out["family"] = {"alpha": FAMILY_ALPHA, "companion": COMPANION,
                     "primary_clears_family_bar": (p is not None and p < FAMILY_ALPHA)}
    if sham:
        out["sham_control"] = perm_test_mean_score(_rows(sham, S_by_id), _tidx(sham, name_idx))
        out["sham_top1"] = L.binom_test_hits(
            sum(1 for r in sham if rk[r["trial_id"]]["rank"] == 1), len(sham))
    out["attractor_sham"] = attractor_counts(_rows(sham, S_by_id) if sham else [], pool_names)
    out["attractor_all"] = attractor_counts(_rows(records, S_by_id) if records else [], pool_names)
    allact = act["physical"] + act["os"]
    if mode == "B" and sender_S_by_id and allact:
        hits = sum(1 for r in allact if score_row(sender_S_by_id[r["trial_id"]], name_idx,
                                                  L.scored_id(r), r["decoy_ids"])["rank"] == 1)
        out["sender_top1_active"] = L.binom_test_hits(hits, len(allact))

    v = {}
    v["V1_prompt"] = {"distinct_prompt_ids_sha256": sorted({r["prompt_ids_sha256"] for r in records}),
                      "pass": len({r["prompt_ids_sha256"] for r in records}) == 1}
    v["prompt_state"] = {"distinct": len({r.get("prompt_state_sha256") for r in records}),
                         "note": "layer-14 state at the last prompt token; one value expected"}
    if channel is not None:
        v["V2_channel"] = dict(channel, **{"pass": bool(channel.get("ok"))})
    if replay is not None:
        rate = replay["n_match"] / replay["n"] if replay["n"] else 0.0
        v["V3_replay"] = dict(replay, rate=round(rate, 4), **{"pass": rate >= L.REPLAY_REQUIRED})
    if sham and out["sham_control"]["p"] is not None:
        v["V4_sham"] = {"p": out["sham_control"]["p"], "pass": out["sham_control"]["p"] >= ALPHA}
    if mode == "B":
        ov = [r.get("overlap_ms") for r in records]
        v["V5_overlap"] = {"min_overlap_ms": min(ov) if ov and None not in ov else None,
                           "pass": bool(ov) and None not in ov and min(ov) > 0}
    src_ok = all(r.get("u_source") == L.ARM_SOURCE[r["arm"]] for r in records)
    v["V6_entropy"] = {"health_at_start": entropy, "every_trial_on_its_arm": src_ok,
                       "pass": src_ok and bool((entropy or {}).get("pass"))}
    out["validity"] = v
    out["calibration"] = calibration
    out["verdict"] = L.verdict(out)
    if out["verdict"]["code"] == "SIGNAL_DETECTED" and not out["family"]["primary_clears_family_bar"]:
        out["verdict"]["text"] += (f" Across the two registered configurations the primary does "
                                   f"not clear the Bonferroni bar p < {FAMILY_ALPHA}.")
    return out


def attractor_counts(S, pool_names):
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2 or len(S) == 0:
        return {"counts": {}, "max_share": None, "top": [], "n_distinct": 0, "n": 0}
    counts = {}
    for i in np.argmax(S, axis=1):
        counts[pool_names[i]] = counts.get(pool_names[i], 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"counts": counts, "max_share": round(top[0][1] / len(S), 4),
            "top": top[:8], "n_distinct": len(counts), "n": int(len(S))}


def exploratory_rescore(records, pool_names, S_by_id):
    """Post-hoc reading of a block scored some other way, by the PMI rule:
    primary-style tests per arm, top-1 against each trial's own decoys, shams.
    Labelled exploratory; never a registered result."""
    name_idx = {n: i for i, n in enumerate(pool_names)}
    rk = ranks(records, S_by_id, name_idx)
    out = {"label": ("EXPLORATORY - post hoc, by a scorer chosen after the block was seen; "
                     "not a registered test and not evidence for or against H1"),
           "n_trials": len(records)}
    for a in L.ARMS:
        act = [r for r in records if not r["is_sham"] and r["arm"] == a]
        out[a] = {"pmi_perm": perm_test_mean_score(_rows(act, S_by_id), _tidx(act, name_idx)),
                  "top1": L.binom_test_hits(sum(1 for r in act if rk[r["trial_id"]]["rank"] == 1),
                                            len(act))} if act else {"n": 0}
    sham = [r for r in records if r["is_sham"]]
    if sham:
        out["sham"] = perm_test_mean_score(_rows(sham, S_by_id), _tidx(sham, name_idx))
    out["attractor_all"] = attractor_counts(_rows(records, S_by_id), pool_names)
    return out
