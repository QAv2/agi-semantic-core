#!/usr/bin/env python3
"""Law P suite — local gates on the pure logic and the entropy sources (no torch).

Pool reproducibility, the per-token sampler, OS-entropy cell draws, scoring,
the permutation tests' calibration under the null and power under an injected
effect, the exact binomial and sensitivity, Holm, ridge, the verdict logic,
the crash-safe log, and both entropy sources (RDSEED live where the CPU has it).

Run:  ~/venvs/semcore/bin/python3 colab/test_lawp_logic.py
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_entropy as E
import lawp_logic as L

passed = []


def check(name, cond, info=""):
    passed.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{info}]" if info else ""))


DICT = json.load(open(os.path.join(HERE, "lawp_data", "dictionary_3108.json")))
POOL = json.load(open(os.path.join(HERE, "lawp_data", "target_pool.json")))
C = DICT["concepts"]
rng = np.random.default_rng(1)

print("== dictionary + pool ==")
check("3,108 concepts, 14D each", len(C) == 3108 and all(len(c["vec14"]) == 14 for c in C))
rebuilt = L.build_target_pool(C)
check("pool rebuilds to the frozen hash", rebuilt["pool_sha256"] == POOL["pool_sha256"],
      POOL["pool_sha256"][:12])
names = [c["name"] for c in POOL["pool"]]
check("M = 32 distinct concepts", len(set(names)) == 32)
elig = {c["name"] for c in L.eligible(C)}
check("every pool concept passes the concreteness rule", set(names) <= elig, f"{len(elig)} eligible")
st = L.pool_stats(POOL["pool"])
el = L.eligible(C)
rand_min = [L.pool_stats([el[i] for i in rng.choice(len(el), 32, replace=False)])["min_deg"]
            for _ in range(1000)]
check("greedy pool beats every random 32-subset on min angle", st["min_deg"] > max(rand_min),
      f"greedy {st['min_deg']} vs random max {max(rand_min):.1f}")

print("== sampler (one uniform per token) ==")
logits = rng.normal(size=50) * 2
z = logits / 0.9
p = np.exp(z - z.max())
p /= p.sum()
order = np.argsort(-p, kind="stable")
c = np.cumsum(p[order])
k = int(np.searchsorted(c, 0.95)) + 1
nuc = set(order[:k].tolist())
draws = [L.nucleus_pick(logits, 0.9, 0.95, u) for u in (np.arange(20000) + 0.5) / 20000]
check("only nucleus tokens are ever chosen", set(draws) <= nuc, f"{len(nuc)} in nucleus")
emp = np.bincount(draws, minlength=50) / len(draws)
want = np.zeros(50)
want[order[:k]] = p[order[:k]] / p[order[:k]].sum()
check("a uniform grid of u reproduces the nucleus distribution (max |d| < 1e-3)",
      np.abs(emp - want).max() < 1e-3, f"{np.abs(emp - want).max():.2e}")
check("deterministic in (logits, u)", all(L.nucleus_pick(logits, 0.9, 0.95, u) ==
                                           L.nucleus_pick(logits, 0.9, 0.95, u)
                                           for u in rng.random(200)))
check("u = 0 picks the most probable token", L.nucleus_pick(logits, 0.9, 0.95, 0.0) == order[0])
top = order[0]
check("banned tokens are never chosen", all(L.nucleus_pick(logits, 0.9, 0.95, u, banned={top})
                                             != top for u in rng.random(500)))
check("u53 -> unit is in [0, 1)", 0 <= E.to_unit((1 << 53) - 1) < 1 and E.to_unit(0) == 0)

print("== entropy sources ==")
hos = E.health(E.OsSource())
check("os.urandom health", hos["pass"], hos)
if "rdseed" in E.cpu_flags():
    with tempfile.TemporaryDirectory() as td:
        hw = E.RdseedSource(cache_dir=td)
        hhw = E.health(hw)
        check("RDSEED live draws pass health (this CPU)", hhw["pass"], hhw)
        check("RDSEED draws are fresh each call", len({hw.u53() for _ in range(1000)}) == 1000)
else:
    try:
        E.RdseedSource()
        check("no-RDSEED CPU refuses the physical arm", False)
    except RuntimeError:
        check("no-RDSEED CPU refuses the physical arm (no fallback)", True)


class _Stuck:
    name = "stuck"

    def u53(self):
        return 12345


check("health catches a stuck source", not E.health(_Stuck(), 256)["pass"])

print("== OS-entropy cell draws ==")
for label in ("full", "dry"):
    counts = L.COUNTS[label]
    recs = []
    while sum(L.remaining_counts(counts, recs).values()):
        recs.append(L.draw_trial(names, L.remaining_counts(counts, recs)))
    got = {}
    for r in recs:
        got[(r["is_sham"], r["arm"])] = got.get((r["is_sham"], r["arm"]), 0) + 1
    check(f"{label} block lands every cell exactly", got == counts, got)
ok = True
for _ in range(2000):
    d = L.draw_trial(names, {(False, "physical"): 3, (True, "os"): 3})
    sid = L.scored_id(d)
    ok &= (len(d["decoy_ids"]) == 3 and sid not in d["decoy_ids"]
           and len(set(d["decoy_ids"])) == 3 and (d["target_id"] is None) == d["is_sham"]
           and d["arm"] in L.ARMS)
check("decoys: 3 distinct, never the scored target; sham has phantom only", ok)
arms = [L.draw_trial(names, {(False, "physical"): 50, (False, "os"): 50})["arm"] for _ in range(4000)]
fr = arms.count("physical") / len(arms)
check("arm draw is balanced at equal counts", 0.47 < fr < 0.53, f"{fr:.3f}")

print("== scoring ==")
check("rank: closest target is rank 1", L.rank_of_first([10, 20, 30, 40]) == 1)
check("rank: farthest target is rank 4", L.rank_of_first([50, 20, 30, 40]) == 4)
check("rank: ties do not demote the target", L.rank_of_first([20, 20, 30, 40]) == 1)

print("== permutation tests ==")
P = rng.normal(size=(32, 24))
fp, fpd, sims = 0, 0, 300
for i in range(sims):
    t = rng.integers(0, 32, 40)
    fp += L.perm_test_mean_angle(rng.normal(size=(40, 24)), P[t], n_perm=199, seed=i)["p"] < 0.05
    fpd += L.perm_test_arm_difference(rng.normal(size=30), rng.normal(size=30), n_perm=199,
                                      seed=i)["p"] < 0.05
check("alignment test FPR at .05 within [.02, .09]", 0.02 <= fp / sims <= 0.09, f"{fp / sims:.3f}")
check("arm-difference test FPR at .05 within [.02, .09]", 0.02 <= fpd / sims <= 0.09,
      f"{fpd / sims:.3f}")
t = rng.integers(0, 32, 80)
r = L.perm_test_mean_angle(rng.normal(size=(80, 24)) + 0.6 * P[t], P[t])
check("injected alignment detected at p < .01 (n = 80)", r["p"] < 0.01, f"p={r['p']:.4g}")
dd = L.perm_test_arm_difference(rng.normal(size=80) - 0.6, rng.normal(size=80))
check("injected arm difference detected", dd["p"] < 0.01, f"p={dd['p']:.4g}")

print("== binomial / sensitivity / Holm ==")
try:
    from scipy.stats import binomtest
    sc = binomtest(30, 80, 0.25, alternative="greater").pvalue
    check("exact binomial matches scipy", abs(L.binom_sf(30, 80, 0.25) - sc) < 1e-12)
except ImportError:
    check("scipy unavailable — skipped", True)
sens = L.sensitivity(80)
check("sensitivity n=80: 30 hits needed, power .71 at 40%", sens["hits_needed"] == 30 and
      abs(sens["power"]["0.40"] - 0.71) < 0.01, sens)
hm = L.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
check("Holm step-down", abs(hm["a"] - 0.03) < 1e-12 and abs(hm["c"] - 0.06) < 1e-12
      and abs(hm["b"] - 0.06) < 1e-12 and hm["d"] is None)

print("== ridge ==")
X = rng.normal(size=(600, 40))
Y = X @ rng.normal(size=(40, 14)) + 0.1 * rng.normal(size=(600, 14)) + 3.0
m, info = L.fit_ridge_cv(X, Y)
check("ridge recovers a linear map (CV R2 > .95)", info["cv_r2"] > 0.95, info["cv_r2"])
check("ridge fit is reproducible", info["sha256"] == L.fit_ridge_cv(X, Y)[1]["sha256"])

print("== analyze + verdict ==")
emb = {n: rng.normal(size=16) for n in names}
v14 = {n: rng.normal(size=14) for n in names}
pool = {"names": names, "emb": emb, "vec14": v14}
cal = {"pass": True, "hits": 8, "n": 8}
ent = {"pass": True}


def synth(counts, effect=None, replay_ok=True):
    effect = effect or {}
    recs = []
    while sum(L.remaining_counts(counts, recs).values()):
        d = L.draw_trial(names, L.remaining_counts(counts, recs))
        sid = L.scored_id(d)
        e = rng.normal(size=16) + (0 if d["is_sham"] else effect.get(d["arm"], 0)) * emb[sid]
        sc = L.score_candidates(e, [emb[c] for c in [sid] + d["decoy_ids"]])
        recs.append(dict(d, **sc, receiver_vec=list(e), proj14_vec=list(rng.normal(size=14)),
                         layer14_vec14=list(rng.normal(size=14)), receiver_text="x",
                         prompt_ids_sha256="P", prompt_state_sha256="S", u_source=L.ARM_SOURCE[d["arm"]],
                         trial_id=len(recs) + 1, channel_ok=True))
    rep = {"n": len(recs), "n_match": len(recs) if replay_ok else len(recs) - 1, "mismatches": []}
    return recs, rep


FULL = L.COUNTS["full"]
recs, rp = synth(FULL)
out = L.analyze(recs, pool, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent)
check("null block -> NOT_DETECTED", out["verdict"]["code"] == "NOT_DETECTED",
      f"p={out['primary']['p']:.3f}")
check("null wording states sensitivity and does not rule out a shared field",
      "does not rule out a shared field" in out["verdict"]["text"] and "needed 30" in out["verdict"]["text"])
recs, rp = synth(FULL, {"physical": 1.5})
out = L.analyze(recs, pool, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent)
check("physical-arm effect with clean checks -> SIGNAL_DETECTED",
      out["verdict"]["code"] == "SIGNAL_DETECTED", f"p={out['primary']['p']:.2g}")
check("the arm difference sees a physical-only effect", out["ARM_DIFF"]["p"] < 0.01,
      f"p={out['ARM_DIFF']['p']:.2g}")
recs, rp = synth(FULL, {"physical": 1.5}, replay_ok=False)
out = L.analyze(recs, pool, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent)
check("effect with a replay mismatch -> ARTIFACT", out["verdict"]["code"] == "ARTIFACT")
recs, rp = synth(FULL, {"os": 1.5})
out = L.analyze(recs, pool, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent)
check("OS-only effect: primary stays NOT_DETECTED but the OS arm is reported",
      out["verdict"]["code"] == "NOT_DETECTED" and "OS-entropy arm reached" in out["verdict"]["text"])
recs, rp = synth(FULL)
recs[5]["u_source"] = "os_urandom" if recs[5]["arm"] == "physical" else "intel_rdseed"
out = L.analyze(recs, pool, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent)
check("a trial drawn from the wrong source fails V6", out["validity"]["V6_entropy"]["pass"] is False)
recs, rp = synth(L.COUNTS["dry"])
out = L.analyze(recs, pool, calibration={"pass": False}, channel={"ok": True}, replay=rp, entropy=ent)
check("dry-run sized block analyses without error", out["n_trials"] == 6, out["verdict"]["code"])

print("== log + prereg ==")
with tempfile.TemporaryDirectory() as td:
    p_ = os.path.join(td, "x.jsonl")
    L.append_jsonl(p_, {"record_type": "header", "prereg_sha256": "h"})
    L.append_jsonl(p_, {"record_type": "trial", "is_sham": False, "trial_id": 1})
    with open(p_, "a") as f:
        f.write('{"record_type": "trial", "is_sh')
    h, tr, ft = L.read_jsonl(p_)
    check("jsonl survives a torn last line", h["prereg_sha256"] == "h" and len(tr) == 1)
pre = L.build_prereg(mode="A", dry_run=False, counts=FULL, pool_info={"pool_sha256": "x"},
                     scorer_info={}, proj14_info={}, probe_info={}, calibration=cal,
                     entropy_health=ent, receiver_ready={"prompt_ids_sha256": "p", "n_prompt_tokens": 40},
                     code_sha256={}, env={}, created_utc="t")
check("prereg hash is canonical", L.prereg_sha256(pre) == L.prereg_sha256(json.loads(L.canonical_json(pre))))
check("prereg states H1 as the author's hypothesis and both arms",
      "shared field" in pre["hypotheses"]["H1"] and set(pre["entropy"]["arms"]) == set(L.ARMS)
      and pre["trials"]["n_total"] == 200)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
