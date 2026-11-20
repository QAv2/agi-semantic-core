#!/usr/bin/env python3
"""Law P suite, OPEN variant — local gates on the pure logic (no torch).

The frozen eligible list, the k-means pool in a model's space, the PMI rank and
permutation tests (calibrated under the null, powered under an injected
effect), the verdict paths, the pre-registration, the exploratory re-score,
and that the registered dictionary suite's files and frozen pool are untouched.

Run:  ~/venvs/semcore/bin/python3 colab/test_lawpo_logic.py
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L    # noqa: E402
import lawpo_logic as LO  # noqa: E402

passed = []


def check(name, cond, info=""):
    passed.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{info}]" if info else ""))


print("== registered suite untouched ==")
REG = {"lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py",
       "lawp_data/target_pool.json", "lawp_data/dictionary_3108.json"}
diff = subprocess.run(["git", "diff", "--name-only", "2b4a9c0", "--", *[f"colab/{f}" for f in REG]],
                      cwd=os.path.join(HERE, ".."), capture_output=True, text=True).stdout.split()
check("lawp_*.py and the dictionary pool are byte-identical to the registered commit",
      diff == [], ", ".join(diff))
POOL = json.load(open(os.path.join(HERE, "lawp_data", "target_pool.json")))
DICT = json.load(open(os.path.join(HERE, "lawp_data", "dictionary_3108.json")))
check("dictionary pool still rebuilds to its frozen sha",
      L.build_target_pool(DICT["concepts"])["pool_sha256"] == POOL["pool_sha256"])

print("== eligible words ==")
E = json.load(open(os.path.join(HERE, "lawp_data", "open_eligible.json")))
check("frozen eligible list hashes to the pinned value",
      LO.eligible_sha256(E["words"]) == E["sha256"] == LO.ELIGIBLE_SHA256, f"n={E['n']}")
tsv = os.path.join(HERE, "lawp_data", "brysbaert2014_concreteness.tsv")
if os.path.exists(tsv):
    check("eligible list rebuilds from the Brysbaert TSV",
          LO.eligible_words(LO.read_brysbaert(tsv)) == E["words"])
check("eligible words are single lower-case nouns with no dictionary in the rule",
      all(w.isalpha() and w.islower() for w in E["words"]) and "dictionary" not in json.dumps(E["rule"]))
print("  INFO  overlap with the dictionary-variant pool:", len(set(E["words"]) & {c["name"].lower() for c in POOL["pool"]}), "of 32 dictionary targets are also eligible here")

print("== k-means pool in a model's own space ==")
rng = np.random.default_rng(7)
centers = rng.normal(size=(32, 48)) * 4
words = [f"w{i:04d}" for i in range(32 * 20)]
X = np.repeat(centers, 20, axis=0) + rng.normal(size=(640, 48)) + 9.0     # common offset
pool = LO.build_open_pool(words, X)
groups = {int(n[1:]) // 20 for n in pool["names"]}
check("k-means picks one typical word from each of 32 planted regions", len(groups) == 32,
      f"{len(groups)} regions")
check("pool names sorted, 32, with states for C14",
      pool["names"] == sorted(pool["names"]) and len(pool["names"]) == 32 and
      len(pool["pool_states"]) == 32)
pool2 = LO.build_open_pool(words, X)
check("pool selection is deterministic", pool2["pool_sha256"] == pool["pool_sha256"])
check("pool sha binds the eligible list", LO.pool_sha256(pool["names"], "other") != pool["pool_sha256"])
check("pool is well separated after centering", pool["stats_own_space"]["min_deg"] > 45,
      f"min {pool['stats_own_space']['min_deg']}°")

print("== PMI rank + permutation ==")
check("rank_high: strictly higher decoys count, ties do not", LO.rank_high([1.0, 1.0, 0.5, 2.0]) == 2)
names = [f"n{i:02d}" for i in range(32)]
idx = {n: i for i, n in enumerate(names)}
null_p = []
for s in range(40):
    r = np.random.default_rng(100 + s)
    S = r.normal(size=(80, 32))
    t = r.integers(0, 32, size=80)
    null_p.append(LO.perm_test_mean_score(S, t, n_perm=2000)["p"])
null_p = np.array(null_p)
check("PMI permutation test is calibrated under the null", 0.3 < null_p.mean() < 0.7 and
      (null_p < 0.01).sum() <= 2, f"mean p {null_p.mean():.2f}, {(null_p < .01).sum()} below .01")
r = np.random.default_rng(5)
S = r.normal(size=(80, 32))
t = r.integers(0, 32, size=80)
S[np.arange(80), t] += 0.6
pt = LO.perm_test_mean_score(S, t)
check("PMI permutation test sees an injected effect", pt["p"] < 0.01, f"p={pt['p']:.2g} z={pt['z']}")
check("permutation test refuses n < 2", LO.perm_test_mean_score(S[:1], t[:1])["p"] is None)


def synth(counts, effect=None, replay_ok=True, seed=11):
    """Records + PMI rows: effect[arm] adds that much PMI to the target's column."""
    effect = effect or {}
    rg = np.random.default_rng(seed)
    recs, S = [], {}
    while sum(L.remaining_counts(counts, recs).values()):
        d = L.draw_trial(names, L.remaining_counts(counts, recs))
        tid = len(recs) + 1
        row = rg.normal(size=32)
        if not d["is_sham"]:
            row[idx[d["target_id"]]] += effect.get(d["arm"], 0)
        S[tid] = row
        recs.append(dict(d, trial_id=tid, receiver_text="x", prompt_ids_sha256="P",
                         prompt_state_sha256="S", u_source=L.ARM_SOURCE[d["arm"]],
                         h14_mean=list(rg.normal(size=16)), overlap_ms=500.0, channel_ok=True))
    rep = {"n": len(recs), "n_match": len(recs) if replay_ok else len(recs) - 1, "mismatches": []}
    return recs, S, rep


W = np.random.default_rng(3).normal(size=(32, 16))
cal = {"pass": True, "hits": 8, "n": 8}
ent = {"pass": True}
FULL = L.COUNTS["full"]

print("== analysis + verdict ==")
recs, S, rp = synth(FULL)
out = LO.analyze(recs, names, S, W, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent, mode="B")
check("null open block -> NOT_DETECTED", out["verdict"]["code"] == "NOT_DETECTED", f"p={out['primary']['p']:.3f}")
check("null wording: does not rule out a shared field, states sensitivity, never 'Law P survives'",
      "does not rule out a shared field" in out["verdict"]["text"] and "needed 30" in out["verdict"]["text"]
      and "survives" not in out["verdict"]["text"])
recs, S, rp = synth(FULL, {"physical": 1.0})
out = LO.analyze(recs, names, S, W, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent, mode="B")
check("physical-arm effect with clean checks -> SIGNAL_DETECTED", out["verdict"]["code"] == "SIGNAL_DETECTED",
      f"p={out['primary']['p']:.2g}")
check("the arm difference sees a physical-only effect", out["ARM_DIFF"]["p"] < 0.01, f"p={out['ARM_DIFF']['p']:.2g}")
check("family bar reported", out["family"]["alpha"] == 0.005 and "primary_clears_family_bar" in out["family"])
recs, S, rp = synth(FULL, {"physical": 1.0}, replay_ok=False)
out = LO.analyze(recs, names, S, W, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent, mode="B")
check("effect with a replay mismatch -> ARTIFACT", out["verdict"]["code"] == "ARTIFACT")
recs, S, rp = synth(FULL, {"os": 1.0})
out = LO.analyze(recs, names, S, W, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent, mode="B")
check("OS-only effect: primary NOT_DETECTED, OS arm reported",
      out["verdict"]["code"] == "NOT_DETECTED" and "OS-entropy arm reached" in out["verdict"]["text"])
recs, S, rp = synth(FULL)
recs[3]["overlap_ms"] = -5.0
out = LO.analyze(recs, names, S, W, calibration=cal, channel={"ok": True}, replay=rp, entropy=ent, mode="B")
check("a non-overlapping Mode B trial fails V5", out["validity"]["V5_overlap"]["pass"] is False)
recs, S, rp = synth(L.COUNTS["dry"])
out = LO.analyze(recs, names, S, W, calibration={"pass": False}, channel={"ok": True}, replay=rp,
                 entropy=ent, mode="A")
check("dry-run sized block analyses without error", out["n_trials"] == 6, out["verdict"]["code"])
check("report json-serialisable", bool(json.dumps(out, default=str)))

print("== pre-registration ==")
pre = LO.build_prereg(mode="B", dry_run=False, counts=FULL, pool={"pool_sha256": "x", "names": names},
                      scorer_info={"frame": LO.PMI_FRAME}, calibration=cal, entropy_health=ent,
                      receiver_ready={"prompt_ids_sha256": "p", "n_prompt_tokens": 30},
                      code_sha256={}, env={}, created_utc="t")
check("prereg carries the open prompt, variant and companion block",
      pre["receiver"]["prompt"] == "Write whatever comes to mind." and pre["variant"] == "open"
      and pre["companion_block"]["run_id"] == "B_20261120_1149")
check("prereg drops the dictionary instruments and descriptions",
      "projection_14d" not in pre and "probe_layer14" not in pre and "{desc}" not in pre["sender"]["template"]
      and "sensory impressions" not in pre["receiver"]["prompt"])
check("prereg primary is PMI by the model's own weights",
      "pointwise mutual information" in pre["analysis_plan"]["primary"] and "MiniLM" not in
      json.dumps(pre["analysis_plan"]))
check("prereg hash is canonical", L.prereg_sha256(pre) == L.prereg_sha256(json.loads(L.canonical_json(pre))))
preA = LO.build_prereg(mode="A", dry_run=True, counts=L.COUNTS["dry"], pool={"names": names},
                       scorer_info={}, calibration=cal, entropy_health=ent,
                       receiver_ready={"prompt_ids_sha256": "p", "n_prompt_tokens": 30},
                       code_sha256={}, env={}, created_utc="t")
check("Mode A display is the word alone", "dictionary" not in preA["sender"]["display"])

print("== exploratory re-score ==")
recs, S, rp = synth(FULL)
ex = LO.exploratory_rescore(recs, names, S)
check("exploratory re-score is labelled, per arm, with shams",
      ex["label"].startswith("EXPLORATORY") and ex["physical"]["pmi_perm"]["n"] == 80 and "sham" in ex)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
