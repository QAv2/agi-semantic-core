#!/usr/bin/env python3
"""Law P suite, BASE variant — local gates on the pure logic (no torch).

Verifies that:
  - Both prior locked variants (lawp_*.py at 2b4a9c0 and lawpo_*.py at e784314)
    and all frozen data files are byte-identical.
  - Raw completion prompts have no trailing whitespace (BPE token boundary safety).
  - Base pool selection, pre-registration, three-configuration family bar,
    analysis/verdict paths (null, signal, family-bar boundary, artifact, OS-only),
    and HTML report generation all behave as registered.

Run:  ~/venvs/semcore/bin/python3 colab/test_lawpb_logic.py
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L     # noqa: E402
import lawpo_logic as LO   # noqa: E402
import lawpb_logic as LB   # noqa: E402
import lawpb_runtime as RB # noqa: E402

passed = []


def check(name, cond, info=""):
    passed.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{info}]" if info else ""))


print("== prior locked suites untouched ==")
REG_DICT = ("lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py",
            "lawp_data/target_pool.json", "lawp_data/dictionary_3108.json")
diff_dict = subprocess.run(
    ["git", "diff", "--name-only", "2b4a9c0", "--", *[f"colab/{f}" for f in REG_DICT]],
    cwd=os.path.join(HERE, ".."), capture_output=True, text=True).stdout.split()
check("lawp_*.py and dictionary data are byte-identical to 2b4a9c0",
      diff_dict == [], ", ".join(diff_dict))

REG_OPEN = ("lawpo_logic.py", "lawpo_worker.py", "lawpo_runtime.py",
            "lawp_data/open_eligible.json")
diff_open = subprocess.run(
    ["git", "diff", "--name-only", "e784314", "--", *[f"colab/{f}" for f in REG_OPEN]],
    cwd=os.path.join(HERE, ".."), capture_output=True, text=True).stdout.split()
check("lawpo_*.py and open_eligible.json are byte-identical to e784314",
      diff_open == [], ", ".join(diff_open))

print("== base configuration & prompt hygiene ==")
check("default model is Qwen/Qwen2.5-1.5B (base, not Instruct)",
      LB.MODEL_ID == "Qwen/Qwen2.5-1.5B" and "Instruct" not in LB.MODEL_ID, LB.MODEL_ID)
check("raw prompts have no trailing whitespace (BPE boundary safety)",
      not LB.RECEIVER_PROMPT.endswith(" ")
      and not LB.SENDER_TEMPLATE.endswith(" ")
      and not LB.CALIBRATION_TEMPLATE.endswith(" ")
      and not LB.SENDER_SHAM_PROMPT.endswith(" "))
check("min_new_tokens >= 16 on receiver and calibration to avoid empty base EOS",
      LB.GEN["receiver_A"]["min_new_tokens"] >= 16
      and LB.GEN["receiver_B"]["min_new_tokens"] >= 16
      and LB.GEN["calibration"]["min_new_tokens"] >= 16)
check("three-configuration Bonferroni bar is alpha/3",
      LB.N_CONFIGURATIONS == 3 and abs(LB.FAMILY_ALPHA - LB.ALPHA / 3) < 1e-5
      and len(LB.COMPANIONS) == 2, f"family_alpha={LB.FAMILY_ALPHA}")

print("== base pool ==")
rng = np.random.default_rng(7)
centers = rng.normal(size=(32, 48)) * 4
words = [f"w{i:04d}" for i in range(32 * 20)]
X = np.repeat(centers, 20, axis=0) + rng.normal(size=(640, 48)) + 9.0
pool = LB.build_base_pool(words, X)
check("build_base_pool tags variant='base' and keeps 32 sorted names",
      pool["variant"] == "base" and len(pool["names"]) == 32 and pool["names"] == sorted(pool["names"]))
check("base pool sha matches open pool sha formula",
      pool["pool_sha256"] == LO.pool_sha256(pool["names"], pool["eligible"]["sha256"]))

print("== pre-registration ==")
rx_ready = {"pid": 1, "model": LB.MODEL_ID, "layer": LB.LAYER, "prompt_ids_sha256": "abc",
            "n_prompt_tokens": 2, "deterministic": True, "chat_template": False}
pre = LB.build_prereg(
    mode="B", dry_run=False, counts=L.COUNTS["full"], pool=pool,
    scorer_info={"primary": "PMI"}, calibration={"pass": True, "hits": 8, "n": 8},
    entropy_health={"pass": True}, receiver_ready=rx_ready,
    code_sha256={f: "0" * 64 for f in RB.CODE_FILES}, env={"python": "3"},
    created_utc="2026-11-25T00:00:00Z")
check("prereg records variant='base', chat_template=False, 2 companions, 10 code files",
      pre["variant"] == "base" and pre["version"] == LB.VERSION
      and pre["model_id"] == LB.MODEL_ID
      and pre["receiver"]["chat_template"] is False
      and pre["sender"]["chat_template"] is False
      and pre["receiver"]["prompt"] == LB.RECEIVER_PROMPT
      and len(pre["companion_blocks"]) == 2
      and len(pre["code_sha256"]) == 10
      and pre["pass_bar"]["family_alpha"] == LB.FAMILY_ALPHA
      and pre["pass_bar"]["n_configurations"] == 3)
check("prereg hashes deterministically",
      L.prereg_sha256(pre) == L.prereg_sha256(json.loads(L.canonical_json(pre))))

print("== analysis + verdict paths ==")
names = [f"n{i:02d}" for i in range(32)]
idx = {n: i for i, n in enumerate(names)}
W = np.random.default_rng(3).normal(size=(32, 16))
cal = {"pass": True, "hits": 8, "n": 8}
ent = {"pass": True}
FULL = L.COUNTS["full"]


def synth(counts, effect=None, replay_ok=True, seed=11):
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
        recs.append(dict(d, trial_id=tid, receiver_text="a quiet street at dusk",
                         prompt_ids_sha256="P", prompt_state_sha256="S",
                         u_source=L.ARM_SOURCE[d["arm"]],
                         h14_mean=list(rg.normal(size=16)), overlap_ms=500.0, channel_ok=True))
    rep = {"n": len(recs), "n_match": len(recs) if replay_ok else len(recs) - 1, "mismatches": []}
    return recs, S, rep


recs, S, rp = synth(FULL, seed=21)
rep_null = LB.analyze(recs, names, S, W, calibration=cal, channel={"ok": True},
                      replay=rp, entropy=ent, mode="B")
check("null block returns NOT_DETECTED with variant='base' and 3-config family record",
      rep_null["verdict"]["code"] == "NOT_DETECTED"
      and rep_null["variant"] == "base"
      and rep_null["family"]["n_configurations"] == 3
      and not rep_null["family"]["primary_clears_family_bar"],
      f"p={rep_null['primary']['p']:.4g}")

recs_s, S_s, rp_s = synth(FULL, effect={"physical": 0.9}, seed=22)
rep_sig = LB.analyze(recs_s, names, S_s, W, calibration=cal, channel={"ok": True},
                     replay=rp_s, entropy=ent, mode="B")
check("strong physical signal returns SIGNAL_DETECTED and clears 3-config bar",
      rep_sig["verdict"]["code"] == "SIGNAL_DETECTED"
      and rep_sig["family"]["primary_clears_family_bar"],
      f"p={rep_sig['primary']['p']:.4g}")

recs_os, S_os, rp_os = synth(FULL, effect={"os": 0.9}, seed=23)
rep_os = LB.analyze(recs_os, names, S_os, W, calibration=cal, channel={"ok": True},
                    replay=rp_os, entropy=ent, mode="B")
check("OS-only signal stays NOT_DETECTED (primary is physical arm)",
      rep_os["verdict"]["code"] == "NOT_DETECTED" and rep_os["arms"]["os"]["primary"]["p"] < 0.01,
      f"phys p={rep_os['primary']['p']:.3g}, os p={rep_os['arms']['os']['primary']['p']:.3g}")

recs_bad, S_bad, rp_bad = synth(FULL, effect={"physical": 0.9}, replay_ok=False, seed=24)
rep_art = LB.analyze(recs_bad, names, S_bad, W, calibration=cal, channel={"ok": True},
                     replay=rp_bad, entropy=ent, mode="B")
check("failed replay returns ARTIFACT even with a signal",
      rep_art["verdict"]["code"] == "ARTIFACT")

html_out = RB.report_html(rep_null, recs)
check("report_html renders cleanly with base header and three-configuration bar",
      "BASE (no chat template, own weights)" in html_out
      and "Three-configuration bar" in html_out
      and "B_20261120_1149" in html_out
      and "openB_20261120_1337" in html_out)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
