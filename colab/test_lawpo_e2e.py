#!/usr/bin/env python3
"""Law P suite, OPEN variant — local end-to-end on CPU (heavy-ish: run alone).

SmolLM2-135M-Instruct stands in for Qwen2.5-1.5B (same worker code, CPU,
float32), on the first 300 eligible words. Exercises: the pool built in the
model's own space and frozen, the PMI scorer process, the positive control,
pre-registration, Mode B concurrent trials with the scorer closed during the
block, the replay audit, scoring after the block in a fresh scorer process,
the report; Mode A through the real widget state machine (fake ipywidgets)
with a crash + resume that reloads the frozen pool; and the exploratory
re-score of a dictionary block (a 20-trial excerpt of the locked
B_20261120_1149 copied to a temp folder).

Run:  ~/venvs/semcore/bin/python3 colab/test_lawpo_e2e.py
"""
import json
import os
import shutil
import sys
import tempfile
import types

if " avx " not in " " + open("/proc/cpuinfo").read().replace("\n", " ") + " ":
    # this laptop: no AVX; MKL's lazy dispatch SIGILLs without these pins (see test_lawp_e2e.py)
    for k, v in (("MKL_ENABLE_INSTRUCTIONS", "SSE4_2"), ("MKL_CBWR", "COMPATIBLE"),
                 ("MKL_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1")):
        os.environ.setdefault(k, v)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L     # noqa: E402
import lawpo_logic as LO   # noqa: E402

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA = os.path.join(HERE, "lawp_data")
DICT_RUN = os.path.join(HERE, "results_lawp", "B_20261120_1149")
LIMIT = 300

passed = []


def check(name, cond, info=""):
    passed.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{info}]" if info else ""), flush=True)


class _W:
    def __init__(self, *a, **k):
        self.__dict__.update(k)
        self.value = k.get("value", "")
        self.disabled = False
        self._cbs = []

    def on_click(self, cb):
        self._cbs.append(cb)

    def click(self):
        for cb in self._cbs:
            cb(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


fake = types.ModuleType("ipywidgets")
for n in ("HTML", "FloatProgress", "Button", "Output", "VBox", "Layout"):
    setattr(fake, n, _W)
sys.modules["ipywidgets"] = fake
_ipy = types.ModuleType("IPython")
_ipyd = types.ModuleType("IPython.display")
_ipyd.display = lambda *a, **k: None
_ipyd.HTML = lambda s="": s
_ipy.display = _ipyd
sys.modules.setdefault("IPython", _ipy)
sys.modules.setdefault("IPython.display", _ipyd)

import lawpo_runtime as RO  # noqa: E402

work = tempfile.mkdtemp(prefix="lawpo_e2e_", dir=DATA)
try:
    def make_suite(mode, run_id=None):
        return RO.Suite(mode=mode, dry_run=True, data_dir=DATA,
                        drive_root=os.path.join(work, "drive"), local_root=os.path.join(work, "local"),
                        run_id=run_id, model_id=SMALL, device="cpu", dtype="float32",
                        eligible_limit=LIMIT)
    cache = os.path.join(work, "cache")

    print("== Mode B dry run (open) ==")
    S = make_suite("B")
    check("run id marks the open variant", S.run_id.startswith("dry_openB_"), S.run_id)
    pool = S.load_pool(cache)
    check("pool built in the model's own space and frozen on 'Drive'",
          pool["frozen"] == "built now" and os.path.exists(S.frozen_pool_path()) and
          len(pool["names"]) == 32, ", ".join(pool["names"][:8]) + " …")
    check("pool separated in the model's space", pool["stats_own_space"]["min_deg"] > 20,
          pool["stats_own_space"])
    S.build_scorer()
    pr = S.scorer_info["pool_prior_logp"]
    check("scorer process ready; prior log-probs for all 32 words",
          len(pr) == 32 and all(v < 0 for v in pr.values()), f"{min(pr.values()):.1f}..{max(pr.values()):.1f}")
    rd = S.start_receiver()
    check("open receiver ready with the open prompt", rd["variant"] == "open" and rd["deterministic"],
          f"{rd['n_prompt_tokens']} prompt tokens")
    eh = S.check_entropy()
    check("entropy gate passes inside the open receiver", eh["pass"],
          f"physical chi2 {eh['physical']['byte_chi2_df255']}")
    S.start_sender()
    cal = S.calibrate()
    check("positive control scored by PMI", cal["n"] == L.CAL_N and all("target_pmi" in r for r in cal["trials"]),
          f"{cal['hits']}/{cal['n']} top-1 (small model)")
    S.close_scorer()
    check("scorer closed before the block", S.scorer is None)
    pre, sha = S.preregister()
    check("prereg written: open prompt, PMI primary, frozen pool sha",
          pre["receiver"]["prompt"] == LO.RECEIVER_PROMPT and pre["variant"] == "open" and
          pre["target_pool"]["pool_sha256"] == pool["pool_sha256"] and
          L.prereg_sha256(json.load(open(os.path.join(S.run_dir, "preregistration.json")))) == sha)
    check("prereg pins all seven code files", len(pre["code_sha256"]) == 7)
    RO.run_mode_b(S)
    tr = S.trials()
    check("6 trials logged, 2 sham, no scores in the log yet",
          len(tr) == 6 and sum(t["is_sham"] for t in tr) == 2 and all("rank" not in t for t in tr))
    check("every receiver window overlaps its sender's", all(t["overlap_ms"] > 0 for t in tr),
          f"min {min(t['overlap_ms'] for t in tr):.0f} ms")
    check("channel carried only GO lines; each trial on its own source",
          all(t["channel_ok"] for t in tr) and all(t["u_source"] == L.ARM_SOURCE[t["arm"]] for t in tr))
    check("sender prompt is the word alone (no dictionary description)",
          RO.sender_prompt({"is_sham": False, "target_id": "apple"}) ==
          "Hold this in mind and focus on it deeply: apple. Write 100 to 150 tokens about it, "
          "whatever it brings to mind.")
    rep = S.finish()
    v = rep["validity"]
    check("replay audit passes in a fresh open receiver", v["V3_replay"]["pass"],
          f"{v['V3_replay']['n_match']}/{v['V3_replay']['n']}")
    check("V1, V2, V5, V6 pass", v["V1_prompt"]["pass"] and v["V2_channel"]["pass"] and
          v["V5_overlap"]["pass"] and v["V6_entropy"]["pass"])
    sc = json.load(open(os.path.join(S.run_dir, "scores.json")))
    check("scores.json: 32 PMI values per receiver and sender text",
          len(sc["receiver"]) == 6 and all(len(x) == 32 for x in sc["receiver"].values()) and
          len(sc["sender"]) == 6)
    check("report written with a verdict", os.path.exists(os.path.join(S.run_dir, "report.html")),
          rep["verdict"]["code"])
    st = rep.get("sender_top1_active", {})
    print(f"        sender's own text top-1: {st.get('hits')}/{st.get('n')}")
    print("        sample receiver:", tr[0]["receiver_text"][:110].replace("\n", " | "))

    print("== Mode A (open): harness, crash + resume ==")
    S = make_suite("A")
    pool = S.load_pool(cache)
    check("second suite loads the frozen pool", pool["frozen"] == "loaded")
    S.build_scorer()
    S.start_receiver()
    S.check_entropy()
    S.start_sender()
    S.calibrate()
    S.sender.close()
    S.sender = None
    S.close_scorer()
    S.preregister()
    fast = {"hold_s": 0.2, "transmit_min_s": 0.2, "rest_s": 0.1}
    H = RO.ModeA(S, timing=fast)
    H.show = lambda: (H._count(), S.begin_block())
    H.show()
    for _ in range(3):
        H.btn.click()
    check("three trials through the open harness", len(S.trials()) == 3, H.counter.value[-50:])
    check("no receiver text on screen mid-block",
          all(t["receiver_text"][:20] not in H.banner.value for t in S.trials() if t["receiver_text"]))
    run_id = S.run_id
    S.receiver.p.kill()
    S.receiver.p.wait()
    S2 = make_suite("A", run_id=run_id)
    S2.load_pool(cache)
    S2.start_receiver()
    S2.check_entropy()
    S2.preregister()
    check("resume verifies code, prompt and frozen pool", S2.segment == 1)
    H2 = RO.ModeA(S2, timing=fast)
    H2.show = lambda: (H2._count(), S2.begin_block())
    H2.show()
    finished = {}
    H2.on_finish = lambda r: finished.update(r=r)
    while not S2.done():
        H2.btn.click()
    tr = S2.trials()
    check("resumed block completes with exact counts across two segments",
          len(tr) == 6 and sum(t["is_sham"] for t in tr) == 2 and
          sorted({t["segment"] for t in tr}) == [0, 1] and [t["trial_id"] for t in tr] == list(range(1, 7)))
    r = finished.get("r", {})
    check("block finished itself: replay passes, scored, verdict",
          r.get("validity", {}).get("V3_replay", {}).get("pass") and "trial_scores" in r,
          r.get("verdict", {}).get("code"))

    print("== exploratory re-score of a dictionary block (20-trial excerpt, temp copy) ==")
    dd = os.path.join(work, "drive", "runs", "B_excerpt")
    os.makedirs(dd)
    shutil.copy(os.path.join(DICT_RUN, "target_pool.json") if os.path.exists(
        os.path.join(DICT_RUN, "target_pool.json")) else os.path.join(DATA, "target_pool.json"), dd)
    src = [f for f in os.listdir(DICT_RUN) if f.endswith(".jsonl")][0]
    h_, trs, ft = L.read_jsonl(os.path.join(DICT_RUN, src))
    for obj in [h_] + trs[:20] + [ft]:
        L.append_jsonl(os.path.join(dd, "results_law_p_model_to_model_B_excerpt.jsonl"), obj)
    before = L.sha256_file(os.path.join(DICT_RUN, src))
    ex = RO.rescore_dict_block(S2, dd)
    check("exploratory re-score labelled and written beside the block",
          ex["label"].startswith("EXPLORATORY") and os.path.exists(os.path.join(dd, "exploratory_open_rescore.json")),
          f"physical top-1 {ex['physical']['top1']['hits']}/{ex['physical']['top1']['n']}")
    check("the locked block's own files are untouched", L.sha256_file(os.path.join(DICT_RUN, src)) == before)
finally:
    shutil.rmtree(work, ignore_errors=True)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
