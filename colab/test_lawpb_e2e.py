#!/usr/bin/env python3
"""Law P suite, BASE variant — local end-to-end on CPU (heavy-ish: run alone).

SmolLM2-135M-Instruct (already cached locally) stands in for Qwen/Qwen2.5-1.5B
using the exact base worker (lawpb_worker.py: raw text tokenization, NO chat
template, min_new_tokens=16), on the first 300 eligible words. Exercises:
  - pool built in the model's own layer-14 space and frozen as base_pool_test300.json
  - PMI scorer process, positive control, pre-registration (all 10 code files)
  - Mode B concurrent trials with scorer closed during block, replay audit 6/6,
    post-block scoring in fresh scorer process, report.json + report.html
  - Mode A through the real widget state machine (fake ipywidgets) with a crash
    and resume across two segments reloading the frozen base pool.

Run:  ~/venvs/semcore/bin/python3 colab/test_lawpb_e2e.py
"""
import json
import os
import shutil
import sys
import tempfile
import types

if " avx " not in " " + open("/proc/cpuinfo").read().replace("\n", " ") + " ":
    for k, v in (("MKL_ENABLE_INSTRUCTIONS", "SSE4_2"), ("MKL_CBWR", "COMPATIBLE"),
                 ("MKL_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1")):
        os.environ.setdefault(k, v)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L     # noqa: E402
import lawpb_logic as LB   # noqa: E402

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA = os.path.join(HERE, "lawp_data")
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

import lawpb_runtime as RB  # noqa: E402

work = tempfile.mkdtemp(prefix="lawpb_e2e_", dir=DATA)
try:
    def make_suite(mode, run_id=None):
        return RB.Suite(mode=mode, dry_run=True, data_dir=DATA,
                        drive_root=os.path.join(work, "drive"), local_root=os.path.join(work, "local"),
                        run_id=run_id, model_id=SMALL, device="cpu", dtype="float32",
                        eligible_limit=LIMIT)
    cache = os.path.join(work, "cache")

    print("== Mode B dry run (base) ==")
    S = make_suite("B")
    check("run id marks the base variant", S.run_id.startswith("dry_baseB_"), S.run_id)
    pool = S.load_pool(cache)
    check("pool built in model's own space and frozen as base_pool*",
          pool["frozen"] == "built now" and pool["variant"] == "base"
          and os.path.basename(S.frozen_pool_path()).startswith("base_pool")
          and os.path.exists(S.frozen_pool_path()) and len(pool["names"]) == 32,
          ", ".join(pool["names"][:8]) + " …")
    S.build_scorer()
    pr = S.scorer_info["pool_prior_logp"]
    check("scorer process ready; prior log-probs for all 32 words",
          len(pr) == 32 and all(v < 0 for v in pr.values()), f"{min(pr.values()):.1f}..{max(pr.values()):.1f}")
    rd = S.start_receiver()
    check("base receiver ready with raw prompt (no chat template, 2 tokens)",
          rd["variant"] == "base" and rd["chat_template"] is False
          and rd["deterministic"] and rd["n_prompt_tokens"] <= 3,
          f"{rd['n_prompt_tokens']} prompt tokens")
    eh = S.check_entropy()
    check("entropy gate passes inside the base receiver", eh["pass"],
          f"physical chi2 {eh['physical']['byte_chi2_df255']}")
    S.start_sender()
    cal = S.calibrate()
    check("positive control scored by PMI", cal["n"] == L.CAL_N and all("target_pmi" in r for r in cal["trials"]),
          f"{cal['hits']}/{cal['n']} top-1 (small stand-in)")
    S.close_scorer()
    check("scorer closed before the block", S.scorer is None)
    pre, sha = S.preregister()
    check("prereg written: base prompt, chat_template=False, PMI primary, frozen pool sha",
          pre["receiver"]["prompt"] == LB.RECEIVER_PROMPT
          and pre["receiver"]["chat_template"] is False
          and pre["variant"] == "base"
          and pre["target_pool"]["pool_sha256"] == pool["pool_sha256"]
          and L.prereg_sha256(json.load(open(os.path.join(S.run_dir, "preregistration.json")))) == sha)
    check("prereg pins all ten code files", len(pre["code_sha256"]) == 10)
    RB.run_mode_b(S)
    tr = S.trials()
    check("6 trials logged, 2 sham, min_new_tokens respected, no scores in log yet",
          len(tr) == 6 and sum(t["is_sham"] for t in tr) == 2
          and all(t["n_content_tokens"] >= 16 for t in tr)
          and all("rank" not in t for t in tr))
    check("every receiver window overlaps its sender's", all(t["overlap_ms"] > 0 for t in tr),
          f"min {min(t['overlap_ms'] for t in tr):.0f} ms")
    check("channel carried only GO lines; each trial on its own source",
          all(t["channel_ok"] for t in tr) and all(t["u_source"] == L.ARM_SOURCE[t["arm"]] for t in tr))
    check("sender prompt is base completion format",
          RB.sender_prompt({"is_sham": False, "target_id": "apple"}) ==
          "Subject: apple\n\nA detailed description of apple:\nIt was")
    rep = S.finish()
    v = rep["validity"]
    check("replay audit passes in a fresh base receiver", v["V3_replay"]["pass"],
          f"{v['V3_replay']['n_match']}/{v['V3_replay']['n']}")
    check("V1, V2, V5, V6 pass", v["V1_prompt"]["pass"] and v["V2_channel"]["pass"] and
          v["V5_overlap"]["pass"] and v["V6_entropy"]["pass"])
    sc = json.load(open(os.path.join(S.run_dir, "scores.json")))
    check("scores.json: 32 PMI values per receiver and sender text",
          len(sc["receiver"]) == 6 and all(len(x) == 32 for x in sc["receiver"].values())
          and len(sc["sender"]) == 6)
    check("report written with a verdict and 3-config family record",
          os.path.exists(os.path.join(S.run_dir, "report.html"))
          and rep["family"]["n_configurations"] == 3,
          rep["verdict"]["code"])
    print("        sample receiver:", tr[0]["receiver_text"][:110].replace("\n", " | "))

    print("== Mode A (base): harness, crash + resume ==")
    S = make_suite("A")
    pool = S.load_pool(cache)
    check("second suite loads the frozen base pool", pool["frozen"] == "loaded")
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
    H = RB.ModeA(S, timing=fast)
    H.show = lambda: (H._count(), S.begin_block())
    H.show()
    for _ in range(3):
        H.btn.click()
    check("three trials through the base Mode A harness", len(S.trials()) == 3, H.counter.value[-50:])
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
    check("resume verifies code, prompt and frozen base pool", S2.segment == 1)
    H2 = RB.ModeA(S2, timing=fast)
    H2.show = lambda: (H2._count(), S2.begin_block())
    H2.show()
    finished = {}
    H2.on_finish = lambda r: finished.update(r=r)
    while not S2.done():
        H2.btn.click()
    tr = S2.trials()
    check("resumed Mode A block completes with exact counts across two segments",
          len(tr) == 6 and sum(t["is_sham"] for t in tr) == 2
          and sorted({t["segment"] for t in tr}) == [0, 1]
          and [t["trial_id"] for t in tr] == list(range(1, 7)))
    r = finished.get("r", {})
    check("Mode A block finished itself: replay passes, scored, verdict",
          r.get("validity", {}).get("V3_replay", {}).get("pass") and "trial_scores" in r,
          r.get("verdict", {}).get("code"))
finally:
    shutil.rmtree(work, ignore_errors=True)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
