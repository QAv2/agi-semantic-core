#!/usr/bin/env python3
"""Law P suite — local end-to-end on CPU (heavy-ish: run alone).

SmolLM2-135M-Instruct stands in for Qwen2.5-1.5B (same worker code, CPU,
bfloat16). Exercises: scorer assembly from Drive-style chunks + hash checks,
the plain-transformers scorer against sentence-transformers, pool rebuild,
probe features through the worker, the positive control, pre-registration,
Mode B concurrent trials with overlap + channel audit, the replay audit in a
fresh process, the report; then Mode A through the real widget state machine
(fake ipywidgets, fast timers) including a crash + resume mid-block.

Run:  ~/venvs/semcore/bin/python3 colab/test_lawp_e2e.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

# This laptop's Pentium 5405U has no AVX, and MKL's VML dispatch intermittently
# runs its AVX cosine kernel (RoPE) anyway: SIGILL at mkl_vml_kernel_sCos
# (vstmxcsr), seen 2026-11-20. Pin MKL to SSE4.2 on such CPUs; workers inherit
# it. Local-only: Colab hosts have AVX and the receiver runs on CUDA there.
if " avx " not in " " + open("/proc/cpuinfo").read().replace("\n", " ") + " ":
    # SSE4_2 alone did not stop it (a second SIGILL, same address, in a replay worker), and a
    # plain torch.cos loop never reproduces it: it looks like a race in MKL's lazy dispatch.
    # Pin every knob: compatible code path, one MKL/OpenMP thread.
    for k, v in (("MKL_ENABLE_INSTRUCTIONS", "SSE4_2"), ("MKL_CBWR", "COMPATIBLE"),
                 ("MKL_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1")):
        os.environ.setdefault(k, v)

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L
import lawp_runtime as RT

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA = os.path.join(HERE, "lawp_data")
SCORER_SRC = os.path.join(HERE, "results_e0e1", "model_V2_conservative")

passed = []


def check(name, cond, info=""):
    passed.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  [{info}]" if info else ""), flush=True)


# ── fake ipywidgets: enough surface for the Mode A harness, no frontend ──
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
# IPython is not in this venv (Colab has it): stub the two names the harness uses
_ipy = types.ModuleType("IPython")
_ipyd = types.ModuleType("IPython.display")
_ipyd.display = lambda *a, **k: None
_ipyd.HTML = lambda s="": s
_ipy.display = _ipyd
sys.modules.setdefault("IPython", _ipy)
sys.modules.setdefault("IPython.display", _ipyd)
ONLY = os.environ.get("LAWP_E2E_ONLY", "")       # "A" runs the Mode A leg alone

work = tempfile.mkdtemp(prefix="lawp_e2e_", dir=os.path.join(HERE, "lawp_data"))
try:
    print("== scorer assembly from chunks ==")
    chunk_dir = os.path.join(work, "chunks")
    os.makedirs(chunk_dir)
    tar = os.path.join(work, "s.tar")
    subprocess.run(["tar", "-cf", tar, "-C", os.path.dirname(SCORER_SRC),
                    os.path.basename(SCORER_SRC)], check=True)
    check("re-made tar is byte-identical to the uploaded one",
          L.sha256_file(tar) == RT.SCORER_TAR_SHA256)
    subprocess.run(["split", "-b", "7000000", "-d", "-a", "2", tar,
                    os.path.join(chunk_dir, "scorer_e1_v2.tar.part")], check=True)
    os.remove(tar)
    scorer_dir, tar_sha = RT.assemble_scorer(chunk_dir, os.path.join(DATA, "scorer_e1_v2_chunks.sha256"),
                                             os.path.join(work, "scorer"))
    check("assemble_scorer verifies + extracts", os.path.exists(os.path.join(scorer_dir,
                                                                             "model.safetensors")))
    again = RT.assemble_scorer(chunk_dir, os.path.join(DATA, "scorer_e1_v2_chunks.sha256"),
                               os.path.join(work, "scorer"))
    check("assemble_scorer is idempotent", again == (scorer_dir, tar_sha))
    shutil.rmtree(chunk_dir)

    emb = RT.Embedder(scorer_dir, device="cpu")
    texts = ["FIRE: Yang, transforming, ascending", "sharp crackle, dry heat, upward flicker",
             "A woman is cutting tofu."]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(scorer_dir, device="cpu")
    diff = float(np.abs(emb.encode(texts) - st.encode(texts, normalize_embeddings=True)).max())
    check("plain-transformers scorer == sentence-transformers", diff < 1e-5, f"max |d| {diff:.2e}")
    del st, emb

    def make_suite(mode, run_id=None):
        return RT.Suite(mode=mode, dry_run=True, data_dir=DATA,
                        drive_root=os.path.join(work, "drive"), local_root=os.path.join(work, "local"),
                        run_id=run_id, model_id=SMALL, device="cpu", dtype="float32")

    print("== Mode B dry run (concurrent, isolated) ==")
    if ONLY == "A":
        print("  (skipped: LAWP_E2E_ONLY=A)")
    else:
        S = make_suite("B")
        S.load_pool()
        S.build_scorer(scorer_dir, tar_sha, os.path.join(work, "cache"))
        check("scorer space keeps the pool apart (min angle > 20 deg)",
              S.scorer_info["pool_stats_scorer_space"]["min_deg"] > 20, S.scorer_info["pool_stats_scorer_space"])
        check("14D projection fitted", S.proj14_info["cv_r2"] > 0.1, S.proj14_info["cv_r2"])
        rd = S.start_receiver()
        check("receiver ready, deterministic algorithms on", rd["deterministic"] is True and
              rd["n_prompt_tokens"] > 20, rd["prompt_ids_sha256"][:12])
        eh = S.check_entropy()
        check("entropy gate: both sources healthy inside the receiver process", eh["pass"],
              f"{eh['cpu']} · physical chi2 {eh['physical']['byte_chi2_df255']}")
        S.build_probe(os.path.join(work, "cache"))
        check("layer-14 probe fitted through the worker", S.probe_info["n"] == 3108,
              f"cv_r2 {S.probe_info['cv_r2']}")
        S.start_sender()
        cal = S.calibrate()
        check("positive control ran (names in prompt)", cal["n"] == L.CAL_N,
              f"{cal['hits']}/{cal['n']} top-1 (small model; Qwen expected higher)")
        pre, sha = S.preregister()
        check("prereg written + hashed", os.path.exists(os.path.join(S.run_dir, "preregistration.json"))
              and L.prereg_sha256(json.load(open(os.path.join(S.run_dir, "preregistration.json")))) == sha)
        RT.run_mode_b(S)
        tr = S.trials()
        check("6 trials logged, 2 sham", len(tr) == 6 and sum(t["is_sham"] for t in tr) == 2)
        check("every receiver window overlaps its sender's", all(t["overlap_ms"] > 0 for t in tr),
              f"min {min(t['overlap_ms'] for t in tr):.0f} ms, skew max "
              f"{max(abs(t['start_skew_ms']) for t in tr):.1f} ms")
        check("one prompt hash, one pre-generation state hash",
              len({t["prompt_ids_sha256"] for t in tr}) == 1 and
              len({t["prompt_state_sha256"] for t in tr}) == 1)
        check("receiver channel carried only the arms' GO lines, each matching its arm",
              all(t["channel_ok"] for t in tr) and tr[-1]["channel_n_writes"] == 6)
        check("both arms ran, each on its own source",
              {t["arm"] for t in tr} == {"physical", "os"} and
              all(t["u_source"] == L.ARM_SOURCE[t["arm"]] for t in tr))
        check("one uniform logged per generated token", all(len(t["uniforms"]) == t["n_gen_tokens"] for t in tr))
        check("receiver and sender are different processes",
              all(t["receiver_pid"] != t["sender_pid"] for t in tr))
        check("uniform streams distinct", len({tuple(t["uniforms"][:4]) for t in tr}) == 6)
        rep = S.finish()
        v = rep["validity"]
        check("replay audit: every trial regenerates from its uniforms in a fresh process",
              v["V3_replay"]["pass"], f"{v['V3_replay']['n_match']}/{v['V3_replay']['n']}")
        check("V1, V2, V5, V6 pass", v["V1_prompt"]["pass"] and v["V2_channel"]["pass"] and
              v["V5_overlap"]["pass"] and v["V6_entropy"]["pass"])
        check("report written", os.path.exists(os.path.join(S.run_dir, "report.html")),
              rep["verdict"]["code"])
        print("        sample receiver:", tr[0]["receiver_text"][:100].replace("\n", " | "))
        print("        sample sender  :", tr[0]["sender_text"][:100].replace("\n", " | "))

    print("== Mode A: widget harness, crash + resume ==")
    S = make_suite("A")
    S.load_pool()
    S.build_scorer(scorer_dir, tar_sha, os.path.join(work, "cache"))
    S.start_receiver()
    S.check_entropy()
    S.build_probe(os.path.join(work, "cache"))
    S.start_sender()
    S.calibrate()
    S.sender.close()
    S.sender = None
    S.preregister()
    fast = {"hold_s": 0.2, "transmit_min_s": 0.2, "rest_s": 0.1}
    H = RT.ModeA(S, timing=fast)
    H.show = lambda: (H._count(), S.begin_block())     # no IPython display here
    H.show()
    for _ in range(3):
        H.btn.click()
    check("three trials through the harness", len(S.trials()) == 3, H.counter.value[-60:])
    check("no receiver text on screen mid-block",
          all(t["receiver_text"][:20] not in H.banner.value for t in S.trials() if t["receiver_text"]))
    run_id = S.run_id
    S.receiver.p.kill()                                 # crash
    S.receiver.p.wait()
    S2 = make_suite("A", run_id=run_id)
    S2.load_pool()
    S2.build_scorer(scorer_dir, tar_sha, os.path.join(work, "cache"))
    S2.start_receiver()
    S2.check_entropy()                                  # the gate runs on every (re)start
    S2.preregister()                                    # resume path: reload + verify
    check("resume reloads registered instruments", S2.probe.sha256() == S2.prereg["probe_layer14"]["sha256"])
    H2 = RT.ModeA(S2, timing=fast)
    H2.show = lambda: (H2._count(), S2.begin_block())
    H2.show()
    finished = {}
    H2.on_finish = lambda r: finished.update(r=r)
    while not S2.done():
        H2.btn.click()
    tr = S2.trials()
    check("resumed block completes with exact counts", len(tr) == 6 and
          sum(t["is_sham"] for t in tr) == 2 and sorted({t["segment"] for t in tr}) == [0, 1]
          and sum(t["arm"] == "physical" for t in tr) == 3)
    check("block finished automatically at the last trial", "r" in finished,
          finished.get("r", {}).get("verdict", {}).get("code"))
    r = finished.get("r", {})
    check("replay audit passes across both segments", r.get("validity", {}).get("V3_replay", {}).get("pass"))
    check("trial ids continue across the resume", [t["trial_id"] for t in tr] == [1, 2, 3, 4, 5, 6])
finally:
    shutil.rmtree(work, ignore_errors=True)

n_fail = sum(1 for _, ok in passed if not ok)
print(f"\n{len(passed) - n_fail}/{len(passed)} passed")
sys.exit(1 if n_fail else 0)
