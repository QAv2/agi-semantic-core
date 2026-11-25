#!/usr/bin/env python3
"""Law P suite, BASE variant — runtime (the notebook's parent process).

Subclasses the open variant's runtime (lawpo_runtime, unchanged) where the base
variant differs: its own worker script (lawpb_worker.py, raw prompts without a
chat template), default model Qwen/Qwen2.5-1.5B, its own frozen pool on Drive
(base_pool.json) built in the base model's layer-14 space, base-completion
sender and calibration prompts, three-configuration family bar, and report.
Both lawp_*.py and lawpo_*.py stay byte-identical.
"""
import html
import json
import os
import subprocess
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawp_logic as L       # noqa: E402
import lawp_runtime as RT    # noqa: E402
import lawpo_logic as LO     # noqa: E402
import lawpo_runtime as RO   # noqa: E402
import lawpb_logic as LB     # noqa: E402

HERE = RT.HERE
utc_now, stamp = RT.utc_now, RT.stamp
CODE_FILES = ("lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py",
              "lawpo_logic.py", "lawpo_worker.py", "lawpo_runtime.py",
              "lawpb_logic.py", "lawpb_worker.py", "lawpb_runtime.py")


# ═══ worker processes: the base worker script ═══════════════════════════════
class WorkerClient(RT.WorkerClient):
    def __init__(self, role, mode, log_dir, model_id=LB.MODEL_ID, layer=LB.LAYER,
                 device="cuda", dtype="float16", ready_timeout=1800, python=sys.executable):
        import queue
        self.role, self.mode = role, mode
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"worker_base_{role}_{stamp()}_{os.getpid()}.log")
        self._err = open(self.log_path, "a")
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false")
        self.p = subprocess.Popen(
            [python, "-u", os.path.join(HERE, "lawpb_worker.py"), "--role", role, "--mode", mode,
             "--model", model_id, "--layer", str(layer), "--device", device, "--dtype", dtype],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
            text=True, bufsize=1, cwd=HERE, env=env)
        self._q = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._lock = threading.Lock()
        self.n_writes = 0
        self.last_cmd = None
        self.block_writes = None
        self.ready = self._read(ready_timeout)
        assert self.ready.get("variant") == LB.VARIANT, self.ready


# ═══ the base suite ═════════════════════════════════════════════════════════
class Suite(RO.Suite):
    def __init__(self, *, mode, dry_run, data_dir, drive_root, local_root, run_id=None,
                 model_id=LB.MODEL_ID, device="cuda", dtype="float16", eligible_limit=None):
        assert mode in ("A", "B")
        self.mode, self.dry_run = mode, bool(dry_run)
        self.model_id, self.device, self.dtype = model_id, device, dtype
        self.counts = L.COUNTS["dry" if dry_run else "full"]
        self.data_dir, self.drive_root, self.local_root = data_dir, drive_root, local_root
        self.eligible_limit = eligible_limit          # tests only: a short word list
        resume = run_id is not None
        self.run_id = run_id or f"{'dry_' if dry_run else ''}base{mode}_{stamp()}"
        self.run_dir = os.path.join(drive_root, "runs", self.run_id)
        self.local_dir = os.path.join(local_root, self.run_id)
        if resume:
            assert os.path.isdir(self.run_dir), f"no run folder {self.run_dir} to resume"
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.local_dir, exist_ok=True)
        self.log_path = os.path.join(
            self.run_dir, f"results_law_p_base_{L.MODE_LABEL[mode]}_{self.run_id}.jsonl")
        self.local_log = os.path.join(self.local_dir, os.path.basename(self.log_path))
        self.resume = resume
        self.receiver = self.sender = self.scorer = None
        self.prereg = self.prereg_sha = None
        self.segment = 0
        self.scratch = os.path.join(self.local_dir, "scratch")

    def _worker(self, role):
        return WorkerClient(role, self.mode, os.path.join(self.local_dir, "logs"),
                            model_id=self.model_id, device=self.device, dtype=self.dtype)

    # ── pool: chosen once in the base model's own space, then frozen on Drive ─
    def frozen_pool_path(self):
        tag = "" if self.eligible_limit is None else f"_test{self.eligible_limit}"
        return os.path.join(self.drive_root, f"base_pool{tag}.json")

    def load_pool(self, cache_dir, bar=None):
        e = json.load(open(os.path.join(self.data_dir, "open_eligible.json")))
        words = e["words"]
        assert LO.eligible_sha256(words) == e["sha256"]
        if self.eligible_limit is None:
            assert e["sha256"] == LB.ELIGIBLE_SHA256, "eligible list differs from the pinned one"
        else:
            words = words[:self.eligible_limit]
        esha = LO.eligible_sha256(words)
        fp = self.frozen_pool_path()
        if os.path.exists(fp):
            pool = json.load(open(fp))
            assert pool["eligible"]["sha256"] == esha, "frozen pool was built on another word list"
            assert LO.pool_sha256(pool["names"], esha) == pool["pool_sha256"], "frozen pool corrupt"
            pool["frozen"] = "loaded"
        else:
            self.start_scorer()
            os.makedirs(cache_dir, exist_ok=True)
            wp = os.path.join(cache_dir, f"base_words_{esha[:12]}.json")
            sp = os.path.join(cache_dir, f"base_states_{esha[:12]}.npy")
            json.dump(words, open(wp, "w"))
            self.scorer.cmd({"cmd": "word_states", "words_path": wp, "out_path": sp,
                             "prefix": LB.WORD_PREFIX}, timeout=3600)
            X = np.load(sp)
            pool = LB.build_base_pool(words, X)
            pool.update({"built_utc": utc_now(), "built_in_run": self.run_id,
                         "built_on": {k: self.scorer.ready.get(k) for k in
                                      ("gpu", "torch", "transformers", "dtype", "model")},
                         "word_states_sha256": L.array_sha256(X, decimals=4)})
            with open(fp, "w") as f:
                json.dump(pool, f, indent=1)
            pool["frozen"] = "built now"
        self.pool = pool
        self.pool_names = list(pool["names"])
        self.pool_states = np.array(pool["pool_states"], dtype=np.float64)
        self.pool_info = {k: v for k, v in pool.items() if k != "pool_states"}
        for p in (self.run_dir, self.local_dir):
            json.dump(pool, open(os.path.join(p, "target_pool.json"), "w"), indent=1)
        return pool

    def calibrate(self, bar=None):
        rows = []
        for i in range(L.CAL_N):
            d = L.draw_trial(self.pool_names, {(False, "os"): 1})
            r = self.sender.cmd({"cmd": "send", "gen": "calibration",
                                 "prompt": LB.CALIBRATION_TEMPLATE.format(name=d["target_id"])})
            rows.append({"target_id": d["target_id"], "decoy_ids": d["decoy_ids"],
                         "text": r["text"]})
            if bar:
                bar.step(f"cal {i + 1}")
        S, _ = RO.pmi_matrix(self.scorer, [r["text"] for r in rows], self.pool_names,
                             self.scratch, "calibration")
        idx = {n: j for j, n in enumerate(self.pool_names)}
        for r, s in zip(rows, S):
            r.update(LO.score_row(s, idx, r["target_id"], r["decoy_ids"]))
        hits = sum(1 for r in rows if r["rank"] == 1)
        self.calibration = {"n": L.CAL_N, "hits": hits, "min_hits": L.CAL_MIN_HITS,
                            "pass": hits >= L.CAL_MIN_HITS,
                            "bits_sent": "the target word (about log2(32) = 5 bits)",
                            "binom_p": L.binom_sf(hits, L.CAL_N, L.CHANCE_TOP1), "trials": rows}
        return self.calibration

    def code_sha256(self):
        return {f: L.sha256_file(os.path.join(HERE, f)) for f in CODE_FILES}

    def preregister(self):
        path = os.path.join(self.run_dir, "preregistration.json")
        if self.resume:
            self.prereg = json.load(open(path))
            self.prereg_sha = L.prereg_sha256(self.prereg)
            header, trials, footer = L.read_jsonl(self.log_path)
            assert header and header["prereg_sha256"] == self.prereg_sha, "log/prereg mismatch"
            assert footer is None, "this block already completed"
            assert self.prereg["code_sha256"] == self.code_sha256(), \
                "code differs from the registered code — a resumed block must fly the same code"
            assert self.prereg["receiver"]["prompt_ids_sha256"] == \
                self.receiver.ready["prompt_ids_sha256"], "receiver prompt ids differ"
            assert self.prereg["target_pool"]["pool_sha256"] == self.pool["pool_sha256"]
            self.load_instruments()
            self.calibration = self.prereg["calibration"]
            self.entropy_health = self.prereg["entropy"]["health_at_start"]
            self.scorer_info = self.prereg["scorer"]
            self.segment = 1 + max([t.get("segment", 0) for t in trials] or [0])
            return self.prereg, self.prereg_sha
        self.prereg = LB.build_prereg(
            mode=self.mode, dry_run=self.dry_run, counts=self.counts, pool=self.pool_info,
            scorer_info=self.scorer_info, calibration=self.calibration,
            entropy_health=self.entropy_health, receiver_ready=self.receiver.ready,
            code_sha256=self.code_sha256(), env=self.environment(), created_utc=utc_now(),
            model_id=self.model_id)
        self.prereg["run_id"] = self.run_id
        self.prereg_sha = L.prereg_sha256(self.prereg)
        for p in (self.run_dir, self.local_dir):
            with open(os.path.join(p, "preregistration.json"), "w") as f:
                f.write(L.canonical_json(self.prereg))
            with open(os.path.join(p, "preregistration.sha256"), "w") as f:
                f.write(self.prereg_sha + "  preregistration.json\n")
        self.save_instruments()
        L.append_jsonl(self.log_path, {
            "record_type": "header", "suite": L.SUITE, "version": LB.VERSION,
            "variant": LB.VARIANT, "run_id": self.run_id, "mode": L.MODE_LABEL[self.mode],
            "dry_run": self.dry_run, "prereg_sha256": self.prereg_sha,
            "created_utc": utc_now()}, mirror=self.local_log)
        return self.prereg, self.prereg_sha

    def make_record(self, d, r, *, transmit_ms=None, sender=None):
        ch = self.receiver.channel_state()
        ch_ok = ch["ok"] and self.receiver.last_cmd == L.GO_CMD[d["arm"]] + "\n"
        assert r["u_source"] == L.ARM_SOURCE[d["arm"]], (r["u_source"], d["arm"])
        self._n_logged += 1
        rec = {
            "record_type": "trial", "variant": LB.VARIANT, "trial_id": self._n_logged,
            "mode": L.MODE_LABEL[self.mode], "is_sham": d["is_sham"], "arm": d["arm"],
            "utc_start": r["utc_start"], "utc_end": r["utc_end"],
            "target_id": d["target_id"], "phantom_id": d["phantom_id"],
            "decoy_ids": d["decoy_ids"], "receiver_text": r["text"],
            "u_source": r["u_source"], "uniforms": r["uniforms"],
            "gen_ids_sha256": r["gen_ids_sha256"],
            "prompt_ids_sha256": r["prompt_ids_sha256"],
            "prompt_state_sha256": r.get("prompt_state_sha256"),
            "n_gen_tokens": r["n_gen_tokens"], "n_content_tokens": r["n_content_tokens"],
            "receiver_pid": r["pid"], "t0_ns": r["t0_ns"], "t1_ns": r["t1_ns"],
            "gen_ms": r["gen_ms"], "transmit_ms": transmit_ms,
            "segment": self.segment, "channel_ok": ch_ok,
            "channel_n_writes": ch["n_writes"], "prereg_sha256": self.prereg_sha,
            "h14_mean": r.get("h14_mean"),
        }
        if sender is not None:
            overlap = (min(r["t1_ns"], sender["t1_ns"]) - max(r["t0_ns"], sender["t0_ns"])) / 1e6
            rec.update({
                "sender_prompt_kind": "sham" if d["is_sham"] else "target",
                "sender_text": sender["text"],
                "sender_utc_start": sender["utc_start"], "sender_utc_end": sender["utc_end"],
                "sender_t0_ns": sender["t0_ns"], "sender_t1_ns": sender["t1_ns"],
                "sender_pid": sender["pid"], "sender_n_gen_tokens": sender["n_gen_tokens"],
                "overlap_ms": round(overlap, 1),
                "start_skew_ms": round((r["t0_ns"] - sender["t0_ns"]) / 1e6, 2),
                "receiver_inside_sender": (sender["t0_ns"] <= r["t0_ns"] and
                                           r["t1_ns"] <= sender["t1_ns"]),
            })
        L.append_jsonl(self.log_path, rec, mirror=self.local_log)
        return rec

    def finish(self, bar=None):
        trials = self.trials()
        channel = {"ok": all(t["channel_ok"] for t in trials),
                   "n_trials": len(trials),
                   "segments": sorted({t["segment"] for t in trials})}
        self.close_workers()
        replay = self.replay_audit(bar)
        sc = self.score_block(trials)
        S_by_id = {int(k): v for k, v in sc["receiver"].items()}
        Ss_by_id = {int(k): v for k, v in sc["sender"].items()} if "sender" in sc else None
        report = LB.analyze(trials, self.pool_names, S_by_id, self.pool_states,
                            sender_S_by_id=Ss_by_id, calibration=self.calibration,
                            channel=channel, replay=replay, entropy=self.entropy_health,
                            mode=self.mode)
        report.update({"run_id": self.run_id, "prereg_sha256": self.prereg_sha,
                       "dry_run": self.dry_run, "mode": L.MODE_LABEL[self.mode],
                       "model_id": self.model_id, "finished_utc": utc_now()})
        for p in (self.run_dir, self.local_dir):
            json.dump(report, open(os.path.join(p, "report.json"), "w"), indent=1, default=str)
            open(os.path.join(p, "report.html"), "w").write(report_html(report, trials))
        L.append_jsonl(self.log_path, {"record_type": "block_end", "n_trials": len(trials),
                                       "verdict": report["verdict"]["code"],
                                       "finished_utc": report["finished_utc"]},
                       mirror=self.local_log)
        return report


# ═══ Mode B: concurrent sender + receiver with base completion prompts ══════
def sender_prompt(d):
    return LB.SENDER_SHAM_PROMPT if d["is_sham"] else LB.SENDER_TEMPLATE.format(name=d["target_id"])


def run_mode_b(suite, bar=None):
    suite.begin_block()
    while not suite.done():
        d = suite.draw()
        prompt = sender_prompt(d)
        res, errs = {}, []
        gate = threading.Barrier(2)

        def fire(key, fn):
            try:
                gate.wait()
                res[key] = fn()
            except Exception as e:      # noqa: BLE001
                errs.append(f"{key}: {e}")

        ts = threading.Thread(target=fire, args=("s", lambda: suite.sender.cmd(
            {"cmd": "send", "gen": "sender", "prompt": prompt})))
        tr = threading.Thread(target=fire, args=("r", lambda: suite.receiver.go(d["arm"])))
        ts.start()
        tr.start()
        ts.join()
        tr.join()
        if errs:
            raise RuntimeError("; ".join(errs))
        rec = suite.make_record(d, res["r"], sender=res["s"])
        if bar:
            bar.step(f"trial {rec['trial_id']} overlap {rec['overlap_ms']:.0f} ms")


# ═══ Mode A: inherits the open harness, renders the base report ═════════════
class ModeA(RO.ModeA):
    def _finish(self):
        from IPython.display import HTML, display
        self.btn.disabled = True
        self._set("DONE", "Block complete", "Replay audit, scoring and analysis running…")
        prog, n = self.prog, max(1, len(self.suite.trials()))

        class _Bar:
            i = 0

            def step(self, note=""):
                self.i += 1
                prog.value = min(1.0, self.i / n)
        prog.value = 0.0
        rep = self.suite.finish(_Bar())
        self._set("DONE", "Block complete", rep["verdict"]["code"])
        with self.out:
            display(HTML(report_html(rep, self.suite.trials())))
        if self.on_finish:
            self.on_finish(rep)


# ═══ report ═════════════════════════════════════════════════════════════════
_p = RT._p


def report_html(rep, trials):
    esc = html.escape
    v = rep.get("verdict", {})
    color = {"NOT_DETECTED": "#455a64", "SIGNAL_DETECTED": "#c62828",
             "ARTIFACT": "#ef6c00", "NO_DATA": "#546e7a"}.get(v.get("code"), "#546e7a")
    rows = []

    def row(k, val, strong=False):
        k = f"<b>{esc(k)}</b>" if strong else esc(k)
        rows.append(f"<tr><td style='padding:3px 14px 3px 0;color:#555;vertical-align:top'>{k}</td>"
                    f"<td style='padding:3px 0'>{val}</td></tr>")

    def perm(t):
        t = t or {}
        return (f"mean PMI {t.get('obs_mean')} vs null {t.get('null_mean')} (sd {t.get('null_sd')}) "
                f"nats, n = {t.get('n')}, <b>p = {_p(t.get('p'))}</b>")

    for arm, label in (("physical", "Physical arm (RDSEED)"), ("os", "OS-stream arm (urandom)")):
        a = (rep.get("arms") or {}).get(arm) or {}
        row(f"{label}: PMI permutation" + (" — PRIMARY" if arm == "physical" else ""),
            perm(a.get("primary")), strong=(arm == "physical"))
        h = a.get("H_top1") or {}
        row(f"{label}: top-1 hits", f"{h.get('hits')}/{h.get('n')} = {h.get('rate')} "
            f"(chance 0.25), p = {_p(h.get('p'))}")
        c = a.get("C14") or {}
        row(f"{label}: C14 (own layer-14 space)", f"mean angle {c.get('obs_mean_deg')}° vs "
            f"{c.get('null_mean_deg')}°, p = {_p(c.get('p'))}")
    d = rep.get("ARM_DIFF") or {}
    row("Physical vs OS (excess PMI)", f"diff {d.get('obs_diff')} nats "
        f"(n {d.get('n_physical')} vs {d.get('n_os')}), p = {_p(d.get('p'))}")
    hb = rep.get("secondary_holm") or {}
    row("Holm (secondaries)", ", ".join(f"{k} {_p(p)}" for k, p in hb.items()))
    fam = rep.get("family") or {}
    comps = ", ".join(f"{esc(str(c.get('run_id')))} ({esc(str(c.get('verdict')))})"
                      for c in (fam.get("companions") or []))
    row("Three-configuration bar", f"p &lt; {fam.get('alpha')} "
        f"({'cleared' if fam.get('primary_clears_family_bar') else 'not cleared'}); prior: {comps}")
    sens = ((rep.get("arms") or {}).get("physical") or {}).get("sensitivity") or {}
    if sens.get("hits_needed"):
        row("Sensitivity (physical arm)", f"needed {sens['hits_needed']}/{sens['n']} top-1 "
            f"({sens['rate_needed']:.0%}); power at true 35 / 40 / 45%: "
            + " / ".join(str(x) for x in sens["power"].values()))
    sc = rep.get("sham_control") or {}
    row("Sham negative control", f"mean PMI {sc.get('obs_mean')}, n = {sc.get('n')}, "
        f"p = {_p(sc.get('p'))}")
    if "sender_top1_active" in rep:
        s_ = rep["sender_top1_active"]
        row("Sender's own text (scorer positive control)", f"{s_['hits']}/{s_['n']} top-1")
    cal = rep.get("calibration") or {}
    row("Positive control (word sent, ≈5 bits)", f"{cal.get('hits')}/{cal.get('n')} top-1 → "
        f"{'PASS' if cal.get('pass') else 'FAIL'}")
    for k, c in (rep.get("validity") or {}).items():
        if "pass" in c:
            extra = f" ({c.get('n_match')}/{c.get('n')})" if k == "V3_replay" else ""
            row(k, ("✓ pass" if c["pass"] else "✗ FAIL") + extra)
    a = rep.get("attractor_all") or {}
    row("Attractor (top-PMI pool word, all trials)",
        f"{a.get('n_distinct')} distinct of 32; top: " +
        ", ".join(f"{n} {c}" for n, c in (a.get("top") or [])[:5]))
    ts = rep.get("trial_scores") or {}
    trs = "".join(
        f"<tr><td>{t['trial_id']}</td><td>{t['arm']}</td><td>{'sham' if t['is_sham'] else ''}</td>"
        f"<td>{esc(str(L.scored_id(t)))}</td>"
        f"<td>{(ts.get(t['trial_id']) or ts.get(str(t['trial_id'])) or {}).get('rank')}</td>"
        f"<td>{(ts.get(t['trial_id']) or ts.get(str(t['trial_id'])) or {}).get('target_pmi')}</td>"
        f"<td>{esc(t['receiver_text'])}</td></tr>"
        for t in trials)
    dry = ("<div style='background:#fff3e0;color:#e65100;padding:8px 12px;font-weight:700;"
           "border-radius:6px;margin-bottom:10px'>DRY RUN — not a registered block</div>"
           if rep.get("dry_run") else "")
    return (
        f"<div style='font-family:system-ui,sans-serif;max-width:1000px'>{dry}"
        f"<div style='border-left:6px solid {color};padding:10px 16px;background:#fafafa'>"
        f"<div style='font-size:13px;letter-spacing:.15em;color:{color}'>{esc(v.get('code', ''))}"
        f" · BASE (no chat template, own weights)</div>"
        f"<div style='font-size:17px;margin-top:4px'>{esc(v.get('text', ''))}</div></div>"
        f"<div style='color:#777;font-size:12px;margin:8px 0'>H1: a shared field carries held "
        f"content with zero classical bits · H0 (Law P at m = 0; standard physics): no alignment"
        f" · model {esc(str(rep.get('model_id', LB.MODEL_ID)))} · raw start "
        f"'{esc(LB.RECEIVER_PROMPT)}' · scored by the base model's own weights (PMI)<br>"
        f"run {esc(str(rep.get('run_id')))} · {esc(str(rep.get('mode')))} · "
        f"prereg sha256 {esc(str(rep.get('prereg_sha256')))}</div>"
        f"<table style='font-size:14px;border-collapse:collapse'>{''.join(rows)}</table>"
        f"<details style='margin-top:12px'><summary>Every trial (arm, scored target, rank, target "
        f"PMI, receiver text)</summary><table style='font-size:12px'>"
        f"<tr><th>#</th><th>arm</th><th></th><th>target</th><th>rank</th><th>PMI</th>"
        f"<th>receiver</th></tr>{trs}</table></details></div>")
