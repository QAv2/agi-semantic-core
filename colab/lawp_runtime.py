#!/usr/bin/env python3
"""Law P suite — runtime (the notebook's parent process).

Owns the worker processes, the scorer, the instruments (14D projection,
layer-14 probe), the crash-safe trial log, the Mode A widget harness, the
Mode B concurrent runner, the replay audit and the report. Numbers are
decided in lawp_logic; this file moves data between processes and screens.
"""
import datetime
import html
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawp_logic as L   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def utc_now():
    return (datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")


# ═══ worker processes ═══════════════════════════════════════════════════════
class WorkerClient:
    """One model in its own OS process. Every byte written to its stdin is
    counted; during a block the receiver must see nothing but 'GO'."""

    def __init__(self, role, mode, log_dir, model_id=L.MODEL_ID, layer=L.LAYER,
                 device="cuda", dtype="float16", ready_timeout=1800, python=sys.executable):
        self.role, self.mode = role, mode
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"worker_{role}_{stamp()}_{os.getpid()}.log")
        self._err = open(self.log_path, "a")
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false")
        self.p = subprocess.Popen(
            [python, "-u", os.path.join(HERE, "lawp_worker.py"), "--role", role, "--mode", mode,
             "--model", model_id, "--layer", str(layer), "--device", device, "--dtype", dtype],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
            text=True, bufsize=1, cwd=HERE, env=env)
        self._q = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._lock = threading.Lock()
        self.n_writes = 0
        self.last_cmd = None
        self.block_writes = None          # None outside a block; else {line: count}
        self.ready = self._read(ready_timeout)

    def _pump(self):
        for line in self.p.stdout:
            line = line.strip()
            if line.startswith("{"):
                self._q.put(line)
        self._q.put(None)

    def _read(self, timeout):
        try:
            line = self._q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"{self.role} worker silent for {timeout}s (log: {self.log_path})")
        if line is None:
            raise RuntimeError(f"{self.role} worker exited (log: {self.log_path}):\n"
                               + self.tail_log())
        obj = json.loads(line)
        if "error" in obj:
            raise RuntimeError(f"{self.role} worker error: {obj['error']}\n{obj.get('trace', '')}")
        return obj

    def _write(self, s):
        self.p.stdin.write(s)
        self.p.stdin.flush()
        self.n_writes += 1
        self.last_cmd = s
        if self.block_writes is not None:
            self.block_writes[s] = self.block_writes.get(s, 0) + 1

    def go(self, arm, timeout=600):
        with self._lock:
            self._write(L.GO_CMD[arm] + "\n")
            return self._read(timeout)

    def cmd(self, obj, timeout=600):
        with self._lock:
            self._write(json.dumps(obj) + "\n")
            return self._read(timeout)

    def begin_block(self):
        self.block_writes = {}

    def channel_state(self):
        bw = self.block_writes or {}
        allowed = {c + "\n" for c in L.GO_CMD.values()}
        return {"ok": set(bw) <= allowed, "n_writes": sum(bw.values())}

    def tail_log(self, n=40):
        try:
            self._err.flush()
            return "".join(open(self.log_path).readlines()[-n:])
        except Exception:
            return ""

    def close(self):
        if self.p.poll() is None:
            try:
                with self._lock:
                    self._write(json.dumps({"cmd": "quit"}) + "\n")
                    self._read(60)
            except Exception:
                pass
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self._err.close()


# ═══ scorer: the E1 instilled all-MiniLM-L6-v2 ══════════════════════════════
class Embedder:
    """Transformer -> mean pooling -> L2 normalise: the sentence-transformers
    pipeline of the saved model, in plain transformers (no ST version pin)."""

    def __init__(self, path, device="cuda", max_length=256):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device, self.max_length = device, max_length
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(device).eval()

    def encode(self, texts, batch=64):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
        return np.concatenate(out, 0).astype(np.float64)


def assemble_scorer(chunk_dir, manifest_path, dest_root):
    """Join the scorer tar from its Drive chunks, verify every hash, extract.
    Idempotent: a verified extraction is reused."""
    import tarfile
    model_dir = os.path.join(dest_root, "model_V2_conservative")
    tar_path = os.path.join(dest_root, "scorer_e1_v2_conservative.tar")
    ok_flag = os.path.join(dest_root, ".scorer_ok")
    if os.path.exists(ok_flag) and os.path.isdir(model_dir):
        return model_dir, open(ok_flag).read().strip()
    os.makedirs(dest_root, exist_ok=True)
    want = {}
    for line in open(manifest_path):
        if line.strip():
            h, name = line.split()
            want[name] = h
    with open(tar_path, "wb") as out:
        for name in sorted(want):
            src = os.path.join(chunk_dir, name)
            got = L.sha256_file(src)
            assert got == want[name], f"chunk {name} hash {got[:12]} != {want[name][:12]}"
            with open(src, "rb") as f:
                out.write(f.read())
    tar_sha = L.sha256_file(tar_path)
    assert tar_sha == SCORER_TAR_SHA256, f"scorer tar {tar_sha[:12]} != registered"
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():       # our own archive, but refuse anything odd anyway
            assert not m.name.startswith("/") and ".." not in m.name.split("/"), m.name
        t.extractall(dest_root)
    os.remove(tar_path)
    open(ok_flag, "w").write(tar_sha)
    return model_dir, tar_sha


SCORER_TAR_SHA256 = "2ab632a41f7ede8c4a0f489776edf017f65b72d1a05b9dd030280987816e345c"


# ═══ the suite ══════════════════════════════════════════════════════════════
class Suite:
    def __init__(self, *, mode, dry_run, data_dir, drive_root, local_root, run_id=None,
                 model_id=L.MODEL_ID, device="cuda", dtype="float16"):
        assert mode in ("A", "B")
        self.mode, self.dry_run = mode, bool(dry_run)
        self.model_id, self.device, self.dtype = model_id, device, dtype
        self.counts = L.COUNTS["dry" if dry_run else "full"]
        self.data_dir, self.drive_root, self.local_root = data_dir, drive_root, local_root
        resume = run_id is not None
        self.run_id = run_id or f"{'dry_' if dry_run else ''}{mode}_{stamp()}"
        self.run_dir = os.path.join(drive_root, "runs", self.run_id)
        self.local_dir = os.path.join(local_root, self.run_id)
        if resume:
            assert os.path.isdir(self.run_dir), f"no run folder {self.run_dir} to resume"
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.local_dir, exist_ok=True)
        self.log_path = os.path.join(self.run_dir,
                                     f"results_law_p_{L.MODE_LABEL[mode]}_{self.run_id}.jsonl")
        self.local_log = os.path.join(self.local_dir, os.path.basename(self.log_path))
        self.resume = resume
        self.receiver = self.sender = None
        self.prereg = self.prereg_sha = None
        self.segment = 0

    # ── data + pool ──────────────────────────────────────────────────────────
    def load_pool(self):
        d = json.load(open(os.path.join(self.data_dir, "dictionary_3108.json")))
        self.concepts = d["concepts"]
        frozen = json.load(open(os.path.join(self.data_dir, "target_pool.json")))
        built = L.build_target_pool(self.concepts)
        assert built["pool_sha256"] == frozen["pool_sha256"], \
            "target pool rebuilt here differs from the frozen pool — refusing to fly"
        self.pool_info = {k: v for k, v in built.items() if k != "pool"}
        self.pool_info["names"] = [c["name"] for c in built["pool"]]
        self.pool_names = self.pool_info["names"]
        self.by_name = {c["name"]: c for c in self.concepts}
        self.vec14 = {n: np.array(self.by_name[n]["vec14"]) for n in self.pool_names}
        for p in (self.run_dir, self.local_dir):
            json.dump(built, open(os.path.join(p, "target_pool.json"), "w"), indent=1)
        return built

    # ── instruments ──────────────────────────────────────────────────────────
    def instruments_path(self):
        return os.path.join(self.run_dir, "instruments.npz")

    def build_scorer(self, scorer_dir, scorer_tar_sha, cache_dir):
        self.emb = Embedder(scorer_dir, device=self.device)
        texts = [L.concept_text(c) for c in self.concepts]
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f"emb_all_{L.sha256_hex(json.dumps(texts))[:12]}.npy")
        if os.path.exists(cache):
            E = np.load(cache)
        else:
            E = self.emb.encode(texts)
            np.save(cache, E)
        self.E_all = E
        idx = {c["name"]: i for i, c in enumerate(self.concepts)}
        self.pool_emb = {n: E[idx[n]] for n in self.pool_names}
        P = np.array([self.pool_emb[n] for n in self.pool_names])
        self.scorer_info = {
            "primary": "E1 instilled all-MiniLM-L6-v2 (results_e0e1/model_V2_conservative), "
                       "mean pooling + L2 norm, 384D",
            "tar_sha256": scorer_tar_sha, "target_text": "NAME: description",
            "pool_embeddings_sha256": L.array_sha256(P),
            "pool_stats_scorer_space": L.pool_stats([{"vec14": list(v)} for v in P]),
        }
        Y = np.array([c["vec14"] for c in self.concepts])
        self.proj14, self.proj14_info = L.fit_ridge_cv(E, Y)
        self.proj14_info["what"] = "ridge: scorer 384D -> dictionary 14D, all 3,108 concepts"
        return self.scorer_info

    def start_receiver(self):
        if self.receiver is None or self.receiver.p.poll() is not None:
            self.receiver = self._worker("receiver")
        return self.receiver.ready

    def _worker(self, role):
        return WorkerClient(role, self.mode, os.path.join(self.local_dir, "logs"),
                            model_id=self.model_id, device=self.device, dtype=self.dtype)

    def start_sender(self):
        if self.sender is None or self.sender.p.poll() is not None:
            self.sender = self._worker("sender")
        return self.sender.ready

    def build_probe(self, cache_dir):
        texts = [L.concept_text(c) for c in self.concepts]
        key = L.sha256_hex(json.dumps([self.model_id, L.LAYER, texts]))[:12]
        cache = os.path.join(cache_dir, f"feat_l{L.LAYER}_{key}.npy")
        if not os.path.exists(cache):
            tp = os.path.join(cache_dir, f"feat_texts_{key}.json")
            json.dump(texts, open(tp, "w"))
            self.receiver.cmd({"cmd": "features", "texts_path": tp, "out_path": cache,
                               "batch": 32}, timeout=1800)
        F = np.load(cache)
        Y = np.array([c["vec14"] for c in self.concepts])
        self.probe, self.probe_info = L.fit_ridge_cv(F, Y)
        self.probe_info["what"] = (f"ridge: receiver layer-{L.LAYER} mean-pooled state of "
                                   "'NAME: description' -> dictionary 14D, all 3,108 concepts")
        return self.probe_info

    def save_instruments(self):
        def pack(prefix, r):
            return {f"{prefix}_lam": np.array(r.lam), f"{prefix}_mx": r.mx, f"{prefix}_sx": r.sx,
                    f"{prefix}_my": r.my, f"{prefix}_W": r.W}
        P = np.array([self.pool_emb[n] for n in self.pool_names])
        np.savez(self.instruments_path(), pool_emb=P, **pack("proj14", self.proj14),
                 **pack("probe", self.probe))

    def load_instruments(self):
        z = np.load(self.instruments_path())

        def unpack(prefix):
            r = L.Ridge(float(z[f"{prefix}_lam"]))
            r.mx, r.sx, r.my, r.W = (z[f"{prefix}_{k}"] for k in ("mx", "sx", "my", "W"))
            return r
        self.proj14, self.probe = unpack("proj14"), unpack("probe")
        self.pool_emb = {n: z["pool_emb"][i] for i, n in enumerate(self.pool_names)}

    # ── entropy arms: health measured inside the receiver process that draws ──
    def check_entropy(self, n=4096):
        h = self.receiver.cmd({"cmd": "health", "n": n}, timeout=900)["health"]
        h["cpu"] = self.receiver.ready.get("cpu")
        h["pass"] = bool(h["os"]["pass"] and h["physical"]["pass"])
        self.entropy_health = h
        if not h["physical"]["pass"]:
            raise RuntimeError("the physical entropy source (RDSEED) is unavailable or failed its "
                               f"health check on this runtime ({h['physical']}). The two-arm "
                               "block cannot fly here, and it never falls back to the OS stream. "
                               "Runtime > Disconnect and delete runtime, then try a fresh VM.")
        return h

    # ── positive control (m > 0), before the block, never in the block receiver ──
    def calibrate(self, bar=None):
        rows = []
        for i in range(L.CAL_N):
            d = L.draw_trial(self.pool_names, {(False, "os"): 1})
            r = self.sender.cmd({"cmd": "send", "gen": "calibration",
                                 "prompt": L.CALIBRATION_TEMPLATE.format(name=d["target_id"])})
            e = self.emb.encode([r["text"]])[0]
            sc = L.score_candidates(e, [self.pool_emb[c] for c in [d["target_id"]] + d["decoy_ids"]])
            rows.append({"target_id": d["target_id"], "decoy_ids": d["decoy_ids"],
                         "text": r["text"], **sc})
            if bar:
                bar.step(f"cal {i + 1}: rank {sc['rank']}")
        hits = sum(1 for r in rows if r["rank"] == 1)
        self.calibration = {"n": L.CAL_N, "hits": hits, "min_hits": L.CAL_MIN_HITS,
                            "pass": hits >= L.CAL_MIN_HITS,
                            "bits_sent": "the target name (about log2(32) = 5 bits)",
                            "binom_p": L.binom_sf(hits, L.CAL_N, L.CHANCE_TOP1), "trials": rows}
        return self.calibration

    # ── pre-registration ─────────────────────────────────────────────────────
    def code_sha256(self):
        return {f: L.sha256_file(os.path.join(HERE, f))
                for f in ("lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py")}

    def environment(self):
        import torch
        import transformers
        return {"python": sys.version.split()[0], "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "receiver_worker": {k: self.receiver.ready.get(k) for k in
                                    ("torch", "transformers", "gpu", "deterministic", "n_layers",
                                     "cpu", "physical_source")}}

    def preregister(self):
        """Write preregistration.json before trial 1 (or, on resume, reload and
        check it). Returns (prereg, sha256)."""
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
            self.load_instruments()
            assert self.proj14.sha256() == self.prereg["projection_14d"]["sha256"]
            assert self.probe.sha256() == self.prereg["probe_layer14"]["sha256"]
            self.calibration = self.prereg["calibration"]
            self.entropy_health = self.prereg["entropy"]["health_at_start"]
            self.segment = 1 + max([t.get("segment", 0) for t in trials] or [0])
            return self.prereg, self.prereg_sha
        self.prereg = L.build_prereg(
            mode=self.mode, dry_run=self.dry_run, counts=self.counts, pool_info=self.pool_info,
            scorer_info=self.scorer_info, proj14_info=self.proj14_info,
            probe_info=self.probe_info, calibration=self.calibration,
            entropy_health=self.entropy_health,
            receiver_ready=self.receiver.ready, code_sha256=self.code_sha256(),
            env=self.environment(), created_utc=utc_now(), model_id=self.model_id)
        self.prereg["run_id"] = self.run_id
        self.prereg_sha = L.prereg_sha256(self.prereg)
        for p in (self.run_dir, self.local_dir):
            with open(os.path.join(p, "preregistration.json"), "w") as f:
                f.write(L.canonical_json(self.prereg))
            with open(os.path.join(p, "preregistration.sha256"), "w") as f:
                f.write(self.prereg_sha + "  preregistration.json\n")
        self.save_instruments()
        L.append_jsonl(self.log_path, {
            "record_type": "header", "suite": L.SUITE, "version": L.VERSION,
            "run_id": self.run_id, "mode": L.MODE_LABEL[self.mode], "dry_run": self.dry_run,
            "prereg_sha256": self.prereg_sha, "created_utc": utc_now()}, mirror=self.local_log)
        return self.prereg, self.prereg_sha

    # ── trials ───────────────────────────────────────────────────────────────
    def trials(self):
        return L.read_jsonl(self.log_path)[1]

    def remaining(self):
        return L.remaining_counts(self.counts, self.trials())

    def n_left(self):
        return sum(self.remaining().values())

    def n_total(self):
        return sum(self.counts.values())

    def done(self):
        return self.n_left() == 0

    def begin_block(self):
        self.receiver.begin_block()
        self._n_logged = len(self.trials())

    def draw(self):
        return L.draw_trial(self.pool_names, self.remaining())

    def make_record(self, d, r, *, transmit_ms=None, sender=None):
        sid = L.scored_id(d)
        cands = [sid] + d["decoy_ids"]
        e = self.emb.encode([r["text"]])[0]
        v14 = self.proj14.predict(e)[0]
        prim = L.score_candidates(e, [self.pool_emb[c] for c in cands])
        s14 = L.score_candidates(v14, [self.vec14[c] for c in cands])
        l14v = (self.probe.predict(np.array(r["h14_mean"]))[0]
                if r.get("h14_mean") is not None else None)
        l14 = L.score_candidates(l14v, [self.vec14[c] for c in cands]) if l14v is not None else None
        ch = self.receiver.channel_state()
        ch_ok = ch["ok"] and self.receiver.last_cmd == L.GO_CMD[d["arm"]] + "\n"
        assert r["u_source"] == L.ARM_SOURCE[d["arm"]], (r["u_source"], d["arm"])
        self._n_logged += 1
        rec = {
            "record_type": "trial", "trial_id": self._n_logged,
            "mode": L.MODE_LABEL[self.mode], "is_sham": d["is_sham"], "arm": d["arm"],
            "utc_start": r["utc_start"], "utc_end": r["utc_end"],
            "target_id": d["target_id"], "phantom_id": d["phantom_id"],
            "decoy_ids": d["decoy_ids"], "receiver_text": r["text"],
            "target_angle_deg": prim["target_angle_deg"],
            "decoy_angles_deg": prim["decoy_angles_deg"], "rank": prim["rank"],
            "layer14_target_angle_deg": l14["target_angle_deg"] if l14 else None,
            "layer14_decoy_angles_deg": l14["decoy_angles_deg"] if l14 else None,
            "layer14_rank": l14["rank"] if l14 else None,
            "proj14_target_angle_deg": s14["target_angle_deg"],
            "proj14_decoy_angles_deg": s14["decoy_angles_deg"], "proj14_rank": s14["rank"],
            "u_source": r["u_source"], "uniforms": r["uniforms"],
            "gen_ids_sha256": r["gen_ids_sha256"],
            "prompt_ids_sha256": r["prompt_ids_sha256"],
            "prompt_state_sha256": r.get("prompt_state_sha256"),
            "n_gen_tokens": r["n_gen_tokens"], "n_content_tokens": r["n_content_tokens"],
            "receiver_pid": r["pid"], "t0_ns": r["t0_ns"], "t1_ns": r["t1_ns"],
            "gen_ms": r["gen_ms"], "transmit_ms": transmit_ms,
            "segment": self.segment, "channel_ok": ch_ok,
            "channel_n_writes": ch["n_writes"], "prereg_sha256": self.prereg_sha,
            "receiver_vec": L.round_list(e), "proj14_vec": L.round_list(v14),
            "layer14_vec14": L.round_list(l14v), "h14_mean": r.get("h14_mean"),
        }
        if sender is not None:
            se = self.emb.encode([sender["text"]])[0]
            ss = L.score_candidates(se, [self.pool_emb[c] for c in cands])
            overlap = (min(r["t1_ns"], sender["t1_ns"]) - max(r["t0_ns"], sender["t0_ns"])) / 1e6
            rec.update({
                "sender_prompt_kind": "sham" if d["is_sham"] else "target",
                "sender_text": sender["text"],
                "sender_utc_start": sender["utc_start"], "sender_utc_end": sender["utc_end"],
                "sender_t0_ns": sender["t0_ns"], "sender_t1_ns": sender["t1_ns"],
                "sender_pid": sender["pid"], "sender_n_gen_tokens": sender["n_gen_tokens"],
                "sender_target_angle_deg": ss["target_angle_deg"], "sender_rank": ss["rank"],
                "overlap_ms": round(overlap, 1),
                "start_skew_ms": round((r["t0_ns"] - sender["t0_ns"]) / 1e6, 2),
                "receiver_inside_sender": (sender["t0_ns"] <= r["t0_ns"] and
                                           r["t1_ns"] <= sender["t1_ns"]),
            })
        L.append_jsonl(self.log_path, rec, mirror=self.local_log)
        return rec

    # ── end of block ─────────────────────────────────────────────────────────
    def close_workers(self):
        for w in (self.sender, self.receiver):
            if w is not None:
                w.close()
        self.sender = self.receiver = None

    def replay_audit(self, bar=None):
        """Fresh receiver process, no sender running: regenerate every trial
        from its logged seed and compare token ids."""
        trials = self.trials()
        w = self._worker("receiver")
        mism = []
        try:
            for t in trials:
                r = w.cmd({"cmd": "replay", "uniforms": t["uniforms"]})
                ok = (r["gen_ids_sha256"] == t["gen_ids_sha256"] and not r["replay_diverged"])
                if not ok:
                    mism.append({"trial_id": t["trial_id"], "logged": t["receiver_text"],
                                 "replayed": r["text"]})
                if bar:
                    bar.step(f"replay {t['trial_id']}: {'ok' if ok else 'MISMATCH'}")
        finally:
            w.close()
        return {"n": len(trials), "n_match": len(trials) - len(mism), "mismatches": mism,
                "replay_pid": w.ready["pid"]}

    def finish(self, bar=None):
        trials = self.trials()
        channel = {"ok": all(t["channel_ok"] for t in trials),
                   "n_trials": len(trials),
                   "segments": sorted({t["segment"] for t in trials})}
        self.close_workers()
        replay = self.replay_audit(bar)
        report = L.analyze(trials, {"names": self.pool_names, "emb": self.pool_emb,
                                    "vec14": self.vec14},
                           calibration=self.calibration, channel=channel, replay=replay,
                           entropy=self.entropy_health, mode=self.mode)
        report.update({"run_id": self.run_id, "prereg_sha256": self.prereg_sha,
                       "dry_run": self.dry_run, "mode": L.MODE_LABEL[self.mode],
                       "finished_utc": utc_now()})
        for p in (self.run_dir, self.local_dir):
            json.dump(report, open(os.path.join(p, "report.json"), "w"), indent=1, default=str)
            open(os.path.join(p, "report.html"), "w").write(report_html(report, trials))
        L.append_jsonl(self.log_path, {"record_type": "block_end", "n_trials": len(trials),
                                       "verdict": report["verdict"]["code"],
                                       "finished_utc": report["finished_utc"]},
                       mirror=self.local_log)
        return report


# ═══ Mode B: model -> model, concurrent and isolated ════════════════════════
def run_mode_b(suite, bar=None):
    suite.begin_block()
    while not suite.done():
        d = suite.draw()
        prompt = (L.SENDER_SHAM_PROMPT if d["is_sham"] else
                  L.SENDER_TEMPLATE.format(name=d["target_id"],
                                           desc=suite.by_name[d["target_id"]]["desc"]))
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


# ═══ Mode A: human -> model, ipywidgets harness ═════════════════════════════
class ModeA:
    """One trial per click: HOLD (target shown) -> TRANSMIT (receiver
    generates while the person holds the target) -> REST. No receiver text, no
    hit or miss, until the block is complete."""

    COLORS = {"HOLD": "#1565c0", "TRANSMIT": "#c62828", "REST": "#546e7a",
              "EMPTY": "#455a64", "IDLE": "#2e7d32", "DONE": "#6a1b9a", "ERROR": "#b71c1c"}

    def __init__(self, suite, timing=None, on_finish=None):
        import ipywidgets as W
        self.W, self.suite = W, suite
        self.timing = dict(L.TIMING_A, **(timing or {}))
        self.on_finish = on_finish
        self.banner = W.HTML()
        self.prog = W.FloatProgress(value=0.0, min=0.0, max=1.0,
                                    layout=W.Layout(width="100%", height="22px"))
        self.counter = W.HTML()
        self.btn = W.Button(description="Next Trial  ▶", button_style="primary",
                            layout=W.Layout(width="260px", height="52px"))
        self.out = W.Output()
        self.btn.on_click(self._click)
        self.busy = False
        self.box = W.VBox([self.banner, self.prog, self.counter, self.btn, self.out])

    def _set(self, phase, big, small=""):
        c = self.COLORS[phase]
        self.banner.value = (
            f"<div style='background:{c};color:#fff;border-radius:10px;padding:22px 26px;"
            f"font-family:system-ui,sans-serif;min-height:150px'>"
            f"<div style='font-size:15px;letter-spacing:.2em;opacity:.85'>{phase}</div>"
            f"<div style='font-size:46px;font-weight:700;margin:6px 0'>{html.escape(big)}</div>"
            f"<div style='font-size:19px;opacity:.95'>{html.escape(small)}</div></div>")

    def _count(self):
        n = len(self.suite.trials())
        total = self.suite.n_total()
        tag = "DRY RUN · " if self.suite.dry_run else ""
        self.counter.value = (f"<pre style='font-size:17px;margin:6px 0'>{tag}trial {n} of "
                              f"{total} logged · run {self.suite.run_id}</pre>")

    def _timed(self, phase, big, small, seconds):
        self._set(phase, big, small)
        t0 = time.monotonic()
        while True:
            el = time.monotonic() - t0
            self.prog.value = min(1.0, el / seconds)
            if el >= seconds:
                break
            time.sleep(0.1)

    def show(self):
        from IPython.display import display
        display(self.box)
        self._count()
        if self.suite.done():
            self._set("DONE", "Block complete", "Run the analysis cell.")
            self.btn.disabled = True
        else:
            self._set("IDLE", "Ready", "Click Next Trial when settled. Each trial: hold 15 s, "
                      "transmit ~8 s, rest 10 s. Breaks between trials are fine.")
        self.suite.begin_block()

    def _click(self, _):
        if self.busy:
            return
        self.busy = True
        self.btn.disabled = True
        try:
            self._trial()
        except Exception:   # noqa: BLE001
            self._set("ERROR", "Trial failed", "The trace is below; nothing was logged for it.")
            with self.out:
                print(traceback.format_exc())
        finally:
            self.busy = False
            self._count()
            if self.suite.done():
                self._finish()
            else:
                self._set("IDLE", "Ready", "Click Next Trial when settled.")
                self.btn.disabled = False

    def _trial(self):
        t = self.timing
        d = self.suite.draw()
        if d["is_sham"]:
            big, small = "REST / EMPTY", "No target this trial. Let the mind rest."
        else:
            big, small = d["target_id"], self.suite.by_name[d["target_id"]]["desc"]
        self._timed("EMPTY" if d["is_sham"] else "HOLD", big, small, t["hold_s"])
        holder = {}

        def run():
            try:
                holder["r"] = self.suite.receiver.go(d["arm"])
            except Exception as e:   # noqa: BLE001
                holder["e"] = e
        th = threading.Thread(target=run)
        if d["is_sham"]:
            self._set("EMPTY", "EMPTY", "Let the mind rest.")
        else:
            self._set("TRANSMIT", f"TRANSMIT · {d['target_id']}", "Hold it in mind.")
        t0 = time.monotonic()
        th.start()
        while True:
            el = time.monotonic() - t0
            self.prog.value = min(1.0, el / t["transmit_min_s"])
            if el >= t["transmit_min_s"] and not th.is_alive():
                break
            time.sleep(0.1)
        th.join()
        if "e" in holder:
            raise holder["e"]
        self.suite.make_record(d, holder["r"], transmit_ms=round((time.monotonic() - t0) * 1000))
        self._timed("REST", "REST", "", t["rest_s"])

    def _finish(self):
        from IPython.display import HTML, display
        self.btn.disabled = True
        self._set("DONE", "Block complete", "Replay audit and analysis running…")
        prog, n = self.prog, max(1, len(self.suite.trials()))

        class _Bar:          # the replay audit drives the on-screen progress bar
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
def _p(x):
    return "—" if x is None else (f"{x:.4g}" if x >= 1e-4 else f"{x:.2e}")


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
        return (f"mean angle {t.get('obs_mean_deg')}° vs null {t.get('null_mean_deg')}° "
                f"(sd {t.get('null_sd_deg')}), n = {t.get('n')}, <b>p = {_p(t.get('p'))}</b>")
    for arm, label in (("physical", "Physical arm (RDSEED)"), ("os", "OS-stream arm (urandom)")):
        a = (rep.get("arms") or {}).get(arm) or {}
        row(f"{label}: permutation" + (" — PRIMARY" if arm == "physical" else ""),
            perm(a.get("primary")), strong=(arm == "physical"))
        h = a.get("H_top1") or {}
        row(f"{label}: top-1 hits", f"{h.get('hits')}/{h.get('n')} = {h.get('rate')} "
            f"(chance 0.25), p = {_p(h.get('p'))}")
        row(f"{label}: S14 · L14", f"p = {_p((a.get('S14') or {}).get('p'))} · "
            f"p = {_p((a.get('L14') or {}).get('p'))}")
    d = rep.get("ARM_DIFF") or {}
    row("Physical vs OS (excess alignment)", f"diff {d.get('obs_diff_deg')}° "
        f"(n {d.get('n_physical')} vs {d.get('n_os')}), p = {_p(d.get('p'))}")
    hb = rep.get("secondary_holm") or {}
    row("Holm (secondaries)", ", ".join(f"{k} {_p(p)}" for k, p in hb.items()))
    sens = ((rep.get("arms") or {}).get("physical") or {}).get("sensitivity") or {}
    if sens.get("hits_needed"):
        row("Sensitivity (physical arm)", f"needed {sens['hits_needed']}/{sens['n']} top-1 "
            f"({sens['rate_needed']:.0%}); power at true 35 / 40 / 45%: "
            + " / ".join(str(x) for x in sens["power"].values()))
    sc = rep.get("sham_control") or {}
    row("Sham negative control", f"mean {sc.get('obs_mean_deg')}°, n = {sc.get('n')}, "
        f"p = {_p(sc.get('p'))}")
    if "sender_top1_active" in rep:
        s_ = rep["sender_top1_active"]
        row("Sender's own text (scorer positive control)", f"{s_['hits']}/{s_['n']} top-1")
    cal = rep.get("calibration") or {}
    row("Positive control (name sent, ≈5 bits)", f"{cal.get('hits')}/{cal.get('n')} top-1 → "
        f"{'PASS' if cal.get('pass') else 'FAIL'}")
    for k, c in (rep.get("validity") or {}).items():
        if "pass" in c:
            extra = f" ({c.get('n_match')}/{c.get('n')})" if k == "V3_replay" else ""
            row(k, ("✓ pass" if c["pass"] else "✗ FAIL") + extra)
    a = rep.get("attractor_all") or {}
    row("Attractor (nearest pool concept, all trials)",
        f"{a.get('n_distinct')} distinct of 32; top: " +
        ", ".join(f"{n} {c}" for n, c in (a.get("top") or [])[:5]))
    trs = "".join(
        f"<tr><td>{t['trial_id']}</td><td>{t['arm']}</td><td>{'sham' if t['is_sham'] else ''}</td>"
        f"<td>{esc(str(L.scored_id(t)))}</td><td>{t['rank']}</td>"
        f"<td>{t['target_angle_deg']:.1f}</td><td>{esc(t['receiver_text'])}</td></tr>"
        for t in trials)
    dry = ("<div style='background:#fff3e0;color:#e65100;padding:8px 12px;font-weight:700;"
           "border-radius:6px;margin-bottom:10px'>DRY RUN — not a registered block</div>"
           if rep.get("dry_run") else "")
    return (
        f"<div style='font-family:system-ui,sans-serif;max-width:1000px'>{dry}"
        f"<div style='border-left:6px solid {color};padding:10px 16px;background:#fafafa'>"
        f"<div style='font-size:13px;letter-spacing:.15em;color:{color}'>{esc(v.get('code', ''))}</div>"
        f"<div style='font-size:17px;margin-top:4px'>{esc(v.get('text', ''))}</div></div>"
        f"<div style='color:#777;font-size:12px;margin:8px 0'>H1: a shared field carries held "
        f"content with zero classical bits · H0 (Law P at m = 0; standard physics): no alignment"
        f"<br>run {esc(str(rep.get('run_id')))} · {esc(str(rep.get('mode')))} · prereg sha256 "
        f"{esc(str(rep.get('prereg_sha256')))}</div>"
        f"<table style='font-size:14px;border-collapse:collapse'>{''.join(rows)}</table>"
        f"<details style='margin-top:12px'><summary>Every trial (arm, scored target, rank, angle, "
        f"receiver text)</summary><table style='font-size:12px'>"
        f"<tr><th>#</th><th>arm</th><th></th><th>target</th><th>rank</th><th>θ°</th>"
        f"<th>receiver</th></tr>{trs}</table></details></div>")
