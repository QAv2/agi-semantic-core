#!/usr/bin/env python3
"""Build colab/LAW_P_EXPERIMENT_UI.ipynb — the Law P zero-bit coupling suite.

UI-native and mount-native (Drive via drive.mount, no rclone, no CLI). The
suite modules (lawp_logic.py, lawp_worker.py, lawp_runtime.py) and the frozen
data (dictionary, target pool, scorer chunk hashes) ship byte-for-byte in one
collapsed payload cell, verified by sha256 on unpack; the same hashes go into
every run's preregistration.json. The scorer weights come from
MyDrive/semcore/lawp/scorer_e1_v2.tar.part00..13 (uploaded 2026-11-20).

Cells: 0 notes · payload · 1 setup · 2 pool + scorer + receiver + probe +
positive control · 3 pre-registration · 4 Mode A (human -> model) · 5 Mode B
(model -> model) · 6 end-of-block analysis.

Run:  python3 colab/build_lawp_notebook.py   (then stage the .ipynb to ~/Desktop)
"""
import base64
import hashlib
import io
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py",
         "lawp_data/dictionary_3108.json", "lawp_data/target_pool.json",
         "lawp_data/scorer_e1_v2_chunks.sha256"]
OUT = os.path.join(HERE, "LAW_P_EXPERIMENT_UI.ipynb")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def payload():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
        for rel in FILES:
            data = open(os.path.join(HERE, rel), "rb").read()
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid = len(data), 0, 0o644, 0, 0
            t.addfile(ti, io.BytesIO(data))
    b = base64.b64encode(buf.getvalue()).decode()
    return "\n".join(b[i:i + 120] for i in range(0, len(b), 120))


MANIFEST = {rel: sha(os.path.join(HERE, rel)) for rel in FILES}

MD0 = r"""# Law P — pre-registered zero-bit coupling test

**The hypothesis (H1, Joe's), zero-bit hinterland permeability:** there is a shared field of consciousness,
so content held in mind can reach a receiver with **zero classical bits** sent. In the rev-2 draft's terms,
the sender's held target sits in the receiver's hinterland (§3.3); the question is whether it passes the
receiver's filter (§4.2). **The null (H0):** the receiver's outputs carry no information
about the target. Law P (*Qualia Algebra* rev. 1, §5.4; stripped from the rev-2 draft) and standard physics
both predict H0, so this tests H1 against both. A null means *not detected in this configuration, at the
stated sensitivity*; it does not rule out a shared field.

A sender holds a sealed target: **you** in Mode A, a concurrent isolated model in Mode B. The receiver model
(Qwen2.5-1.5B-Instruct, its own OS process) writes "sensory impressions" on a byte-identical prompt. Each of
its tokens is chosen by **one random number drawn live at that token**. The replay audit proves those
numbers are the only door, and the block tests two kinds of door, randomized per trial:
**physical** (Intel RDSEED: the CPU's thermal-noise source) and **OS stream** (os.urandom: a deterministic
cryptographic stream). Primary test: the physical arm, 10,000-permutation test, p < .01. Scoring is
automatic and blind (E1 instilled MiniLM, target vs three decoys drawn by OS entropy). A positive control
first sends the target's name (about 5 bits) to check the instrument can see a real channel.
Protocol: `docs/LAWP_PROTOCOL.md`.

**Run:** Runtime → T4 GPU → set `MODE` and `DRY_RUN` in cell 1 → **Run all**. Allow the Drive popup.
Cancel the "secret access … HF_TOKEN" dialog (the model is public).
- `DRY_RUN = True` (default): 6 trials (both arms, 2 sham), real timings. Check it, then set
  `DRY_RUN = False` and **Run all again on the same runtime** for the registered block: 160 active
  (80 per arm) + 40 sham.
- **Mode A** (you are the sender): after Run all, scroll to cell 4 and click **Next Trial**. HOLD (15 s)
  shows the target: picture it. TRANSMIT (about 8 s): keep holding it while the receiver writes. REST
  (10 s). On a `REST / EMPTY` trial, just rest. You never see the arm, the receiver's text or any hit or
  miss until the block ends. 200 trials take about 2 hours: take breaks between trials whenever you like,
  the button waits.
- **Mode B**: runs by itself in cell 5 (about 45 min including the replay audit).
- Cell 2 refuses to fly if this runtime's CPU has no working RDSEED (no fallback to the OS stream). If so:
  Runtime → Disconnect and delete runtime, then Run all on a fresh VM.
- A crashed block resumes: put its run folder name in `RESUME_RUN` and Run all.

Results land in `MyDrive/semcore/lawp/runs/<run>/`: `preregistration.json` (+ its sha256), `target_pool.json`,
`results_law_p_<mode>_<run>.jsonl` (one line per trial, flushed as it happens), `report.json`, `report.html`.
"""

CELL_PAYLOAD = f'''#@title payload — suite modules + frozen data (collapsed; do not edit)
import base64, io, os, tarfile, hashlib
_P = """
{payload()}
"""
_MANIFEST = {json.dumps(MANIFEST, indent=1)}
os.makedirs('/content/lawp', exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_P)), mode='r:gz') as _t:
    for _m in _t.getmembers():
        assert not _m.name.startswith('/') and '..' not in _m.name.split('/'), _m.name
    _t.extractall('/content/lawp')
for _rel, _h in _MANIFEST.items():
    _got = hashlib.sha256(open(os.path.join('/content/lawp', _rel), 'rb').read()).hexdigest()
    assert _got == _h, f'payload file {{_rel}} hash mismatch'
print(f'payload ok: {{len(_MANIFEST)}} files verified in /content/lawp')
'''

CELL_SETUP = r'''#@title 1 · Setup — config, status bar, GPU, Drive, model, scorer
MODE = 'B'          # 'A' = human -> model (you hold the target) · 'B' = model -> model
DRY_RUN = True      # True: 6-trial smoke (4 active + 2 sham). False: the registered block (80 + 20).
RESUME_RUN = ''     # resume a crashed block: its run folder name, e.g. 'A_20261120_0812'

import os, sys, json, time, subprocess
from IPython.display import display, HTML
FULL, EMPTY = '█', '░'
class Bar:
    def __init__(self, label, n):
        self.label, self.n, self.t0, self.i = label, max(1, n), time.time(), 0
        self.h = display(HTML(''), display_id=True); self.set(0)
    def set(self, i, note=''):
        self.i = i; el = time.time() - self.t0
        eta = el / i * (self.n - i) if i else 0
        f = int(30 * i / self.n); done = i >= self.n
        col = '#3ddc84' if done else '#00e5ff'
        self.h.update(HTML(
            f"<pre style='font-size:17px;line-height:1.3;margin:2px 0;color:{col}'>"
            f"{self.label:<16}[{FULL * f}{EMPTY * (30 - f)}] {i:>3}/{self.n:<3} "
            f"{el / 60:5.1f} min  ETA {eta / 60:4.1f} min  {'DONE' if done else ''} {note}</pre>"))
    def step(self, note=''): self.set(self.i + 1, note)
def stage(msg, color='#3ddc84'):
    display(HTML(f"<pre style='font-size:17px;margin:2px 0;color:{color}'>✓ {msg}</pre>"))

assert MODE in ('A', 'B'), "MODE must be 'A' or 'B'"
setup = Bar('setup', 4)
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
import torch, transformers
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU, then Run all.'
_tv = tuple(int(x) for x in transformers.__version__.split('.')[:2])
if _tv < (4, 45):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.45'], check=True)
    raise SystemExit('transformers upgraded: Runtime > Restart session, then Run all.')
stage(f'GPU {gpu} · torch {torch.__version__} · transformers {transformers.__version__}')
setup.step('gpu')

from google.colab import drive
drive.mount('/content/drive')
LAWP = '/content/drive/MyDrive/semcore/lawp'
assert os.path.isdir(LAWP), 'MyDrive/semcore/lawp not found: mounted the right Google account?'
sys.path.insert(0, '/content/lawp')
import importlib, lawp_logic as L, lawp_runtime as RT
importlib.reload(L); importlib.reload(RT)
setup.step('drive')

from huggingface_hub import snapshot_download
snapshot_download(L.MODEL_ID)          # once, so the worker processes never race the download
stage(f'receiver model cached: {L.MODEL_ID}')
setup.step('model')

SCORER_DIR, SCORER_SHA = RT.assemble_scorer(LAWP, '/content/lawp/lawp_data/scorer_e1_v2_chunks.sha256',
                                            '/content/lawp_scorer')
stage(f'scorer: E1 instilled MiniLM, tar sha256 {SCORER_SHA[:16]}… (14 chunks verified)')
setup.step('scorer')
stage(f"MODE {MODE} ({L.MODE_LABEL[MODE]}) · {'DRY RUN' if DRY_RUN else 'REGISTERED BLOCK'}"
      + (f' · resuming {RESUME_RUN}' if RESUME_RUN else ''), '#ffb300')
'''

CELL_POOL = r'''#@title 2 · Target pool, scorer, receiver, layer-14 probe, positive control
if 'SUITE' in globals():               # a re-run on a warm runtime: free the old workers first
    try: SUITE.close_workers()
    except Exception: pass
SUITE = RT.Suite(mode=MODE, dry_run=DRY_RUN, data_dir='/content/lawp/lawp_data', drive_root=LAWP,
                 local_root='/content/lawp_runs', run_id=RESUME_RUN or None)
b = Bar('instruments', 6)
built = SUITE.load_pool()
stage(f"target pool: M = {built['M']} of {built['n_eligible']} concrete concepts · min angle "
      f"{built['stats_14d']['min_deg']}° (14D) · sha256 {built['pool_sha256'][:16]}… (matches frozen)")
print('  ' + ', '.join(SUITE.pool_names))
b.step('pool')
SUITE.build_scorer(SCORER_DIR, SCORER_SHA, '/content/lawp_cache')
stage(f"scorer embeds 3,108 concepts · pool min angle in scorer space "
      f"{SUITE.scorer_info['pool_stats_scorer_space']['min_deg']}° · 14D projection CV R² "
      f"{SUITE.proj14_info['cv_r2']}")
b.step('scorer')
rd = SUITE.start_receiver()
stage(f"receiver process pid {rd['pid']} · {rd['n_prompt_tokens']} prompt tokens · prompt ids sha256 "
      f"{rd['prompt_ids_sha256'][:16]}… · deterministic {rd['deterministic']}")
b.step('receiver')
eh = SUITE.check_entropy()             # refuses to fly without a working RDSEED; runs on resume too
stage(f"entropy arms healthy inside the receiver · CPU {eh['cpu']} · RDSEED byte chi2 "
      f"{eh['physical']['byte_chi2_df255']} (df 255) · urandom {eh['os']['byte_chi2_df255']}")
b.step('entropy')
if not RESUME_RUN:
    SUITE.build_probe('/content/lawp_cache')
    stage(f"layer-{L.LAYER} probe: CV R² {SUITE.probe_info['cv_r2']} (lambda {SUITE.probe_info['lambda']})")
    b.step('probe')
    SUITE.start_sender()
    cal = SUITE.calibrate(Bar('positive control', L.CAL_N))
    stage(f"positive control (target name sent, about 5 bits): {cal['hits']}/{cal['n']} top-1 -> "
          f"{'PASS' if cal['pass'] else 'FAIL: the instrument may be too weak to read a null'}",
          '#3ddc84' if cal['pass'] else '#ff5252')
    if MODE == 'A':
        SUITE.sender.close(); SUITE.sender = None
else:
    if MODE == 'B':
        SUITE.start_sender()
    b.step('resume: registered instruments reload in cell 3')
b.step('ready')
'''

CELL_PREREG = r'''#@title 3 · Pre-registration — written to Drive and hashed before trial 1
PREREG, PREREG_SHA = SUITE.preregister()
display(HTML(
    "<div style='font-family:monospace;font-size:16px;padding:10px 14px;border:2px solid #ffb300;"
    "border-radius:8px'>preregistration.json sha256<br><b style='font-size:19px'>" + PREREG_SHA +
    "</b><br><span style='font-size:13px'>" + SUITE.run_dir + "</span></div>"))
t = PREREG['trials']
print('H1:', PREREG['hypotheses']['H1'])
print(f"{PREREG['status']} · mode {PREREG['mode_label']} · cells {t['cells']} · "
      f"k = {t['k_decoys']} decoys · model {PREREG['model_id']} · pass bar p < {PREREG['pass_bar']['primary_alpha']} "
      f"({PREREG['pass_bar']['n_perm']} permutations)")
print('receiver prompt:', PREREG['receiver']['prompt'])
print('log:', SUITE.log_path)
'''

CELL_MODE_A = r'''#@title 4 · Mode A — human -> model (you are the sender; runs when MODE == 'A')
if MODE != 'A':
    print("skipped: MODE = 'B'")
else:
    HARNESS = RT.ModeA(SUITE)
    HARNESS.show()
    stage(f'{SUITE.n_left()} trials to go. Click Next Trial when settled. The analysis runs itself after the last one.',
          '#ffb300')
'''

CELL_MODE_B = r'''#@title 5 · Mode B — model -> model, concurrent isolated processes (runs when MODE == 'B')
if MODE != 'B':
    print("skipped: MODE = 'A'")
elif SUITE.done():
    print('block already complete: see cell 6')
else:
    RT.run_mode_b(SUITE, Bar('mode B trials', SUITE.n_left()))
    stage(f'block complete: {len(SUITE.trials())} trials logged to Drive')
'''

CELL_ANALYSIS = r'''#@title 6 · End-of-block analysis (replay audit, permutation test, binomial, sham + attractor)
_rep = os.path.join(SUITE.run_dir, 'report.json')
if os.path.exists(_rep):
    REPORT = json.load(open(_rep))
    display(HTML(RT.report_html(REPORT, SUITE.trials())))
elif not SUITE.done():
    print(f'Block in progress ({SUITE.n_left()} trials to go). Mode A runs this analysis itself after the last trial;'
          ' re-run this cell afterwards to see the report again.')
else:
    REPORT = SUITE.finish(Bar('replay audit', len(SUITE.trials())))
    display(HTML(RT.report_html(REPORT, SUITE.trials())))
    stage(f"report: {SUITE.run_dir}/report.html · verdict {REPORT['verdict']['code']}")
'''


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"colab": {"provenance": [], "gpuType": "T4"},
                       "language_info": {"name": "python"}, "accelerator": "GPU",
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": []}

    def add(kind, src, form=False):
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
            if form:
                cell["metadata"]["cellView"] = "form"
        nb["cells"].append(cell)

    add("markdown", MD0)
    add("code", CELL_PAYLOAD, form=True)
    add("code", CELL_SETUP)
    add("code", CELL_POOL)
    add("code", CELL_PREREG)
    add("code", CELL_MODE_A)
    add("code", CELL_MODE_B)
    add("code", CELL_ANALYSIS)
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1)
    size = os.path.getsize(OUT)
    print(f"wrote {OUT} ({len(nb['cells'])} cells, {size / 1024:.0f} KB)")
    for rel, h in MANIFEST.items():
        print(f"  {h[:16]}  {rel}")


if __name__ == "__main__":
    main()
