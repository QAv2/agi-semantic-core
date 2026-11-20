#!/usr/bin/env python3
"""Build colab/LAW_P_OPEN_UI.ipynb — the Law P suite's OPEN, dictionary-free block.

UI-native and mount-native (Drive via drive.mount, no rclone, no CLI). Every
module (the registered lawp_*.py, unchanged, and the open lawpo_*.py) and the
frozen eligible word list ship byte-for-byte in one collapsed payload cell,
verified by sha256 on unpack; the same hashes go into every run's
preregistration.json. No scorer weights to fetch: the receiver model scores.

Cells: 0 notes · payload · 1 setup · 2 pool (built once in the model's own
space, then frozen on Drive) + scorer + receiver + entropy + positive control ·
3 pre-registration · 4 Mode A · 5 Mode B · 6 end-of-block analysis ·
7 exploratory re-score of the dictionary block (only after a registered open
block has finished).

Run:  python3 colab/build_lawpo_notebook.py   (then stage the .ipynb to ~/Desktop)
"""
import base64
import hashlib
import io
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["lawp_logic.py", "lawp_entropy.py", "lawp_worker.py", "lawp_runtime.py",
         "lawpo_logic.py", "lawpo_worker.py", "lawpo_runtime.py",
         "lawp_data/open_eligible.json"]
OUT = os.path.join(HERE, "LAW_P_OPEN_UI.ipynb")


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

MD0 = r"""# Law P — OPEN block: dictionary-free, the model's own weights

**The hypothesis (H1, Joe's), zero-bit hinterland permeability:** there is a shared field of consciousness,
so content held in mind can reach a receiver with **zero classical bits** sent. **H0:** the receiver's
outputs carry no information about the target (Law P rev. 1 §5.4 and standard physics both predict H0).
A null means *not detected in this configuration, at the stated sensitivity*; it does not rule out a shared field.

**Why this block (Joe, 2026-11-20).** The registered dictionary block `B_20261120_1149` came back NOT_DETECTED.
The dictionary was a factor with no baseline: it chose the 32 targets and its trained MiniLM read the receiver's
text, and the prompt boxed the receiver into "5 sensory impressions". This block takes all three away:
- **Receiver** (Qwen2.5-1.5B-Instruct, its own OS process): *"Write whatever comes to mind."* Each token is
  chosen by **one random number drawn live at that token**, from the physical (RDSEED) or OS (urandom) arm,
  randomized per trial.
- **Targets:** everyday concrete nouns (Brysbaert norms, a third-party list), grouped into 32 regions of the
  **receiver model's own** layer-14 space; the most typical word of each region is a target. Built once on
  the first run and frozen on Drive (`lawp/open_pool.json`).
- **Scoring by the model's own weights:** a fresh scorer process (same model, after the block, nothing else
  running) asks how much more likely each pool word becomes after the text:
  PMI = log P(word | text + "In one word, the text above is about:") − log P(word | that frame alone).
  Primary: the physical arm, 10,000-permutation test, p < .01.

**Run:** Runtime → T4 GPU → set `MODE` and `DRY_RUN` in cell 1 → **Run all**. Allow the Drive popup; Cancel the
"secret access … HF_TOKEN" dialog. `DRY_RUN = True` first (6 trials); then `DRY_RUN = False` and **Run all again
on the same runtime**. Mode A: scroll to cell 4, click **Next Trial** (HOLD 15 s shows the word: picture it ·
TRANSMIT ~8 s · REST 10 s; breaks between trials are fine). Mode B runs itself in cell 5. A crashed block resumes
with its run folder name in `RESUME_RUN`. Results: `MyDrive/semcore/lawp/runs/open…/`.
"""

CELL_PAYLOAD = f'''#@title payload — suite modules + frozen word list (collapsed; do not edit)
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

CELL_SETUP = r'''#@title 1 · Setup — config, status bar, GPU, Drive, model
MODE = 'B'          # 'A' = human -> model (you hold the word) · 'B' = model -> model
DRY_RUN = True      # True: 6-trial smoke (4 active + 2 sham). False: the registered block (80 + 20 per arm).
RESUME_RUN = ''     # resume a crashed block: its run folder name, e.g. 'openA_20261120_1812'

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
setup = Bar('setup', 3)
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
import importlib, lawp_logic as L, lawp_runtime as RT, lawpo_logic as LO, lawpo_runtime as RO
for _m in (L, RT, LO, RO):
    importlib.reload(_m)
setup.step('drive')

from huggingface_hub import snapshot_download
snapshot_download(L.MODEL_ID)          # once, so the worker processes never race the download
stage(f'model cached: {L.MODEL_ID} (receiver, sender and scorer)')
setup.step('model')
stage(f"OPEN variant · MODE {MODE} ({L.MODE_LABEL[MODE]}) · {'DRY RUN' if DRY_RUN else 'REGISTERED BLOCK'}"
      + (f' · resuming {RESUME_RUN}' if RESUME_RUN else ''), '#ffb300')
'''

CELL_POOL = r'''#@title 2 · Target pool (model's own space), scorer, receiver, entropy, positive control
if 'SUITE' in globals():               # a re-run on a warm runtime: free the old workers first
    try: SUITE.close_workers()
    except Exception: pass
SUITE = RO.Suite(mode=MODE, dry_run=DRY_RUN, data_dir='/content/lawp/lawp_data', drive_root=LAWP,
                 local_root='/content/lawp_runs', run_id=RESUME_RUN or None)
b = Bar('instruments', 6)
pool = SUITE.load_pool('/content/lawp_cache')
stage(f"target pool ({pool['frozen']}): 32 regions of {pool['eligible']['n']} everyday concrete nouns in the "
      f"model's own layer-{L.LAYER} space · min angle {pool['stats_own_space']['min_deg']}° · sha256 "
      f"{pool['pool_sha256'][:16]}…")
print('  ' + ', '.join(SUITE.pool_names))
b.step('pool')
if not RESUME_RUN:
    SUITE.build_scorer()
    pr = SUITE.scorer_info['pool_prior_logp']
    stage(f"scorer process ready (PMI, the model's own weights) · prior log P per word "
          f"{min(pr.values()):.1f} .. {max(pr.values()):.1f}")
b.step('scorer')
rd = SUITE.start_receiver()
stage(f"receiver process pid {rd['pid']} · prompt '{LO.RECEIVER_PROMPT}' · {rd['n_prompt_tokens']} tokens · "
      f"ids sha256 {rd['prompt_ids_sha256'][:16]}… · deterministic {rd['deterministic']}")
b.step('receiver')
eh = SUITE.check_entropy()             # refuses to fly without a working RDSEED; runs on resume too
stage(f"entropy arms healthy inside the receiver · CPU {eh['cpu']} · RDSEED byte chi2 "
      f"{eh['physical']['byte_chi2_df255']} (df 255) · urandom {eh['os']['byte_chi2_df255']}")
b.step('entropy')
if not RESUME_RUN:
    SUITE.start_sender()
    cal = SUITE.calibrate(Bar('positive control', L.CAL_N))
    stage(f"positive control (target word sent, about 5 bits): {cal['hits']}/{cal['n']} top-1 -> "
          f"{'PASS' if cal['pass'] else 'FAIL: the instrument may be too weak to read a null'}",
          '#3ddc84' if cal['pass'] else '#ff5252')
    SUITE.close_scorer()               # no scorer process alive during the block
    if MODE == 'A':
        SUITE.sender.close(); SUITE.sender = None
    b.step('calibration')
else:
    if MODE == 'B':
        SUITE.start_sender()
    b.step('resume: the registered pool and calibration reload in cell 3')
b.step('ready')
'''

CELL_PREREG = r'''#@title 3 · Pre-registration — written to Drive and hashed before trial 1
PREREG, PREREG_SHA = SUITE.preregister()
display(HTML(
    "<div style='font-family:monospace;font-size:16px;padding:10px 14px;border:2px solid #ffb300;"
    "border-radius:8px'>preregistration.json sha256 (OPEN)<br><b style='font-size:19px'>" + PREREG_SHA +
    "</b><br><span style='font-size:13px'>" + SUITE.run_dir + "</span></div>"))
t = PREREG['trials']
print('H1:', PREREG['hypotheses']['H1'])
print('this block:', PREREG['hypotheses']['this_block'])
print(f"{PREREG['status']} · mode {PREREG['mode_label']} · cells {t['cells']} · "
      f"k = {t['k_decoys']} decoys · model {PREREG['model_id']} · pass bar p < {PREREG['pass_bar']['primary_alpha']} "
      f"({PREREG['pass_bar']['n_perm']} permutations) · two-configuration bar p < {PREREG['pass_bar']['family_alpha']}")
print('receiver prompt:', PREREG['receiver']['prompt'])
print('log:', SUITE.log_path)
'''

CELL_MODE_A = r'''#@title 4 · Mode A — human -> model (you are the sender; runs when MODE == 'A')
if MODE != 'A':
    print("skipped: MODE = 'B'")
else:
    HARNESS = RO.ModeA(SUITE)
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
    RO.run_mode_b(SUITE, Bar('mode B trials', SUITE.n_left()))
    stage(f'block complete: {len(SUITE.trials())} trials logged to Drive')
'''

CELL_ANALYSIS = r'''#@title 6 · End-of-block analysis (replay audit, PMI scoring in a fresh process, permutation tests)
_rep = os.path.join(SUITE.run_dir, 'report.json')
if os.path.exists(_rep):
    REPORT = json.load(open(_rep))
    display(HTML(RO.report_html(REPORT, SUITE.trials())))
elif not SUITE.done():
    print(f'Block in progress ({SUITE.n_left()} trials to go). Mode A runs this analysis itself after the last trial;'
          ' re-run this cell afterwards to see the report again.')
else:
    REPORT = SUITE.finish(Bar('replay audit', len(SUITE.trials())))
    display(HTML(RO.report_html(REPORT, SUITE.trials())))
    stage(f"report: {SUITE.run_dir}/report.html · verdict {REPORT['verdict']['code']}")
'''

CELL_RESCORE = r'''#@title 7 · EXPLORATORY: the dictionary block read by this block's scorer (after a registered open block only)
RESCORE_DICT = True
_dict_run = os.path.join(LAWP, 'runs', LO.COMPANION['run_id'])
if not RESCORE_DICT:
    print('skipped')
elif DRY_RUN or not os.path.exists(os.path.join(SUITE.run_dir, 'report.json')):
    print('waits for a finished REGISTERED open block, so this post-hoc reading is never seen before it flies')
elif not os.path.isdir(_dict_run):
    print(f'no {_dict_run} on Drive')
else:
    EX = RO.rescore_dict_block(SUITE, _dict_run)
    stage('EXPLORATORY (post hoc, not a registered test): ' + EX['label'], '#ffb300')
    for _a in ('physical', 'os'):
        _x = EX[_a]
        print(f"{_a:9s} PMI perm p = {_x['pmi_perm']['p']:.4g} (mean {_x['pmi_perm']['obs_mean']} vs "
              f"{_x['pmi_perm']['null_mean']}) · top-1 {_x['top1']['hits']}/{_x['top1']['n']}")
    print('sham     PMI perm p =', EX.get('sham', {}).get('p'), '· attractor', EX['attractor_all']['top'][:5])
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
    for c in (CELL_SETUP, CELL_POOL, CELL_PREREG, CELL_MODE_A, CELL_MODE_B, CELL_ANALYSIS, CELL_RESCORE):
        add("code", c)
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1)
    size = os.path.getsize(OUT)
    print(f"wrote {OUT} ({len(nb['cells'])} cells, {size / 1024:.0f} KB)")
    for rel, h in MANIFEST.items():
        print(f"  {h[:16]}  {rel}")


if __name__ == "__main__":
    main()
