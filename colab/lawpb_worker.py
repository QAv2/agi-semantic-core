#!/usr/bin/env python3
"""Law P suite, BASE variant — isolated model worker.

Imports the registered Engine, sampler, replay and stdout discipline unchanged
from lawp_worker, and the PMI / layer-state Scorer unchanged from lawpo_worker.
The only behavioral difference is raw text tokenization (no chat template) for
pretrained base models (Qwen/Qwen2.5-1.5B) and the base variant's prompt and
generation profiles:

  receiver  GO / GO HW (block), replay, health   — raw continuation from 'It was'
  sender    send (profiles: sender | calibration) — raw completion prompts
  scorer    word_states, pmi                     — identical to lawpo_worker.Scorer
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawp_worker as W      # noqa: E402  (sets up the reply channel first)
import lawpo_worker as WO    # noqa: E402
import numpy as np           # noqa: E402
import torch                 # noqa: E402

import lawp_entropy as E     # noqa: E402
import lawp_logic as L       # noqa: E402
import lawpb_logic as LB     # noqa: E402


def raw_ids(eng, text):
    """Tokenize a raw prompt with no chat template and no added special tokens."""
    ids = eng.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    assert ids.shape[1] >= 1, f"raw prompt tokenized to 0 tokens: {text!r}"
    return text, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["receiver", "sender", "scorer"], required=True)
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--model", default=LB.MODEL_ID)
    ap.add_argument("--layer", type=int, default=LB.LAYER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()

    eng = W.Engine(a.model, a.layer, a.device, a.dtype)
    os_src = E.OsSource()
    hw_src, hw_err = None, None
    if a.role == "receiver":
        try:
            hw_src = E.RdseedSource()
        except Exception as e:          # reported, never substituted
            hw_err = f"{type(e).__name__}: {e}"
    ready = {"ready": True, "variant": LB.VARIANT, "role": a.role, "mode": a.mode,
             "pid": os.getpid(), "model": a.model, "layer": a.layer, "device": a.device,
             "dtype": a.dtype, "chat_template": False, "torch": torch.__version__,
             "transformers": __import__("transformers").__version__,
             "deterministic": torch.are_deterministic_algorithms_enabled(),
             "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
             "n_layers": int(eng.model.config.num_hidden_layers),
             "physical_source": hw_src.name if hw_src else None, "physical_error": hw_err,
             "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                          if l.startswith("model name")), None)}
    rx_ids = None
    if a.role == "receiver":
        rx_text, rx_ids = raw_ids(eng, LB.RECEIVER_PROMPT)
        ready.update({"prompt_text_sha256": L.sha256_hex(rx_text),
                      "prompt_ids_sha256": L.ids_sha256(rx_ids[0].tolist()),
                      "n_prompt_tokens": int(rx_ids.shape[1])})
    sc = WO.Scorer(eng) if a.role == "scorer" else None
    W.emit(ready)
    rx_gen = LB.GEN["receiver_" + a.mode]

    for raw in sys.stdin:
        line = raw.rstrip("\n")
        try:
            if line in ("GO", "GO HW"):
                if a.role != "receiver":
                    raise ValueError("GO is a receiver command")
                if line == "GO HW" and hw_src is None:
                    raise RuntimeError(f"physical source unavailable: {hw_err}")
                W.emit(eng.generate(rx_ids, rx_gen, hw_src if line == "GO HW" else os_src,
                                    hidden=True))
                continue
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "quit":
                W.emit({"bye": True, "pid": os.getpid()})
                break
            if cmd == "replay" and a.role == "receiver":
                W.emit(eng.generate(rx_ids, rx_gen, W._Replay(msg["uniforms"]), hidden=False))
            elif cmd == "health" and a.role == "receiver":
                n = int(msg.get("n", 4096))
                rep = {"os": E.health(os_src, n)}
                rep["physical"] = (E.health(hw_src, n) if hw_src else
                                   {"source": None, "pass": False, "error": hw_err})
                W.emit({"health": rep})
            elif cmd == "send" and a.role == "sender":
                gen_name = msg.get("gen", "sender")
                if gen_name not in ("sender", "calibration"):
                    raise ValueError(f"unknown generation profile {gen_name!r}")
                _, ids = raw_ids(eng, msg["prompt"])
                W.emit(eng.generate(ids, LB.GEN[gen_name], os_src, hidden=False))
            elif cmd == "word_states" and a.role == "scorer":
                words = json.load(open(msg["words_path"]))
                X = sc.word_states(words, msg.get("prefix", LB.WORD_PREFIX))
                np.save(msg["out_path"], X)
                W.emit({"word_states": msg["out_path"], "shape": list(X.shape)})
            elif cmd == "pmi" and a.role == "scorer":
                job = json.load(open(msg["job_path"]))
                S, prior = sc.pmi(job["texts"], job["words"], job.get("frame", LB.PMI_FRAME))
                np.savez(msg["out_path"], S=S, prior=prior)
                W.emit({"pmi": msg["out_path"], "shape": list(S.shape)})
            else:
                raise ValueError(f"unknown or role-forbidden command {cmd!r} for {a.role}")
        except Exception as e:   # report, stay alive; the parent decides
            W.emit({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})


if __name__ == "__main__":
    main()
