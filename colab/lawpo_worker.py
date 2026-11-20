#!/usr/bin/env python3
"""Law P suite, OPEN variant — isolated model worker.

The registered worker's Engine, sampler, replay and stdout discipline are
imported unchanged from lawp_worker (importing it points fd 1 at stderr and
keeps a private dup for replies). This file only swaps the receiver's prompt
and generation profile for the open variant's and adds a scorer role:

  receiver  GO / GO HW (block), replay, health          — the open prompt
  sender    send (profiles: sender | calibration)
  scorer    word_states: the layer-L state of each word (mean over its own tokens
                         after the prefix 'Concept:')
            pmi:         log P(' word' | text + frame) - log P(' word' | frame) for
                         every text x word, from this model's own weights
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawp_worker as W      # noqa: E402  (sets up the reply channel first)
import numpy as np           # noqa: E402
import torch                 # noqa: E402

import lawp_entropy as E     # noqa: E402
import lawp_logic as L       # noqa: E402
import lawpo_logic as LO     # noqa: E402


def _pad_batch(seqs, pad_id, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


class Scorer:
    def __init__(self, eng):
        self.eng, self.tok = eng, eng.tok
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def word_states(self, words, prefix, batch=64):
        pre = self.ids(prefix)
        seqs, spans = [], []
        for w in words:
            wi = self.ids(" " + w)
            seqs.append(pre + wi)
            spans.append((len(pre), len(pre) + len(wi)))
        out = []
        for i in range(0, len(seqs), batch):
            ids, att = _pad_batch(seqs[i:i + batch], self.pad, self.eng.device)
            hs = self.eng.model(input_ids=ids, attention_mask=att,
                                output_hidden_states=True).hidden_states[self.eng.layer].float()
            for j, (a, b) in enumerate(spans[i:i + batch]):
                out.append(hs[j, a:b].mean(0).cpu().numpy())
        return np.stack(out).astype(np.float64)

    @torch.no_grad()
    def _logp_words(self, ctx, word_ids, batch=64):
        """Sum of log P(word tokens | ctx) for every word; ctx is a list of ids."""
        res = np.empty(len(word_ids))
        base = self.eng.model.base_model
        head = self.eng.model.get_output_embeddings()
        c0 = len(ctx) - 1                   # logits at c0 + k predict word token k
        for i in range(0, len(word_ids), batch):
            chunk = word_ids[i:i + batch]
            wmax = max(len(w) for w in chunk)
            ids, att = _pad_batch([ctx + w for w in chunk], self.pad, self.eng.device)
            h = base(input_ids=ids, attention_mask=att).last_hidden_state[:, c0:c0 + wmax]
            lp = torch.log_softmax(head(h).float(), dim=-1)        # [B, wmax, V] only
            for j, w in enumerate(chunk):
                k = torch.arange(len(w), device=lp.device)
                tgt = torch.tensor(w, device=lp.device)
                res[i + j] = float(lp[j, k, tgt].sum())
        return res

    def pmi(self, texts, words, frame):
        frame_ids = self.ids(frame)
        word_ids = [self.ids(" " + w) for w in words]
        prior = self._logp_words(frame_ids, word_ids)
        S = np.stack([self._logp_words(self.ids(t) + frame_ids, word_ids) - prior
                      for t in texts]) if texts else np.zeros((0, len(words)))
        return S, prior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["receiver", "sender", "scorer"], required=True)
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--model", default=L.MODEL_ID)
    ap.add_argument("--layer", type=int, default=L.LAYER)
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
    ready = {"ready": True, "variant": LO.VARIANT, "role": a.role, "mode": a.mode,
             "pid": os.getpid(), "model": a.model, "layer": a.layer, "device": a.device,
             "dtype": a.dtype, "torch": torch.__version__,
             "transformers": __import__("transformers").__version__,
             "deterministic": torch.are_deterministic_algorithms_enabled(),
             "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
             "n_layers": int(eng.model.config.num_hidden_layers),
             "physical_source": hw_src.name if hw_src else None, "physical_error": hw_err,
             "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                          if l.startswith("model name")), None)}
    rx_ids = None
    if a.role == "receiver":
        rx_text, rx_ids = eng.chat_ids(LO.RECEIVER_PROMPT)
        ready.update({"prompt_text_sha256": L.sha256_hex(rx_text),
                      "prompt_ids_sha256": L.ids_sha256(rx_ids[0].tolist()),
                      "n_prompt_tokens": int(rx_ids.shape[1])})
    sc = Scorer(eng) if a.role == "scorer" else None
    W.emit(ready)
    rx_gen = LO.GEN["receiver_" + a.mode]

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
                _, ids = eng.chat_ids(msg["prompt"])
                W.emit(eng.generate(ids, LO.GEN[gen_name], os_src, hidden=False))
            elif cmd == "word_states" and a.role == "scorer":
                words = json.load(open(msg["words_path"]))
                X = sc.word_states(words, msg.get("prefix", LO.WORD_PREFIX))
                np.save(msg["out_path"], X)
                W.emit({"word_states": msg["out_path"], "shape": list(X.shape)})
            elif cmd == "pmi" and a.role == "scorer":
                job = json.load(open(msg["job_path"]))
                S, prior = sc.pmi(job["texts"], job["words"], job.get("frame", LO.PMI_FRAME))
                np.savez(msg["out_path"], S=S, prior=prior)
                W.emit({"pmi": msg["out_path"], "shape": list(S.shape)})
            else:
                raise ValueError(f"unknown or role-forbidden command {cmd!r} for {a.role}")
        except Exception as e:   # report, stay alive; the parent decides
            W.emit({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})


if __name__ == "__main__":
    main()
