#!/usr/bin/env python3
"""Law P suite — isolated model worker. One OS process per model instance.

The parent talks to it over stdin/stdout, one JSON object per line. During a
block the receiver hears only two constant lines:

  GO       generate on the registered prompt, one uniform per token from os.urandom
  GO HW    the same, one uniform per token from Intel RDSEED (the physical arm)

The uniforms are drawn live, token by token, inside this process. Nothing about
the trial's target ever reaches it.

Other commands (outside the block):
  {"cmd": "replay", "uniforms": [...]}        receiver: regenerate from logged uniforms
  {"cmd": "health", "n": N}                   receiver: entropy health of both sources, here
  {"cmd": "send", "prompt": P, "gen": G}      sender: generate on P (G: sender | calibration)
  {"cmd": "features", "texts_path": IN, "out_path": OUT, "batch": B}
                                              mean-pooled layer-L states of each text
  {"cmd": "quit"}

Replies go to a private dup of the original stdout; fd 1 is pointed at stderr
at start-up so library chatter can't corrupt the protocol.
"""
import argparse
import datetime
import json
import os
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np   # noqa: E402
import torch         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawp_entropy as E   # noqa: E402
import lawp_logic as L     # noqa: E402


def utc_now():
    return (datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="milliseconds").replace("+00:00", "Z"))


def emit(obj):
    _OUT.write(json.dumps(obj) + "\n")
    _OUT.flush()


class _Replay:
    """Feeds logged uniforms back; runs dry if the replay needs more than were logged
    (only possible when the replay diverges)."""
    name = "replay"

    def __init__(self, us):
        self.us, self.i = list(us), 0

    def u53(self):
        if self.i >= len(self.us):
            raise IndexError("replay needs more uniforms than were logged")
        v = self.us[self.i]
        self.i += 1
        return int(v)


class Engine:
    def __init__(self, model_id, layer, device, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.device, self.layer = device, layer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dt = {"float16": torch.float16, "bfloat16": torch.bfloat16,
              "float32": torch.float32}[dtype]
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        kw = {"dtype": dt} if (major, minor) >= (4, 56) else {"torch_dtype": dt}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()
        got = next(self.model.parameters()).dtype
        assert got == dt, f"model loaded as {got}, registered {dt}"
        stops = set()
        for t in (self.tok.eos_token_id, self.tok.pad_token_id):
            if t is not None:
                stops.add(int(t))
        ge = getattr(self.model, "generation_config", None)
        eos = getattr(ge, "eos_token_id", None) if ge is not None else None
        if isinstance(eos, int):
            stops.add(eos)
        elif isinstance(eos, (list, tuple)):
            stops.update(int(t) for t in eos)
        self.stops = stops

    def chat_ids(self, user_text):
        text = self.tok.apply_chat_template([{"role": "user", "content": user_text}],
                                            tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        return text, ids

    @torch.no_grad()
    def layer_states(self, ids):
        out = self.model(ids.to(self.device), output_hidden_states=True)
        return out.hidden_states[self.layer][0].float().cpu().numpy()

    @torch.no_grad()
    def generate(self, ids, gen, source, hidden):
        """Decode token by token; each token is nucleus_pick on ONE uniform from
        `source`, drawn at that token's moment. Deterministic in the uniforms."""
        ids = ids.to(self.device)
        P = int(ids.shape[1])
        T, top_p = gen["temperature"], gen["top_p"]
        u0, t0 = utc_now(), time.perf_counter_ns()
        out = self.model(input_ids=ids, use_cache=True, output_hidden_states=hidden)
        past, logits = out.past_key_values, out.logits[0, -1]
        prompt_state = (out.hidden_states[self.layer][0, P - 1].float().cpu().numpy()
                        if hidden else None)
        toks, us = [], []
        diverged = False
        for step in range(gen["max_new_tokens"]):
            try:
                u = source.u53()
            except IndexError:          # replay ran out of logged uniforms: it diverged
                diverged = True
                break
            us.append(u)
            banned = self.stops if step < gen.get("min_new_tokens", 0) else ()
            t = L.nucleus_pick(logits.float().cpu().numpy(), T, top_p, E.to_unit(u), banned)
            toks.append(t)
            if t in self.stops:
                break
            out = self.model(input_ids=torch.tensor([[t]], device=self.device),
                             past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
        t1, u1 = time.perf_counter_ns(), utc_now()
        n_eff = next((i for i, t in enumerate(toks) if t in self.stops), len(toks))
        rec = {"text": self.tok.decode(toks[:n_eff], skip_special_tokens=True).strip(),
               "gen_ids_sha256": L.ids_sha256(toks), "n_gen_tokens": len(toks),
               "n_content_tokens": n_eff, "uniforms": us, "u_source": source.name,
               "t0_ns": t0, "t1_ns": t1, "utc_start": u0, "utc_end": u1,
               "prompt_ids_sha256": L.ids_sha256(ids[0].tolist()),
               "gen_ms": round((t1 - t0) / 1e6, 1), "pid": os.getpid(),
               "replay_diverged": diverged}
        if hidden:
            rec["prompt_state_sha256"] = L.sha256_hex(
                np.ascontiguousarray(prompt_state, dtype="<f4").tobytes())
            if n_eff > 0:
                full = torch.cat([ids[0], torch.tensor(toks[:n_eff], device=self.device)])
                hs = self.layer_states(full.unsqueeze(0))
                rec["h14_mean"] = [round(float(x), 5) for x in hs[P:P + n_eff].mean(0)]
            else:
                rec["h14_mean"] = None
        return rec

    @torch.no_grad()
    def features(self, texts, batch):
        feats = []
        side = self.tok.padding_side
        self.tok.padding_side = "right"
        try:
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.device)
                hs = self.model(**enc, output_hidden_states=True).hidden_states[self.layer].float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                feats.append(((hs * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
        finally:
            self.tok.padding_side = side
        return np.concatenate(feats, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["receiver", "sender"], required=True)
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--model", default=L.MODEL_ID)
    ap.add_argument("--layer", type=int, default=L.LAYER)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()

    eng = Engine(a.model, a.layer, a.device, a.dtype)
    os_src = E.OsSource()
    hw_src, hw_err = None, None
    if a.role == "receiver":
        try:
            hw_src = E.RdseedSource()
        except Exception as e:          # reported, never substituted
            hw_err = f"{type(e).__name__}: {e}"
    ready = {"ready": True, "role": a.role, "mode": a.mode, "pid": os.getpid(),
             "model": a.model, "layer": a.layer, "device": a.device, "dtype": a.dtype,
             "torch": torch.__version__,
             "transformers": __import__("transformers").__version__,
             "deterministic": torch.are_deterministic_algorithms_enabled(),
             "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
             "n_layers": int(eng.model.config.num_hidden_layers),
             "physical_source": hw_src.name if hw_src else None, "physical_error": hw_err,
             "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                          if l.startswith("model name")), None)}
    rx_ids = None
    if a.role == "receiver":
        rx_text, rx_ids = eng.chat_ids(L.RECEIVER_PROMPT)
        ready.update({"prompt_text_sha256": L.sha256_hex(rx_text),
                      "prompt_ids_sha256": L.ids_sha256(rx_ids[0].tolist()),
                      "n_prompt_tokens": int(rx_ids.shape[1])})
    emit(ready)
    rx_gen = L.GEN["receiver_" + a.mode]

    for raw in sys.stdin:
        line = raw.rstrip("\n")
        try:
            if line in ("GO", "GO HW"):
                if a.role != "receiver":
                    raise ValueError("GO is a receiver command")
                if line == "GO HW" and hw_src is None:
                    raise RuntimeError(f"physical source unavailable: {hw_err}")
                emit(eng.generate(rx_ids, rx_gen, hw_src if line == "GO HW" else os_src,
                                  hidden=True))
                continue
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "quit":
                emit({"bye": True, "pid": os.getpid()})
                break
            if cmd == "replay" and a.role == "receiver":
                emit(eng.generate(rx_ids, rx_gen, _Replay(msg["uniforms"]), hidden=False))
            elif cmd == "health" and a.role == "receiver":
                n = int(msg.get("n", 4096))
                rep = {"os": E.health(os_src, n)}
                rep["physical"] = (E.health(hw_src, n) if hw_src else
                                   {"source": None, "pass": False, "error": hw_err})
                emit({"health": rep})
            elif cmd == "send" and a.role == "sender":
                gen_name = msg.get("gen", "sender")
                if gen_name not in ("sender", "calibration"):
                    raise ValueError(f"unknown generation profile {gen_name!r}")
                _, ids = eng.chat_ids(msg["prompt"])
                emit(eng.generate(ids, L.GEN[gen_name], os_src, hidden=False))
            elif cmd == "features":
                texts = json.load(open(msg["texts_path"]))
                F = eng.features(texts, int(msg.get("batch", 32)))
                np.save(msg["out_path"], F)
                emit({"features": msg["out_path"], "shape": list(F.shape)})
            else:
                raise ValueError(f"unknown or role-forbidden command {cmd!r} for {a.role}")
        except Exception as e:   # report, stay alive; the parent decides
            emit({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})


if __name__ == "__main__":
    main()
