#!/usr/bin/env python3
"""Law P suite — BASE variant: pretrained base model, neutral start, no chat template.
Pure logic, no torch.

Third registered configuration of the Law P zero-bit coupling suite, following:
  1. B_20261120_1149      (dictionary + sensory format, Qwen2.5-1.5B-Instruct): NOT_DETECTED
  2. openB_20261120_1337  (open prompt, Qwen2.5-1.5B-Instruct):                 NOT_DETECTED

In the open block, 119 of 200 replies (60%) were the instruction-tuned model's
assistant reflex ("As an AI language model...", "Sure, I'm ready to write...").
This variant removes instruction tuning and the chat template:

  model     Qwen/Qwen2.5-1.5B (pretrained base model, not -Instruct)
  receiver  raw completion from a minimal neutral English start ("It was"),
            no chat template, min_new_tokens=16, max_new_tokens=96
  targets   the same frozen 1,454 Brysbaert concrete nouns, grouped into 32
            regions in Qwen2.5-1.5B's OWN layer-14 space (frozen on Drive as
            base_pool.json)
  scoring   PMI from Qwen2.5-1.5B's own weights in a fresh scorer process after
            the block (same PMI rule as the open variant)

Everything else is unchanged: two entropy arms per trial (RDSEED, os.urandom),
one live uniform per token, 160 active + 40 sham, replay audit, V1-V6, Mode B
and Mode A. Both lawp_*.py and lawpo_*.py stay byte-identical; this module
imports and extends them.
"""
import lawp_logic as L
import lawpo_logic as LO

VARIANT = "base"
VERSION = "2.2.0-base"

MODEL_ID = "Qwen/Qwen2.5-1.5B"
LAYER = L.LAYER                 # 14 (same 28-layer architecture as Qwen2.5-1.5B-Instruct)

# Raw text prompts (no chat template, no trailing whitespace to preserve BPE alignment).
RECEIVER_PROMPT = "It was"
GEN = {
    "receiver_A":  {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 16},
    "receiver_B":  {"temperature": 0.9,  "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 16},
    "sender":      {"temperature": 0.9,  "top_p": 0.95, "max_new_tokens": 150, "min_new_tokens": 100},
    "calibration": {"temperature": 0.85, "top_p": 0.95, "max_new_tokens": 96, "min_new_tokens": 16},
}
SENDER_TEMPLATE = "Subject: {name}\n\nA detailed description of {name}:\nIt was"
SENDER_SHAM_PROMPT = ("Counting upward in words:\n"
                      "one, two, three, four, five, six, seven, eight, nine, ten,")
# Positive control (m > 0): the target word prepended to the exact receiver start (~5 bits).
CALIBRATION_TEMPLATE = "Subject: {name}\n\nIt was"

PMI_FRAME = LO.PMI_FRAME
WORD_PREFIX = LO.WORD_PREFIX
UNITS = LO.UNITS
POOL_M = LO.POOL_M
ELIGIBLE_SHA256 = LO.ELIGIBLE_SHA256

ALPHA = L.ALPHA
N_CONFIGURATIONS = 3
FAMILY_ALPHA = round(ALPHA / N_CONFIGURATIONS, 6)   # 0.003333 (three-configuration Bonferroni note)
COMPANIONS = [
    {"run_id": "B_20261120_1149", "variant": "dictionary", "verdict": "NOT_DETECTED",
     "prereg_sha256": "7230f4e43190300d052599312c4e76311a7a3c8f2d2ccb868ee32a0ea458fc4e",
     "commit": "442d673"},
    {"run_id": "openB_20261120_1337", "variant": "open", "verdict": "NOT_DETECTED",
     "prereg_sha256": "a0bbddde288767fe2c34aaa8249774baf45d3490379452207939ee37a99ba004",
     "commit": "e784314"},
]


def build_base_pool(words, states, M=POOL_M):
    """Build the 32-target pool in the base model's own layer-14 space."""
    pool = LO.build_open_pool(words, states, M=M)
    pool["variant"] = VARIANT
    return pool


def hypotheses():
    h = dict(L.hypotheses())
    h["this_block"] = (
        "The base-model, dictionary-free configuration, following two locked NOT_DETECTED "
        "Mode B blocks on Qwen2.5-1.5B-Instruct (B_20261120_1149 dictionary; "
        "openB_20261120_1337 open prompt, where 60% of replies were the instruct model's "
        "assistant reflex). It swaps to the pretrained base model (Qwen2.5-1.5B, no chat "
        "template) continuing from a minimal neutral English start ('It was'), with targets "
        "clustered and scored in the base model's own weights.")
    return h


def analysis_plan():
    ap = LO.analysis_plan()
    ap["secondary"] = dict(ap["secondary"])
    ap["secondary"]["family"] = (
        f"This is the third registered configuration of the test, after "
        f"{COMPANIONS[0]['run_id']} (dictionary, {COMPANIONS[0]['verdict']}) and "
        f"{COMPANIONS[1]['run_id']} (open instruct, {COMPANIONS[1]['verdict']}). The block's "
        f"own bar stays p < {ALPHA}; the report also states whether the primary clears the "
        f"three-configuration Bonferroni bar p < {FAMILY_ALPHA}.")
    ap["controls"] = dict(ap["controls"])
    ap["controls"]["calibration"] = (
        f"Positive control before the block, in a separate sender worker: {L.CAL_N} raw "
        f"completions on '{CALIBRATION_TEMPLATE}' (about 5 bits), scored by the same PMI rule. "
        f"The instrument passes at >= {L.CAL_MIN_HITS}/{L.CAL_N} top-1.")
    return ap


def build_prereg(*, mode, dry_run, counts, pool, scorer_info, calibration, entropy_health,
                 receiver_ready, code_sha256, env, created_utc, model_id=MODEL_ID):
    pre = LO.build_prereg(
        mode=mode, dry_run=dry_run, counts=counts, pool=pool, scorer_info=scorer_info,
        calibration=calibration, entropy_health=entropy_health, receiver_ready=receiver_ready,
        code_sha256=code_sha256, env=env, created_utc=created_utc, model_id=model_id)
    pre.pop("companion_block", None)
    pre.update({
        "version": VERSION, "variant": VARIANT,
        "companion_blocks": COMPANIONS,
        "hypotheses": hypotheses(),
        "analysis_plan": analysis_plan(),
        "pass_bar": dict(pre["pass_bar"], family_alpha=FAMILY_ALPHA,
                         n_configurations=N_CONFIGURATIONS),
    })
    pre["receiver"].update({
        "prompt": RECEIVER_PROMPT,
        "prompt_sha256": L.sha256_hex(RECEIVER_PROMPT),
        "chat_template": False,
        "generation": GEN["receiver_" + mode],
    })
    if mode == "B":
        pre["sender"].update({
            "template": SENDER_TEMPLATE,
            "sham_prompt": SENDER_SHAM_PROMPT,
            "chat_template": False,
            "generation": GEN["sender"],
        })
    return pre


def analyze(records, pool_names, S_by_id, pool_states, *, sender_S_by_id=None,
            calibration=None, channel=None, replay=None, entropy=None, mode="A"):
    """Everything the base block reports. Uses the open variant's exact PMI and
    validity analysis, updating the variant tag and three-configuration family bar."""
    out = LO.analyze(records, pool_names, S_by_id, pool_states,
                     sender_S_by_id=sender_S_by_id, calibration=calibration,
                     channel=channel, replay=replay, entropy=entropy, mode=mode)
    out["variant"] = VARIANT
    p = out["primary"].get("p")
    out["family"] = {
        "alpha": FAMILY_ALPHA,
        "n_configurations": N_CONFIGURATIONS,
        "companions": COMPANIONS,
        "primary_clears_family_bar": (p is not None and p < FAMILY_ALPHA),
    }
    out["verdict"] = L.verdict(out)
    if out["verdict"]["code"] == "SIGNAL_DETECTED" and not out["family"]["primary_clears_family_bar"]:
        out["verdict"]["text"] += (
            f" Across the {N_CONFIGURATIONS} registered configurations the primary does "
            f"not clear the Bonferroni bar p < {FAMILY_ALPHA}.")
    return out
