#!/usr/bin/env python3
"""Law P suite, OPEN variant — freeze the eligible word list.

Reads the Brysbaert et al. (2014) concreteness TSV (git-ignored; URL and sha256
in lawp_logic), keeps the single-word everyday concrete nouns, and writes
lawp_data/open_eligible.json. Its sha256 is pinned as
lawpo_logic.ELIGIBLE_SHA256. The 32 targets are chosen on Colab from these
words, in the receiver model's own layer-14 space (lawpo_runtime).

Run:  ~/venvs/semcore/bin/python3 colab/lawpo_build_data.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L    # noqa: E402
import lawpo_logic as LO  # noqa: E402

TSV = os.path.join(HERE, "lawp_data", "brysbaert2014_concreteness.tsv")
OUT = os.path.join(HERE, "lawp_data", "open_eligible.json")


def main():
    assert L.sha256_file(TSV) == L.BRYSBAERT_SHA256, "Brysbaert TSV differs from the pinned file"
    words = LO.eligible_words(LO.read_brysbaert(TSV))
    rec = {"variant": LO.VARIANT, "source": L.BRYSBAERT_URL, "tsv_sha256": L.BRYSBAERT_SHA256,
           "rule": {"bigram": 0, "alphabetic_lowercase": True, "min_letters": 3,
                    "dom_pos": "Noun", "conc_min": LO.CONC_MIN, "known_min": LO.KNOWN_MIN,
                    "subtlex_min": LO.FREQ_MIN},
           "n": len(words), "sha256": LO.eligible_sha256(words), "words": words}
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=0)
    print(f"{len(words)} eligible words -> {OUT}")
    print(f"sha256 {rec['sha256']}")
    if LO.ELIGIBLE_SHA256 != rec["sha256"]:
        print("pin this in lawpo_logic.ELIGIBLE_SHA256")


if __name__ == "__main__":
    main()
