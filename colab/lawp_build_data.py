#!/usr/bin/env python3
"""Build the Law P suite's frozen data (run locally, before any flight).

  lawp_data/dictionary_3108.json  every concept: name, desc, level, pos, 14D vec,
                                  Brysbaert (2014) concreteness where the name matches
  lawp_data/target_pool.json      the M = 32 max-min pool (lawp_logic.build_target_pool)

The notebook re-runs the pool selection on the shipped dictionary and refuses
to fly if the hash differs. The Brysbaert TSV stays local (git-ignored); its
URL and sha256 are recorded in lawp_logic.

Run:  python3 colab/lawp_build_data.py
"""
import csv
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lawp_logic as L

DB = os.path.join(HERE, "..", "db", "semantic.db")
TSV = os.path.join(HERE, "lawp_data", "brysbaert2014_concreteness.tsv")
OUT_DICT = os.path.join(HERE, "lawp_data", "dictionary_3108.json")
OUT_POOL = os.path.join(HERE, "lawp_data", "target_pool.json")
COLS14 = ["x", "y", "z", "e", "f", "g", "h", "fx", "fy", "fz", "fe", "ff", "fg", "fh"]


def main():
    assert L.sha256_file(TSV) == L.BRYSBAERT_SHA256, "Brysbaert TSV hash mismatch"
    conc = {}
    with open(TSV, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            conc[r["Word"].strip().lower()] = {"mean": float(r["Conc.M"]),
                                               "known": float(r["Percent_known"])}
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    rows = con.execute(f"select name, description, level, pos, {', '.join(COLS14)} "
                       "from concepts order by id").fetchall()
    concepts = []
    for r in rows:
        name = r[0]
        concepts.append({"name": name, "desc": r[1], "level": r[2], "pos": r[3],
                         "vec14": [round(float(x), 6) for x in r[4:]],
                         "conc": conc.get(name.lower()) if "_" not in name else None})
    d = {"suite": L.SUITE, "source": "agi-semantic-core db/semantic.db (concepts table, id order)",
         "space": "14D content: x y z e f g h fx fy fz fe ff fg fh (both w slots excluded)",
         "concreteness": {"source": "Brysbaert, Warriner & Kuperman (2014), Behavior Research "
                                    "Methods 46:904-911", "url": L.BRYSBAERT_URL,
                          "sha256": L.BRYSBAERT_SHA256},
         "n": len(concepts), "concepts": concepts}
    with open(OUT_DICT, "w") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
    pool = L.build_target_pool(concepts)
    with open(OUT_POOL, "w") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    print(f"dictionary: {len(concepts)} concepts, {sum(c['conc'] is not None for c in concepts)} "
          f"with concreteness -> {OUT_DICT} ({os.path.getsize(OUT_DICT)} bytes, "
          f"sha256 {L.sha256_file(OUT_DICT)[:16]})")
    print(f"pool: M={pool['M']} of {pool['n_eligible']} eligible | 14D {pool['stats_14d']} | "
          f"7D {pool['stats_7d_essence']} | sha256 {pool['pool_sha256'][:16]}")
    print("  " + ", ".join(c["name"] for c in pool["pool"]))


if __name__ == "__main__":
    main()
