# Opposite-Pair Kind Sort & Norm-Preserving Re-Encoding (Session 140)

**Date:** 2026-11-27  
**Instrument:** `tools/sort_opposites_by_kind.py` · Report JSON: `docs/opposition_kind_sort_report.json`  
**Database:** `db/semantic.db` (`3,108 → 3,130` concepts; `5,306 → 4,738` relations; `987 → 999` aliases)

---

## 1. Plain Summary

Earlier versions of the semantic dictionary placed almost every kind of everyday "opposite" under one `90°` complement rule, leaving spatial and vertical pairs uneven (`UP–DOWN` at `90.0°`, `HIGH–LOW` at `169.1°`, `TALL–SHORT` unlinked at `75.0°`, `TALL–DEEP` unlinked at `60.2°`, and non-opposite `SHORT–SHALLOW` at `159.7°`). In addition, ~`556` rows in the `complement` table were Session-100 auto-linked alphabetical `~90°` filler pairs (for example `STONE↔ABIDING`, `OR↔ABOVE`, `DOWN↔THINK`, `UP↔CHAOS`) rather than real semantic opposites, and `247` stored relation angles had drifted out of sync with live concept vectors.

Following **Lyons (1977)** and **Cruse (1986)** — and matching *Qualia Algebra* Rev. 2 §3.4 (*Kinds of opposition*) and §10.3 (**S1**) — this pass:

1. **Added an explicit `opposition_kind` column** on `relations` (and exposed it in `v_relations`, `core.OppositionKind`, `api.SemanticCore`, `api.ConceptBuilder`, and `tools.validate`).
2. **Pruned `636` filler and mislabeled edges** (Session-100 alphabetical auto-links plus synonym/affinity mislabels such as `DANGER–PERIL`, `VOID–EMPTY`, `ROOT–EARTH`, `CLOSET–CLOSE`, and reverse-order duplicate `STRONG–WEAK`), while rescuing every genuine semantic pair inside those ID ranges (`ALWAYS–NEVER`, `COME–GO`, `COURAGE–ANXIETY`, `HEAVEN–ABYSS`, `UNDER–ABOVE`, `OBSCURE–VISIBLE`, etc.).
3. **Promoted `53` genuine opposite pairs** previously stored as `adjacent` (`HIGH–LOW`, `PEAK–PIT`, `SUMMIT–VALLEY`, `ALTITUDE–DEPTH`, `WEALTH–POVERTY`, `THICK–THIN`, `LARGE–SMALL`, `STRONG–WEAK`, `WORK–REST`, `PRESENCE–ABSENCE`, etc.) and linked `14` previously unlinked pairs (`TALL–SHORT`, `TALL–DEEP`, `LONG–SHORT`, `WIDE–NARROW`, `OVER–UNDER`, `WARM–COOL`, `HEAVY–LIGHT_WEIGHT`, `PARENT–CHILD`, `TEACHER–STUDENT`, `MASTER–SERVANT`, `WIN–LOSE`, `INCREASE–DECREASE`, etc.).
4. **Added `22` missing canonical Lyons/Cruse concepts** (`13` pairs, `12` non-colliding aliases): `ALIVE/DEAD`, `FALSE` (with `TRUE`), `AWAKE/ASLEEP`, `BUY/SELL`, `LEND` (with `BORROW`), `RICH/POOR`, `ENTER/EXIT`, `ASCEND/DESCEND`, `ARRIVE/DEPART`, `NORTH/SOUTH`, `EAST/WEST`, `SHRINK` (with `GROW`), and `DISCONNECT` (with `CONNECT`). All 22 clear `>= 5.4°` in 7D and carry core norms `0.65–0.94` (`<= 1.0`).
5. **Re-encoded `283` existing concept cores using a norm-preserving spherical Riemannian solver** (rotating function cores rigidly by Rodrigues rotation from old to new essence direction), freezing all **30 anchors** (`0.00°` drift across all 435 anchor pairs), all **75 machine-wing v1 concepts** (`38` cohort relations frozen under Session 125's label-over-band contract), and all **QA Rev. 2 worked-example & temporal-layer landmarks** (`ANGER, STOP, TOLERANCE, VIRTUE, HAVE, POSSESS, PAST, FUTURE, BEFORE, AFTER, NOW, BIRTH, DEATH, HIGH, ABOVE, BELOW, UP, CALM`).
6. **Refreshed all stale `angle_4d` and `angle_8d` values** across the entire `relations` table (`1,335` rows updated).

---

## 2. Classification Contract & Measured Results

| `opposition_kind` | `rel_type` | Lyons / Cruse Class | Count | Mean Core | Median | Range | Contract Compliance |
|---|---|---|---:|---:|---:|---:|---|
| `contrary` | `complement` | Gradable contraries on one scale | `270` | `90.9°` | `90.1°` | `75.1°–104.9°` | `100%` in `[60°, 120°]` (`97.8%` in `[80°, 105°]`) |
| `either_or` | `complement` | Binary complementaries / contradictories | `112` | `91.4°` | `90.1°` | `76.0°–111.3°` | `100%` in `[60°, 120°]` (`96.4%` in `[80°, 105°]`) |
| `converse` | `complement` | Relational converses | `37` | `90.6°` | `90.0°` | `76.5°–98.8°` | `100%` in `[60°, 120°]` (`97.3%` in `[80°, 105°]`) |
| `orthogonal` | `complement` | Non-opposite thematic complements | `37` | `89.8°` | `90.0°` | `80.0°–100.6°` | `100%` in `[60°, 120°]` (`100.0%` in `[80°, 105°]`) |
| `directional` | `opposition` | Directional reversals & reversives | `85` | `172.8°` | `173.5°` | `143.5°–179.5°` | `100% >= 135°` (`98.8% >= 150°`), `dsim > 0.5` |
| `cohort` | `complement` (9) / `opposition` (29) | Session-125 machine wing v1 (frozen) | `38` | `130.6°` | `141.8°` | `66.0°–167.0°` | `100%` valid under Session-125 label-over-band |

- **Human-directed complements combined (`n = 456`):** mean `90.9°`, median `90.1°`, **`97.6%` within `80°–105°`**, `100%` within `60°–120°`.
- **Complement raw-product versine deviation (`|w_raw − 1|` across all `465` complements):** median **`0.035`** (compared to `0.005` on the pre-sort `1,066`-row table, whose auto-linked `90.0°` filler rows depressed the median).

---

## 3. Vertical Family & Canonical Lyons/Cruse Showcase (Before → After)

| Pair | Relation / Kind | Before | After (Core) | Ray Angle |
|---|---|---:|---:|---:|
| `UP ↔ DOWN` | `opposition / directional` | `90.0°` (comp) | **`171.2°`** | `89.1°` |
| `TALL ↔ DEEP` | `opposition / directional` | `60.2°` (none) | **`173.2°`** | `77.9°` |
| `HIGH ↔ LOW` | `complement / contrary` | `169.1°` (adj) | **`94.8°`** | `37.2°` |
| `TALL ↔ SHORT` | `complement / contrary` | `75.0°` (none) | **`92.6°`** | `40.3°` |
| `DEEP ↔ SHALLOW` | `complement / contrary` | `99.7°` (comp) | **`85.1°`** | `54.8°` |
| `PROFOUND ↔ SHALLOW` | `complement / contrary` | `170.5°` (opp) | **`85.3°`** | `51.3°` |
| `LONG ↔ SHORT` | `complement / contrary` | `35.4°` (none) | **`86.0°`** | `25.5°` |
| `SHORT ↔ SHALLOW` | *unlinked (same low-extent pole)* | `159.7°` (none) | **`49.2°`** | `33.0°` |
| `ABOVE ↔ BELOW` | `complement / converse` | `90.0°` (comp) | **`90.0°`** | `56.7°` |
| `OVER ↔ UNDER` | `complement / converse` | `90.8°` (none) | **`90.8°`** | `55.2°` |
| `ALIVE ↔ DEAD` | `complement / either_or` | *new* | **`87.0°`** | `54.9°` |
| `TRUE ↔ FALSE` | `complement / either_or` | *new* | **`86.9°`** | `45.6°` |
| `BUY ↔ SELL` | `complement / converse` | *new* | **`89.1°`** | `49.4°` |
| `NORTH ↔ SOUTH` | `opposition / directional` | *new* | **`179.5°`** | `83.6°` |
| `EAST ↔ WEST` | `opposition / directional` | *new* | **`179.5°`** | `80.8°` |
| `ENTER ↔ EXIT` | `opposition / directional` | *new* | **`179.5°`** | `78.7°` |
| `ASCEND ↔ DESCEND` | `opposition / directional` | *new* | **`179.5°`** | `86.5°` |

---

## 4. Regression & Integrity Gates (All Green)

- **`python3 -m tools.validate`:** **0 issues** — `3,130` concepts, `4,738` relations (`affinity 3,613; complement 465; synonym 281; adjacent 139; opposition 114; homonym 95; isomorphic 31`), `999` aliases, `465/465` complements, `114/114` oppositions, `579/579` opposition kinds, `281/281` synonyms, `0` zero vectors, `30/30` anchors with **`0.00°` drift** across all `435` anchor pairs.
- **Norm & antipode control (resolving the March 2026 Session-107 confound):** Max core norm unchanged at **`1.2135`** (`109` concepts > `1.0`, `3.5%`; zero norm blowup). Core antipodes (`> 179°`) across all `3,130` concepts: **`298`** (up from `248` on `3,033` / `261` on `3,108`). Linked pairs with ray angle `> 90°`: **`7`** directional reversals whose core norms satisfy `n₁n₂ > 1` (max `95.38°` for `TOP–BOTTOM`; `BIRTH–DEATH` unchanged at `168.96°` core / `90.42°` ray).
- **Compositional anchors:** `LOVE ∘ TRUTH → VIRTUE` unchanged (`12.77°`), `ANGER ∘ STOP → TOLERANCE` (`QIAN`, `76.4°`), `HAVE ∘ POSSESS` (`0.00°` core, `w_versin = 0.0000`, `w_raw = 0.7378`), `PAST–FUTURE` (`90.00°`), `BEFORE–AFTER` (`89.97°`).
- **Benchmarks:** **`SCB-1` = `93.3%`** (`83/89`, violation precision `98.3%`, recall `92.2%`, F1 `95.2%` — bit-identical to pre-sort); **`SCB-M` = `45/45`** (`100.0%`, F1 `1.000`).
- **Epistemic boundary:** Sorting the dictionary by kind makes the instrument internally consistent; it is construction fidelity, not empirical evidence for human or model geometry. Prediction **S1** (*Qualia Algebra* Rev. 2 §10.3) remains an open empirical hypothesis.
