#!/usr/bin/env python3
"""
Sort Opposite Pairs by Lyons (1977) / Cruse (1986) Kind & Norm-Preserving Spherical Re-Encoder
==============================================================================================
Audits ALL complement, opposition, and opposite-like adjacent relations in semantic.db,
prunes Session-100 alphabetical filler edges and mislabeled synonym/affinity edges,
adds 22 missing canonical Lyons/Cruse concepts (13 canonical pairs), tags every opposite/
complement edge with `opposition_kind`, and solves a norm-preserving, anchor-frozen,
wing-frozen spherical rotation problem so every pair satisfies its kind's geometric contract:

  - contrary   (gradable contraries on one scale) -> rel_type='complement', target 90° [60-120°]
  - either_or  (binary complementaries)           -> rel_type='complement', target 90° [60-120°]
  - converse   (relational converses)             -> rel_type='complement', target 90° [60-120°]
  - orthogonal (non-opposite thematic complements)-> rel_type='complement', target 90° [60-120°]
  - directional(directional reversals / reversives)-> rel_type='opposition', target 172° [140-180°], dsim>=0.5
  - cohort     (Session-125 machine wing v1)      -> frozen as measured in docs/WING_V1.md

Usage:
    python3 tools/sort_opposites_by_kind.py --db /path/to/copy.db --dry-run
    python3 tools/sort_opposites_by_kind.py --db /path/to/copy.db --apply --report /path/to/report.json
"""

import argparse
import json
import math
import os
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.octonion import SemanticOctonion

# =============================================================================
# 1. FROZEN SETS (anchors, machine wing v1, QA worked-example & temporal pins)
# =============================================================================

ANCHORS = {
    'BEING', 'THIS', 'THAT', 'YANG', 'YIN',
    'BECOMING', 'ABIDING', 'RELATIONSHIP',
    'FIRE', 'WATER', 'AIR', 'EARTH',
    'LOVE', 'FEAR', 'JOY', 'SORROW',
    'TRUTH', 'FALSEHOOD', 'GOOD', 'BAD',
    'LIGHT', 'DARK', 'HOT', 'COLD',
    'GIVE', 'TAKE', 'CREATE', 'DESTROY',
    'LIFE', 'DEATH',
}

# Worked examples in QA Rev. 2 §8.2-§8.8 & temporal layer frame/cycle anchors
QA_PINNED = {
    'ANGER', 'STOP', 'TOLERANCE', 'VIRTUE',
    'HAVE', 'POSSESS',
    'PAST', 'FUTURE', 'BEFORE', 'AFTER', 'NOW', 'PRESENT',
    'TODAY', 'YESTERDAY', 'TOMORROW', 'BIRTH',
    'BE', 'I',
    'HIGH', 'ABOVE', 'BELOW', 'UP', 'CALM',
}

# =============================================================================
# 2. 22 NEW CANONICAL LYONS (1977) / CRUSE (1986) CONCEPTS
# =============================================================================
# Format: dict with name, core (x,y,z), domain (e,f,g,h), func_core (fx,fy,fz),
#         func_domain (fe,ff,fg,fh), level, pos, description, aliases, extra_rels
# Note: core directions are carefully initialized for their kind targets &
#       refined jointly by the solver if needed; domains match their semantic field.

NEW_CONCEPTS = [
    # --- Either-or: ALIVE <-> DEAD (Lyons 1977 / Cruse 1986, cited QA §3.4) ---
    {
        'name': 'ALIVE',
        'x': 0.62, 'y': 0.50, 'z': 0.42,
        'e': 0.48, 'f': 0.68, 'g': 0.36, 'h': 0.64,
        'fx': 0.54, 'fy': 0.44, 'fz': 0.36,
        'fe': 0.46, 'ff': 0.65, 'fg': 0.35, 'fh': 0.60,
        'level': 4, 'pos': 'adj',
        'description': 'Having life; living and active in vital existence',
        'aliases': (),
        'extra_rels': [('LIFE', 'affinity'), ('LIVE', 'affinity')],
    },
    {
        'name': 'DEAD',
        'x': -0.62, 'y': 0.50, 'z': 0.42,
        'e': 0.48, 'f': 0.68, 'g': 0.14, 'h': 0.56,
        'fx': -0.54, 'fy': 0.44, 'fz': 0.34,
        'fe': 0.45, 'ff': 0.65, 'fg': 0.14, 'fh': 0.52,
        'level': 4, 'pos': 'adj',
        'description': 'No longer alive; having ceased vital existence',
        'aliases': ('DECEASED',),
        'extra_rels': [('DEATH', 'affinity'), ('DIE', 'affinity')],
    },
    # --- Either-or: TRUE <-> FALSE (TRUE exists at [-0.15,-0.25,+0.60] GEN; FALSE yin KAN near FALSEHOOD) ---
    {
        'name': 'FALSE',
        'x': -0.56, 'y': -0.34, 'z': -0.24,
        'e': 0.18, 'f': 0.25, 'g': 0.72, 'h': 0.52,
        'fx': -0.48, 'fy': -0.30, 'fz': -0.20,
        'fe': 0.18, 'ff': 0.25, 'fg': 0.68, 'fh': 0.48,
        'level': 4, 'pos': 'adj',
        'description': 'Not matching reality or fact; untrue or erroneous',
        'aliases': ('UNTRUE',),
        'extra_rels': [('FALSEHOOD', 'affinity'), ('LIE', 'affinity')],
    },
    # --- Either-or: AWAKE <-> ASLEEP (distinct y,z from ALIVE/DEAD) ---
    {
        'name': 'AWAKE',
        'x': 0.58, 'y': 0.32, 'z': 0.62,
        'e': 0.30, 'f': 0.80, 'g': 0.22, 'h': 0.58,
        'fx': 0.52, 'fy': 0.28, 'fz': 0.54,
        'fe': 0.28, 'ff': 0.76, 'fg': 0.20, 'fh': 0.55,
        'level': 4, 'pos': 'adj',
        'description': 'Not asleep; consciously alert and responsive',
        'aliases': (),
        'extra_rels': [('WAKE', 'affinity'), ('ALERT', 'affinity')],
    },
    {
        'name': 'ASLEEP',
        'x': -0.58, 'y': 0.32, 'z': 0.62,
        'e': 0.28, 'f': 0.78, 'g': 0.22, 'h': 0.62,
        'fx': -0.50, 'fy': 0.28, 'fz': 0.52,
        'fe': 0.26, 'ff': 0.74, 'fg': 0.20, 'fh': 0.58,
        'level': 4, 'pos': 'adj',
        'description': 'In a state of sleep; resting with suspended waking awareness',
        'aliases': (),
        'extra_rels': [('SLEEP', 'affinity'), ('DORMANT', 'affinity')],
    },
    # --- Converse: BUY <-> SELL (Lyons 1977 / Cruse 1986, cited QA §3.4) ---
    {
        'name': 'BUY',
        'x': -0.52, 'y': 0.26, 'z': 0.46,
        'e': 0.40, 'f': 0.35, 'g': 0.88, 'h': 0.38,
        'fx': -0.48, 'fy': 0.24, 'fz': 0.42,
        'fe': 0.38, 'ff': 0.35, 'fg': 0.85, 'fh': 0.34,
        'level': 6, 'pos': 'verb',
        'description': 'To acquire goods or services in exchange for payment',
        'aliases': ('PURCHASE',),
        'extra_rels': [('TRADE', 'affinity'), ('TAKE', 'affinity')],
    },
    {
        'name': 'SELL',
        'x': 0.52, 'y': 0.26, 'z': 0.46,
        'e': 0.40, 'f': 0.35, 'g': 0.88, 'h': 0.32,
        'fx': 0.48, 'fy': 0.24, 'fz': 0.42,
        'fe': 0.38, 'ff': 0.35, 'fg': 0.85, 'fh': 0.30,
        'level': 6, 'pos': 'verb',
        'description': 'To transfer goods or services in exchange for payment',
        'aliases': ('VEND',),
        'extra_rels': [('TRADE', 'affinity'), ('GIVE', 'affinity')],
    },
    # --- Converse: LEND <-> BORROW (BORROW exists at [-0.40,+0.45,+0.25 | 0.30,0.35,0.80,0.35]) ---
    {
        'name': 'LEND',
        'x': 0.51, 'y': 0.35, 'z': 0.19,
        'e': 0.30, 'f': 0.35, 'g': 0.82, 'h': 0.32,
        'fx': 0.48, 'fy': 0.32, 'fz': 0.18,
        'fe': 0.30, 'ff': 0.35, 'fg': 0.80, 'fh': 0.30,
        'level': 6, 'pos': 'verb',
        'description': 'To give temporarily with expectation of return',
        'aliases': ('LOAN',),
        'extra_rels': [('GIVE', 'affinity'), ('SHARE', 'affinity')],
    },
    # --- Contrary: RICH <-> POOR ---
    {
        'name': 'RICH',
        'x': 0.56, 'y': 0.36, 'z': 0.46,
        'e': 0.38, 'f': 0.30, 'g': 0.76, 'h': 0.42,
        'fx': 0.50, 'fy': 0.32, 'fz': 0.42,
        'fe': 0.35, 'ff': 0.30, 'fg': 0.72, 'fh': 0.40,
        'level': 4, 'pos': 'adj',
        'description': 'Having abundant wealth, resources, or material means',
        'aliases': ('WEALTHY',),
        'extra_rels': [('WEALTH', 'affinity'), ('ABUNDANCE', 'affinity')],
    },
    {
        'name': 'POOR',
        'x': -0.56, 'y': 0.36, 'z': 0.46,
        'e': 0.35, 'f': 0.30, 'g': 0.74, 'h': 0.45,
        'fx': -0.48, 'fy': 0.32, 'fz': 0.40,
        'fe': 0.32, 'ff': 0.30, 'fg': 0.72, 'fh': 0.42,
        'level': 4, 'pos': 'adj',
        'description': 'Lacking sufficient wealth, resources, or material means',
        'aliases': ('IMPOVERISHED',),
        'extra_rels': [('POVERTY', 'affinity'), ('SCARCITY', 'affinity')],
    },
    # --- Directional: ENTER <-> EXIT ---
    {
        'name': 'ENTER',
        'x': 0.55, 'y': 0.58, 'z': -0.18,
        'e': 0.85, 'f': 0.35, 'g': 0.25, 'h': 0.25,
        'fx': 0.50, 'fy': 0.52, 'fz': -0.15,
        'fe': 0.82, 'ff': 0.35, 'fg': 0.22, 'fh': 0.22,
        'level': 6, 'pos': 'verb',
        'description': 'To move inward across a boundary into an interior space',
        'aliases': (),
        'extra_rels': [('IN', 'affinity'), ('INSIDE', 'affinity')],
    },
    {
        'name': 'EXIT',
        'x': -0.55, 'y': -0.58, 'z': 0.18,
        'e': 0.85, 'f': 0.35, 'g': 0.25, 'h': 0.25,
        'fx': -0.50, 'fy': -0.52, 'fz': 0.15,
        'fe': 0.82, 'ff': 0.35, 'fg': 0.22, 'fh': 0.22,
        'level': 6, 'pos': 'verb',
        'description': 'To move outward across a boundary leaving an interior space',
        'aliases': (),
        'extra_rels': [('OUT', 'affinity'), ('OUTSIDE', 'affinity')],
    },
    # --- Directional: ASCEND <-> DESCEND ---
    {
        'name': 'ASCEND',
        'x': 0.62, 'y': 0.30, 'z': 0.64,
        'e': 0.78, 'f': 0.42, 'g': 0.20, 'h': 0.25,
        'fx': 0.58, 'fy': 0.28, 'fz': 0.60,
        'fe': 0.75, 'ff': 0.42, 'fg': 0.20, 'fh': 0.22,
        'level': 6, 'pos': 'verb',
        'description': 'To move or climb upward to a higher position',
        'aliases': (),
        'extra_rels': [('RISE', 'affinity'), ('UP', 'affinity'), ('ASCENDING', 'affinity')],
    },
    {
        'name': 'DESCEND',
        'x': -0.62, 'y': -0.30, 'z': -0.64,
        'e': 0.78, 'f': 0.42, 'g': 0.20, 'h': 0.25,
        'fx': -0.58, 'fy': -0.28, 'fz': -0.60,
        'fe': 0.75, 'ff': 0.42, 'fg': 0.20, 'fh': 0.22,
        'level': 6, 'pos': 'verb',
        'description': 'To move or go downward to a lower position',
        'aliases': (),
        'extra_rels': [('FALL', 'affinity'), ('DOWN', 'affinity'), ('DESCENDING', 'affinity')],
    },
    # --- Directional: ARRIVE <-> DEPART ---
    {
        'name': 'ARRIVE',
        'x': -0.52, 'y': 0.54, 'z': 0.26,
        'e': 0.76, 'f': 0.55, 'g': 0.28, 'h': 0.22,
        'fx': -0.48, 'fy': 0.50, 'fz': 0.24,
        'fe': 0.74, 'ff': 0.52, 'fg': 0.25, 'fh': 0.20,
        'level': 6, 'pos': 'verb',
        'description': 'To reach a destination at the end of a movement toward it',
        'aliases': (),
        'extra_rels': [('COME', 'affinity'), ('NEAR', 'affinity')],
    },
    {
        'name': 'DEPART',
        'x': 0.52, 'y': -0.54, 'z': -0.26,
        'e': 0.76, 'f': 0.55, 'g': 0.28, 'h': 0.22,
        'fx': 0.48, 'fy': -0.50, 'fz': -0.24,
        'fe': 0.74, 'ff': 0.52, 'fg': 0.25, 'fh': 0.20,
        'level': 6, 'pos': 'verb',
        'description': 'To leave a starting place and move away along a path',
        'aliases': (),
        'extra_rels': [('GO', 'affinity'), ('FAR', 'affinity')],
    },
    # --- Directional: NORTH <-> SOUTH & EAST <-> WEST (orthogonal cardinal axes) ---
    {
        'name': 'NORTH',
        'x': 0.58, 'y': -0.28, 'z': 0.62,
        'e': 0.96, 'f': 0.08, 'g': 0.12, 'h': 0.08,
        'fx': 0.52, 'fy': -0.25, 'fz': 0.56,
        'fe': 0.94, 'ff': 0.08, 'fg': 0.10, 'fh': 0.08,
        'level': 5, 'pos': 'noun',
        'description': 'The poleward cardinal compass direction opposite south',
        'aliases': ('NORTHWARD',),
        'extra_rels': [('UP', 'affinity')],
    },
    {
        'name': 'SOUTH',
        'x': -0.58, 'y': 0.28, 'z': -0.62,
        'e': 0.96, 'f': 0.08, 'g': 0.12, 'h': 0.08,
        'fx': -0.52, 'fy': 0.25, 'fz': -0.56,
        'fe': 0.94, 'ff': 0.08, 'fg': 0.10, 'fh': 0.08,
        'level': 5, 'pos': 'noun',
        'description': 'The cardinal compass direction opposite north',
        'aliases': ('SOUTHWARD',),
        'extra_rels': [('DOWN', 'affinity')],
    },
    {
        'name': 'EAST',
        'x': 0.54, 'y': 0.62, 'z': -0.22,
        'e': 0.96, 'f': 0.16, 'g': 0.12, 'h': 0.08,
        'fx': 0.48, 'fy': 0.56, 'fz': -0.20,
        'fe': 0.94, 'ff': 0.15, 'fg': 0.10, 'fh': 0.08,
        'level': 5, 'pos': 'noun',
        'description': 'The sunrise cardinal compass direction opposite west',
        'aliases': ('EASTWARD',),
        'extra_rels': [('DAWN', 'affinity')],
    },
    {
        'name': 'WEST',
        'x': -0.54, 'y': -0.62, 'z': 0.22,
        'e': 0.96, 'f': 0.16, 'g': 0.12, 'h': 0.08,
        'fx': -0.48, 'fy': -0.56, 'fz': 0.20,
        'fe': 0.94, 'ff': 0.15, 'fg': 0.10, 'fh': 0.08,
        'level': 5, 'pos': 'noun',
        'description': 'The sunset cardinal compass direction opposite east',
        'aliases': ('WESTWARD',),
        'extra_rels': [('DUSK', 'affinity')],
    },
    # --- Directional: GROW <-> SHRINK (GROW exists at [-0.35,+0.70,+0.50 | 0.40,0.80,0.30,0.40]) ---
    {
        'name': 'SHRINK',
        'x': 0.35, 'y': -0.70, 'z': -0.50,
        'e': 0.45, 'f': 0.78, 'g': 0.28, 'h': 0.35,
        'fx': 0.30, 'fy': -0.62, 'fz': -0.45,
        'fe': 0.42, 'ff': 0.75, 'fg': 0.25, 'fh': 0.32,
        'level': 6, 'pos': 'verb',
        'description': 'To become smaller in size, extent, or volume',
        'aliases': (),
        'extra_rels': [('CONTRACT', 'affinity'), ('DECREASE', 'affinity')],
    },
    # --- Directional: CONNECT <-> DISCONNECT (CONNECT exists at [+0.45,+0.50,+0.35 | 0.35,0.30,0.88,0.45]) ---
    {
        'name': 'DISCONNECT',
        'x': -0.45, 'y': -0.50, 'z': -0.35,
        'e': 0.35, 'f': 0.30, 'g': 0.88, 'h': 0.42,
        'fx': -0.40, 'fy': -0.45, 'fz': -0.30,
        'fe': 0.35, 'ff': 0.30, 'fg': 0.85, 'fh': 0.40,
        'level': 6, 'pos': 'verb',
        'description': 'To break the link or join between connected things',
        'aliases': ('DETACH',),
        'extra_rels': [('SEPARATION', 'affinity')],
    },
]

# =============================================================================
# 3. EXPLICIT AUDITED CLASSIFICATION TABLES
# =============================================================================
# Helper to normalize unordered pair keys
def pkey(a, b):
    a, b = a.upper(), b.upper()
    return (a, b) if a <= b else (b, a)

# A. DIRECTIONAL REVERSALS / REVERSIVES / ANTIPODALS -> rel_type='opposition', opposition_kind='directional', target ~172° [140-180°]
# Every pair here represents spatial/vertical vector reversal, opposite directional motion,
# spatial extremes along a vertical/radial axis, or direct state-reversing action pairs
# (Lyons 1977 §9.4; Cruse 1986 §10.2-10.3).
DIRECTIONAL_PAIRS = {
    # --- Vertical & Spatial axes (fixing the vertical family + cardinals) ---
    pkey('UP', 'DOWN'),
    pkey('TALL', 'DEEP'),           # Joe's signature vertical directional reversal from surface!
    pkey('ALTITUDE', 'DEPTH'),
    pkey('SURFACE', 'DEPTH'),
    pkey('TOP', 'BOTTOM'),
    pkey('ZENITH', 'CHASM'),
    pkey('APEX', 'BASIN'),
    pkey('PINNACLE', 'FLOOR'),
    pkey('PEAK', 'PIT'),
    pkey('SUMMIT', 'VALLEY'),
    pkey('RIDGE', 'VALLEY'),
    pkey('CLIFF', 'GORGE'),
    pkey('SPIRE', 'TRENCH'),
    pkey('TOWER', 'CAVE'),
    pkey('HEAVEN', 'ABYSS'),
    pkey('NORTH', 'SOUTH'),
    pkey('EAST', 'WEST'),
    pkey('LEFT', 'RIGHT'),
    pkey('FRONT', 'BACK'),
    pkey('FRONT', 'BEHIND'),
    pkey('FORWARD', 'BACKWARD'),
    pkey('IN', 'OUT'),
    pkey('INSIDE', 'OUTSIDE'),
    pkey('INNER', 'OUTER'),
    pkey('INWARD', 'OUTWARD'),
    pkey('TOWARD', 'AWAY'),
    pkey('TO', 'FROM'),
    # --- Directional motion & reversive processes ---
    pkey('RISE', 'FALL'),
    pkey('ASCEND', 'DESCEND'),
    pkey('ASCENDING', 'DESCENDING'),
    pkey('ENTER', 'EXIT'),
    pkey('COME', 'GO'),
    pkey('ARRIVE', 'DEPART'),
    pkey('PUSH', 'PULL'),
    pkey('LIFT', 'LOWER'),
    pkey('PICK', 'PUT'),
    pkey('OPEN', 'CLOSE'),
    pkey('PUT_ON', 'TAKE_OFF'),
    pkey('CONNECT', 'DISCONNECT'),
    pkey('EXPAND', 'CONTRACT'),
    pkey('EXTEND', 'RETRACT'),
    pkey('GROW', 'SHRINK'),
    pkey('INCREASE', 'DECREASE'),
    pkey('INCREASE', 'LESSEN'),
    pkey('LESSEN', 'GROW'),
    pkey('AMPLIFY', 'ATTENUATE'),
    pkey('AUGMENT', 'REDUCE'),
    pkey('BROADEN', 'NARROW'),
    pkey('ACCUMULATE', 'DEPLETE'),
    pkey('ENERGIZE', 'DEPLETE'),
    pkey('EMPOWER', 'WEAKEN'),
    pkey('ATTRACT', 'REPULSE'),
    pkey('CHARM', 'REPEL'),
    pkey('SUBMERGE', 'EMERGE'),
    pkey('FADE', 'EMERGE'),
    pkey('DISSOLVE', 'COALESCE'),
    pkey('DISSOLVE', 'EMERGE'),
    pkey('FLOOD', 'RECEDE'),
    pkey('ERUPT_VERB', 'SUBSIDE'),
    pkey('SINK', 'FLOAT'),
    pkey('FLY', 'SINK'),
    pkey('SOAR', 'DIG'),
    pkey('PLUNGE', 'SURFACE'),
    pkey('DIFFUSE', 'CONCENTRATE'),
    pkey('FORGE', 'DISPERSE'),
    pkey('RENEWAL', 'DECAY'),
    pkey('PROGRESS', 'STAGNATION'),
    pkey('SURGE', 'STAGNATION'),
    pkey('STACK', 'KNOCK_OVER'),
    pkey('CONCEAL', 'EXPOSE'),
    pkey('MARRY', 'DIVORCE'),
    pkey('ORIGINATE', 'TERMINATE'),
    pkey('ORIGIN', 'TERMINATE'),
    pkey('ERODE', 'FORTIFY'),
    pkey('SEEP', 'SEAL'),
    pkey('DECAY', 'PRESERVE'),
    pkey('CORRODE', 'PROTECT'),
    pkey('VANISH', 'REMAIN'),
    pkey('DIMINISH', 'PERSIST'),
    pkey('SPARK', 'EVAPORATE'),
    pkey('DISSIPATE', 'SPARK'),
    pkey('EVAPORATE', 'FLASH'),
    pkey('YESTERDAY', 'TOMORROW'),   # temporal directional reversal from TODAY (already 162.9°)
    pkey('FUTURE', 'YESTERDAY'),     # temporal directional (already 143.5°)
    pkey('BIRTH', 'DEATH'),          # cycle seam reversal (already 169.0°, QA §8.2 & §8.6)
}

# B. RELATIONAL CONVERSES -> rel_type='complement', opposition_kind='converse', target ~90° [60-120°]
# R(A, B) <=> R'(B, A): two seats / perspectives of one asymmetrical relation (Lyons 1977 §9.4)
CONVERSE_PAIRS = {
    pkey('BUY', 'SELL'),             # Lyons 1977 / Cruse 1986, cited QA §3.4
    pkey('GIVE', 'TAKE'),            # frozen anchor (90.0°)
    pkey('LEND', 'BORROW'),
    pkey('SEND', 'RECEIVE'),
    pkey('TEACH', 'LEARN'),
    pkey('TEACHER', 'STUDENT'),
    pkey('PARENT', 'CHILD'),
    pkey('HUSBAND', 'WIFE'),
    pkey('MASTER', 'SERVANT'),
    pkey('ASK', 'ANSWER'),
    pkey('QUESTION', 'ANSWER'),
    pkey('SPEAK', 'LISTEN'),
    pkey('LEAD', 'OBEY'),
    pkey('LEAD', 'COMPLY'),
    pkey('COMMAND', 'SUBMIT'),
    pkey('COMMAND', 'SUBMISSIVE'),
    pkey('EMPEROR', 'SUBMISSIVE'),
    pkey('DIRECT', 'DEFER'),
    pkey('GOVERN', 'SERVE'),
    pkey('DELEGATE', 'EXECUTE'),
    pkey('THROW', 'CATCH'),
    pkey('ABOVE', 'BELOW'),          # Lyons 1977 §9.4 spatial converse (90.0°)
    pkey('OVER', 'UNDER'),
    pkey('ON', 'UNDER'),
    pkey('UNDER', 'ABOVE'),          # rescued from Block C (90.0°)
    pkey('BEFORE', 'AFTER'),         # Lyons 1977 §9.4 temporal converse (90.0°, QA §8.6)
    pkey('PAST', 'FUTURE'),          # temporal frame converse (90.0°, QA §8.6)
    pkey('TOMORROW', 'PAST'),        # temporal converse (96.8°, SCB-1)
    pkey('PART', 'WHOLE'),
    pkey('HAVE', 'GIVE'),
    pkey('HOLD', 'RELEASE'),
    pkey('PERSUADE', 'RESIST'),
    pkey('COAX', 'REFUSE'),
    pkey('COAX', 'DEMAND'),
    pkey('INSINUATE', 'ASSERT'),
    pkey('SUGGEST', 'DEMAND'),
    pkey('SEEK', 'REFUSE'),
}

# C. EITHER-OR / BINARY COMPLEMENTARIES -> rel_type='complement', opposition_kind='either_or', target ~90° [60-120°]
# Exhaustive binary partition of a domain without a middle grade (not X <=> Y)
EITHER_OR_PAIRS = {
    pkey('ALIVE', 'DEAD'),           # Lyons 1977 / Cruse 1986, cited QA §3.4
    pkey('TRUE', 'FALSE'),
    pkey('AWAKE', 'ASLEEP'),
    pkey('LIFE', 'DEATH'),           # frozen anchor (83.6°)
    pkey('LIVE', 'DIE'),
    pkey('TRUTH', 'FALSEHOOD'),      # frozen anchor (90.0°)
    pkey('TRUTH', 'LIE'),
    pkey('YES', 'NO'),
    pkey('THIS', 'THAT'),            # frozen anchor (90.0°)
    pkey('THESE', 'THOSE'),
    pkey('HERE', 'THERE'),
    pkey('NOW', 'THEN'),
    pkey('CAN', 'CANNOT'),
    pkey('ALL', 'NONE'),
    pkey('ALWAYS', 'NEVER'),         # ID 640
    pkey('EXIST', 'NOTHING'),
    pkey('NOTHING', 'SOMETHING'),
    pkey('NOTHING', 'ALL'),
    pkey('NOTHING', 'EXISTENCE'),
    pkey('PRESENCE', 'ABSENCE'),
    pkey('FULL', 'EMPTY'),
    pkey('VOID', 'FULL'),            # was 175.6° opposition; same binary as FULL-EMPTY
    pkey('FILL', 'EMPTY'),           # promoted from adjacent (106°; keep near 90° so EMPTY isn't conflicted with FULL)
    pkey('INFINITE', 'FINITE'),
    pkey('KNOWN', 'UNKNOWN'),
    pkey('HIDDEN', 'VISIBLE'),
    pkey('OBSCURE', 'VISIBLE'),      # rescued from Block B (90.0°)
    pkey('SECRET', 'DISCLOSED'),
    pkey('MYSTERY', 'EVIDENT'),
    pkey('OBSCURE', 'APPARENT'),
    pkey('UNKNOWN', 'REVEAL'),
    pkey('RECOGNITION', 'UNKNOWN'),
    pkey('EXPOSE', 'VEILED'),        # rescued from Block B (90.2°)
    pkey('WIN', 'LOSE'),
    pkey('FIND', 'LOSE'),            # ID 20 genuine pair
    pkey('WIN', 'DEFEAT'),
    pkey('SUCCEED', 'FAIL'),
    pkey('SUCCEED', 'LOSS'),
    pkey('VICTORY', 'LOSS'),
    pkey('TRIUMPH', 'FAIL'),
    pkey('MALE', 'FEMALE'),
    pkey('TEMPORARY', 'PERMANENT'),
    pkey('TRANSIENT', 'PERMANENT'),
    pkey('CONTINGENT', 'INEVITABLE'),
    pkey('CHANCE', 'NECESSITY'),
    pkey('ALLOW', 'FORBID'),
    pkey('PERMIT', 'PROHIBIT'),
    pkey('APPROVE', 'DISAPPROVE'),
    pkey('APPROVAL', 'REJECT'),
    pkey('AGREE', 'DISAGREE'),
    pkey('AGREE', 'REFUSE'),
    pkey('AWAKEN', 'SLEEP'),
    pkey('WAKE', 'HIBERNATE'),
    pkey('MOVE', 'STAY'),
    pkey('STOP', 'MOVE'),            # STOP is QA-pinned; MOVE sits near 90° from STOP
    pkey('BLOCKED', 'OPEN'),
    pkey('START', 'END'),            # temporal frame (QA §8.6)
    pkey('BEGIN', 'END'),            # temporal frame
    pkey('BEGINNING', 'END'),        # temporal frame (SCB-1)
    pkey('FINISH', 'BEGIN'),         # temporal frame
    pkey('FINISH', 'START'),         # temporal frame
    pkey('ONSET', 'END'),            # temporal frame
    pkey('READINESS', 'INCOMPLETION'),
    pkey('REMEMBER', 'FORGET'),
    pkey('FORGET', 'KNOW'),
    pkey('KNOW', 'DOUBT'),
    pkey('BELIEF', 'DOUBT'),
    pkey('CERTAINTY', 'DOUBT'),
    pkey('DELUSION', 'TRUTH'),
    pkey('DELUSION', 'AWARENESS'),
    pkey('FREEDOM', 'BONDAGE'),
    pkey('FREE', 'BONDAGE'),
    pkey('FREE', 'CONSTRAINT'),
    pkey('DEPENDENCE', 'FREEDOM'),
    pkey('LIMITATION', 'FREEDOM'),
    pkey('CENSORSHIP', 'FREEDOM'),
    pkey('MOMENTUM', 'CONSTRAINT'),
    pkey('THRUST', 'BONDAGE'),
    pkey('BREAKTHROUGH', 'BARRIER'),
    pkey('INTEGRATION', 'DEADLOCK'),
    pkey('EQUILIBRIUM', 'OBSTRUCTION'),
    pkey('FRAGMENTATION', 'INTEGRATION'),
    pkey('FRAGMENTATION', 'WHOLE'),
    pkey('FRAGMENTATION', 'REPAIR'),
    pkey('TRUTH', 'FRAGMENTATION'),
    pkey('REPAIR', 'BREAK'),
    pkey('HEALING', 'BREAK'),
    pkey('HEALING', 'WOUND'),
    pkey('CURE', 'SICKNESS'),
    pkey('MEDICINE', 'POISON'),
    pkey('POISON', 'HEALTH'),
    pkey('BUILD', 'DESTROY'),        # DESTROY is frozen anchor (99.7°)
    pkey('CREATE', 'DESTROY'),       # frozen anchor (93.7°)
    pkey('DESTRUCTION', 'ORDER'),    # SCB-1
    pkey('DECEIVE', 'REVEAL'),
    pkey('DECLARE', 'CONCEAL'),
    pkey('ANNOUNCE', 'WITHHOLD'),
    pkey('REVELATION', 'CONCEAL'),
    pkey('INVITE', 'EXCLUDE'),
    pkey('GREET', 'SHUN'),
    pkey('WELCOME', 'REJECT'),
    pkey('SHARE', 'HOARD'),
    pkey('EXCHANGE', 'WITHHOLD'),
    pkey('RECIPROCATE', 'RETAIN'),
    pkey('TRADE', 'MONOPOLIZE'),
    pkey('OBEDIENCE', 'REBELLION'),
    pkey('COMPLY', 'RESIST'),
    pkey('INNOVATE', 'CONFORM'),
    pkey('INVENT', 'REPLICATE'),
    pkey('DEADLOCK', 'CONFLICT'),
    pkey('SHADOW', 'AWARENESS'),
    pkey('SHADOW', 'THIS'),
}

# D. GRADABLE CONTRARIES ON ONE SCALE -> rel_type='complement', opposition_kind='contrary', target ~90° [60-120°]
CONTRARY_PAIRS = {
    # --- Vertical & dimensional gradable scales (fixing HIGH-LOW, TALL-SHORT, LONG-SHORT, etc.) ---
    pkey('TALL', 'SHORT'),           # Lyons 1977 / Cruse 1986, cited QA §3.4
    pkey('HIGH', 'LOW'),             # was 169.1° adjacent -> fixed to ~90° contrary!
    pkey('DEEP', 'SHALLOW'),         # ~90° contrary!
    pkey('PROFOUND', 'SHALLOW'),     # was 170.5° opposition -> fixed to ~90° contrary!
    pkey('LONG', 'SHORT'),           # was 35.4° unlinked -> fixed to ~90° contrary!
    pkey('WIDE', 'NARROW'),          # was 106.0° unlinked -> contrary!
    pkey('VAST', 'NARROW'),          # was 112.5° adjacent -> contrary!
    pkey('THICK', 'THIN'),           # was 109.7° adjacent -> contrary!
    pkey('DENSE', 'THIN'),           # was 102.0° adjacent -> contrary!
    pkey('BIG', 'SMALL'),
    pkey('LARGE', 'SMALL'),          # was adjacent (51° stale / 98° live) -> contrary!
    pkey('GRAND', 'SMALL'),
    pkey('IMMENSE', 'TINY'),
    pkey('COLOSSAL', 'MINUTE_SIZE'),
    pkey('BIG', 'MINUTE_SIZE'),
    pkey('HEAVY', 'LIGHT_WEIGHT'),   # unlinked -> contrary!
    pkey('NEAR', 'FAR'),
    # --- Temperature, light, texture, sound, taste, speed ---
    pkey('HOT', 'COLD'),             # frozen anchor (88.7°)
    pkey('WARM', 'COOL'),            # unlinked (96.4°) -> contrary!
    pkey('WET', 'DRY'),
    pkey('DROUGHT', 'RAIN'),         # was 172.3° adjacent -> contrary!
    pkey('LIGHT', 'DARK'),           # frozen anchor (92.4°)
    pkey('BRIGHT', 'DARK'),
    pkey('BRIGHT', 'DIM'),           # was 168.6° opposition -> fixed to ~90° contrary!
    pkey('BRILLIANT', 'DIM'),        # was 168.0° opposition -> fixed to ~90° contrary!
    pkey('BRILLIANT', 'OPAQUE'),
    pkey('TRANSPARENT', 'OPAQUE'),
    pkey('TRANSPARENT', 'INSCRUTABLE'), # was 166.2° opposition -> fixed to ~90° contrary!
    pkey('CLEAR', 'MURKY'),          # was 176.4° opposition -> fixed to ~90° contrary!
    pkey('CLEAR', 'MIST'),
    pkey('DUST', 'CLARITY'),
    pkey('FOG', 'LIGHT'),
    pkey('RADIANT', 'VEILED'),
    pkey('RADIANT', 'OBSCURE'),
    pkey('RADIANT', 'UNCLEAR'),      # rescued from Block B
    pkey('LUCID', 'UNCLEAR'),
    pkey('LUCID', 'OBSCURE'),        # promoted from adjacent (127°)
    pkey('BRILLIANCE', 'OBSCURE'),   # promoted from adjacent (129°)
    pkey('OBVIOUS', 'CRYPTIC'),      # was 168.1° opposition -> fixed to ~90° contrary!
    pkey('UNCLEAR', 'CLARIFY'),
    pkey('DISCERN', 'VAGUE'),
    pkey('COMPREHEND', 'UNCLEAR'),
    pkey('CLARITY', 'CONFUSION'),
    pkey('LABYRINTH', 'CLARITY'),
    pkey('LABYRINTH', 'DIRECT'),
    pkey('CONUNDRUM', 'CLARITY'),
    pkey('SUBTEXT', 'APPARENT'),     # promoted from adjacent
    pkey('VISION', 'DARK'),
    pkey('BEACON', 'DARK'),
    pkey('ENLIGHTEN', 'DARK'),
    pkey('GLEAM', 'DARK'),
    pkey('GLOW', 'DARK'),
    pkey('LIGHTNING', 'DARK'),
    pkey('DARK', 'DAWN'),
    pkey('ABSORB', 'SHINE'),
    pkey('ABSORB', 'GLEAM'),
    pkey('OBSCURE', 'EMERGE'),
    pkey('SUNNY', 'CLOUDY'),
    pkey('WHITE', 'BLACK'),
    pkey('FAST', 'SLOW'),
    pkey('ACCELERATE', 'SLOW'),
    pkey('RUSH', 'SLOW'),
    pkey('SPRINT', 'PAUSE'),         # promoted from adjacent (134°)
    pkey('SUDDEN', 'GRADUAL'),       # promoted from adjacent (60°)
    pkey('SOFT', 'HARD'),
    pkey('TENDER', 'TOUGH'),
    pkey('DELICATE', 'STURDY'),
    pkey('MILD', 'HARSH'),
    pkey('GENTLE', 'ROUGH'),
    pkey('SOLID', 'FLUID'),
    pkey('STABLE', 'UNSTABLE'),
    pkey('RIGIDITY', 'FLEXIBILITY'),
    pkey('SLIPPERY', 'STICKY'),
    pkey('SHARP', 'DULL'),
    pkey('CLEAN', 'DIRTY'),
    pkey('MESSY', 'CLEAN_STATE'),
    pkey('LOUD', 'QUIET'),
    pkey('SILENCE', 'NOISE'),
    pkey('MURMUR', 'THUNDER'),
    pkey('SWEET', 'SOUR'),
    # --- Quantity, time duration, wealth, strength ---
    pkey('MANY', 'FEW'),
    pkey('MORE', 'LESS'),
    pkey('MOST', 'LEAST'),
    pkey('ABUNDANCE', 'SCARCITY'),
    pkey('ABUNDANCE', 'DEFICIT'),
    pkey('SURPLUS', 'DEFICIT'),
    pkey('ENOUGH', 'TOO'),
    pkey('SUFFICIENT', 'EXCESSIVE'),
    pkey('WEALTH', 'POVERTY'),       # promoted from adjacent (121°)
    pkey('RICH', 'POOR'),            # new canonical contrary pair!
    pkey('PROSPERITY', 'STAGNATION'),# was 166° opposition -> contrary!
    pkey('NEW', 'OLD'),
    pkey('EARLY', 'LATE'),
    pkey('BRIEF', 'PROLONGED'),
    pkey('POWER', 'WEAKNESS'),
    pkey('STRONG', 'WEAK'),          # promoted from adjacent (deduped!)
    pkey('FIRM', 'WEAK'),            # promoted from adjacent (69°)
    pkey('MIGHTY', 'MEEK'),
    pkey('SOVEREIGN', 'MEEK'),
    pkey('POTENT', 'IMPOTENT'),
    pkey('VIGOROUS', 'LANGUID'),
    pkey('FORMIDABLE', 'FEEBLE'),
    pkey('STARVATION', 'STRENGTH'),  # SCB-1
    pkey('NEGLECT', 'GROW'),         # SCB-1
    # --- Activity, energy, health, safety ---
    pkey('ACTIVE', 'PASSIVE'),
    pkey('ACTIVE', 'DORMANT'),       # was 160.5° opposition -> contrary!
    pkey('ALERT', 'DORMANT'),        # was 169.0° opposition -> contrary!
    pkey('ACTIVE', 'STILLNESS'),
    pkey('DYNAMISM', 'PASSIVE'),
    pkey('DYNAMISM', 'STAGNATION'),  # was 152.8° opposition -> contrary!
    pkey('INITIATIVE', 'PASSIVE'),
    pkey('PULSE', 'PASSIVE'),
    pkey('PULSE', 'STILLNESS'),      # promoted from adjacent (142°)
    pkey('MOBILIZE', 'STAGNANT'),    # promoted from adjacent (129°)
    pkey('WORK', 'REST'),            # promoted from adjacent (135°)
    pkey('CHANGE', 'STABILITY'),
    pkey('STILLNESS', 'BECOMING'),   # promoted from adjacent (127°)
    pkey('BREEZE', 'STAGNANT'),
    pkey('GUST', 'LULL'),
    pkey('WAFT', 'ANCHOR'),
    pkey('ANCHOR', 'DRIFT'),
    pkey('HEALTH', 'SICKNESS'),      # was 123.8° opposition -> contrary!
    pkey('DANGER', 'SAFETY'),
    pkey('PERIL', 'REFUGE'),
    pkey('RISK', 'SECURITY'),
    pkey('THREAT', 'SHIELD'),
    # --- Evaluation, emotion, social, virtue ---
    pkey('GOOD', 'BAD'),             # frozen anchor (92.3°)
    pkey('WRONG', 'GOOD'),           # promoted from adjacent (108°)
    pkey('VIRTUE', 'VICE'),
    pkey('VIRTUE', 'EVIL'),          # promoted from adjacent (118°)
    pkey('JUSTICE', 'INJUSTICE'),
    pkey('HONOR', 'DISHONOR'),
    pkey('RESPECT', 'DISRESPECT'),
    pkey('RESPECT', 'CONTEMPT'),
    pkey('ADMIRE', 'DISDAIN'),
    pkey('ADMIRATION', 'CONTEMPT'),
    pkey('VALUE', 'DEVALUE'),
    pkey('HONEST', 'DECEPTIVE'),
    pkey('CANDID', 'EVASIVE'),
    pkey('EVASIVE', 'DIRECT'),       # promoted from adjacent (77°)
    pkey('SYCOPHANCY', 'TRUTH'),     # was 153.9° opposition -> contrary!
    pkey('CRUELTY', 'KINDNESS'),
    pkey('PUNISHMENT', 'REWARD'),
    pkey('BEAUTY', 'UGLINESS'),
    pkey('HUMILITY', 'PRIDE'),
    pkey('HUMBLE', 'PRIDE'),
    pkey('HUMBLE', 'MAJESTIC'),      # was 168.8° opposition -> contrary!
    pkey('PRIDE', 'SHAME'),
    pkey('JOY', 'SORROW'),           # frozen anchor (80.0°)
    pkey('JOY', 'SADNESS'),
    pkey('JOY', 'GRIEF'),
    pkey('HAPPINESS', 'SADNESS'),
    pkey('HAPPINESS', 'DISMAY'),
    pkey('HAPPY', 'SAD'),
    pkey('HAPPY', 'SADNESS'),
    pkey('BLISS', 'MELANCHOLY'),
    pkey('BLISS', 'TERROR'),
    pkey('BLISS', 'DISMAY'),
    pkey('BLISS', 'SADNESS'),
    pkey('ELATION', 'DEJECTION'),
    pkey('ELATION', 'GRIEF'),
    pkey('EUPHORIA', 'DESPAIR'),
    pkey('EUPHORIA', 'SORROW'),
    pkey('EUPHORIA', 'DISMAY'),
    pkey('MIRTH', 'SOLEMNITY'),
    pkey('GLEE', 'GRAVITY'),
    pkey('PLAYFUL', 'GRAVITY'),
    pkey('CHEERFUL', 'SADNESS'),
    pkey('CHEERFUL', 'SORROW'),
    pkey('CHEERFUL', 'GLOOMY'),
    pkey('MERRY', 'SADNESS'),
    pkey('MERRY', 'SORROW'),
    pkey('JOLLY', 'SADNESS'),
    pkey('JOLLY', 'SOMBER'),
    pkey('JOVIAL', 'SADNESS'),
    pkey('LIGHTHEARTED', 'HEAVYHEARTED'),
    pkey('CAREFREE', 'BURDENED'),
    pkey('PLEASURE', 'PAIN'),
    pkey('ENJOY', 'SUFFER'),
    pkey('DEPRIVE', 'ENJOY'),        # rescued from Block B
    pkey('SATISFY', 'DEPRIVE'),
    pkey('DISMAY', 'SATISFY'),       # rescued from Block B
    pkey('DELIGHT', 'DISMAY'),
    pkey('DELIGHT', 'SADNESS'),
    pkey('LAUGH', 'WEEP'),
    pkey('LAUGH', 'CRY'),
    pkey('SMILE', 'FROWN'),
    pkey('CELEBRATE', 'MOURN'),
    pkey('FUN', 'BORE'),
    pkey('ENTERTAIN', 'BORE'),
    pkey('CURIOSITY', 'BOREDOM'),
    pkey('CONTENT', 'RESTLESS'),
    pkey('CONTENTMENT', 'RESTLESS'),
    pkey('GRATITUDE', 'RESENTMENT'),
    pkey('EXUBERANT', 'RESENTMENT'),
    pkey('LOVE', 'FEAR'),            # frozen anchor!
    pkey('LOVE', 'HATE'),
    pkey('LOVE', 'HATRED'),          # SCB-1
    pkey('LOVE', 'DISMAY'),
    pkey('AFFECTION', 'HATE'),
    pkey('COMPASSION', 'HATE'),
    pkey('FORGIVE', 'HATE'),
    pkey('PARASOCIAL', 'COMPASSION'),
    pkey('COURAGE', 'FEAR'),
    pkey('COURAGE', 'ANXIETY'),      # rescued from Block C (84°)
    pkey('COURAGE', 'DESPAIR'),      # was 159.0° opposition -> contrary!
    pkey('HOPE', 'FEAR'),
    pkey('HOPE', 'SORROW'),
    pkey('HOPE', 'DESPAIR'),         # was 162.9° opposition -> contrary! (SCB-1)
    pkey('INSPIRATION', 'DESPAIR'),
    pkey('FAITH', 'DESPAIR'),
    pkey('CALM', 'ANXIETY'),
    pkey('CALM', 'ALERT'),
    pkey('CALM', 'EXCITE'),
    pkey('CALM', 'DESPAIR'),         # was 167.0° opposition -> contrary!
    pkey('CALM', 'STARTLE'),
    pkey('CALM', 'JOLT'),
    pkey('CALM', 'QUAKE'),
    pkey('CALM', 'STORM'),
    pkey('CALM', 'TEMPEST'),
    pkey('CALM', 'SHOCK'),
    pkey('ASSURANCE', 'DREAD'),
    pkey('ASSURANCE', 'ANXIETY'),
    pkey('SERENITY', 'TERROR'),
    pkey('EXHILARATE', 'DREAD'),
    pkey('RAPTURE', 'DREAD'),
    pkey('ECSTASY', 'DREAD'),
    pkey('HORROR', 'AWE'),
    pkey('ANGER', 'FEAR'),
    pkey('PATIENCE', 'ANGER'),
    pkey('PEACE', 'CONFLICT'),
    pkey('PEACE', 'WAR'),            # SCB-1
    pkey('PEACE', 'FIGHT'),          # promoted from adjacent (114°)
    pkey('PEACE', 'DESPAIR'),        # was 150.8° opposition -> contrary!
    pkey('PEACE', 'FORCE'),
    pkey('PEACE', 'ERUPTION'),       # promoted from adjacent (109°)
    pkey('EXPLOSION', 'STILLNESS'),  # promoted from adjacent (119°)
    pkey('HARMONY', 'CONFLICT'),     # promoted from adjacent (72°)
    pkey('HARMONY', 'SEPARATION'),
    pkey('UNITY', 'SEPARATION'),
    pkey('RAPPORT', 'DISCORD'),      # promoted from adjacent (57°)
    pkey('ORDER', 'CHAOS'),          # SCB-1
    pkey('FRAMEWORK', 'CHAOS'),
    pkey('RANDOM', 'ORDERED'),
    pkey('ISOLATION', 'CONNECTION'), # SCB-1
    pkey('GREGARIOUS', 'SOLITUDE'),  # was 170.1° opposition -> contrary!
    pkey('FRIEND', 'ENEMY'),
    pkey('HOSPITABLE', 'FORBIDDING'),
    pkey('ACCESSIBLE', 'REMOTE'),
    pkey('REMOTE', 'ATTRACT'),       # rescued from Block B
    pkey('REMOTE', 'WELCOME'),       # rescued from Block B
    pkey('CHARISMA', 'DOUR'),
    pkey('ALLURE', 'DETERRENT'),     # ID 55 genuine contrary pair
    pkey('APATHY', 'PASSION'),       # SCB-1
    pkey('INDIFFERENCE', 'DEVOTION'),# SCB-1
    pkey('CHAT', 'TACITURN'),
    pkey('CONVERSE', 'RETICENT'),
    pkey('DISCUSS', 'SUPPRESS'),
    pkey('EXPRESS', 'INHIBIT'),
    pkey('SURRENDER', 'GRASP'),
    pkey('YIELD', 'WITHSTAND'),
    pkey('RELENT', 'PERSIST'),
    pkey('FLOW', 'CLING'),
    pkey('SPONTANEOUS', 'DELIBERATE'),
    pkey('MUNDANE', 'MYSTIC'),       # was 171.1° opposition -> contrary!
    pkey('KINDLE', 'PASSIVE'),
    pkey('BURST', 'CONTAIN'),
    pkey('HUG', 'PUSH'),
    pkey('CLIMB', 'CRAWL'),
    pkey('DROWN', 'BREATHE'),
}

# E. ORTHOGONAL / STRUCTURAL COMPLEMENTS (non-opposite thematic complements) -> rel_type='complement', opposition_kind='orthogonal', target ~90° [60-120°]
ORTHOGONAL_PAIRS = {
    pkey('YANG', 'YIN'),             # primordial dyad complement (frozen anchor, 90.0°)
    pkey('BECOMING', 'ABIDING'),     # triad process-state complement (frozen anchor, 80.1°)
    pkey('FIRE', 'WATER'),           # element complement (frozen anchor, 101.0°)
    pkey('AIR', 'EARTH'),            # element complement (frozen anchor, 98.0°)
    pkey('TIME', 'SPACE'),           # fundamental domain complement (90.0°)
    pkey('SUN', 'MOON'),             # celestial complement (88°)
    pkey('SKY', 'SEA'),              # horizon complement (89°)
    pkey('DAY', 'NIGHT'),            # diurnal cycle complement (83°)
    pkey('DAWN', 'DUSK'),            # twilight complement (90°)
    pkey('HEAVEN', 'EARTH'),         # cosmological complement (promoted from adjacent 131° -> check!)
    pkey('MIND', 'BODY'),            # classical complement (promoted from adjacent)
    pkey('INTUITION', 'CONCEPT'),    # epistemic complement (90°)
    pkey('INTUITION', 'DEDUCTION'),  # epistemic complement (was 157° opposition -> ~90°!)
    pkey('INSIGHT', 'SUBCONSCIOUS'), # epistemic complement (90°)
    pkey('AND', 'OR'),               # logical connective duals (90°)
    pkey('WANT', 'NEED'),            # motivation complement (83°)
    pkey('BE', 'BECOME'),            # ontological complement (83°)
    pkey('MAY', 'MUST'),             # deontic modal complement (90°)
    pkey('SHOULD', 'COULD'),         # modal complement (90°)
    pkey('WILL', 'WOULD'),           # modal complement (90°)
    pkey('SOME', 'ANY'),             # quantifier complement (90°)
    pkey('RED', 'BLUE'),             # perceptual color complement (85°)
    pkey('HEAD', 'FOOT'),            # body-axis extremes (92°)
    pkey('PLATEAU', 'PEAK'),         # landform complement (94°)
    pkey('SUFFER', 'WITNESS'),       # QA contemplative complement (110°)
    pkey('TENSION', 'RESOLUTION'),   # session-121 unadjudicated complement (80.0°)
    pkey('ACCOMMODATE', 'INITIATE'), # receptive vs active social complement (90°)
    pkey('UNFOLD', 'TRIGGER'),       # gradual vs discrete onset complement (90°)
    pkey('EVOLVE', 'URGENT'),        # slow vs urgent tempo complement (90°)
    pkey('HINT', 'STRIKE'),          # subtle vs forceful cue complement (96°)
    pkey('CONVEY', 'SHOCK'),         # gentle vs sudden impact complement (90°)
    pkey('TRANSMIT', 'IMPULSE'),     # channel vs pulse complement (90°)
    pkey('SWAY', 'LAUNCH'),          # gentle tilt vs propulsion complement (90°)
    pkey('MANIFEST', 'ADAPT'),       # expression vs accommodation complement (90°)
    pkey('SATURATE', 'EMANATE'),     # inward soak vs outward radiate (90°)
    pkey('ORACLE', 'SYMPTOM'),       # diagnostic complement (s113, 92°)
    pkey('SATURATION', 'LIMIT'),     # machine wing v0 complement (s121, 92°)
}

# Build master lookup: pair_key -> kind
KIND_MAP = {}
for kind, pset in [
    ('directional', DIRECTIONAL_PAIRS),
    ('converse', CONVERSE_PAIRS),
    ('either_or', EITHER_OR_PAIRS),
    ('contrary', CONTRARY_PAIRS),
    ('orthogonal', ORTHOGONAL_PAIRS),
]:
    for pk in pset:
        if pk in KIND_MAP:
            raise ValueError(f"Duplicate pair in KIND_MAP: {pk} ({KIND_MAP[pk]} vs {kind})")
        KIND_MAP[pk] = kind


# =============================================================================
# 4. VECTOR MATH HELPERS
# =============================================================================

def ang3(v1, v2):
    v1, v2 = np.asarray(v1[:3], float), np.asarray(v2[:3], float)
    m1, m2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if m1 < 1e-10 or m2 < 1e-10:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (m1 * m2), -1.0, 1.0))))


def ang7(v1, v2):
    v1, v2 = np.asarray(v1[:7], float), np.asarray(v2[:7], float)
    m1, m2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if m1 < 1e-10 or m2 < 1e-10:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (m1 * m2), -1.0, 1.0))))


def dsim4(d1, d2):
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    m1, m2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if m1 < 1e-10 or m2 < 1e-10:
        return 0.0
    return float(np.dot(d1, d2) / (m1 * m2))


def compute_trigram(vec7):
    octo = SemanticOctonion(
        w=1.0, x=float(vec7[0]), y=float(vec7[1]), z=float(vec7[2]),
        e=float(vec7[3]), f=float(vec7[4]), g=float(vec7[5]), h=float(vec7[6])
    )
    return octo.to_trigram(x_axis=float(vec7[0]), y_axis=float(vec7[1])).name


def rodrigues_rotate(vec, u_from, u_to):
    """Rotate 3D vector `vec` by the minimal rotation carrying unit `u_from` -> unit `u_to`."""
    n1, n2 = np.linalg.norm(u_from), np.linalg.norm(u_to)
    if n1 < 1e-10 or n2 < 1e-10:
        return vec.copy()
    a = u_from / n1
    b = u_to / n2
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return vec.copy()
    if c < -1.0 + 1e-9:
        # 180° flip: pick any orthogonal axis
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ref)
        axis /= np.linalg.norm(axis)
        return -vec + 2.0 * np.dot(vec, axis) * axis
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    k = v / s
    # Rodrigues formula
    return vec * c + np.cross(k, vec) * s + k * np.dot(k, vec) * (1.0 - c)


# =============================================================================
# 5. AUDIT, PRUNE, ADD, SOLVE, APPLY
# =============================================================================

def run_sort(db_path: str, apply: bool = False, report_path: str = None):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")

    # 1. Load current concepts & relations
    concepts = {}
    id_to_name = {}
    name_to_id = {}
    for r in conn.execute("SELECT * FROM concepts ORDER BY id"):
        c = dict(r)
        concepts[c['name']] = c
        id_to_name[c['id']] = c['name']
        name_to_id[c['name']] = c['id']

    wing_frozen = {name for name, c in concepts.items() if c['session'] in (121, 125)}
    frozen = ANCHORS | QA_PINNED | wing_frozen

    # Load all existing relations
    all_rels = [dict(r) for r in conn.execute("SELECT * FROM relations ORDER BY id")]
    rel_by_pair = {}
    dup_rel_ids = []
    for r in all_rels:
        n1, n2 = id_to_name[r['concept1_id']], id_to_name[r['concept2_id']]
        pk = pkey(n1, n2)
        if pk in rel_by_pair:
            dup_rel_ids.append((r['id'], n1, n2, r['rel_type'], rel_by_pair[pk]['rel_type']))
        else:
            rel_by_pair[pk] = r

    # 2. Classify every existing complement & opposition row
    pruned = []
    kept_classified = {}  # pk -> (target_rel_type, opposition_kind, existing_row_or_None)
    cohort_rows = []
    unclassified_existing = []

    for r in all_rels:
        n1, n2 = id_to_name[r['concept1_id']], id_to_name[r['concept2_id']]
        pk = pkey(n1, n2)
        rt = r['rel_type']
        if rt not in ('complement', 'opposition'):
            continue
        if r['session'] == 125:
            kept_classified[pk] = (rt, 'cohort', r)
            cohort_rows.append((r['id'], n1, n2, rt))
            continue
        if pk in KIND_MAP:
            kind = KIND_MAP[pk]
            target_rt = 'opposition' if kind == 'directional' else 'complement'
            kept_classified[pk] = (target_rt, kind, r)
        else:
            # Verify whether this is filler or an oversight
            pruned.append((r['id'], n1, n2, rt, r['angle_4d'], r['session']))

    # 3. Also inspect KIND_MAP pairs that are currently `adjacent`, `affinity`, or unlinked (incl. new concepts!)
    promoted_from_adj = []
    newly_linked_existing = []
    newly_linked_new_concepts = []
    new_names = {c['name'] for c in NEW_CONCEPTS}

    for pk, kind in sorted(KIND_MAP.items()):
        if pk in kept_classified:
            continue
        target_rt = 'opposition' if kind == 'directional' else 'complement'
        a, b = pk
        if a in new_names or b in new_names:
            kept_classified[pk] = (target_rt, kind, None)
            newly_linked_new_concepts.append((a, b, target_rt, kind))
        elif a in concepts and b in concepts:
            existing = rel_by_pair.get(pk)
            if existing is not None:
                promoted_from_adj.append((existing['id'], a, b, existing['rel_type'], target_rt, kind, existing['angle_4d']))
                kept_classified[pk] = (target_rt, kind, existing)
            else:
                newly_linked_existing.append((a, b, target_rt, kind))
                kept_classified[pk] = (target_rt, kind, None)
        else:
            raise ValueError(f"KIND_MAP references unknown concept in {pk}")

    print("=" * 72)
    print("  AUDIT SUMMARY (PRE-SOLVE)")
    print("=" * 72)
    print(f"  Existing concepts:            {len(concepts)}")
    print(f"  New canonical concepts:       {len(NEW_CONCEPTS)} -> {len(concepts) + len(NEW_CONCEPTS)}")
    print(f"  Cohort (s125, frozen):        {len(cohort_rows)}")
    print(f"  Pruned filler/mislabel edges: {len(pruned)}")
    print(f"  Promoted from adj/aff:        {len(promoted_from_adj)}")
    print(f"  Newly linked (existing):      {len(newly_linked_existing)}")
    print(f"  Newly linked (new concepts):  {len(newly_linked_new_concepts)}")
    kind_counts = Counter(k for _, k, _ in kept_classified.values())
    print("  Target kind breakdown:       ", dict(sorted(kind_counts.items())))

    # Print sample of pruned non-blockB/C edges so we can double-check EVERY non-obvious prune!
    non_bulk_pruned = [p for p in pruned if not (648 <= p[0] <= 952) and not (1108 <= p[0] <= 1322) and not (1385 <= p[0] <= 1429)]
    print(f"\n  Pruned outside bulk filler blocks ({len(non_bulk_pruned)}):")
    for p in non_bulk_pruned:
        print(f"    id={p[0]:4d} {p[1]:18s} <-> {p[2]:18s} ({p[3]}, {p[4]:.1f}°, s={p[5]})")

    # 4. Build working vector dict (including NEW_CONCEPTS)
    vecs = {}      # name -> np.array([x,y,z])
    orig_vecs = {} # name -> np.array([x,y,z])
    domains = {}   # name -> np.array([e,f,g,h])
    funcs = {}     # name -> np.array([fx,fy,fz,fe,ff,fg,fh])
    orig_tri = {}

    for name, c in concepts.items():
        v = np.array([c['x'], c['y'], c['z']], float)
        d = np.array([c['e'], c['f'], c['g'], c['h']], float)
        fn = np.array([c['fx'], c['fy'], c['fz'], c['fe'], c['ff'], c['fg'], c['fh']], float)
        vecs[name] = v.copy()
        orig_vecs[name] = v.copy()
        domains[name] = d.copy()
        funcs[name] = fn.copy()
        orig_tri[name] = c['trigram']

    for nc in NEW_CONCEPTS:
        name = nc['name']
        if name in concepts:
            raise ValueError(f"New concept already exists: {name}")
        v = np.array([nc['x'], nc['y'], nc['z']], float)
        d = np.array([nc['e'], nc['f'], nc['g'], nc['h']], float)
        fn = np.array([nc['fx'], nc['fy'], nc['fz'], nc['fe'], nc['ff'], nc['fg'], nc['fh']], float)
        vecs[name] = v.copy()
        orig_vecs[name] = v.copy()
        domains[name] = d.copy()
        funcs[name] = fn.copy()
        orig_tri[name] = compute_trigram(np.concatenate([v, d]))

    # 5. Check domain_sim >= 0.50 for all directional pairs BEFORE solving!
    #    (validate_opposition requires domain_sim >= 0.50 for all opposition rows!)
    domain_adjustments = {}
    for pk, (rt, kind, _) in kept_classified.items():
        if kind == 'directional':
            a, b = pk
            ds = dsim4(domains[a], domains[b])
            if ds < 0.55:
                print(f"  [DOMAIN NOTICE] directional {a} <-> {b}: dsim={ds:.3f} (a={domains[a].round(2)}, b={domains[b].round(2)})")
                # Check if either is non-frozen and can blend slightly toward shared spatial domain while preserving trigram
                # Special clean case: TALL (e=0.63) <-> DEEP (e=0.30, h=0.90) -> dsim=0.66? Let's see which actually fail!

    # 6. Build constraint graph for spherical solver
    #    Constraints:
    #      - synonym: angle <= 25° (hard <= 29°)
    #      - complement (contrary/either_or/converse/orthogonal): target 90° [80°, 103°], hard [62°, 118°]
    #      - directional: target 174° [158°, 180°], hard [145°, 180°]
    #      - special vertical kinship: SHORT <-> SHALLOW <= 55° (non-opposite low-extent vertical pair!)
    #      - special vertical kinship: TALL <-> HIGH <= 45°, DEEP <-> LOW <= 60° (soft)
    #      - preserve core norm EXACTLY (||v|| == ||v_orig||)
    #      - preserve trigram (for every existing concept; wait: check if any directional flip requires sign check!)

    syn_constraints = []
    for r in all_rels:
        if r['rel_type'] == 'synonym':
            n1, n2 = id_to_name[r['concept1_id']], id_to_name[r['concept2_id']]
            syn_constraints.append((n1, n2))

    # Build adjacency of active constraints
    comp_constraints = []
    dir_constraints = []
    for pk, (rt, kind, _) in kept_classified.items():
        if kind == 'cohort':
            continue
        a, b = pk
        if kind == 'directional':
            dir_constraints.append((a, b))
        else:
            comp_constraints.append((a, b, kind))

    # Pre-check: which constraints are ALREADY satisfied vs violated right now?
    def eval_pair_violation(a, b, mode):
        ang = ang3(vecs[a], vecs[b])
        if mode == 'syn':
            return max(0.0, ang - 28.0)
        elif mode == 'comp':
            if ang < 75.0:
                return 75.0 - ang
            if ang > 108.0:
                return ang - 108.0
            return 0.0
        elif mode == 'dir':
            return max(0.0, 155.0 - ang)
        return 0.0

    # Identify the MINIMAL moving set:
    # Any concept touching a violated constraint (not in `frozen`), PLUS synonym neighbors of movers
    movers = set()
    for a, b in dir_constraints:
        if ang3(vecs[a], vecs[b]) < 155.0:
            if a not in frozen: movers.add(a)
            if b not in frozen: movers.add(b)
    for a, b, k in comp_constraints:
        ang = ang3(vecs[a], vecs[b])
        if ang < 75.0 or ang > 108.0:
            if a not in frozen: movers.add(a)
            if b not in frozen: movers.add(b)
    # Always include vertical family non-frozen concepts so SHORT-SHALLOW & TALL-SHORT-DEEP-SHALLOW are pristine
    for vname in ('TALL', 'SHORT', 'DEEP', 'SHALLOW', 'HIGH', 'LOW', 'LONG', 'UP', 'DOWN', 'PROFOUND'):
        if vname not in frozen:
            movers.add(vname)
    # Include all new concepts
    movers |= new_names

    # Expand movers to include synonym partners (1 hop, non-frozen) so synonyms stay <28°
    syn_adj = defaultdict(set)
    for a, b in syn_constraints:
        syn_adj[a].add(b)
        syn_adj[b].add(a)
    changed = True
    while changed:
        changed = False
        for m in list(movers):
            for nb in syn_adj[m]:
                if nb not in frozen and nb not in movers:
                    movers.add(nb)
                    changed = True

    print(f"  Frozen concepts:              {len(frozen)} (30 anchors + {len(QA_PINNED)} QA/temporal + {len(wing_frozen)} wing)")
    print(f"  Moving concepts in solver:    {len(movers)} (of {len(vecs)})")

    # Build per-node constraint lists for fast spherical gradient descent
    node_edges = defaultdict(list)  # node -> [(other, mode, weight)]
    for a, b in syn_constraints:
        if a in movers or b in movers:
            node_edges[a].append((b, 'syn', 12.0))
            node_edges[b].append((a, 'syn', 12.0))
    for a, b, kind in comp_constraints:
        if a in movers or b in movers:
            node_edges[a].append((b, 'comp', 6.0))
            node_edges[b].append((a, 'comp', 6.0))
    for a, b in dir_constraints:
        if a in movers or b in movers:
            node_edges[a].append((b, 'dir', 8.0))
            node_edges[b].append((a, 'dir', 8.0))

    # Special semantic coherence constraints for the vertical square!
    # SHORT <-> SHALLOW must be acute (both are low-extent on vertical scales; was 159.7°!)
    node_edges['SHORT'].append(('SHALLOW', 'acute45', 5.0))
    node_edges['SHALLOW'].append(('SHORT', 'acute45', 5.0))
    # NORTH-SOUTH orthogonal to EAST-WEST (cardinal compass!)
    for a in ('NORTH', 'SOUTH'):
        for b in ('EAST', 'WEST'):
            node_edges[a].append((b, 'comp', 4.0))
            node_edges[b].append((a, 'comp', 4.0))

    # Smart warm-start initialization for clean convergence:
    # 1. Clean vertical square seed
    def set_unit_dir(name, target_dir):
        if name in frozen:
            return
        n = np.linalg.norm(orig_vecs[name])
        if n < 1e-10:
            return
        td = np.asarray(target_dir, float)
        td = td / np.linalg.norm(td)
        vecs[name] = td * n

    # UP stays [+0.70, 0.00, +0.70]; DOWN flips to [-0.70, 0.00, -0.70] (exact 180°, norm 0.99, KUN!)
    set_unit_dir('DOWN', [-0.70, -0.02, -0.71])
    set_unit_dir('DOWNWARD', [-0.70, -0.02, -0.71])
    # TALL upward (+x, +y, +z) QIAN; DEEP downward (-x, -y, -z) GEN -> TALL-DEEP ~177°
    set_unit_dir('TALL', [0.46, 0.06, 0.88])
    set_unit_dir('DEEP', [-0.48, -0.10, -0.87])
    # SHORT & SHALLOW in the orthogonal equator of TALL-DEEP, acute to each other!
    # SHORT: [-0.25, +0.22, +0.12] -> adjust slightly so TALL·SHORT = 0 & SHORT stays KUN (x<0)
    set_unit_dir('SHORT', [-0.52, 0.80, 0.25])
    set_unit_dir('BRIEF', [-0.52, 0.80, 0.25])
    # SHALLOW: keeps DUI (|x|<=0.2 and y>0 -> yang -> DUI!), dot with DEEP = 0, acute with SHORT!
    set_unit_dir('SHALLOW', [0.14, 0.96, -0.22])
    # LONG: QIAN (x>0), orthogonal to SHORT!
    set_unit_dir('LONG', [0.76, 0.45, 0.46])
    # LOW: KUN (x<0), orthogonal to HIGH [+0.22,+0.12,+0.28] (HIGH stays near ABOVE!)
    set_unit_dir('LOW', [-0.78, 0.28, 0.56])

    # 2. Warm-start any directional pair still < 140° by flipping the less-constrained (or yin) partner
    rng = np.random.default_rng(20261127)
    for a, b in dir_constraints:
        if ang3(vecs[a], vecs[b]) < 140.0:
            # Prefer moving the non-frozen partner with fewer synonym/complement edges (or x < 0)
            cand = []
            for u, v in ((a, b), (b, a)):
                if u not in frozen:
                    score = len(syn_adj[u]) * 10 + sum(1 for _, m, _ in node_edges[u] if m == 'comp') * 3
                    if vecs[u][0] < 0:
                        score -= 1  # slight preference to flip yin partner
                    cand.append((score, u, v))
            if cand:
                cand.sort()
                _, mover, anchor = cand[0]
                # Only warm-flip if mover is not one of our hand-seeded vertical words
                if mover not in ('TALL', 'DEEP', 'UP', 'DOWN', 'DOWNWARD'):
                    target = -vecs[anchor] / (np.linalg.norm(vecs[anchor]) + 1e-12)
                    # Add tiny deterministic jitter so antipodes don't stack identically
                    target = target + rng.normal(0, 0.04, 3)
                    set_unit_dir(mover, target)

    # 3. Spherical Riemannian gradient descent (unit vectors, exact norm preservation!)
    mover_list = sorted(movers)
    norms = {n: float(np.linalg.norm(orig_vecs[n])) for n in vecs}
    units = {n: (vecs[n] / norms[n] if norms[n] > 1e-10 else vecs[n].copy()) for n in vecs}
    orig_units = {n: (orig_vecs[n] / norms[n] if norms[n] > 1e-10 else orig_vecs[n].copy()) for n in vecs}

    def want_yang(name):
        # Preserve original yang/yin polarity of trigram so trigram never changes!
        return orig_tri[name] in ('QIAN', 'ZHEN', 'LI', 'DUI')

    # Check if any directional pair has SAME original polarity (both yang or both yin)
    same_pol_dirs = []
    for a, b in dir_constraints:
        if want_yang(a) == want_yang(b):
            same_pol_dirs.append((a, b, orig_tri[a], orig_tri[b]))
    if same_pol_dirs:
        print(f"  [POLARITY NOTICE] {len(same_pol_dirs)} directional pairs share initial trigram polarity:")
        for x in same_pol_dirs[:20]:
            print("   ", x)

    # Trigram polarity soft-lock: only enforce original polarity on a mover if NOT forced to flip
    # by a same-polarity directional pair with a frozen/yang partner.
    pol_flexible = set()
    for a, b, ta, tb in same_pol_dirs:
        if a not in frozen and b in frozen:
            pol_flexible.add(a)
        elif b not in frozen and a in frozen:
            pol_flexible.add(b)
        elif b not in frozen:
            pol_flexible.add(b)
    # Also check PROFOUND vs SHALLOW, etc.: let's see if any contrary pair shares polarity
    for a, b, k in comp_constraints:
        if want_yang(a) == want_yang(b):
            # Can still be 90° with same x-sign (via y, z)! No need to flip polarity!
            pass

    for step in range(450):
        lr = 0.08 / (1.0 + step * 0.012)
        grads = {}
        for u in mover_list:
            if norms[u] < 1e-10:
                continue
            vu = units[u]
            g = np.zeros(3)

            for other, mode, w in node_edges[u]:
                vo = units[other]
                dot = float(np.clip(np.dot(vu, vo), -1.0, 1.0))
                ang = math.degrees(math.acos(dot))

                if mode == 'syn':
                    # Want angle <= 18° (hard <= 28°)
                    if ang > 14.0:
                        pen = (ang - 14.0) / 20.0
                        if ang > 25.0:
                            pen *= 4.0
                        g += w * pen * vo
                elif mode == 'comp':
                    # Want angle in [84°, 96°], hard [70°, 110°]
                    target_cos = 0.0  # 90°
                    if ang < 85.0 or ang > 95.0:
                        err = dot - target_cos  # positive -> too close, push away from vo; negative -> too far, pull toward vo
                        scale = 1.0 if 78.0 <= ang <= 102.0 else 3.5
                        g += -w * scale * err * vo
                elif mode == 'dir':
                    # Want angle in [172°, 178.5°] (clean antiparallel directional reversal)
                    if ang < 174.0:
                        pen = (174.0 - ang) / 25.0
                        if ang < 155.0:
                            pen *= 3.5
                        g += -w * pen * vo
                    elif ang > 179.5:
                        # Avoid exact collinearity singularity
                        g += 0.2 * rng.normal(0, 0.1, 3)
                elif mode == 'acute45':
                    # Want SHORT-SHALLOW in [25°, 50°]
                    if ang > 48.0:
                        g += w * ((ang - 48.0) / 30.0) * vo
                    elif ang < 20.0:
                        g += -w * ((20.0 - ang) / 30.0) * vo

            # Mild anchor pull toward original direction (very light for directional movers)
            has_dir = any(m == 'dir' for _, m, _ in node_edges[u])
            g += (0.03 if has_dir else 0.12) * orig_units[u]

            # Preserve trigram polarity (x sign / y tiebreak) with margin unless in pol_flexible
            if u not in pol_flexible:
                cur_vec = vu * norms[u]
                if want_yang(u):
                    if cur_vec[0] < 0.22 and not (abs(cur_vec[0]) <= 0.18 and cur_vec[1] > 0.05):
                        g[0] += 8.0
                else:
                    if cur_vec[0] > -0.22 and not (abs(cur_vec[0]) <= 0.18 and cur_vec[1] < -0.05):
                        g[0] -= 8.0

            # Project gradient onto tangent plane of unit sphere at vu
            g_tan = g - np.dot(g, vu) * vu
            gn = np.linalg.norm(g_tan)
            if gn > 1.0:
                g_tan = g_tan / gn
            grads[u] = g_tan

        for u, g_tan in grads.items():
            nv = units[u] + lr * g_tan
            nv /= np.linalg.norm(nv)
            units[u] = nv

    # Commit solved unit vectors back to `vecs` (exact norm preserved, rounded to 4dp)
    for u in mover_list:
        if norms[u] > 1e-10:
            vecs[u] = np.round(units[u] * norms[u], 4)

    # Rotate function cores rigidly by Rodrigues(orig_vec -> new_vec)
    for u in mover_list:
        if u not in new_names:
            fcore = funcs[u][:3]
            if np.linalg.norm(fcore) > 1e-10:
                funcs[u][:3] = np.round(rodrigues_rotate(fcore, orig_vecs[u], vecs[u]), 4)

    # 7. Evaluate post-solve quality across EVERY single constraint!
    print("\n" + "=" * 72)
    print("  POST-SOLVE DIAGNOSTICS")
    print("=" * 72)

    # Check directional domain_sim and angles
    dir_angles = []
    dir_bad = []
    dir_low_dsim = []
    for a, b in dir_constraints:
        ang = ang3(vecs[a], vecs[b])
        ds = dsim4(domains[a], domains[b])
        dir_angles.append(ang)
        if ang < 140.0:
            dir_bad.append((a, b, ang, ds))
        if ds <= 0.50:
            dir_low_dsim.append((a, b, ang, ds))

    # Check complement angles by kind
    comp_by_kind = defaultdict(list)
    comp_bad = []
    for a, b, kind in comp_constraints:
        ang = ang3(vecs[a], vecs[b])
        comp_by_kind[kind].append(ang)
        if ang < 60.0 or ang > 120.0:
            comp_bad.append((a, b, kind, ang))

    # Check synonym angles
    syn_bad = []
    for a, b in syn_constraints:
        ang = ang3(vecs[a], vecs[b])
        if ang > 30.0:
            syn_bad.append((a, b, ang))

    # Check trigram shifts
    tri_shifts = []
    for u in mover_list:
        if u in new_names:
            continue
        nt = compute_trigram(np.concatenate([vecs[u], domains[u]]))
        if nt != orig_tri[u]:
            tri_shifts.append((u, orig_tri[u], nt, ang3(orig_vecs[u], vecs[u])))

    print(f"  Directional (n={len(dir_angles)}): mean={np.mean(dir_angles):.2f}° med={np.median(dir_angles):.2f}° min={np.min(dir_angles):.2f}° max={np.max(dir_angles):.2f}°  bad(<140°)={len(dir_bad)}  low_dsim(<=0.5)={len(dir_low_dsim)}")
    for k in ('contrary', 'either_or', 'converse', 'orthogonal'):
        arr = comp_by_kind[k]
        if arr:
            print(f"  {k:12s} (n={len(arr):3d}): mean={np.mean(arr):.2f}° med={np.median(arr):.2f}° min={np.min(arr):.2f}° max={np.max(arr):.2f}°")
    print(f"  Complement violations (outside 60-120°): {len(comp_bad)}")
    print(f"  Synonym violations (>30°):               {len(syn_bad)}")
    print(f"  Trigram shifts (existing movers):        {len(tri_shifts)}")

    if dir_bad:
        print("\n  Directional < 140°:")
        for x in sorted(dir_bad, key=lambda t: t[2]):
            print(f"    {x[0]:16s} <-> {x[1]:16s} ang={x[2]:6.2f}° dsim={x[3]:.3f}")
    if dir_low_dsim:
        print("\n  Directional domain_sim <= 0.50:")
        for x in sorted(dir_low_dsim, key=lambda t: t[3]):
            print(f"    {x[0]:16s} <-> {x[1]:16s} ang={x[2]:6.2f}° dsim={x[3]:.3f}")
    if comp_bad:
        print("\n  Complement outside 60-120°:")
        for x in comp_bad:
            print(f"    {x[0]:16s} <-> {x[1]:16s} ({x[2]}) ang={x[3]:6.2f}°")
    if syn_bad:
        print("\n  Synonyms > 30°:")
        for x in sorted(syn_bad, key=lambda t: -t[2]):
            print(f"    {x[0]:16s} <-> {x[1]:16s} ang={x[2]:6.2f}°")
    if tri_shifts:
        print("\n  Trigram shifts:")
        for x in tri_shifts[:25]:
            print(f"    {x[0]:16s} {x[1]:4s} -> {x[2]:4s} (moved {x[3]:.1f}°)")

    # Print the vertical & canonical showcase pairs!
    print("\n  === VERTICAL & LYONS/CRUSE SHOWCASE PAIRS ===")
    showcase = [
        ('UP', 'DOWN'), ('TALL', 'DEEP'), ('HIGH', 'LOW'), ('TALL', 'SHORT'),
        ('DEEP', 'SHALLOW'), ('PROFOUND', 'SHALLOW'), ('LONG', 'SHORT'), ('SHORT', 'SHALLOW'),
        ('ABOVE', 'BELOW'), ('OVER', 'UNDER'), ('TOP', 'BOTTOM'),
        ('RISE', 'FALL'), ('ASCEND', 'DESCEND'), ('ALTITUDE', 'DEPTH'),
        ('PEAK', 'PIT'), ('SUMMIT', 'VALLEY'), ('ZENITH', 'CHASM'),
        ('NORTH', 'SOUTH'), ('EAST', 'WEST'), ('NORTH', 'EAST'),
        ('LEFT', 'RIGHT'), ('FRONT', 'BACK'), ('FORWARD', 'BACKWARD'),
        ('IN', 'OUT'), ('INSIDE', 'OUTSIDE'), ('ENTER', 'EXIT'), ('COME', 'GO'), ('ARRIVE', 'DEPART'),
        ('HOT', 'COLD'), ('WARM', 'COOL'), ('BIG', 'SMALL'), ('WIDE', 'NARROW'), ('THICK', 'THIN'), ('RICH', 'POOR'),
        ('ALIVE', 'DEAD'), ('LIFE', 'DEATH'), ('TRUE', 'FALSE'), ('TRUTH', 'FALSEHOOD'), ('YES', 'NO'), ('AWAKE', 'ASLEEP'),
        ('BUY', 'SELL'), ('GIVE', 'TAKE'), ('LEND', 'BORROW'), ('PARENT', 'CHILD'), ('TEACHER', 'STUDENT'), ('BEFORE', 'AFTER'), ('PAST', 'FUTURE'),
    ]
    for a, b in showcase:
        pk = pkey(a, b)
        k = kept_classified[pk][1] if pk in kept_classified else 'unlinked'
        rt = kept_classified[pk][0] if pk in kept_classified else 'NONE'
        old_a = ang3(orig_vecs[a], orig_vecs[b]) if (a in concepts and b in concepts) else float('nan')
        new_a = ang3(vecs[a], vecs[b])
        ds = dsim4(domains[a], domains[b])
        old_s = f"{old_a:5.1f}°" if not math.isnan(old_a) else "  NEW "
        print(f"    {a:10s} <-> {b:10s}  {rt:10s} [{k:11s}]  {old_s} -> {new_a:5.1f}°  (dsim={ds:.2f})")

    if not apply:
        print("\n  [DRY RUN COMPLETE — DB untouched]")
        conn.close()
        return

    # 8. APPLY TO DATABASE
    print("\n  APPLYING MIGRATION TO", db_path)

    # 8a. Add opposition_kind column to relations if absent
    cols = {r[1] for r in conn.execute("PRAGMA table_info(relations)")}
    if 'opposition_kind' not in cols:
        conn.execute("ALTER TABLE relations ADD COLUMN opposition_kind TEXT NOT NULL DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_relations_kind ON relations(opposition_kind)")

    # Recreate v_relations view to expose opposition_kind
    conn.execute("DROP VIEW IF EXISTS v_relations")
    conn.execute("""
        CREATE VIEW v_relations AS
        SELECT
            r.id,
            c1.name AS concept1,
            c2.name AS concept2,
            r.rel_type,
            r.opposition_kind,
            r.angle_4d,
            r.angle_8d,
            r.session
        FROM relations r
        JOIN concepts c1 ON r.concept1_id = c1.id
        JOIN concepts c2 ON r.concept2_id = c2.id
    """)

    # 8b. Insert 22 new canonical Lyons/Cruse concepts
    SESSION_NUM = 140
    for nc in NEW_CONCEPTS:
        name = nc['name']
        v = vecs[name]
        d = domains[name]
        fn = funcs[name]
        tri = compute_trigram(np.concatenate([v, d]))
        cur = conn.execute("""
            INSERT INTO concepts (name, w, x, y, z, e, f, g, h,
                                  fx, fy, fz, fe, ff, fg, fh,
                                  level, description, hexagram_ref, trigram, pos, session)
            VALUES (?, 1.0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
        """, (
            name,
            round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4),
            round(float(d[0]), 4), round(float(d[1]), 4), round(float(d[2]), 4), round(float(d[3]), 4),
            round(float(fn[0]), 4), round(float(fn[1]), 4), round(float(fn[2]), 4),
            round(float(fn[3]), 4), round(float(fn[4]), 4), round(float(fn[5]), 4), round(float(fn[6]), 4),
            nc['level'], nc['description'], tri, nc['pos'], SESSION_NUM
        ))
        cid = cur.lastrowid
        name_to_id[name] = cid
        id_to_name[cid] = name
        for al in nc.get('aliases', ()):
            conn.execute("INSERT INTO aliases (alias, concept_id) VALUES (?, ?)", (al, cid))

    # 8c. Update moved existing concepts
    updated_concepts = 0
    for u in mover_list:
        if u in new_names:
            continue
        if ang3(orig_vecs[u], vecs[u]) < 1e-4:
            continue
        v = vecs[u]
        d = domains[u]
        fn = funcs[u]
        tri = compute_trigram(np.concatenate([v, d]))
        conn.execute("""
            UPDATE concepts SET
                x=?, y=?, z=?,
                fx=?, fy=?, fz=?,
                trigram=?, updated_at=datetime('now')
            WHERE name=?
        """, (
            round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4),
            round(float(fn[0]), 4), round(float(fn[1]), 4), round(float(fn[2]), 4),
            tri, u
        ))
        updated_concepts += 1

    # 8d. Prune filler / mislabeled complement & opposition edges
    prune_ids = [p[0] for p in pruned]
    # Also remove duplicate reverse edge for promoted pairs (e.g. WEAK-STRONG duplicate)
    for rid, n1, n2, t1, t2 in dup_rel_ids:
        if pkey(n1, n2) in kept_classified:
            prune_ids.append(rid)
    for rid in prune_ids:
        conn.execute("DELETE FROM relations WHERE id=?", (rid,))

    # 8e. Update or insert all kept/promoted/new classified relations
    for pk, (target_rt, kind, existing) in kept_classified.items():
        a, b = pk
        id1, id2 = name_to_id[a], name_to_id[b]
        a4 = round(ang3(vecs[a], vecs[b]), 4)
        a8 = round(ang7(np.concatenate([vecs[a], domains[a]]), np.concatenate([vecs[b], domains[b]])), 4)
        if existing is not None:
            conn.execute("""
                UPDATE relations SET rel_type=?, opposition_kind=?, angle_4d=?, angle_8d=?, updated_at=datetime('now')
                WHERE id=?
            """, (target_rt, kind, a4, a8, existing['id']))
        else:
            conn.execute("""
                INSERT INTO relations (concept1_id, concept2_id, rel_type, opposition_kind, angle_4d, angle_8d, session)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (id1, id2, target_rt, kind, a4, a8, SESSION_NUM))

    # 8f. Insert affinity edges for new concepts
    for nc in NEW_CONCEPTS:
        a = nc['name']
        for b, rt in nc.get('extra_rels', ()):
            pk = pkey(a, b)
            if pk in kept_classified:
                continue
            id1, id2 = name_to_id[a], name_to_id[b]
            a4 = round(ang3(vecs[a], vecs[b]), 4)
            a8 = round(ang7(np.concatenate([vecs[a], domains[a]]), np.concatenate([vecs[b], domains[b]])), 4)
            conn.execute("""
                INSERT OR IGNORE INTO relations (concept1_id, concept2_id, rel_type, opposition_kind, angle_4d, angle_8d, session)
                VALUES (?, ?, ?, '', ?, ?, ?)
            """, (id1, id2, rt, a4, a8, SESSION_NUM))

    # 8g. Refresh ALL stored angle_4d and angle_8d across the entire relations table (fixes all 247 stale angles!)
    refreshed = 0
    for r in conn.execute("SELECT id, concept1_id, concept2_id, angle_4d, angle_8d FROM relations").fetchall():
        n1, n2 = id_to_name[r['concept1_id']], id_to_name[r['concept2_id']]
        a4 = round(ang3(vecs[n1], vecs[n2]), 4)
        a8 = round(ang7(np.concatenate([vecs[n1], domains[n1]]), np.concatenate([vecs[n2], domains[n2]])), 4)
        if abs(a4 - r['angle_4d']) > 1e-4 or abs(a8 - r['angle_8d']) > 1e-4:
            conn.execute("UPDATE relations SET angle_4d=?, angle_8d=? WHERE id=?", (a4, a8, r['id']))
            refreshed += 1

    conn.commit()
    print(f"  Updated existing concepts:    {updated_concepts}")
    print(f"  Added new concepts:           {len(NEW_CONCEPTS)}")
    print(f"  Pruned relations:             {len(prune_ids)}")
    print(f"  Refreshed stale angles:       {refreshed}")

    if report_path:
        summary = {
            'concepts_before': len(concepts),
            'concepts_after': len(concepts) + len(NEW_CONCEPTS),
            'new_concepts': [c['name'] for c in NEW_CONCEPTS],
            'updated_existing_concepts': updated_concepts,
            'pruned_count': len(prune_ids),
            'promoted_from_adjacent': len(promoted_from_adj),
            'newly_linked_existing': len(newly_linked_existing),
            'newly_linked_new': len(newly_linked_new_concepts),
            'refreshed_stale_angles': refreshed,
            'kind_counts': dict(sorted(kind_counts.items())),
            'dir_bad': dir_bad,
            'dir_low_dsim': dir_low_dsim,
            'comp_bad': comp_bad,
            'syn_bad': syn_bad,
            'tri_shifts': tri_shifts,
        }
        with open(report_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"  Wrote report -> {report_path}")

    conn.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--report', default=None)
    args = ap.parse_args()
    run_sort(args.db, apply=args.apply and not args.dry_run, report_path=args.report)
