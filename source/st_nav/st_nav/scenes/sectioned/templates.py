"""Predefined pole arrangements (fixed geometric templates).

A family is a fixed list of pole centres (x, y) relative to the centre of the pole section (x along the corridor, +y
left) plus the transforms that may produce variants: "mirror" (y -> -y) and "reverse" (x -> -x, the arrangement met
from the other end). Transforms that reproduce an earlier variant's pole set are dropped, so every listed variant is a
distinct geometry. The pole count is fixed by the family.

Design (m; corridor 1.5 wide, R = 0.227, pole radius 0.04, inflated pole radius rho = 0.267; robot-centre band
|y| <= B = 0.523). A pole at lateral y blocks the robot-centre interval [y - rho, y + rho] (0.534 of the 1.046 band), so
at least three distinct lateral levels are needed to close every straight lane robustly. Outer poles at |y| = 0.39 leave
0.32 m to the wall, less than the robot diameter (0.354): unambiguously closed. All other gaps are >= 0.50 m, above
2R = 0.454 (unambiguously open). Validation: tools/sectioned_layouts.py (report in Navigation/layouts/sectioned_v2).

  zigzag    alternating sides with decreasing amplitude (+0.39, -0.10, +0.10, -0.39), dx = 0.55: closes both wall lanes
            and the centre; the shortest path weaves (38 cm deviation). The symmetric +-a zigzag cannot do this in a
            1.5 m corridor: every straight lane is closed only for a in [0.256, 0.267], where the pole-wall gap (0.45 m)
            is passable by the real robot but forbidden by the safety margin and the weave is ~1 cm.
  diagonal  four poles on a line from -0.39 to +0.39, dx = 0.6: a fence the robot crosses between two poles.
  triangle  apex (0, 0) on the centre line, base (+-0.39) 0.6 m behind: pass the apex on one side, then go back through
            the 0.70 m central gap. Closes the axial lanes and the wall bypass, but a 27 deg oblique straight line
            through it remains (3.8 cm margin): fails the strict straight-traversal criterion. "reverse": base first.
  row       two poles side by side at +-0.13 (transverse gate): closes the centre but leaves a straight lane along each
            wall; any single transverse row leaves a straight lane through its open gap (all poles share one x).
            Default probability 0 (open decision).
"""
from __future__ import annotations

import numpy as np

FAMILIES = {
    "zigzag": {"points": ((-0.825, 0.39), (-0.275, -0.10), (0.275, 0.10), (0.825, -0.39)),
               "transforms": ("base", "mirror", "reverse")},
    "diagonal": {"points": ((-0.9, -0.39), (-0.3, -0.13), (0.3, 0.13), (0.9, 0.39)),
                 "transforms": ("base", "mirror", "reverse")},
    "triangle": {"points": ((-0.3, 0.0), (0.3, 0.39), (0.3, -0.39)), "transforms": ("base", "mirror", "reverse")},
    "row": {"points": ((0.0, 0.13), (0.0, -0.13)), "transforms": ("base", "mirror", "reverse")},
}


def _apply(points: np.ndarray, t: str) -> np.ndarray:
    p = points.copy()
    if t in ("mirror", "mirror_reverse"):
        p[:, 1] *= -1
    if t in ("reverse", "mirror_reverse"):
        p[:, 0] *= -1
    return p


def _canon(p: np.ndarray) -> tuple:
    return tuple(sorted(tuple(np.round(q, 6) + 0.0) for q in p))


def variants(family: str, families: dict | None = None) -> dict:
    """variant name -> (P, 2) pole centres, distinct geometries only, in a fixed order."""
    fam = (families or FAMILIES)[family]
    base = np.asarray(fam["points"], float)
    out, seen = {}, set()
    for t in fam["transforms"]:
        p = _apply(base, t)
        c = _canon(p)
        if c not in seen:
            seen.add(c)
            out[t] = p
    return out


def all_variants(families: dict | None = None) -> list:
    """[(family, variant, points)] for every distinct variant of every family."""
    fams = families or FAMILIES
    return [(f, v, p) for f in fams for v, p in variants(f, fams).items()]
