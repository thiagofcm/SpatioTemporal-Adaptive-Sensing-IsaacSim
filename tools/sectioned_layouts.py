#!/usr/bin/env python3
"""Simplified sectioned corridor (st_nav.scenes.sectioned): validate every structural configuration (each distinct
pole-arrangement variant in both section orders), check the per-episode sampler, draw the gallery and write the report.
Kit-free (numpy, scipy, torch CPU, matplotlib); no simulator.

    python tools/sectioned_layouts.py [--out Navigation/layouts/sectioned_v2]          # 4-section corridor (NAV06-NAV13)
    python tools/sectioned_layouts.py --section_lengths 2.4 2.2 2.4 --out Navigation/layouts/sectioned_v3
                                                                                       # empty A | poles | empty B

Output: <out>/layouts.json (configuration + digest, one record per structural configuration, sampler check),
<out>/gallery/<family>.png (every variant, both orders, same scale), <out>/gallery/overview.png, <out>/README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "st_nav"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

from st_nav.scenes.sectioned.config import LayoutCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import (LayoutKey, build_geometry, enumerate_keys, episode_key,  # noqa: E402
                                              key_probabilities, sample_episodes)
from st_nav.scenes.sectioned.templates import FAMILIES, all_variants  # noqa: E402
from st_nav.scenes.sectioned.validate import validate  # noqa: E402

SCALE = 1.45          # inches per metre, every panel
COL = {"wall": "#3a3f47", "pole": "#111111", "infl": "#e8a0a0", "path": "#1f6fd1", "walls_path": "#8a8f98",
       "start": "#2e9e5b", "goal": "#c2410c", "zone_pole": "#f2a33a", "zone_free": "#9fd8b0", "lane": "#b5179e",
       "text": "#22262c", "muted": "#6b7280", "bad": "#d62728"}


def draw(ax, cfg: LayoutCfg, rec: dict):
    g = build_geometry(LayoutKey(rec["order"], rec["family"], rec["variant"]), cfg)
    cx = rec.get("_complexity")
    L, W, th = cfg.length, cfg.width, cfg.wall_thickness
    R, rho = cfg.effective_radius, cfg.pole_inflated_radius
    interior = Rectangle((0, -W / 2), L, W, transform=ax.transData)
    for b in g.boxes:
        ax.add_patch(FancyBboxPatch((b[0] - b[2], b[1] - b[3]), 2 * b[2], 2 * b[3], boxstyle=f"round,pad={R},rounding_size={R}",
                                    color=COL["infl"], alpha=0.35, lw=0, zorder=1)).set_clip_path(interior)
        ax.add_patch(Rectangle((b[0] - b[2], b[1] - b[3]), 2 * b[2], 2 * b[3], color=COL["wall"], lw=0, zorder=3))
    for p in g.poles:
        ax.add_patch(Circle(p[:2], rho, color=COL["infl"], alpha=0.35, lw=0, zorder=1)).set_clip_path(interior)
        ax.add_patch(Circle(p[:2], p[2], color=COL["pole"], zorder=5))
    if len(cfg.section_lengths) == 3:
        names = ["empty A", "poles", "empty B"]
    else:
        names = ["start", "poles" if rec["order"] == "poles_first" else "empty",
                 "empty" if rec["order"] == "poles_first" else "poles", "goal"]
    for k, (x0, x1) in enumerate(cfg.section_bounds):
        if k:
            ax.plot([x0, x0], [-W / 2, W / 2], ":", color=COL["muted"], lw=0.8, zorder=2)
        ax.text((x0 + x1) / 2, W / 2 + th + 0.04, f"S{k + 1} · {names[k]}", ha="center", va="bottom", fontsize=7,
                color=COL["muted"])
    for reg, col in ((cfg.start_region, COL["start"]), (cfg.goal_region, COL["goal"])):
        ax.plot([reg[0], reg[1]], [reg[2], reg[3]], "-", color=col, lw=2.5, alpha=0.5, zorder=4, solid_capstyle="butt")
    sc = cfg.start_center
    ax.add_patch(Circle(sc, cfg.footprint_radius, fill=False, color=COL["start"], lw=1.2, zorder=6))
    ax.add_patch(Circle(sc, R, fill=False, color=COL["start"], lw=0.7, ls="--", zorder=6))
    ax.arrow(sc[0], sc[1], 0.22, 0, width=0.006, head_width=0.05, color=COL["start"], zorder=6, length_includes_head=True)
    ax.add_patch(Circle(cfg.goal_center, cfg.goal_tolerance, fill=False, color=COL["goal"], lw=1.0, zorder=6))
    m = rec.get("metrics", {})
    if cx is not None:
        wp, pp = cx["walls_only"]["path"], cx["with_poles"]["path"]
        ax.plot(wp[:, 0], wp[:, 1], "--", color=COL["walls_path"], lw=1.1, zorder=6)
        ax.plot(pp[:, 0], pp[:, 1], "-", color=COL["path"], lw=1.6, zorder=7)
        x0, x1 = cx["arrangement_window"]
        if cx["straight_exists"]:
            ax.plot([x0, x1], cx["straight_best"], "-", color=COL["lane"], lw=1.0, zorder=7)
        if cx["axial_exists"]:
            ax.plot([x0, x1], [cx["axial_best_y"]] * 2, ":", color=COL["lane"], lw=1.3, zorder=7)
        yb = -W / 2 - th - 0.10
        a, b = cx["pole_zone"]
        z0 = cfg.section_bounds[0 if len(cfg.section_lengths) == 3 else 1][0]
        ax.add_patch(Rectangle((z0, yb), cfg.section_bounds[2][1] - z0, 0.06,
                               color=COL["zone_free"], lw=0))
        ax.add_patch(Rectangle((a, yb), b - a, 0.06, color=COL["zone_pole"], lw=0))
    ax.set_xlim(-th - 0.05, L + th + 0.05)
    ax.set_ylim(-W / 2 - th - 0.14, W / 2 + th + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    title = f"{rec['id']}   ({rec['n_poles']} poles)"
    if not rec["valid"]:
        title += "   REJECTED"
        sub = "; ".join(rec["reasons"])
    else:
        ok = "meets all requirements" if m["meets_requirements"] else \
            "fails: " + ", ".join(k for k, v in m["criteria"].items() if not v)
        title += f"   [{ok}]"
        sub = (f"straight traversal {m['straight_margin'] * 100:+.1f} cm"
               + (f" ({m['straight_angle_deg']:+.0f} deg)" if m["straight_margin"] >= 0 else "")
               + f" · axial lanes {m['axial_lane_width'] * 100:.0f} cm · wall bypass "
               + ("none" if m["bypass_margin"] is None else f"{m['bypass_margin'] * 100:+.1f} cm")
               + f" · deviation {m['pole_deviation'] * 100:.1f} cm · +{m['pole_extra_length'] * 100:.1f} cm path"
               + f" · bottleneck +{m['bottleneck_margin'] * 100:.1f} cm · min open gap {rec['min_gap_m']['open']:.2f} m"
               + f" · tortuosity {m['tortuosity']:.3f}")
    if rec["warnings"]:
        sub += " · " + "; ".join(rec["warnings"])
    sub = textwrap.fill(sub, int((L + 0.4) * SCALE * 15))
    nl = sub.count("\n") + 1
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4 + 9 * nl), textcoords="offset points",
                fontsize=9.5, color=COL["text"] if rec["valid"] else COL["bad"], va="bottom", ha="left", fontweight="bold")
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 2), textcoords="offset points", fontsize=7.2,
                color=COL["muted"], va="bottom", ha="left", linespacing=1.15)


def page(cfg, recs, path, title):
    th = cfg.wall_thickness
    xr, yr = cfg.length + 2 * th + 0.1, cfg.width + 2 * th + 0.34
    head, foot, top, left = 0.62, 0.75, 0.55, 0.25
    fw, ph = xr * SCALE + 2 * left, yr * SCALE + head
    fh = top + ph * len(recs) + foot
    fig = plt.figure(figsize=(fw, fh))
    fig.text(left / fw, 1 - 0.18 / fh, title, ha="left", va="top", fontsize=12, color=COL["text"])
    for k, rec in enumerate(recs):
        ax = fig.add_axes((left / fw, (fh - top - ph * (k + 1)) / fh, xr * SCALE / fw, yr * SCALE / fh))
        draw(ax, cfg, rec)
    fig.text(left / fw, 0.06 / fh,
             "grey: walls · black: poles (8 cm) · pink: obstacles inflated by R = 0.227 m (the robot centre must stay "
             "outside)\ngreen: start positions (lateral segment), footprint 0.177 m (dashed: R) · orange: goal "
             "positions, goal tolerance\nblue: shortest path · grey dashed: shortest path without poles · magenta: "
             "best straight traversal (solid) / axial lane (dotted), drawn only when one exists\nbar below the corridor: "
             f"pole zone (orange) within the intermediate sections (green) · scale {SCALE} in/m",
             fontsize=7, color=COL["muted"], ha="left", va="bottom", linespacing=1.4)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def sampler_check(cfg: LayoutCfg, n: int = 100_000) -> dict:
    """Empirical frequencies of the per-episode sampler vs the configured probabilities; determinism."""
    seeds = torch.arange(n, dtype=torch.int64) * 7919 + 12345
    d1, d2 = sample_episodes(cfg, seeds), sample_episodes(cfg, seeds)
    same = all(torch.equal(d1[k], d2[k]) for k in ("family_index", "variant_index", "poles_first", "start", "goal", "poles"))
    counts = {}
    for i in range(n):
        k = episode_key(d1, i).id
        counts[k] = counts.get(k, 0) + 1
    exp = key_probabilities(cfg)
    return {"n": n, "deterministic": same, "max_abs_freq_error": max(abs(counts.get(k, 0) / n - p) for k, p in exp.items()),
            "unexpected_keys": sorted(set(counts) - set(exp)),
            "start_y_range": [round(float(d1["start"][:, 1].min()), 4), round(float(d1["start"][:, 1].max()), 4)],
            "goal_y_range": [round(float(d1["goal"][:, 1].min()), 4), round(float(d1["goal"][:, 1].max()), 4)],
            "start_yaw_deg_range": [round(math.degrees(float(d1["start"][:, 2].min())), 3),
                                    round(math.degrees(float(d1["start"][:, 2].max())), 3)],
            "probabilities": exp}


def write_report(out, cfg, doc):
    recs = doc["records"]
    lines = ["# Simplified sectioned corridor: structural configurations (generated)", "",
             f"Generated by `tools/sectioned_layouts.py` (`st_nav.scenes.sectioned`, cfg digest `{doc['cfg_digest']}`). "
             "Geometric validation only (disc robot, R = 0.227 m); dynamics and sensing are evaluated in simulation.", "",
             f"Corridor {cfg.length:g} m x {cfg.width:g} m, sections {', '.join(f'{s:g}' for s in cfg.section_lengths)} m; "
             f"poles d = {2 * cfg.pole_radius:g} m, h = {cfg.pole_height:g} m; start x = {cfg.start_x:g} m, "
             f"y in {list(cfg.start_y)}; goal x = {cfg.length - cfg.goal_x_from_end:g} m, y in {list(cfg.goal_y)}.", "",
             "| configuration | poles | P | valid | requirements | straight [cm] | axial lanes [cm] | bypass [cm] | "
             "deviation [cm] | extra path [cm] | bottleneck [cm] | tortuosity |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        m = r.get("metrics")
        if not m:
            lines.append(f"| {r['id']} | {r['n_poles']} | {r['probability']:.4f} | no: {', '.join(r['reasons'])} | | | | | | | | |")
            continue
        req = "all met" if m["meets_requirements"] else "fails " + ", ".join(k for k, v in m["criteria"].items() if not v)
        st = f"{m['straight_margin'] * 100:+.1f}" + (f" ({m['straight_angle_deg']:+.0f} deg)" if m["straight_margin"] >= 0 else "")
        lines.append(f"| {r['id']} | {r['n_poles']} | {r['probability']:.4f} | yes | {req} | {st} | "
                     f"{m['axial_lane_width'] * 100:.0f} | {m['bypass_margin'] * 100:+.1f} | {m['pole_deviation'] * 100:.1f} | "
                     f"{m['pole_extra_length'] * 100:.1f} | {m['bottleneck_margin'] * 100:+.1f} | {m['tortuosity']:.3f} |")
    act = [r for r in recs if r["active"]]
    sc = doc["sampler_check"]
    no = len(cfg.orders)
    lines += ["", f"Structural configurations: {len(recs)} enumerated ({len(recs) // no} distinct arrangements x {no} "
              f"section order(s)), "
              f"{sum(r['valid'] for r in recs)} valid, {sum(r['valid'] and r['metrics']['meets_requirements'] for r in recs)} "
              f"meet every requirement; {len(act)} active (probability > 0).", "",
              f"Sampler check ({sc['n']} episode seeds): deterministic = {sc['deterministic']}, max |frequency - "
              f"probability| = {sc['max_abs_freq_error']:.4f}, start y {sc['start_y_range']}, goal y {sc['goal_y_range']}, "
              f"start yaw [deg] {sc['start_yaw_deg_range']}.", "",
              "Gallery: " + ", ".join(f"`gallery/{f}.png`" for f in FAMILIES) + ", `gallery/overview.png`."]
    open(os.path.join(out, "README.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "Navigation", "layouts", "sectioned_v2"))
    ap.add_argument("--section_lengths", type=float, nargs="+", default=None,
                    help="3 (empty A, poles, empty B) or 4 values; default: LayoutCfg (4-section corridor)")
    a = ap.parse_args()
    cfg = LayoutCfg() if a.section_lengths is None else LayoutCfg(section_lengths=tuple(a.section_lengths))
    os.makedirs(os.path.join(a.out, "gallery"), exist_ok=True)
    recs = []
    for f, v, _ in all_variants():
        for o in cfg.orders:
            recs.append(validate(build_geometry(LayoutKey(o, f, v), cfg)))
            print(recs[-1]["id"], recs[-1]["valid"], recs[-1].get("metrics", {}).get("meets_requirements"), flush=True)
    probs = dict(cfg.family_probs)
    for f in FAMILIES:
        rs = [r for r in recs if r["family"] == f]
        page(cfg, rs, os.path.join(a.out, "gallery", f"{f}.png"),
             f"{f}: {len(rs) // len(cfg.orders)} distinct variant(s) x {len(cfg.orders)} section order(s)   "
             f"(P(family) = {probs.get(f, 0):.3f})")
    over = [r for r in recs if r["order"] == cfg.orders[0] and r["variant"] == "base"]
    page(cfg, over, os.path.join(a.out, "gallery", "overview.png"), f"All pole families (base variant, {cfg.orders[0]})")
    sc = sampler_check(cfg)
    active = {k.id for k in enumerate_keys(cfg)}
    doc = {"format": "st_nav.sectioned_layouts/2", "cfg": cfg.to_dict(), "cfg_digest": cfg.digest(),
           "templates": {f: {"points": [list(p) for p in d["points"]], "transforms": list(d["transforms"])}
                         for f, d in FAMILIES.items()},
           "records": [{**{k: v for k, v in r.items() if k != "_complexity"}, "active": r["id"] in active,
                        "probability": sc["probabilities"].get(r["id"], 0.0)} for r in recs],
           "sampler_check": sc}
    json.dump(doc, open(os.path.join(a.out, "layouts.json"), "w"), indent=1)
    write_report(a.out, cfg, doc)
    print("done", flush=True)


if __name__ == "__main__":
    main()
