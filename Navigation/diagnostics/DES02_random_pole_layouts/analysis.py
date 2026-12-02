"""DES02 analysis and figures (scratchpad): C6 robustness margin, C3 breakdown, kinematic rollouts, observability,
route transfer, near-duplicate distances, constraint examples, gallery."""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["x", "--n", "1"]
sys.path.insert(0, HERE)
import study as S  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

OUT = os.path.join(HERE, "out")
res = json.load(open(os.path.join(OUT, "candidates.json")))
summ = json.load(open(os.path.join(OUT, "summary.json")))
by = {k: [r for r in res if r["kind"] == k] for k in ("B1", "B2", "zigzag", "zigzag+mirror")}
A = {k: [r for r in v if r.get("accept_zone")] for k, v in by.items()}
report = {}

# ---- C6 robustness margin: acceptance vs required blocking depth delta (zone window)
deltas = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
report["acceptance_vs_C6_margin"] = {}
for k in by:
    base = [r for r in by[k] if r.get("C2") and r.get("C3") and r.get("C4")]
    report["acceptance_vs_C6_margin"][k] = {
        f"{d:.2f}": round(sum(r.get("straight_zone_margin", 1) < -d for r in base) / len(by[k]), 4) for d in deltas}
report["zigzag_bank_exact_straight_path_share"] = round(1 - np.mean([r["C6_zone"] for r in by["zigzag"]]), 3)

# ---- C3 breakdown among C6-zone passers
for k in ("B1", "B2"):
    z = [r for r in by[k] if r.get("C6_zone")]
    report[f"{k}_C3_breakdown_among_C6"] = {
        "n": len(z), "not_connected": sum(not r["connected"] for r in z),
        "connected_bottleneck_below_3cm": sum(r["connected"] and r["bottleneck"] < 0.03 for r in z),
        "C4_reject_after_C3": sum(r["C3"] and not r["C4"] for r in z),
        "pocket_after_C3": sum(r["C3"] and r["pocket"] for r in z),
        "pstart_below_25pct_after_C3": sum(r["C3"] and r["pstart_frac"] < 0.25 for r in z)}

# ---- kinematic rollouts (pure pursuit, env action limits, wheel saturation, 5 Hz)
rng = np.random.default_rng(1)
report["kinematic"] = {}
for k in ("B1", "B2", "zigzag"):
    pick = [A[k][i] for i in rng.choice(len(A[k]), min(300, len(A[k])), replace=False)]
    kr = [S.kinematic_rollout(r["pts"]) for r in pick]
    kr = [x for x in kr if x]
    mc = np.array([x["min_clearance_beyond_footprint"] for x in kr])
    report["kinematic"][k] = {"layouts": len(kr), "reached": int(sum(x["reached"] for x in kr)),
                              "min_clearance_ge_margin_0.05": int((mc >= 0.05).sum()),
                              "min_clearance_p5_median": [round(float(np.percentile(mc, 5)), 3), round(float(np.median(mc)), 3)],
                              "time_s_median_max": [round(float(np.median([x["time_s"] for x in kr])), 1),
                                                    round(float(max(x["time_s"] for x in kr)), 1)]}

# ---- observability: first detection before closest approach, per pole, along the layout's shortest path
cols = (15, 5, 4, 3, 2)
report["observability"] = {}
for k in ("B1", "zigzag"):
    pick = [A[k][i] for i in rng.choice(len(A[k]), min(300, len(A[k])), replace=False)]
    never = {c: [] for c in cols}
    lead = {c: [] for c in cols}
    for r in pick:
        ob = S.observability(r["pts"], r["path"], cols)
        for c in cols:
            v = ob[c]["lead_m"]
            never[c] += [x is None for x in v]
            lead[c] += [x for x in v if x is not None]
    report["observability"][k] = {str(c): {"poles_never_hit_before_closest": round(float(np.mean(never[c])), 3),
                                           "lead_m_median": round(float(np.median(lead[c])), 2) if lead[c] else None} for c in cols}

# ---- route transfer matrix (80 layouts)
def transfer(Lk, n=80):
    sub = [Lk[i] for i in np.random.default_rng(2).choice(len(Lk), n, replace=False)]
    C = S.coverage([r["path"] for r in sub], [r["pts"] for r in sub])
    o = np.argsort([r["word"] for r in sub], kind="stable")
    return C[np.ix_(o, o)], [sub[i]["word"] for i in o]


TM = {k: transfer(A[k]) for k in ("B1", "zigzag+mirror")}

# ---- near-duplicate distances (min over the 24 pole correspondences of the mean pole distance)
def nn_dist(L):
    L = np.asarray(L)
    perms = np.array(list(itertools.permutations(range(4))))
    best = np.full(len(L), np.inf)
    for i in range(len(L)):
        Q = L[:, perms]                                        # (M, 24, 4, 2)
        d = np.hypot(*(Q - L[i][None, None]).transpose(3, 0, 1, 2)).mean(-1).min(-1)
        d[i] = np.inf
        best[i] = d.min()
    return best


nnd = nn_dist([r["pts"] for r in A["B1"]])
report["B1_nearest_neighbour_mean_pole_distance_m"] = {"p5": round(float(np.percentile(nnd, 5)), 3),
                                                       "median": round(float(np.median(nnd)), 3),
                                                       "below_5cm": round(float((nnd < 0.05).mean()), 3)}
json.dump(report, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
print(json.dumps(report, indent=1))


# ================================================================ figures
def base_ax(ax, xlim=(1.6, 5.4)):
    ax.add_patch(Rectangle((S.SX0, -0.75), S.SX1 - S.SX0, 1.5, color="#f4f4f4", lw=0, zorder=0))
    ax.plot(xlim, [0.75, 0.75], "k", lw=1.3)
    ax.plot(xlim, [-0.75, -0.75], "k", lw=1.3)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_full(ax, pts, title):
    r = S.evaluate(pts, full=True)
    base_ax(ax)
    if "free" in r:
        F = r["free"]
        ax.imshow(~F.T, origin="lower", extent=S.EXT, cmap="Greys", alpha=0.18, aspect="auto", zorder=1)
        ax.set_aspect("equal")
        P, ok, conn = r["P"], r["ok"], r["conn"]
        ax.scatter(*P[ok & conn].T, s=1.2, color="#2ca02c", zorder=2)
        ax.scatter(*P[ok & ~conn].T, s=3, color="#ff7f0e", zorder=2)
    for x, y in pts:
        ax.add_patch(Circle((x, y), S.RHO, fill=False, ls="--", lw=0.7, color="#555", zorder=3))
        ax.add_patch(Circle((x, y), S.PR, color="k", zorder=4))
    if r.get("path"):
        q = np.asarray(r["path"])
        ax.plot(q[:, 0], q[:, 1], color="#1f77b4", lw=1.6, zorder=5)
    zx0, zx1 = r["zone"]
    if r.get("straight_zone_margin", -1) >= 0:
        ya, yb = r["straight_zone_best"]
        ax.plot([zx0, zx1], [ya, yb], color="#d62728", lw=1.8, zorder=6)
    elif r.get("straight_section_margin", -1) >= 0:
        ya, yb = r["straight_section_best"]
        ax.plot([S.SX0, S.SX1], [ya, yb], color="#d62728", lw=1.8, zorder=6)
    ax.set_title(title, fontsize=7.5)
    return r


def find(kind, pred, k=1):
    out = [r for r in by[kind] if pred(r)]
    return out[:k]


ex = []
for r in [A["B1"][i] for i in (0, 7, 21)]:
    ex.append((r["pts"], f"ACCEPTED | route {r['word']} | bottleneck {100 * r['bottleneck']:.1f} cm | P-start {100 * r['pstart_frac']:.0f} %"))
r = find("B1", lambda r: not r["C2"])[0]
ex.append((r["pts"], f"REJECT C2: poles overlap / touch (gap {100 * r['pole_gap_min']:.1f} cm)"))
r = find("B1", lambda r: r.get("C2") and not r["C6_section"])[0]
ex.append((r["pts"], f"REJECT C6: straight path (margin +{100 * r['straight_section_margin']:.1f} cm)"))
r = find("B1", lambda r: r.get("C6_zone") and not r.get("connected", True))[0]
ex.append((r["pts"], "REJECT C3: no collision-free path (R = 0.227 m)"))
r = find("B1", lambda r: r.get("C6_zone") and r.get("connected") and r["bottleneck"] < 0.03)[0]
ex.append((r["pts"], f"REJECT C3: bottleneck {100 * r['bottleneck']:.1f} cm < 3 cm"))
pk = find("B1", lambda r: r.get("C6_zone") and r.get("C3") and r["pocket"])
pk = pk[0] if pk else find("B2", lambda r: r.get("C6_zone") and r.get("C3") and r["pocket"])[0]
ex.append((pk["pts"], "REJECT C4: start pocket (orange) not connected to A / B"))
fig, axes = plt.subplots(4, 2, figsize=(13, 10.5))
for ax, (pts, t) in zip(axes.ravel(), ex):
    draw_full(ax, np.asarray(pts), t)
fig.legend(handles=[plt.Line2D([], [], color="#1f77b4", label="shortest safe path (robot centre)"),
                    plt.Line2D([], [], color="#555", ls="--", label="inflated pole: R + pole radius = 0.267 m"),
                    plt.Line2D([], [], color="#d62728", label="collision-free straight robot-centre path"),
                    plt.Line2D([], [], marker="s", ls="", color="#bbb", label="configuration-space obstacle (grey)"),
                    plt.Line2D([], [], marker="o", ls="", ms=3, color="#2ca02c", label="valid pole-section start (>= 7 cm, connected)"),
                    plt.Line2D([], [], marker="o", ls="", ms=3, color="#ff7f0e", label="start-clear but disconnected (pocket)")],
           loc="lower center", ncol=3, fontsize=8)
fig.suptitle("Independent uniform placement (|y| <= 0.68 m): accepted and rejected examples; light grey: pole section 2.2 m", fontsize=10)
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig(os.path.join(OUT, "fig1_constraints.png"), dpi=140)
plt.close(fig)

# gallery with the NAV18 memorized route
mem = S.memorized()["NAV18"][0]
fig, axes = plt.subplots(5, 4, figsize=(15, 9.5))
rows = [("zigzag", "current: zigzag bank")] + [("B1", "proposed random")] * 4
for i, (k, lab) in enumerate(rows):
    pool = A[k]
    pick = [pool[j] for j in np.random.default_rng(10 + i).choice(len(pool), 4, replace=False)]
    for j, r in enumerate(pick):
        ax = axes[i, j]
        base_ax(ax, (1.9, 5.1))
        P = np.asarray(r["pts"])
        for x, y in P:
            ax.add_patch(Circle((x, y), S.RHO, fill=False, ls="--", lw=0.6, color="#777"))
            ax.add_patch(Circle((x, y), S.PR, color="k"))
        q = np.asarray(r["path"])
        ax.plot(q[:, 0], q[:, 1], color="#1f77b4", lw=1.5)
        safe = (np.hypot(mem[:, None, 0] - P[None, :, 0], mem[:, None, 1] - P[None, :, 1]).min() - S.PR) >= S.R
        ax.plot(mem[:, 0], mem[:, 1], ls="--", lw=1, color="#2ca02c" if safe else "#d62728")
        ax.set_title(f"{lab} | {r['word']}", fontsize=7.5)
fig.legend(handles=[plt.Line2D([], [], color="#1f77b4", label="shortest safe path"),
                    plt.Line2D([], [], color="#2ca02c", ls="--", label="NAV18 memorized crossing: safe here"),
                    plt.Line2D([], [], color="#d62728", ls="--", label="NAV18 memorized crossing: violates margin")],
           loc="lower center", ncol=3, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "fig2_gallery.png"), dpi=130)
plt.close(fig)

# diversity: cover curves, word distribution, entry vs exit
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for k, c in (("zigzag", "#7f7f7f"), ("zigzag+mirror", "#9467bd"), ("B1", "#1f77b4"), ("B2", "#ff7f0e")):
    cv = summ[k]["accept_zone_population"]["cover_curve"]
    axes[0].plot(range(1, len(cv) + 1), cv, color=c, label=f"{k} ({summ[k]['accept_zone_population']['routes_needed']['80%']} routes for 80 %)")
axes[0].set_xlabel("number of memorized routes (greedy)")
axes[0].set_ylabel("share of layouts crossed safely")
axes[0].set_xlim(1, 60)
axes[0].legend(fontsize=7)
axes[0].set_title("How many fixed routes solve the population?", fontsize=9)
from collections import Counter  # noqa: E402
words = sorted({w for k in ("B1", "zigzag+mirror") for w in (r["word"] for r in A[k])})
for off, (k, c) in enumerate((("zigzag+mirror", "#9467bd"), ("B1", "#1f77b4"))):
    cnt = Counter(r["word"] for r in A[k])
    tot = sum(cnt.values())
    axes[1].bar(np.arange(len(words)) + 0.4 * off, [cnt[w] / tot for w in words], width=0.4, color=c, label=k)
axes[1].set_xticks(np.arange(len(words)) + 0.2)
axes[1].set_xticklabels(words, rotation=90, fontsize=7)
axes[1].legend(fontsize=7)
axes[1].set_title("Passing side per pole (sorted by x) of the shortest path", fontsize=9)
for k, c in (("zigzag+mirror", "#9467bd"), ("B1", "#1f77b4")):
    Y = np.array([r["station_y"] for r in A[k]])
    axes[2].scatter(Y[:, 0], Y[:, 2], s=3, alpha=0.35, color=c, label=k)
axes[2].set_xlabel("path y at x = 2.7 m (section entry)")
axes[2].set_ylabel("path y at x = 4.3 m (section exit)")
axes[2].legend(fontsize=7)
axes[2].set_title("Is the exit decision predictable from the entry?", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_diversity.png"), dpi=130)
plt.close(fig)

# transfer matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, k in zip(axes, ("zigzag+mirror", "B1")):
    C, w = TM[k]
    ax.imshow(C, cmap="Greens", interpolation="nearest")
    ax.set_title(f"{k}: route of layout i (row) safe in layout j (column)\nmean {C.mean():.3f}", fontsize=9)
    ax.set_xlabel("layout j (sorted by route word)")
    ax.set_ylabel("route of layout i")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_transfer.png"), dpi=120)
plt.close(fig)

# observability
fig, ax = plt.subplots(figsize=(7, 3.6))
for off, (k, c) in enumerate((("zigzag", "#7f7f7f"), ("B1", "#1f77b4"))):
    v = [report["observability"][k][str(cc)]["poles_never_hit_before_closest"] for cc in cols]
    ax.bar(np.arange(len(cols)) + 0.4 * off, v, width=0.4, color=c, label=k)
ax.set_xticks(np.arange(len(cols)) + 0.2)
ax.set_xticklabels([f"{c} columns" for c in cols])
ax.set_ylabel("share of poles never hit before closest approach")
ax.set_title("Horizontal-plane LiDAR columns (28 deg FoV) along the shortest path", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_observability.png"), dpi=130)
plt.close(fig)
print("figures ->", OUT)
