"""DES03 figures from out/accept_summary.json, out/population_summary.json, out/accept/*.npz (matplotlib)."""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom as G  # noqa: E402
from study import COMBOS, L_GRID, RHO_GRID  # noqa: E402

OUT = os.path.join(HERE, "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
acc = {c["id"]: c for c in json.load(open(os.path.join(OUT, "accept_summary.json")))["combos"]}
pop = {r["id"]: r for r in json.load(open(os.path.join(OUT, "population_summary.json")))} \
    if os.path.exists(os.path.join(OUT, "population_summary.json")) else {}


def cid(L, rho):
    return f"L{L:.1f}_N{G.n_poles(rho, L)}"


# 1) acceptance heatmaps (L x rho) for C6 depths 0 / 1 / 2 cm
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, d in zip(axes, ("0.00", "0.01", "0.02")):
    M = np.array([[100 * acc[cid(L, r)]["acceptance_by_C6_depth"][d] for r in RHO_GRID] for L in L_GRID])
    im = ax.imshow(M, cmap="viridis", origin="lower", aspect="auto", vmin=0, vmax=max(20, M.max()))
    for i, L in enumerate(L_GRID):
        for j, r in enumerate(RHO_GRID):
            ax.text(j, i, f"{M[i, j]:.1f} %\nN={G.n_poles(r, L)}", ha="center", va="center", fontsize=7,
                    color="w" if M[i, j] < 0.6 * M.max() else "k")
    ax.set_xticks(range(len(RHO_GRID)))
    ax.set_xticklabels([f"{r}" for r in RHO_GRID])
    ax.set_yticks(range(len(L_GRID)))
    ax.set_yticklabels([f"{L} m" for L in L_GRID])
    ax.set_xlabel("pole density rho (poles / m)")
    ax.set_ylabel("pole-section length L")
    b = 100 * acc["L2.2_N4"]["acceptance_by_C6_depth"][d]
    ax.set_title(f"acceptance, C6 blocking depth > {float(d) * 100:.0f} cm\n(baseline 2.2 m / 4 poles: {b:.2f} %)", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_acceptance_heatmaps.png"), dpi=130)
plt.close(fig)

# 2) rejection breakdown (stacked) per combination
ids = [c["id"] for c in COMBOS]
keys = ("C2", "C6", "C3_no_path", "C3_bottleneck", "C4_pocket", "C4_area")
fig, ax = plt.subplots(figsize=(15, 4.2))
bot = np.zeros(len(ids))
for k, col in zip(keys, ("#8c564b", "#d62728", "#1f77b4", "#17becf", "#ff7f0e", "#bcbd22")):
    v = np.array([acc[i]["rejection_share"][k] for i in ids])
    ax.bar(ids, v, bottom=bot, color=col, label=k)
    bot += v
ax.bar(ids, [acc[i]["acceptance"] for i in ids], bottom=bot, color="#2ca02c", label="accepted")
ax.set_xticks(range(len(ids)))
ax.set_xticklabels(ids, rotation=70, fontsize=7)
ax.set_ylabel("share of candidates (sequential: first failed constraint)")
ax.legend(ncol=7, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_rejections.png"), dpi=130)
plt.close(fig)


# 3) representative accepted layouts with reference paths, inflated poles, c-space, start regions
def panel(ax, L, pts, title, paths=True):
    pts = np.asarray(pts)
    r = G.evaluate(L, len(pts), pts, full=True)
    x0, x1 = G.section(L)
    ax.add_patch(Rectangle((x0, -0.75), L, 1.5, color="#f1f1f1", lw=0, zorder=0))
    ax.plot([0.8, 6.2], [0.75, 0.75], "k", lw=1.2)
    ax.plot([0.8, 6.2], [-0.75, -0.75], "k", lw=1.2)
    gr = r["grid"]
    ax.imshow(~r["free"].T, origin="lower", extent=(gr.xs[0] - 0.005, gr.xs[-1] + 0.005, -0.75, 0.75), cmap="Greys",
              alpha=0.18, aspect="auto", zorder=1)
    P = r["P"]
    ax.scatter(*P[r["ok"] & r["conn"]].T, s=0.6, color="#2ca02c", zorder=2)
    ax.scatter(*P[r["ok"] & ~r["conn"]].T, s=2, color="#ff7f0e", zorder=2)
    for x, y in pts:
        ax.add_patch(Circle((x, y), G.RHO, fill=False, ls="--", lw=0.6, color="#555", zorder=3))
        ax.add_patch(Circle((x, y), G.PR, color="k", zorder=4))
    if paths and r.get("connected"):
        ref = G.reference_paths(L, pts, r["bottleneck"])
        q = ref["shortest"][0]
        ax.plot(q[:, 0], q[:, 1], color="#1f77b4", lw=1.5, zorder=5)
        if "max_clearance" in ref:
            q = ref["max_clearance"][0]
            ax.plot(q[:, 0], q[:, 1], color="#9467bd", lw=1.2, ls="-.", zorder=5)
    if r.get("straight_margin", -1) >= 0:
        ya, yb = r["straight_best"]
        ax.plot([x0, x1], [ya, yb], color="#d62728", lw=1.8, zorder=6)
    ax.set_xlim(0.8, 6.2)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7.5)


reps = ["L2.2_N4", "L2.5_N5", "L3.0_N6", "L3.5_N7", "L4.0_N8", "L3.0_N8"]
fig, axes = plt.subplots(len(reps), 3, figsize=(17, 2.2 * len(reps) + 0.8))
rng = np.random.default_rng(4)
for i, c_id in enumerate(reps):
    c = next(c for c in COMBOS if c["id"] == c_id)
    A = np.load(os.path.join(OUT, "accept", f"{c_id}.npz"))["accepted"]
    for j, k in enumerate(rng.choice(len(A), 3, replace=False)):
        r = G.evaluate(c["L"], c["N"], A[k])
        panel(axes[i, j], c["L"], A[k], f"{c_id} (rho {c['rhos'][0]}): accepted | bottleneck {100 * r['bottleneck']:.1f} cm | "
              f"straight-line blocking {-100 * r['straight_margin']:.1f} cm")
fig.legend(handles=[plt.Line2D([], [], color="#1f77b4", label="shortest safe path"),
                    plt.Line2D([], [], color="#9467bd", ls="-.", label="maximum-clearance path"),
                    plt.Line2D([], [], color="#555", ls="--", label="inflated pole (0.267 m)"),
                    plt.Line2D([], [], marker="o", ls="", ms=3, color="#2ca02c", label="valid pole-section start"),
                    plt.Line2D([], [], marker="o", ls="", ms=3, color="#ff7f0e", label="disconnected start pocket"),
                    plt.Line2D([], [], marker="s", ls="", color="#bbb", label="configuration-space obstacle")],
           loc="lower center", ncol=6, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(FIG, "fig3_accepted_layouts.png"), dpi=120)
plt.close(fig)

# 4) rejected examples (one per constraint)
fig, axes = plt.subplots(2, 3, figsize=(17, 5.4))
ex_src = [("L3.0_N6", "C2"), ("L3.0_N6", "C6"), ("L3.0_N6", "C3_no_path"), ("L3.0_N6", "C3_bottleneck"),
          ("L3.0_N8", "C4_pocket"), ("L2.0_N3", "C6")]
for ax, (c_id, reason) in zip(axes.ravel(), ex_src):
    c = next(c for c in COMBOS if c["id"] == c_id)
    exs = acc[c_id]["examples_rejected"].get(reason) or []
    if not exs:
        ax.axis("off")
        continue
    pts = np.asarray(exs[0])
    r = G.evaluate(c["L"], c["N"], pts)
    extra = {"C2": f"poles overlap (gap {100 * r['pole_gap']:.1f} cm)", "C6": f"straight path (+{100 * r.get('straight_margin', 0):.1f} cm)",
             "C3_no_path": "no safe path", "C3_bottleneck": f"bottleneck {100 * r.get('bottleneck', 0):.1f} cm < 3 cm",
             "C4_pocket": "disconnected start pocket"}[reason]
    panel(ax, c["L"], pts, f"{c_id}: REJECTED {reason}: {extra}")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_rejected_layouts.png"), dpi=120)
plt.close(fig)

if pop:
    # 5) diversity and transferability per combination
    ids_p = [i for i in ids if i in pop]
    met = [("distinct passing-side patterns", lambda r: r["distinct_words"]),
           ("best single route: share of layouts safe", lambda r: r["best_single_coverage"]),
           ("routes needed for 80 % of layouts", lambda r: r["routes_needed"]["80%"] or 400),
           ("mean transfer of shortest paths", lambda r: r["transfer_shortest_mean"]),
           ("exit uncertainty given entry + middle (bits)", lambda r: r["H_exit_given_entry_mid"]),
           ("shortest path length / (L + 0.6 m)", lambda r: r["detour_ratio_median"])]
    fig, axes = plt.subplots(3, 2, figsize=(15, 10))
    for ax, (name, f) in zip(axes.ravel(), met):
        ax.bar(ids_p, [f(pop[i]) for i in ids_p], color=["#d62728" if i == "L2.2_N4" else "#1f77b4" for i in ids_p])
        ax.set_title(name, fontsize=9)
        ax.set_xticks(range(len(ids_p)))
        ax.set_xticklabels(ids_p, rotation=70, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_diversity_transfer.png"), dpi=120)
    plt.close(fig)

    # 6) observability: detection rate by columns, and dense - sparse difference heatmap
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for i in ids_p:
        axes[0].plot(G.COLUMNS, [pop[i]["observability"][str(c)]["detection_rate"] for c in G.COLUMNS],
                     marker="o", lw=2.2 if i == "L2.2_N4" else 0.8, color="#d62728" if i == "L2.2_N4" else None, alpha=0.8)
    axes[0].set_xlabel("horizontal columns (28 deg FoV)")
    axes[0].set_ylabel("poles detected before closest approach")
    axes[0].set_title("detection rate per combination (red: 2.2 m / 4-pole baseline)", fontsize=9)
    axes[0].invert_xaxis()
    for ax, (nm, key) in zip(axes[1:], (("detection rate: 15 - 2 columns", "detection_rate"),
                                        ("median first-detection range (m): 15 - 2 columns", "first_range_m_median"))):
        M = np.array([[(pop[cid(L, r)]["observability"]["15"][key] or 0) - (pop[cid(L, r)]["observability"]["2"][key] or 0)
                       if cid(L, r) in pop else np.nan for r in RHO_GRID] for L in L_GRID])
        im = ax.imshow(M, cmap="magma", origin="lower", aspect="auto")
        for a_ in range(len(L_GRID)):
            for b_ in range(len(RHO_GRID)):
                ax.text(b_, a_, f"{M[a_, b_]:.2f}", ha="center", va="center", fontsize=8, color="w")
        ax.set_xticks(range(len(RHO_GRID)))
        ax.set_xticklabels(RHO_GRID)
        ax.set_yticks(range(len(L_GRID)))
        ax.set_yticklabels(L_GRID)
        ax.set_xlabel("rho (poles / m)")
        ax.set_ylabel("L (m)")
        ax.set_title(nm, fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_observability.png"), dpi=120)
    plt.close(fig)

    # 7) cover curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in ids_p:
        cv = pop[i]["cover_curve"]
        ax.plot(range(1, len(cv) + 1), cv, lw=2.2 if i == "L2.2_N4" else 0.8, color="#d62728" if i == "L2.2_N4" else None,
                label=i if i in ("L2.2_N4", "L3.0_N6", "L3.5_N7", "L4.0_N8", "L1.5_N4") else None)
    ax.set_xlabel("number of routes (greedy, library: random routes + reference paths)")
    ax.set_ylabel("share of layouts crossed safely")
    ax.set_xlim(1, 120)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_cover_curves.png"), dpi=120)
    plt.close(fig)
print("figures ->", FIG)
