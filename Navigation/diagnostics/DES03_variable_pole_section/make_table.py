"""DES03: comparison table (markdown + csv) from the stage outputs."""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "out")
acc = json.load(open(os.path.join(O, "accept_summary.json")))["combos"]
pop = {r["id"]: r for r in json.load(open(os.path.join(O, "population_summary.json")))}
rows = []
for c in acc:
    p = pop.get(c["id"], {})
    ob = p.get("observability", {})
    kin = p.get("kinematic", {})
    rj = c["rejection_share"]
    rows.append({
        "config": c["id"], "L_m": c["L"], "rho": "/".join(str(r) for r in c["rhos"]), "N": c["N"],
        "candidates": c["candidates"], "accepted": c["counts"]["accepted"],
        "acc_%_depth0": round(100 * c["acceptance_by_C6_depth"]["0.00"], 2),
        "acc_%_depth1": round(100 * c["acceptance_by_C6_depth"]["0.01"], 2),
        "acc_%_depth2": round(100 * c["acceptance_by_C6_depth"]["0.02"], 2),
        "rej_%_C2": round(100 * rj["C2"], 1), "rej_%_C6": round(100 * rj["C6"], 1),
        "rej_%_C3_path": round(100 * rj["C3_no_path"], 1), "rej_%_C3_clear": round(100 * rj["C3_bottleneck"], 1),
        "rej_%_C4": round(100 * (rj["C4_pocket"] + rj["C4_area"]), 2),
        "passage_clear_cm_p5/50/95": "/".join(f"{100 * v:.1f}" for v in (c["bottleneck_q5_25_50_75_95"] or [0] * 5)[::2]) if c["bottleneck_q5_25_50_75_95"] else "",
        "start_area_%_p5/50": "/".join(f"{100 * v:.0f}" for v in (c["pstart_frac_q"] or [0] * 5)[:3:2]) if c["pstart_frac_q"] else "",
        "patterns": p.get("distinct_words", ""), "pattern_bits": p.get("word_entropy_bits", ""),
        "transfer_%": round(100 * p["transfer_shortest_mean"], 2) if p else "",
        "best_route_%": round(100 * p["best_single_coverage"], 1) if p else "",
        "routes_80%": (p["routes_needed"]["80%"] or ">400") if p else "",
        "kin_reach/margin_of_100": f"{kin.get('reached')}/{kin.get('margin_kept')}" if kin else "",
        "det_%_15/5/2": "/".join(f"{100 * ob[k]['detection_rate']:.0f}" for k in ("15", "5", "2")) if ob else "",
        "first_range_m_15/2": f"{ob['15']['first_range_m_median']}/{ob['2']['first_range_m_median']}" if ob else "",
        "cpu_s_per_accepted": round(c["cpu_s_per_accepted"], 2) if c["counts"]["accepted"] else ""})
with open(os.path.join(O, "comparison_table.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
cols = list(rows[0])
md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
for r in rows:
    md += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
open(os.path.join(O, "comparison_table.md"), "w").write(md)
print(md)
