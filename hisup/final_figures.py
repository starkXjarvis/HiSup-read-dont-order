"""Paper figures from results/final/table_main.json and executor_compare/sensitivity_hard.json.
Colors: validated default categorical palette, slot 1 blue = installation executor, slot 2 orange = echelon executor."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(BASE, "final"); C = {"inst": "#257de0", "ech": "#f47230"}
NAME = {"inst": "Installation POUT (decentralised)", "ech": "Echelon POUT (Clark-Scarf)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False})

def fig_main():
    rows = json.load(open(os.path.join(OUT, "table_main.json")))
    order = ["Oracle (perfect reading)", "Vote3 qwen3:4b", "Vote3 qwen3:8b", "Single read 4b (T=0.7)", "Single read 8b (T=0.7)",
             "Single read 4b (T=0.2)", "Filter+vote3 4b", "Filter+vote3 1.7b", "Vote3 qwen3:1.7b"]
    order = [m for m in order if any(r["method"] == m for r in rows)]
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(order) + 1.1))
    for k, ex in enumerate(["inst", "ech"]):
        for i, m in enumerate(order):
            r = next(r for r in rows if r["method"] == m and r["executor"] == ex)
            y = len(order) - 1 - i + (0.17 if ex == "inst" else -0.17)
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=C[ex], lw=2, solid_capstyle="round")
            ax.plot(r["vs_pos"], y, "o", ms=8, color=C[ex], mec="white", mew=2, label=NAME[ex] if i == 0 else None)
    ax.axvline(0, color="#666666", lw=1); ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1])
    ax.set_xlabel("Cost vs shared POS, same executor (%) - mean, 95% bootstrap CI")
    ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    n = rows[1]["n"]; ax.set_title("S6-hard: value of reading text, by reader and executor", loc="left", fontsize=10, color="#191919", pad=22)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    fig.tight_layout(); [fig.savefig(os.path.join(OUT, f"fig_main.{e}"), dpi=300) for e in ("png", "pdf")]

def fig_sens():
    rows = json.load(open(os.path.join(BASE, "executor_compare", "sensitivity_hard.json")))
    sets = list(dict.fromkeys(r["setting"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, rd, title in [(axes[0], "perfect", "Perfect reading (oracle)"), (axes[1], "sim_4b", "Simulated 4b-like reading errors")]:
        for ex in ["inst", "ech"]:
            for i, s in enumerate(sets):
                r = next(r for r in rows if r["setting"] == s and r["executor"] == ex and r["reader"] == rd)
                y = len(sets) - 1 - i + (0.15 if ex == "inst" else -0.15)
                ax.plot([0, r["vs_pos_same_exec"]], [y, y], color=C[ex], lw=2, solid_capstyle="round")
                ax.plot(r["vs_pos_same_exec"], y, "o", ms=7, color=C[ex], mec="white", mew=2,
                        label=NAME[ex] if (i == 0 and rd == "perfect") else None)
        ax.axvline(0, color="#666666", lw=1); ax.set_title(title, loc="left", fontsize=9, color="#191919")
        ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True); ax.set_xlabel("Cost vs shared POS (%)")
    axes[0].set_yticks(range(len(sets))); axes[0].set_yticklabels(sets[::-1])
    fig.legend(frameon=False, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); [fig.savefig(os.path.join(OUT, f"fig_sensitivity.{e}"), dpi=300) for e in ("png", "pdf")]

if __name__ == "__main__":
    fig_main(); fig_sens(); print("figures written to", OUT)
