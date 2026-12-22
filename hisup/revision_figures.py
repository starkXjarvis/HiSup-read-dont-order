"""Figures for the revised manuscript (Fig2: readers, fixed vs tuned view; Fig3: sensitivity)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "revision")
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else R
C = {"inst": "#257de0", "ech": "#f47230"}; MK = {"inst": "o", "ech": "s"}
NAME = {"inst": "Installation POUT", "ech": "Echelon POUT"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#333333"})

def fig_readers():
    rows = json.load(open(os.path.join(R, "table_readers.json")))
    order = ["Oracle (perfect reading)", "Vote3 qwen3:4b", "Vote3 qwen3:8b", "Single read 4b (T=0.2)", "Single read 4b (T=0.7)",
             "Single read 8b (T=0.7)", "Vote3 gemma3:4b", "Rule-based reader", "Filter+Vote3 1.7b", "Vote3 qwen3:1.7b"]
    lab = {"Oracle (perfect reading)": "Oracle (perfect reading)", "Vote3 qwen3:4b": "Vote3 qwen3:4b", "Vote3 qwen3:8b": "Vote3 qwen3:8b",
           "Single read 4b (T=0.2)": "Single read 4b, T=0.2", "Single read 4b (T=0.7)": "Single read 4b, T=0.7",
           "Single read 8b (T=0.7)": "Single read 8b, T=0.7", "Vote3 gemma3:4b": "Vote3 gemma3:4b", "Rule-based reader": "Rule-based reader",
           "Filter+Vote3 1.7b": "Filter + Vote3 1.7b", "Vote3 qwen3:1.7b": "Vote3 qwen3:1.7b"}
    have = [(m, "hard") for m in order if any(r["method"] == m and r["scen"] == "hard" and r["seeds"] == "100-159" for r in rows)]
    have += [(m, "para") for m in ["Vote3 qwen3:4b", "Rule-based reader"] if any(r["method"] == m and r["scen"] == "para" for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 0.42 * len(have) + 1.1), sharey=True)
    for ax, view, title in zip(axes, ["fixed", "tuned"], ["Fixed view (identical parameters)", "Tuned view (own parameters)"]):
        for i, (m, sc) in enumerate(have):
            for j, ex in enumerate(["inst", "ech"]):
                r = [x for x in rows if x["method"] == m and x["scen"] == sc and x["seeds"] == "100-159" and x["executor"] == ex and x["view"] == view][0]
                y = i + (-0.17 if ex == "inst" else 0.17)
                ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=C[ex], lw=1.6, solid_capstyle="round")
                ax.plot(r["vs_ref"], y, MK[ex], color=C[ex], ms=6, mec="white", mew=1.2, label=NAME[ex] if i == 0 else None)
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        npara = sum(1 for _, sc in have if sc == "para")
        if npara: ax.axhline(len(have) - npara - 0.5, color="#bbbbbb", lw=0.7, ls=(0, (3, 3)))
        ax.set_title(title, fontsize=9, color="#333333", loc="left")
        ax.set_xlabel("Cost change vs. no text (%)")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(have))); axes[0].set_yticklabels([lab[m] + (" (new wording)" if sc == "para" else "") for m, sc in have]); axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUTDIR, "Fig2.pdf")); fig.savefig(os.path.join(OUTDIR, "Fig2.png"), dpi=200)

def fig_sens():
    rows = json.load(open(os.path.join(R, "sensitivity_v2.json")))
    sets = list(dict.fromkeys(r["setting"] for r in rows))
    short = {s: s.replace("base (b/h=2, ship 2, sd 1.5)", "Base").replace("ship lead", "Shipping lead").replace("demand noise sd 3", "Demand noise σ=3") for s in sets}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.9), sharey=True)
    for ax, view, title in zip(axes, ["fixed", "own"], ["Fixed view (identical parameters)", "Tuned view (own parameters)"]):
        for i, s in enumerate(sets):
            for ex in ["inst", "ech"]:
                for rd, fill in [("perfect", True), ("sim_4b", False)]:
                    r = [x for x in rows if x["setting"] == s and x["executor"] == ex and x["reader"] == rd and x["view"] == view][0]
                    y = i + (-0.2 if ex == "inst" else 0.2) + (-0.07 if fill else 0.07)
                    ax.plot(r["vs_none_pct"], y, MK[ex], ms=6, color=C[ex], mfc=C[ex] if fill else "white", mew=1.3,
                            label=(NAME[ex] + (", perfect" if fill else ", simulated 4B")) if i == 0 else None)
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.set_title(title, fontsize=9, color="#333333", loc="left"); ax.set_xlabel("Cost change vs. no text (%)")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(sets))); axes[0].set_yticklabels([short[s] for s in sets]); axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(OUTDIR, "Fig3.pdf")); fig.savefig(os.path.join(OUTDIR, "Fig3.png"), dpi=200)

if __name__ == "__main__":
    fig_readers(); fig_sens(); print("ok")
