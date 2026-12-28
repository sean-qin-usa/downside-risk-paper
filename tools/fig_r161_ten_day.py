# fig_r161_ten_day.py -- the figure of results note Section 81: how often each ten-day 2.5% quantile is breached, by where
# the evening of the forecast stands relative to the firm's report. Reads the rows saved by r161 and writes the
# figure and the numbers in it to results/paper/diagnostics/r161/. Nothing is estimated.
# Usage: python tools/fig_r161_ten_day.py
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r161")
T = np.load(os.path.join(UD, "r161rows.npz")); R = T["R"].astype(float); cls, ahead, since = T["cls"], T["ahead"], T["since"]; LI = 0
x = list(range(-10, 0)) + list(range(0, 30)); sel = [(cls == 0) & (ahead == -k) for k in range(-10, 0)] + [(cls != 0) & (since == k) for k in range(30)]
S = {"GARCH-t": [100 * float((R <= T["G10"][:, LI])[m].mean()) for m in sel], "the model": [100 * float((R <= T["M10"][:, LI])[m].mean()) for m in sel], "the model's probability for GARCH-t": [100 * float(T["pG"][:, LI][m].mean()) for m in sel]}
json.dump({"level": 0.025, "evening, trading days from the report (negative: the report is that many days ahead; 0: the evening of the reaction day)": x, "breached, pct": {k: [round(v, 3) for v in S[k]] for k in ("GARCH-t", "the model")}, "the model's probability that GARCH-t is breached, mean, pct": [round(v, 3) for v in S["the model's probability for GARCH-t"]], "windows": [int(m.sum()) for m in sel]}, open(os.path.join(OUTD, "by_evening.json"), "w"), indent=1)
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(6.4, 3.5)); xb, xa = np.array(x[:10]), np.array(x[10:]) + 1   # a gap at the report
for xs, sl in ((xb, slice(0, 10)), (xa, slice(10, 40))):
    ax.plot(xs, S["the model's probability for GARCH-t"][sl], color=BLUE, lw=1.2, ls=(0, (4, 2)), zorder=2)
    ax.plot(xs, S["GARCH-t"][sl], color=BLUE, lw=2, marker="o", ms=3.5, zorder=3)
    ax.plot(xs, S["the model"][sl], color=ORANGE, lw=2, marker="s", ms=3.5, zorder=3)
ax.axhline(2.5, color=MUTED, lw=0.8, ls=":", zorder=1); ax.axvline(0, color=MUTED, lw=0.8, zorder=1); ax.text(0.3, 8.75, "report", color=MUTED, fontsize=8, va="top")
ax.text(-10, 8.25, "GARCH-t", color=INK, fontsize=9, va="bottom"); ax.text(-10, 3.25, "the model", color=INK, fontsize=9, va="bottom"); ax.text(5.5, 0.72, "dashed: what the model says GARCH-t's rate should be", color=INK, fontsize=8, va="bottom")
ax.set_xlim(-10.8, 31); ax.set_ylim(0, 9); ax.set_yticks([0, 2.5, 5, 7.5]); ax.set_yticklabels(["0", "2.5%", "5%", "7.5%"]); ax.set_xticks([-10, -5, -1, 1, 6, 11, 16, 21, 26, 30]); ax.set_xticklabels(["10", "5", "1", "0", "5", "10", "15", "20", "25", "29"])
ax.set_xlabel("trading days until the report                    trading days since the report                    ".rstrip() , labelpad=4); ax.set_ylabel("ten-day 2.5% quantile breached"); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "ten_day_by_evening.pdf")); fig.savefig(os.path.join(OUTD, "ten_day_by_evening.png"), dpi=200); print("wrote the figure and by_evening.json")
