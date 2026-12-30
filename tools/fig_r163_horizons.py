# fig_r163_horizons.py -- the figure of the horizon section: what the schedule does to an H-day quantile, for H from 1 to 44
# trading days. Left: how often the 2.5% quantile is breached in the windows that hold a report, for GARCH-t (the
# formula's number, written before the horizons were scored, and the data) and for the variance-sum rule with the
# schedule. Right: the share of that rule's gain that is kept when the date is guessed (the formula and the data)
# and when a one-day VaR is scaled by root H. Reads results/paper/diagnostics/r163/law.json and universe.json; the
# one-day points are from Sections 34, 47 and 59 of the results note. Nothing is estimated.
# Usage: python tools/fig_r163_horizons.py
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r163"); LAW = json.load(open(os.path.join(OUTD, "law.json"))); U = json.load(open(os.path.join(OUTD, "universe.json")))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"; LV = "level 2.5%"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
KB = "breached in windows that hold a report, pct: the formula F(q / root V) with the one-day shape; draws of the sum; draws with the multiple lognormal across firms"
hl = [r["H"] for r in LAW["rows"]]; law_b = [r[LV][KB][1] for r in LAW["rows"]]; law_k = [r[LV]["share of the gain kept when the date is guessed, pct"] for r in LAW["rows"]]
hs = [2, 3, 5, 10, 15, 22, 44]; D = {h: U["H %d" % h][LV] for h in hs}; g = [D[h]["breached, pct: all windows, A, B, C"]["Gv"][1] for h in hs]; m = [D[h]["breached, pct: all windows, A, B, C"]["Mv"][1] for h in hs]
kept = [D[h]["share of Mv's gain kept when the date is guessed (Mgv), pct"] for h in hs]; KF = "fall in H-day quantile loss against Gv, pct of its loss (Diebold-Mariano)"; root = [100 * D[h][KF]["Ms"][0] / D[h][KF]["Mv"][0] for h in hs]
H1 = {"GARCH-t": 22.27, "the model": 2.54, "kept": 67.0}   # one day: results note Sections 34, 47 and 59
json.dump({"level": 0.025, "horizons": [1] + hs, "breached in windows that hold a report, pct": {"the formula, GARCH-t": dict(zip(hl, law_b)), "GARCH-t (variance sum; one day: its VaR)": [H1["GARCH-t"]] + g, "the model (variance-sum rule; one day: its VaR)": [H1["the model"]] + m},
           "share of the gain kept, pct": {"the date guessed, the formula": dict(zip(hl, law_k)), "the date guessed": [H1["kept"]] + kept, "one-day VaR times root H": [100.0] + [round(x, 1) for x in root]}}, open(os.path.join(OUTD, "by_horizon.json"), "w"), indent=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.1)); xt = [1, 2, 3, 5, 10, 22, 44]
a1.set_yscale("log"); a1.axhline(2.5, color=MUTED, lw=0.8, ls=":"); a1.plot(hl, law_b, color=BLUE, lw=1.2, ls=(0, (4, 2)), zorder=2); a1.plot([1] + hs, [H1["GARCH-t"]] + g, color=BLUE, lw=0, marker="o", ms=5, zorder=3); a1.plot([1] + hs, [H1["the model"]] + m, color=ORANGE, lw=2, marker="s", ms=4, zorder=3)
a1.set_yticks([2.5, 5, 10, 20]); a1.set_yticklabels(["2.5%", "5%", "10%", "20%"]); a1.minorticks_off(); a1.set_ylim(1.8, 30); a1.set_title("Breached in windows that hold a report", fontsize=9, loc="left", color=INK); a1.text(2.6, 17.5, "GARCH-t (dashed: the formula)", color=INK, fontsize=8); a1.text(2.6, 2.95, "the model", color=INK, fontsize=8)
a2.axhline(100, color=MUTED, lw=0.8, ls=":"); a2.axhline(0, color=MUTED, lw=0.6); a2.plot(hl, law_k, color=ORANGE, lw=1.2, ls=(0, (4, 2)), zorder=2); a2.plot([1] + hs, [H1["kept"]] + kept, color=ORANGE, lw=0, marker="s", ms=5, zorder=3); a2.plot([1] + hs, [100.0] + root, color=BLUE, lw=2, marker="o", ms=4, zorder=3)
a2.set_ylim(-85, 118); a2.set_yticks([-50, 0, 50, 100]); a2.set_yticklabels(["-50%", "0", "50%", "100%"]); a2.set_title("Share of the model's gain kept", fontsize=9, loc="left", color=INK); a2.text(5.2, 74, "date guessed\n(dashed: the formula)", color=INK, fontsize=8, va="top"); a2.text(2.4, -6, "one-day VaR\ntimes root H", color=INK, fontsize=8, va="top")
for a_ in (a1, a2): a_.set_xscale("log"); a_.set_xticks(xt); a_.set_xticklabels([str(x) for x in xt]); a_.minorticks_off(); a_.set_xlim(0.85, 52); a_.set_xlabel("horizon, trading days"); a_.grid(axis="y", color=GRID, lw=0.6); a_.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUTD, "by_horizon.pdf")); fig.savefig(os.path.join(OUTD, "by_horizon.png"), dpi=200); print("wrote by_horizon.pdf, .png and .json")
