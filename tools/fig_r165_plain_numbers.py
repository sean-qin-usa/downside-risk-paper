# fig_r165_plain_numbers.py -- three figures from numbers already in the results note. Nothing is estimated and no
# row of data is read: the first two are drawn from results/paper/diagnostics/r165/universe.json, the third from
# the note's table of the model's forms on the 1,830 stocks (Sections 34 to 47), in the order in which each adds something.
#   day_by_day            how often the 2.5% VaR is breached on each trading day from ten before a report to twenty after
#   multiple_by_volatility   the reaction day's variance multiple, and the breach rate of a forecast with one multiple
#                         per stock, by fifth of the stock's volatility over its usual level
#   ladder                what each step from GARCH-t to the model adds: the gain in quantile loss, and the breach
#                         rate on reaction days
# Usage: python tools/fig_r165_plain_numbers.py
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r165"); U = json.load(open(os.path.join(OUTD, "universe.json")))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(OUTD, name + ".pdf")); fig.savefig(os.path.join(OUTD, name + ".png"), dpi=200); plt.close(fig)

# 1. day by day
A = U["a. day by day"]; k = np.array(A["days from the reaction day"]); L = A["level 2.5%"]; g = np.array(L["GARCH-t: breached, pct"]); m = np.array(L["the model: breached, pct"]); p = np.array(L["the model's probability that GARCH-t's VaR is breached, mean, pct"])
fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.set_yscale("log"); ax.axhline(2.5, color=MUTED, lw=0.8, ls=":", zorder=1)
ax.plot(k, p, color=BLUE, lw=1.2, ls=(0, (4, 2)), zorder=2); ax.plot(k, g, color=BLUE, lw=2, marker="o", ms=3.5, zorder=3); ax.plot(k, m, color=ORANGE, lw=2, marker="s", ms=3.5, zorder=4)
ax.set_yticks([1.5, 2.5, 5, 10, 20]); ax.set_yticklabels(["1.5%", "2.5%", "5%", "10%", "20%"]); ax.minorticks_off(); ax.set_ylim(1.25, 30); ax.set_xlim(-10.6, 20.6); ax.set_xticks([-10, -5, 0, 5, 10, 15, 20]); ax.set_xticklabels(["10 before", "5 before", "reaction day", "5 after", "10 after", "15 after", "20 after"])
ax.annotate("GARCH-t: %.1f%%" % g[k == 0][0], (0, g[k == 0][0]), (1.2, 21.5), color=INK, fontsize=9, va="center"); ax.annotate("the model: %.1f%%" % m[k == 0][0], (0, m[k == 0][0]), (-7.6, 3.75), color=INK, fontsize=9, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.text(8.5, 1.38, "GARCH-t, days 2 to 10 after: %.2f%%" % g[(k >= 2) & (k <= 10)].mean(), color=INK, fontsize=8, va="bottom"); ax.text(8.5, 6.2, "dashed: what the model says\nGARCH-t's rate should be", color=INK, fontsize=8, va="bottom")
ax.set_ylabel("2.5% VaR breached (log scale)"); ax.set_xlabel("trading day relative to the firm's reaction day"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); save(fig, "day_by_day")

# 2. the multiple by the stock's volatility
C = U["c. the reaction day's multiple by the stock's volatility"]; x = np.arange(5); lab = ["lowest\nfifth", "2", "3", "4", "highest\nfifth"]; B = C["breached by fifth, pct, level 2.5%"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
a1.plot(x, C["the model's multiple the same way (sum of v over sum of h), by fifth"], color=ORANGE, lw=2, marker="s", ms=4, label="the model"); a1.plot(x, C["realized multiple, sum of squared demeaned returns over sum of h, by fifth"], color=INK, lw=0, marker="o", ms=5, label="realized")
a1.set_ylim(0, 17); a1.set_title("Reaction-day variance multiple", fontsize=9, loc="left", color=INK); a1.legend(frameon=False, fontsize=8, loc="lower left")
a2.axhline(2.5, color=MUTED, lw=0.8, ls=":"); a2.plot(x, B["two multiples per stock"], color=BLUE, lw=2, marker="o", ms=4, label="one multiple per stock"); a2.plot(x, B["the model"], color=ORANGE, lw=2, marker="s", ms=4, label="the model"); a2.set_ylim(0, 7.5); a2.set_yticks([0, 2.5, 5, 7.5]); a2.set_yticklabels(["0", "2.5%", "5%", "7.5%"]); a2.set_title("2.5% VaR breached on reaction days", fontsize=9, loc="left", color=INK); a2.legend(frameon=False, fontsize=8, loc="lower left")
for a_ in (a1, a2): a_.set_xticks(x); a_.set_xticklabels(lab); a_.set_xlabel("stock's ordinary variance over its usual level"); a_.grid(axis="y", color=GRID, lw=0.6); a_.set_axisbelow(True)
save(fig, "multiple_by_volatility")

# 3. the ladder (the forms of the model on the 1,830 stocks, results note Sections 34 to 47)
steps = ["GARCH-t", "two multiples, all stocks", "two multiples per stock", "the firm's own level", "the model"]; gain = [0.0, 7.31, 7.80, 8.24, 8.42]; rate = [22.3, 5.3, 4.9, 3.7, 2.5]; yy = np.arange(5)[::-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
a1.barh(yy[1:], gain[1:], height=0.6, color=BLUE, zorder=3)
for i in range(1, 5): a1.text(gain[i] + 0.15, yy[i], "%.2f%%" % gain[i], ha="left", va="center", fontsize=8, color=INK)
a1.set_xlim(0, 10.4); a1.set_xticks([0, 2, 4, 6, 8]); a1.set_xticklabels(["0", "2%", "4%", "6%", "8%"]); a1.set_title("Fall in quantile loss", fontsize=9, loc="left", color=INK); a1.set_yticks(yy); a1.set_yticklabels(steps, color=INK)
a2.axvline(2.5, color=MUTED, lw=0.8, ls=":", zorder=1); a2.barh(yy, rate, height=0.6, color=[MUTED] + [ORANGE] * 4, zorder=3)
for i in range(5): a2.text(rate[i] + 0.4, yy[i], "%.1f%%" % rate[i], ha="left", va="center", fontsize=8, color=INK)
a2.set_xlim(0, 27); a2.set_xticks([2.5, 10, 20]); a2.set_xticklabels(["2.5%", "10%", "20%"]); a2.set_title("Breached on reaction days", fontsize=9, loc="left", color=INK)
for a_ in (a1, a2): a_.grid(axis="x", color=GRID, lw=0.6); a_.set_axisbelow(True); a_.tick_params(axis="y", length=0)
save(fig, "ladder"); print("wrote day_by_day, multiple_by_volatility and ladder to results/paper/diagnostics/r165/")
