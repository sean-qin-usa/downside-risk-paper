# r128: the published designs of r119 with the announcement variance of r127, against the model of r127.
#
# r123 gave the asymmetric CAViaR and the one-factor score-driven design the announcement clock of r122 and scored
# them against the model of r122. r127 has since added a common level and a scale term to that clock, which removed
# the model's shortfall on reaction days. A comparison between a model that has the level and designs that do not
# would not be like for like, so each design is given the new announcement variance in the same way as before: on a
# reaction day its masked forecast is multiplied by sqrt(1 + J' / s2), where J' = m_t J_n (h_t / hbar)^gamma is the
# announcement variance of r127 (second run, both terms, daily clocks re-estimated; estimated before 2016 inside the
# model) and s2 is the design's implied variance as in r119 and r123; on the day after it keeps its multiplier of
# r119. Nothing is chosen for the designs here. Same 1,830 stocks and rows, scored 2016 to 2024.
#
# Written on 2026-12-03 with r123 and r127 known (with r122's clock: CAViaR gains 8.79% and 12.82% over GARCH-t and is
# breached on 4.2% of reaction days at 2.5%; score-driven 6.14%, 8.06% and 4.4%; the model of r127 gains 8.42% and
# 13.36% and is breached on 2.54%). PREDICTIONS, WRITTEN BEFORE THE RUN:
#  Y1. The new announcement variance raises each design's gain over GARCH-t by 0.08 to 0.30 points at 2.5% and by 0.10
#      to 0.35 at 1%, and lowers its breach rate on reaction days at 2.5% to between 2.8% and 3.6% (CAViaR) and between
#      2.9% and 3.8% (score-driven).
#  Y2. CAViaR against the model of r127 over all days: its loss is lower by between -0.3% and +0.8% of the model's at
#      2.5% and by between -0.8% and +0.3% at 1%, with Diebold-Mariano statistics below 2.5 in absolute value. On
#      reaction days the model has the lower loss at both levels, statistic beyond 2.
#  Y3. The score-driven design is behind the model of r127 by 2.0% to 2.8% at 2.5% and by 5.4% to 6.5% at 1%.
# How to read it. If Y1 holds the level is a property of the announcement day and not of our model: it helps designs
# that were not built with it. If CAViaR with the level is ahead of the model beyond chance, the paper says so.
# Usage: python tools/r128_designs_with_the_level.py
#        (needs r116rows.npz, r119rows.npz, r122rows.npz and r127rows_wide.npz under data/panels/crsp_universe/; the
#         last is written by R127_BOUNDS=0.01,100 R127_SAVE=1 python tools/r127_common_level.py)
import os, json, math, time
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r128"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", "crsp_universe", f)
RES = lambda r: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", r, "universe.json")))
AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
if __name__ == "__main__":
    A = np.load(DP("r116rows.npz")); B = np.load(DP("r122rows.npz")); D = np.load(DP("r119rows.npz")); RW = os.environ.get("R128_ROWS", "r127rows_wide.npz"); W = np.load(DP(RW));   # R128_ROWS=r134rows.npz: the model with the day-after share (r136), labelled "of r127" in the output
    nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; assert np.array_equal(nid, B["nid"]) and len(D["cav_0"]) == len(nid) == len(W["v"])
    y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v2, mu2, nu2, J2 = (B[k].astype(float) for k in ("v", "mu", "nu", "J")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); N = int(nid.max()) + 1
    pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; J7 = np.where(r0, v7 - h7, 0.0); P119 = RES("r119")["parameters_pre_2016"]; m_ = pre & o; ysq = np.bincount(nid[m_], y[m_] ** 2, N) / np.bincount(nid[m_], minlength=N)
    def clock(q, d1, J, X1=None): k2 = np.bincount(nid[m_], q[m_] ** 2, N) / np.bincount(nid[m_], minlength=N) / ysq; s2 = q ** 2 / k2[nid]; return np.where(r0, np.sqrt(1 + J / s2), np.where(r1, d1 if X1 is None else np.sqrt(1 + X1 / s2), 1.0))   # X1: the model's excess variance on the day after, used in place of the design's own multiplier (r136)
    X7 = np.where(r1, v7 - h7, 0.0); AFT = " and its day-after variance"
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o)); M2, M7, OLD, NEW = "the model of r122", "the model of r127", " with the announcement clock of r122", " with the announcement variance of r127"
    OUT = {"universe": "the 1,830 stocks and rows of r116, r119, r122 and r127; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (Y1-Y3)", "names": N, "test_rows": int(te.sum())}
    for li, a in enumerate(AL):
        cavm, gvm, gem = (D["%s_%d" % (k, li)].astype(float) for k in ("cavm", "gvm", "gem")); c1c, c1g = P119["CAViaR with the date"]["c1"], P119["score-driven with the date"]["c1"]
        V = {"GARCH-t": mu + sig * tq(a, nu), M2: mu2 + np.sqrt(v2) * tq(a, nu2), M7: mu7 + np.sqrt(v7) * tq(a, nu7), "CAViaR" + OLD: cavm * clock(cavm, c1c, J2), "CAViaR" + NEW: cavm * clock(cavm, c1c, J7), "score-driven" + OLD: gvm * clock(gvm, c1g, J2), "score-driven" + NEW: gvm * clock(gvm, c1g, J7)}
        E = {M7: mu7 + np.sqrt(v7) * tes(a, nu7), "score-driven" + NEW: gem * clock(gvm, c1g, J7)}; L = {k: pin(y, v, a) for k, v in V.items()}; K = list(V); G0 = K[0]; tot = L[G0][te].sum(); gain = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[ref][m].sum()), 2)
        row = {"gain_over_garch_t_pct": {k: {"all days": gain(k, G0, te), "DM": dm(L[G0] - L[k], te)} for k in K[1:]}, "breach_pct": {k: {lab: round(100 * float((y <= v)[te & c_].mean()), 2) for lab, c_ in CELL} for k, v in V.items()},
               "the new announcement variance in place of the old, points of GARCH-t's loss": {d_: {"points": round(100 * float((L[d_ + OLD] - L[d_ + NEW])[te].sum() / tot), 3), "DM": dm(L[d_ + OLD] - L[d_ + NEW], te), "reaction days, percent of the loss there": gain(d_ + NEW, d_ + OLD, te & r0), "DM reaction days": dm(L[d_ + OLD] - L[d_ + NEW], te & r0)} for d_ in ("CAViaR", "score-driven")},
               "against the model of r127 (positive: the design has the lower loss; percent of the model's loss)": {d_ + NEW: {lab: {"gain_pct": gain(d_ + NEW, M7, te & c_), "DM": dm(L[M7] - L[d_ + NEW], te & c_)} for lab, c_ in CELL} for d_ in ("CAViaR", "score-driven")}}
        okz = te & np.all([(V[k] < 0) & (E[k] < 0) for k in E], axis=0); F = {k: fz0(y, np.minimum(V[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in E}; row["fz0"] = {"mean_loss": {k: round(float(F[k][okz].mean()), 4) for k in E}, "DM the model of r127 against the score-driven design (positive: the model has the lower loss)": dm(F["score-driven" + NEW] - F[M7], okz)}
        # ADDED AFTER THE RESULTS (for the paper's table of designs): what the date with this announcement variance adds to
        # each design's own loss, against the same design without the date (r119's forecasts); nothing is fitted.
        cav0, gv0 = D["cav_%d" % li].astype(float), D["gv_%d" % li].astype(float); row["the date with the announcement variance of r127, percent of the design's own loss without the date (added after the results)"] = {}
        for d_, q0 in (("CAViaR", cav0), ("score-driven", gv0)):
            l0 = pin(y, q0, a); row["the date with the announcement variance of r127, percent of the design's own loss without the date (added after the results)"][d_] = {"gain_pct": round(100 * float((l0 - L[d_ + NEW])[te].sum() / l0[te].sum()), 2), "DM": dm(l0 - L[d_ + NEW], te), "breach on reaction days without the date": round(100 * float((y <= q0)[te & r0].mean()), 2)}
        if RW != "r127rows_wide.npz":   # r136: each design also with the model's day-after variance in place of its own multiplier
            row["with the model's day-after variance (r136)"] = {}
            for d_, q_, c1_ in (("CAViaR", cavm, c1c), ("score-driven", gvm, c1g)):
                qa = q_ * clock(q_, c1_, J7, X7); la = pin(y, qa, a); row["with the model's day-after variance (r136)"][d_] = {"gain_over_garch_t_pct": round(100 * float((L[G0] - la)[te].sum() / tot), 2), "DM": dm(L[G0] - la, te), "breach_pct": {lab: round(100 * float((y <= qa)[te & c_].mean()), 2) for lab, c_ in CELL}, "against the same design with its own day-after multiplier, points of GARCH-t's loss": round(100 * float((L[d_ + NEW] - la)[te].sum() / tot), 3), "DM against it": dm(L[d_ + NEW] - la, te),
                    "against the model (positive: the design has the lower loss; percent of the model's loss)": {lab: {"gain_pct": round(100 * float((L[M7] - la)[te & c_].sum() / L[M7][te & c_].sum()), 2), "DM": dm(L[M7] - la, te & c_)} for lab, c_ in CELL}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
        assert abs(row["gain_over_garch_t_pct"]["CAViaR" + OLD]["all days"] - RES("r123")[str(a)]["gain_over_garch_t_pct"]["CAViaR with the date and the model's announcement clock"]["all days"]) < 0.011, "CAViaR with r122's clock does not reproduce r123"
    OUT["rows of the model labelled r127"] = RW; json.dump(OUT, open(os.path.join(OUTD, "universe.json" if RW == "r127rows_wide.npz" else "universe_day_after.json"), "w"), indent=1); lg("wrote the result file")
