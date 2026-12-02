# r123: the published designs of r119, given the date, against the two-clock model in its final form (r122).
#
# A follow-up, written on 2026-12-02 after the results of r119 and r122 were seen. r119 compared CAViaR and the
# one-factor score-driven model, each given the date and the firm's announcement variance, with C2, the form the
# model had on that day. The model has since been restated (r122). Two things are done here, on the same 1,830
# stocks and rows, estimated before 2016 and scored on 2016-2024:
#
#   1. each design with the date and the firm's announcement variance (the eight-announcement rule, exactly as in
#      r119) is scored against the model of r122;
#   2. each design is given the model's announcement clock J in place of the eight-announcement rule: on a reaction
#      day its masked forecast is multiplied by sqrt(1 + J / s2), where s2 is the design's implied variance as in
#      r119 (its squared forecast, scaled per stock to the mean squared return on ordinary days before 2016); on the
#      day after it keeps its own multiplier of r119. J was estimated by likelihood before 2016 inside the model and
#      nothing is chosen for the design here.
#
# What is arithmetic and what is new. The gains over GARCH-t of item 1 are already in the result files of r119 and
# r122 (CAViaR with both 8.71% and 12.77%, score-driven 6.08% and 8.00%, the model 8.24% and 13.14%), so the size of
# each difference is known before the run. New are the Diebold-Mariano statistics of those differences, where on the
# calendar they arise, and everything in item 2.
#
# Predictions, written before the run (2026-12-02):
#  R1. Reproduction: the model's gain over GARCH-t is 8.24% and 13.14%, and it is ahead of C2 by 0.24 points of
#      GARCH-t's loss at both levels; the designs' gains of r119 are reproduced to 0.01.
#  R2. CAViaR with both, against the model. At 2.5% CAViaR's loss is lower by 0.3% to 0.7% of the model's loss, with a
#      Diebold-Mariano statistic between 0.8 and 2.5. At 1% the model's loss is lower by 0.2% to 0.7%, with a
#      statistic below 2 in absolute value.
#  R3. Score-driven with both, against the model: the model's loss is lower by 2.0% to 2.7% at 2.5% and by 5.4% to
#      6.4% at 1%, with a statistic beyond 2.5 at both levels.
#  R4. The model's announcement clock in place of the eight-announcement rule moves each design's gain over GARCH-t
#      by between -0.1 and +0.3 points at both levels (inside the masked GARCH it added 0.14, r121), and the move is
#      positive for CAViaR at both levels.
#  R5. Where CAViaR is ahead at 2.5% it is on ordinary days: there its loss is lower than the model's by 0.4% to 1.1%.
#      On reaction days the model's loss is lower than, or within 1% of, that of CAViaR with either announcement
#      variance, at both levels.
#  R6. In the joint loss for value at risk and expected shortfall (FZ0) the model has a lower loss than the
#      score-driven design with either announcement variance at both levels, with a statistic above 2.
#
# Usage: python tools/r123_designs_against_the_model.py
#        (needs r116rows.npz, r122rows.npz and r119rows.npz under data/panels/crsp_universe/; the last is written by
#         R119_SAVE=1 python tools/r119_published_designs.py)
import os, json, math, time
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r123"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", "crsp_universe", f)
RES = lambda r: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", r, "universe.json")))
AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def tes(a, nu):   # expected shortfall of a Student-t with unit variance, level a
    x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0

if __name__ == "__main__":
    A = np.load(DP("r116rows.npz")); B = np.load(DP("r122rows.npz")); D = np.load(DP("r119rows.npz")); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]
    assert np.array_equal(nid, B["nid"]) and np.array_equal(dd, B["d"]) and np.array_equal(typ, B["typ"]) and np.array_equal(te, B["te"]) and len(D["cav_0"]) == len(nid), "the three row files do not line up"
    y, sig, ms, H, mu, nu, mm, mn, sb = (A[k].astype(float) for k in ("y", "sig", "ms", "H", "mu", "nu", "mm", "mn", "sb")); v2, mu2, nu2, J = (B[k].astype(float) for k in ("v", "mu", "nu", "J")); N = int(nid.max()) + 1
    pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; P119 = RES("r119")["parameters_pre_2016"]; p = P119["C1 and C2"]; lg("%d stocks, %d rows, %d in the test period" % (N, len(y), te.sum()))
    Jr = np.where(np.isfinite(H), (1 - p["w"]) * p["theta"] * sb + p["w"] * np.nan_to_num(H), p["theta_no_history"] * sb); sd1 = np.where(r0, p["c0"] * ms, np.where(r1, p["c1"] * ms, ms)); sd2 = np.where(r0, np.sqrt(ms ** 2 + Jr), sd1)
    m_ = pre & o; ysq = np.bincount(nid[m_], y[m_] ** 2, N) / np.bincount(nid[m_], minlength=N)
    def clock(q, d1):   # the model's announcement clock on the design's implied variance
        k2 = np.bincount(nid[m_], q[m_] ** 2, N) / np.bincount(nid[m_], minlength=N) / ysq; s2 = q ** 2 / k2[nid]; return np.where(r0, np.sqrt(1 + J / s2), np.where(r1, d1, 1.0))
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("other days", o)); MOD = "the model (r122)"; RULE = " with the date and the firm's announcement variance (eight-announcement rule, r119)"; CLK = " with the date and the model's announcement clock"
    OUT = {"universe": "the 1,830 stocks and rows of r116, r119 and r122; estimated on rows before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (R1-R6); a follow-up written after the results of r119 and r122 were seen", "names": N, "test_rows": int(te.sum()),
           "announcement_variance_given_to_the_designs": "J of r122 (estimated by likelihood before 2016 inside the model); nothing chosen for the designs in this script; day-after multipliers of r119: CAViaR %s, score-driven %s" % (P119["CAViaR with the date"]["c1"], P119["score-driven with the date"]["c1"])}
    for li, a in enumerate(AL):
        cavm, gvm, gem = (D["%s_%d" % (k, li)].astype(float) for k in ("cavm", "gvm", "gem")); fc = clock(cavm, P119["CAViaR with the date"]["c1"]); fg = clock(gvm, P119["score-driven with the date"]["c1"])
        V = {"GARCH-t": mu + sig * tq(a, nu), "C2": mm + sd2 * tq(a, mn), MOD: mu2 + np.sqrt(v2) * tq(a, nu2), "CAViaR": D["cav_%d" % li].astype(float), "CAViaR" + RULE: cavm * D["fc2_%d" % li], "CAViaR" + CLK: cavm * fc,
             "score-driven": D["gv_%d" % li].astype(float), "score-driven" + RULE: gvm * D["fg2_%d" % li], "score-driven" + CLK: gvm * fg}
        E = {MOD: mu2 + np.sqrt(v2) * tes(a, nu2), "score-driven" + RULE: gem * D["fg2_%d" % li], "score-driven" + CLK: gem * fg}
        L = {k: pin(y, v, a) for k, v in V.items()}; K = list(V); G0 = K[0]; gain = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[ref][m].sum()), 2); pts = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[G0][m].sum()), 2)
        row = {"gain_over_garch_t_pct": {k: {"all days": gain(k, G0, te), "DM": dm(L[G0] - L[k], te), "other days": gain(k, G0, te & o)} for k in K[1:]}, "breach_pct_test": {k: {lab: round(100 * float((y <= v)[te & c_].mean()), 2) for lab, c_ in CELL} for k, v in V.items()},
               "the model over C2": {"points_of_garch_t_loss": pts(MOD, "C2", te), "DM": dm(L["C2"] - L[MOD], te)}, "against_the_model (positive: the design has the lower loss; in percent of the model's loss)": {}, "the model's clock in place of the rule (points of GARCH-t's loss; positive: the clock is better)": {}}
        for d_ in ("CAViaR", "score-driven"):
            for s_ in (RULE, CLK): row["against_the_model (positive: the design has the lower loss; in percent of the model's loss)"][d_ + s_] = {lab: {"gain_pct": gain(d_ + s_, MOD, te & c_), "DM": dm(L[MOD] - L[d_ + s_], te & c_)} for lab, c_ in CELL}
            row["the model's clock in place of the rule (points of GARCH-t's loss; positive: the clock is better)"][d_] = {"all days": {"points": pts(d_ + CLK, d_ + RULE, te), "DM": dm(L[d_ + RULE] - L[d_ + CLK], te)}, "reaction days, in percent of the loss there": {"gain_pct": gain(d_ + CLK, d_ + RULE, te & r0), "DM": dm(L[d_ + RULE] - L[d_ + CLK], te & r0)}}
        okz = te & np.all([(V[k] < 0) & (E[k] < 0) for k in E], axis=0); F = {k: fz0(y, np.minimum(V[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in E}
        row["fz0_test"] = {"rows_used_share": round(float(okz.sum() / te.sum()), 5), "mean_loss": {k: round(float(F[k][okz].mean()), 4) for k in E}, "DM the model against the design (positive: the model has the lower loss)": {k: dm(F[k] - F[MOD], okz) for k in list(E)[1:]}}
        OUT[str(a)] = row; lg("%s%%: gain over GARCH-t %s" % (100 * a, {k: (v_["all days"], v_["DM"]) for k, v_ in row["gain_over_garch_t_pct"].items()})); lg("   against the model %s" % row["against_the_model (positive: the design has the lower loss; in percent of the model's loss)"])
        lg("   clock in place of rule %s" % row["the model's clock in place of the rule (points of GARCH-t's loss; positive: the clock is better)"]); lg("   breach on reaction days %s" % {k: v_["reaction days"] for k, v_ in row["breach_pct_test"].items()}); lg("   FZ0 %s" % row["fz0_test"])
        ref9 = RES("r119")[str(a)]["gain_over_garch_t_pct"]; ref2 = RES("r122")[str(a)]["gain_over_garch_t_pct"][MOD]["gain"]
        assert abs(row["gain_over_garch_t_pct"][MOD]["all days"] - ref2) < 0.011, "the model's gain does not reproduce r122"
        for d_ in ("CAViaR", "score-driven"): assert abs(row["gain_over_garch_t_pct"][d_ + RULE]["all days"] - ref9[d_ + " with the date and the firm's announcement variance"]["all days"]) < 0.011, "%s does not reproduce r119" % d_
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
