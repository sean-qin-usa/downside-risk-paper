# r143: expected shortfall by kind of day.
#
# The paper is about VaR and expected shortfall (ES), and until now ES appears in it in one way only: the joint loss
# (FZ0) over all days, in which the model is ahead of GARCH-t (r130). That says the pair is better; it does not say
# what happens to ES on the days the paper is about. This pass states the failure and the repair in ES terms, by kind
# of day, for three forecasts on the 1,830 stocks, 2016 to 2024, parameters from before 2016: GARCH-t, GARCH-t with
# two variance multiples per stock (what standard software would give with two indicators), and the model (r127).
# No model is estimated except the per-stock two-multiple GARCH-t (as in r130). ES is the Student-t expected
# shortfall of each forecast, mu + sd * ES_t(a, nu).
#
# For each forecast, level a (2.5%, 1%) and kind of day (reaction day, day after, ordinary, all):
#   - breach rate of the VaR (known from r130);
#   - severity: on breach days, the mean of return / ES (both negative; 1 if ES is right on average, above 1 if the
#     losses beyond the VaR are larger than ES says), and the mean exceedance residual (return - ES) / sd with a
#     statistic from daily means and a Newey-West variance (McNeil and Frey 2000);
#   - tail loss against ES: the sum of the returns on breach days divided by a * (sum of ES over all days of that
#     kind). It is 1 for a calibrated forecast and is one plus the second statistic of Acerbi and Szekely (2014): it
#     counts both how often the VaR is breached and how bad the breaches are;
#   - the ES forecast itself in percent of price (median), and the realized mean return on breach days;
#   - the joint loss FZ0 (Patton, Ziegel and Chen 2019) by kind of day: mean, and the Diebold-Mariano statistic of
#     the model against each of the other two on the days of that kind; the share of the model's all-day FZ0 gain
#     over GARCH-t that comes from reaction days.
#
# Known when this was written (2026-12-24), from r127 and r130: VaR breach rates on reaction days at 2.5% (1%) are
# 22.27% (17.03%) for GARCH-t, 4.87% for the two-multiple GARCH-t at 2.5%, 2.54% (1.00%) for the model; on ordinary
# days 2.11%, 2.52% and 2.54% at 2.5%; mean FZ0 over all days at 2.5% is 1.8586, 1.7418 and 1.738. Nothing about
# severity, tail loss against ES, or FZ0 by kind of day has been computed for these forecasts.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  S1. GARCH-t on reaction days. Severity (mean return / ES on breach days) is 1.5 to 2.0 at 2.5% and 1.4 to 1.9 at
#      1%. Tail loss against ES is 11 to 17 at 2.5% and 21 to 33 at 1%: the losses beyond GARCH-t's VaR on
#      announcement days add up to more than ten times what its ES allows for.
#  S2. The model on reaction days. Severity is 1.00 to 1.12 at both levels (the Student-t tail is a little thin for
#      announcement returns, so I expect it above 1, with an exceedance-residual statistic that may or may not
#      exceed 2). Tail loss against ES is 1.00 to 1.20 at both levels.
#  S3. GARCH-t with two multiples per stock on reaction days. Severity 1.10 to 1.30; tail loss against ES 2.2 to 3.2
#      at 2.5% and 2.7 to 4.2 at 1%.
#  S4. Ordinary days. GARCH-t's tail loss against ES is 0.82 to 0.95 at 2.5% (its variance is inflated by the
#      announcement days it has absorbed, so it over-covers); the model's is 0.98 to 1.12.
#  S5. FZ0. The model's gain over GARCH-t on reaction days has a Diebold-Mariano statistic above 10 at both levels;
#      on ordinary days it is positive with a statistic above 2; 75% to 95% of the all-day gain comes from reaction
#      days. Against the two-multiple GARCH-t the model is ahead on reaction days with a statistic above 5.
#  S6. In percent of price, the model's median ES on reaction days is 2.4 to 3.2 times GARCH-t's at 2.5%.
# What the outcome will mean: if S1 and S2 hold, the paper can state its first finding in the terms a risk manager
# uses for capital (ES at 97.5%), and the ES of the model needs no separate tail. If the model's severity on
# reaction days is above 1.12, its VaR is calibrated there but its ES is not, and the paper has to say that the
# tail beyond the VaR on announcement days is heavier than the model's Student-t.
# NOTE ADDED AFTER THE RESULTS WERE SEEN (2026-12-24): the description above of "tail loss against ES" as one plus
# the second statistic of Acerbi and Szekely is wrong for what the code computes. The code takes the ratio of sums
# (weights days by the size of their ES); their statistic is the mean over days of return * breach / (a * ES). The
# mean of ratios equals (breach days / days) / a * (mean of return / ES on breach days), both of which are in the
# output, and the results note (Section 60) reports it beside the coded quantity. The code is unchanged.
# Usage: python tools/r143_expected_shortfall_by_day.py   (needs r116rows.npz and r127rows_wide.npz under data/panels/crsp_universe/)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r143"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz"))
    nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); dm = T.dmf(dd)
    G, MD, SA = "GARCH-t", "the model", "GARCH-t with two multiples per stock"; F = {G: (mu, sig, nu), MD: (W["mu"].astype(float), np.sqrt(W["v"].astype(float)), W["nu"].astype(float))}
    st = T.stage(y, typ, te, nid, None, 1.0); F[SA] = (st["mu"], np.sqrt(st["v"]), st["nu"]); lg("the two-multiple GARCH-t refitted"); K = (G, SA, MD)
    KD = (("reaction days", typ == 0), ("day after", typ == 1), ("ordinary days", typ == 2), ("all days", np.ones(len(y), bool)))
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (S1-S6)", "days": {lab: int((te & c).sum()) for lab, c in KD}}
    for a in AL:
        Q = {k: c + s * M.tq(a, v) for k, (c, s, v) in F.items()}; E = {k: c + s * tes(a, v) for k, (c, s, v) in F.items()}; row = {}
        okz = te & np.all([(Q[k] < 0) & (E[k] < 0) for k in K], axis=0); Z = {k: fz0(y, np.minimum(Q[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in K}; row["rows with a negative VaR and ES in all three, share"] = R(okz.sum() / te.sum(), 5)
        for k in K:
            c, s, v = F[k]; hit = y <= Q[k]; d = {}
            for lab, m in KD:
                mm = te & m; b = mm & hit
                d[lab] = {"breach, pct": R(100 * hit[mm].mean(), 2), "breach days": int(b.sum()),
                          "severity, mean of return / ES on breach days": R((y[b] / E[k][b]).mean()),
                          "severity, sum of returns / sum of ES on breach days": R(y[b].sum() / E[k][b].sum()),
                          "exceedance residual (return - ES) / sd on breach days, mean (statistic)": [R(((y - E[k]) / s)[b].mean()), dm((y - E[k]) / s, b)],
                          "tail loss against ES": R(y[b].sum() / (a * E[k][mm].sum())),
                          "median ES, pct of price": R(np.median(E[k][mm]), 2), "median VaR, pct of price": R(np.median(Q[k][mm]), 2),
                          "mean return on breach days, pct": R(y[b].mean(), 2), "mean FZ0": R(Z[k][okz & m].mean(), 4)}
            row[k] = d
        row["FZ0, the model against the others (DM; positive: the model has the lower loss)"] = {o_: {lab: {"difference in mean FZ0": R((Z[o_] - Z[MD])[okz & m].mean(), 4), "DM": dm(Z[o_] - Z[MD], okz & m)} for lab, m in KD} for o_ in (G, SA)}
        g = Z[G] - Z[MD]; row["share of the model's all-day FZ0 gain over GARCH-t, pct"] = {lab: R(100 * g[okz & m].sum() / g[okz].sum(), 1) for lab, m in KD[:3]}
        row["median ES of the model over median ES of GARCH-t"] = {lab: R(np.median(E[MD][te & m]) / np.median(E[G][te & m]), 2) for lab, m in KD}
        row["mean over reaction days of the model's ES / GARCH-t's ES"] = R((E[MD] / E[G])[te & (typ == 0)].mean(), 2)
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
