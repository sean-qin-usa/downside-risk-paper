# r125: GARCH with an extreme-value tail (McNeil and Frey 2000), without and with the date, on the 1,830 stocks.
#
# GARCH-EVT is the classical two-step benchmark for tail risk (ranked first among classical methods by Kuester,
# Mittnik and Paolella 2006) and is not among the designs of r118 and r119. Two forecasts, estimated on rows before
# 2016 and scored on 2016 to 2024:
#   without the date: the GARCH-t filter of r116 (mu, sigma_t), and for the tail a generalized Pareto distribution
#     fitted by maximum likelihood, per stock, to the 10% largest losses among its standardized residuals before 2016.
#     VaR_p = mu + sigma_t * z_p and ES_p = mu + sigma_t * e_p, with z_p and e_p from the fitted tail.
#   with the date: the same tail estimator applied to the standardized surprises of the two-clock model of r122 (all
#     days before 2016, which the model takes to be identically distributed), on the model's variance v_t.
#     So the second forecast is the two-clock model with an extreme-value tail in place of its Student-t quantile, and
#     the comparison isolates what the tail estimator does and what the date does.
# The quantile needs p below the share of exceedances (10%), which holds at 2.5% and 1%.
#
# Written on 2026-12-03 with every result to r124 known. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  E1. An extreme-value tail does not know the date: GARCH-EVT without it is breached on 20% to 24% of reaction days at
#      2.5% and on 14% to 19% at 1% (GARCH-t: 22.3% and 17.0%).
#  E2. Without the date it is within one percent of GARCH-t over all days: a gain between -0.5% and +1.0% at 2.5% and
#      between -0.5% and +2.0% at 1%.
#  E3. With the date it gains 7.8% to 8.8% over GARCH-t at 2.5% and 12.5% to 13.8% at 1%, and is within 0.3 points of
#      the two-clock model at both levels (the sign is not predicted).
#  E4. The date adds 7% to 9% of GARCH-EVT's own loss at 2.5% and 11% to 14% at 1%, Diebold-Mariano above 12.
#  E5. In the joint loss for VaR and ES (FZ0) the version with the date is ahead of the version without it with a
#      Diebold-Mariano statistic above 10 at both levels.
# SECOND MODE, added on 2026-12-03 after r127 and r130 (R125_ROWS=r127rows_wide.npz): the same two forecasts with the
# model of r127 (common level and scale term) in place of the model of r122, so that the row of the paper's table
# that gives GARCH-EVT the date uses the paper's model. Written to universe_model_with_level.json. Known beforehand:
# everything above for r122 (the extreme-value tail lowers the model's loss by 0.21% and 0.51%, DM 2.5 and 3.0, is
# worse on reaction days, and the joint loss cannot tell the two tails apart, DM 1.9 and 1.8).
# PREDICTIONS FOR THE SECOND MODE, WRITTEN BEFORE ITS RUN:
#  E6. Inside the model of r127 the extreme-value tail lowers quantile loss by 0.1% to 0.4% of the model's at 2.5% and
#      by 0.3% to 0.7% at 1% over all days, and does not lower it on reaction days (difference negative or DM under 2).
#  E7. In the joint loss the DM statistic of the extreme-value tail over the Student-t is under 2.5 at both levels.
#  E8. With the extreme-value tail the model of r127 is breached on 2.3% to 2.9% of reaction days at 2.5%.
# How to read it. If E1 fails on the low side (under 15% at 2.5%), a tail estimated from the data partly substitutes
# for the date and the paper must say so. If E1 and E4 hold, the classical benchmark the earlier designs left out
# behaves as they do.
# Usage: python tools/r125_garch_evt.py     (needs r116rows.npz and r122rows.npz under data/panels/crsp_universe/)
import os, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r125"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01)
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def tes(a, n): x = stats.t.ppf(a, n); return -(stats.t.pdf(x, n) / a) * (n + x * x) / (n - 1) * np.sqrt((n - 2) / n)
fz0 = lambda y, v, e, a: -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
def gpd(z):   # z: standardized residuals of the estimation sample; returns (xi, beta, u, share of exceedances) and the standardized VaR and ES at each level
    L = -z[np.isfinite(z)]; u = float(np.quantile(L, 0.90)); e = L[L > u] - u; xi, _, be = stats.genpareto.fit(e, floc=0.0); xi = float(min(max(xi, -0.5), 0.9)); k = len(e) / len(L); out = [xi, float(be), u, k]
    for a in AL:
        x = u + (be / xi) * ((a / k) ** (-xi) - 1.0) if abs(xi) > 1e-8 else u - be * math.log(a / k); out += [-x, -(x + be - xi * u) / (1.0 - xi)]
    return out
def work(job): key, z1, z2 = job; return key, gpd(z1), gpd(z2)

if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); RW = os.environ.get("R125_ROWS", "r122rows.npz"); B = np.load(os.path.join(UD, RW)); nid, dd, typ, te = A["nid"], A["d"], A["typ"], A["te"]; assert len(B["v"]) == len(nid)
    y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v2, mu2, nu2 = (B[k].astype(float) for k in ("v", "mu", "nu")); s2 = np.sqrt(v2); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; N = int(nid.max()) + 1
    z1 = (y - mu) / sig; z2 = (y - mu2) / s2; cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = [(i, z1[s:e][pre[s:e]], z2[s:e][pre[s:e]]) for i, (s, e) in enumerate(zip(st, en))]
    with Pool(8) as pool: res = dict((k, (a_, b_)) for k, a_, b_ in pool.map(work, jobs, chunksize=16))
    P1 = np.array([res[i][0] for i in range(N)]); P2 = np.array([res[i][1] for i in range(N)]); lg("%d stocks fitted; median xi %.3f (GARCH-t residuals), %.3f (two-clock surprises)" % (N, np.median(P1[:, 0]), np.median(P2[:, 0])))
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    K = ("GARCH-t", "GARCH-EVT", "the two-clock model (Student-t)", "the two-clock model with an extreme-value tail (GARCH-EVT with the date)"); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
    OUT = {"universe": "the 1,830 stocks and rows of r116 and r122; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (E1-E5)", "names": N, "test_rows": int(te.sum()),
           "tail_parameters_median_over_stocks": {"GARCH-t residuals": {"xi": round(float(np.median(P1[:, 0])), 3), "beta": round(float(np.median(P1[:, 1])), 3), "threshold": round(float(np.median(P1[:, 2])), 3)}, "two-clock surprises": {"xi": round(float(np.median(P2[:, 0])), 3), "beta": round(float(np.median(P2[:, 1])), 3), "threshold": round(float(np.median(P2[:, 2])), 3)}}}
    for li, a in enumerate(AL):
        V = {K[0]: mu + sig * tq(a, nu), K[1]: mu + sig * P1[nid, 4 + 2 * li], K[2]: mu2 + s2 * tq(a, nu2), K[3]: mu2 + s2 * P2[nid, 4 + 2 * li]}; E = {K[0]: mu + sig * tes(a, nu), K[1]: mu + sig * P1[nid, 5 + 2 * li], K[2]: mu2 + s2 * tes(a, nu2), K[3]: mu2 + s2 * P2[nid, 5 + 2 * li]}
        L = {k: pin(y, V[k], a) for k in K}; ref = L[K[0]]; gain = lambda k, r_, m: round(100 * float((L[r_] - L[k])[m].sum() / L[r_][m].sum()), 2); okz = te & np.all([(V[k] < 0) & (E[k] < 0) for k in K], axis=0); F = {k: fz0(y, np.minimum(V[k], -1e-9), np.minimum(E[k], -1e-9), a) for k in K}
        row = {"median_standardized_quantile": {"Student-t, GARCH-t": round(float(np.median(pd.Series(tq(a, nu)).groupby(nid).first())), 3), "extreme-value, GARCH-t residuals": round(float(np.median(P1[:, 4 + 2 * li])), 3), "Student-t, two-clock": round(float(np.median(pd.Series(tq(a, nu2)).groupby(nid).first())), 3), "extreme-value, two-clock surprises": round(float(np.median(P2[:, 4 + 2 * li])), 3)},
               "gain_over_garch_t_pct": {k: {"all days": gain(k, K[0], te), "DM": dm(ref - L[k], te), "ordinary days": gain(k, K[0], te & o)} for k in K[1:]}, "breach_pct": {k: {lab: round(100 * float((y <= V[k])[te & c_].mean()), 2) for lab, c_ in CELL} for k in K},
               "the date added to GARCH-EVT, in its own loss": {"gain_pct": gain(K[3], K[1], te), "DM": dm(L[K[1]] - L[K[3]], te)}, "the extreme-value tail against the Student-t inside the two-clock model (positive: the extreme-value tail has the lower loss)": {lab: {"gain_pct": gain(K[3], K[2], te & c_), "DM": dm(L[K[2]] - L[K[3]], te & c_)} for lab, c_ in CELL},
               "points_of_garch_t_loss, extreme-value tail over Student-t in the two-clock model": round(100 * float((L[K[2]] - L[K[3]])[te].sum() / ref[te].sum()), 2),
               "fz0": {"rows_used_share": round(float(okz.sum() / te.sum()), 5), "mean_loss": {k: round(float(F[k][okz].mean()), 4) for k in K}, "DM with the date over without (GARCH-EVT)": dm(F[K[1]] - F[K[3]], okz), "DM GARCH-EVT over GARCH-t": dm(F[K[0]] - F[K[1]], okz), "DM extreme-value tail over Student-t in the two-clock model": dm(F[K[2]] - F[K[3]], okz)}}
        OUT[str(a)] = row; lg("%s%%: %s" % (100 * a, json.dumps(row)))
    OUT["rows of the model with the date"] = RW; json.dump(OUT, open(os.path.join(OUTD, {"r122rows.npz": "universe.json", "r127rows_wide.npz": "universe_model_with_level.json"}.get(RW, "universe_day_after.json")), "w"), indent=1); lg("wrote the result file")
