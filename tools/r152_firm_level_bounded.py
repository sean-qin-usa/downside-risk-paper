# r152: the firm's own level updated by a bounded score, as the common level is.
#
# In the paper's model the announcement variance of firm n is m_t a_n (h / hbar)^gamma. The common level m is
# revised by a bounded function of the day's standardized returns (the Student-t score, which cannot exceed nu + 1
# times the variance however large the return), and the firm's own level a_n by the raw squared surprise:
#   a_n' = (1 - phi - rho) theta hbar_n + phi (e^2 - h) / (m (h / hbar)^gamma) + rho a_n.
# The two halves of the model therefore treat an outlier differently, and the difference was never tested: it is
# there because the firm's recursion was written first (r122) and the common level added later (r127). This script
# estimates the model with the firm's level revised by the same bounded quantity,
#   e^2  replaced by  u (h + J),   u = (nu + 1) z^2 / (nu - 2 + z^2),   z^2 = e^2 / (h + J),
# which equals e^2 when the distribution is normal and is at most (nu + 1)(h + J). Everything else is the paper's:
# the daily clocks of the last pass (r127rows_wide.npz) are held fixed for both versions, the five pooled numbers
# are estimated by likelihood on reaction days before 2016, and both are scored on the 1,830 stocks from 2016 to
# 2024. The two versions differ on reaction days only.
#
# Known when this was written (2026-12-24): the paper's estimates (theta 3.10, phi 0.113, rho 0.876, gamma 0.471,
# lambda 0.0042) and scores (8.42% and 13.36% over GARCH-t; breached on 2.54% and 1.00% of reaction days; shortfall
# ratios of 1.01 and 0.99 there); that a common level revised by the raw ratio (r126) learned too slowly and was
# breached on 3.2%. No version with a bounded update of the firm's level has been estimated.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  B1. The bounded version has the higher log-likelihood on the reaction days before 2016, by between 20 and 400.
#  B2. Its phi is larger than the paper's 0.113 (a bounded surprise can be given more weight) and phi + rho stays
#      between 0.97 and 0.999.
#  B3. From 2016 to 2024 its quantile loss is lower than the paper's model's by between 0.00 and 0.15 points of
#      GARCH-t's loss at 2.5% and by between -0.02 and 0.20 at 1%, with a Diebold-Mariano statistic between 0 and 4.
#  B4. Its VaR is breached on 2.3% to 2.8% of reaction days at 2.5% and on 0.85% to 1.15% at 1%.
#  B5. (check, not a prediction) With the paper's update this script reproduces the paper's model: the same five
#      numbers to two digits, and a variance within 1% of r127's on 99% of scored reaction days.
# What the outcome will mean. If B1 and B3 hold with a Diebold-Mariano statistic above 2, the raw update of the
# firm's level is a weakness of the model as written, and the paper should say that a bounded update does better
# and by how much (the model of the paper stays the one whose predictions were written beforehand). If the two
# cannot be told apart, the asymmetry is harmless and one sentence says so. If the bounded version is worse, the
# raw squared surprise carries information about the firm's level that the bounded score throws away, and the
# asymmetry has a reason.
# Code test before the run: R152_TEST=1 (60 stocks) checks that the new routine with the bounded update switched
# off returns the announcement variances of r127's routine exactly. No number from it is a result. It passed
# (2026-12-24). Its output for those 60 stocks was seen before the full run and after the predictions above were
# written, which were not changed: a log-likelihood higher by 2.6 with the bounded update, phi 0.158 against 0.117,
# and a gain over GARCH-t at 2.5% of 7.60% against 7.74%.
# Usage: python tools/r152_firm_level_bounded.py   (needs r116rows.npz and r127rows_wide.npz and gcc)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r152"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); TEST = bool(os.environ.get("R152_TEST")); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
CSRC = r"""#include <math.h>
#include <stdlib.h>
void aclock2(const int* fi, const double* x, const double* hh, const double* lr, const double* nu, const int* gs, int ng, const double* SB, int nf,
            double th, double a, double b, double gam, double lam, int raw, double mlo, double mhi, double* J, double* mdate, int bounded){
    double* j = (double*)malloc(nf * sizeof(double)); double m = 1.0; for (int i = 0; i < nf; i++) j[i] = th * SB[i];
    for (int g = 0; g < ng; g++){
        int s = gs[g], e = gs[g + 1], n = e - s; double su = 0.0, sx = 0.0, sb = 0.0; mdate[g] = m;
        for (int k = s; k < e; k++){
            int f = fi[k]; double gg = gam == 0.0 ? 1.0 : exp(gam * lr[k]); double base = j[f] * gg; double Jk = m * base; J[k] = Jk;
            double z2 = (x[k] + hh[k]) / (hh[k] + Jk); double u = (nu[k] + 1.0) * z2 / (nu[k] - 2.0 + z2); su += u; sx += x[k]; sb += base;
            double xe = bounded ? u * (hh[k] + Jk) - hh[k] : x[k];
            double jn = (1.0 - a - b) * th * SB[f] + a * xe / (m * gg) + b * j[f]; j[f] = jn > 0.0 ? jn : 0.0; }
        if (lam > 0.0){ double w = 1.0 - pow(1.0 - lam, (double)n); if (!raw) m = m * (1.0 + w * (su / n - 1.0)); else if (sb > 0.0) m = (1.0 - w) * m + w * sx / sb; if (m < mlo) m = mlo; if (m > mhi) m = mhi; }
    }
    mdate[ng] = m; free(j);
}
"""
class Lib:   # stands in for r127's library inside its clock class: the same call, with the switch appended
    def __init__(s, bounded):
        so = os.path.join(tempfile.gettempdir(), "r152_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
        if not os.path.exists(so): src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src, "-lm"]); os.replace(so + ".tmp", so)
        s.L = ctypes.CDLL(so); s.L.aclock2.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_int] + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 2 + [ctypes.c_int]; s.L.aclock2.restype = None; s.bounded = int(bounded)
    def aclock(s, *a): return s.L.aclock2(*a, s.bounded)
def tes(a, nu): x = stats.t.ppf(a, nu); return -(stats.t.pdf(x, nu) / a) * (nu + x * x) / (nu - 1) * np.sqrt((nu - 2) / nu)
if __name__ == "__main__":
    A = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = A["nid"].astype(np.int64), A["d"], A["typ"], A["te"]; y, sig, mu, nu = (A[k].astype(float) for k in ("y", "sig", "mu", "nu")); v7, mu7, nu7, h7 = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    if TEST: keep = nid < 60; nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7 = (x[keep] for x in (nid, dd, typ, te, y, sig, mu, nu, v7, mu7, nu7, h7))
    r0 = typ == 0; yr = pd.to_datetime(dd, unit="D").year.values; dm = T.dmf(dd); PAPER = (3.10, 0.113, 0.876, 0.471, 0.0042); VER = {}
    if TEST:
        C_old, _, _ = C7.clock_factory(C7._lib(), y, nid, dd, typ, te, 0.01, 100.0); C_new, _, _ = C7.clock_factory(Lib(0), y, nid, dd, typ, te, 0.01, 100.0); Ja, _, _ = C_old(h7, mu7, nu7).rows(PAPER); Jb, _, _ = C_new(h7, mu7, nu7).rows(PAPER); Jc, _, _ = C7.clock_factory(Lib(1), y, nid, dd, typ, te, 0.01, 100.0)[0](h7, mu7, nu7).rows(PAPER)
        assert np.array_equal(Ja, Jb) and not np.allclose(Ja, Jc); lg("code test passed: with the switch off the routine returns r127's announcement variances exactly; with it on they differ")
    for name, b in (("the paper's update (raw squared surprise)", 0), ("bounded update", 1)):
        Clock, _, _ = C7.clock_factory(Lib(b), y, nid, dd, typ, te, 0.01, 100.0); C = Clock(h7, mu7, nu7); p, ll = C.fit(True, True, PAPER[:3]); J, _, _ = C.rows(p); VER[name] = dict(p=p, ll=ll, v=np.where(r0, h7 + J, v7)); lg("%s: theta %.3f phi %.4f rho %.4f gamma %.4f lambda %.5f, log-likelihood %.1f" % ((name,) + tuple(p) + (ll,)))
    N0, N1 = list(VER); q = np.abs(VER[N0]["v"] / v7 - 1.0)[te & r0]
    OUT = {"universe": "the 1,830 stocks and rows of r116; daily clocks of r127's last pass held fixed; pooled numbers estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (B1-B5)", "reaction days scored": int((te & r0).sum()),
           "estimates": {k: {"theta": R(d["p"][0], 2), "phi": R(d["p"][1]), "rho": R(d["p"][2]), "phi + rho": R(d["p"][1] + d["p"][2]), "gamma": R(d["p"][3]), "lambda": R(d["p"][4], 5), "log-likelihood on reaction days before 2016": R(d["ll"], 1)} for k, d in VER.items()},
           "log-likelihood, bounded less the paper's": R(VER[N1]["ll"] - VER[N0]["ll"], 1), "check: share of scored reaction days with a variance within 1% of r127's, largest relative difference": [R(np.mean(q < 0.01), 4), R(q.max(), 4)],
           "mean of z^2 on scored reaction days": {k: R(((y - mu7) ** 2 / d["v"])[te & r0].mean()) for k, d in VER.items()}}
    for a in AL:
        g = M.pin(y, mu + sig * M.tq(a, nu), a); tot = g[te].sum(); tq7 = M.tq(a, nu7); es7 = tes(a, nu7); Q = {k: mu7 + np.sqrt(d["v"]) * tq7 for k, d in VER.items()}; L = {k: M.pin(y, q_, a) for k, q_ in Q.items()}; m = te & r0; o = {}
        o["gain over GARCH-t, pct of its loss"] = {k: R(100 * (1 - L[k][te].sum() / tot), 3) for k in VER}
        o["the bounded update ahead of the paper's, points of GARCH-t's loss (Diebold-Mariano)"] = [R(100 * (L[N0][te].sum() - L[N1][te].sum()) / tot, 3), dm(L[N0] - L[N1], te)]
        o["breach on reaction days, pct"] = {k: R(100 * (y <= Q[k])[m].mean(), 2) for k in VER}
        o["breach on reaction days by year, pct: lowest, highest"] = {k: (lambda b_: [R(min(b_), 2), R(max(b_), 2)])([100 * (y <= Q[k])[m & (yr == Y)].mean() for Y in sorted(set(yr[te]))]) for k in VER}
        o["shortfall ratio on reaction days (1 is calibrated)"] = {k: R(np.mean(np.where((y <= Q[k])[m], y[m] / (mu7 + np.sqrt(d["v"]) * es7)[m], 0.0)) / a, 3) for k, d in VER.items()}
        OUT["level %g%%" % (100 * a)] = o; lg("%g%%: %s" % (100 * a, json.dumps(o)))
    lg(json.dumps({k: v for k, v in OUT.items() if not k.startswith("level")}))
    if not TEST: json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the result file")
