# r165_plain_numbers.py -- THREE READINGS OF THE MODEL IN PLAIN NUMBERS: THE BREACH RATE DAY BY DAY AROUND A REPORT, THE SHARE OF A STOCK'S VARIANCE
# THAT FALLS ON SCHEDULED DAYS, AND WHAT GAMMA BELOW ONE MEANS FOR THE REACTION DAY'S MULTIPLE.
#
# Why. The paper states its core finding as three averages (GARCH-t's 2.5% VaR is breached on 22.3% of reaction days,
# 4.6% of days after and 1.76% of days two to ten after) and its model as six estimates. Neither is easy to see.
# Nothing here is a new claim: the stored forecasts of 2016 to 2024 are tabulated three ways, for one figure and
# two sentences.
#  (a) Day by day. For each trading day from ten before a reaction day to twenty after: how often the 2.5% and 1%
#      VaR of GARCH-t, of GARCH-t with two multiples per stock and of the model is breached, and the model's
#      probability that GARCH-t's is (Remark 1, every number from before 2016).
#  (b) The variance budget. The share of the sum of squared demeaned returns of 2016 to 2024 that falls on reaction
#      days and on days after, against their share of days; the same share in the model's forecast variance.
#  (c) Gamma. The announcement variance is J = m a (h / hbar)^gamma with gamma 0.47, so the reaction day's multiple
#      1 + J / h falls as the stock's volatility rises. Reaction days are sorted into fifths by h / hbar (hbar the
#      mean of the stock's ordinary variance before 2016). In each fifth: the model's multiple, the realized one (sum
#      of squared demeaned returns over the sum of h), and the breach rate of three forecasts: GARCH-t, the two
#      multiples per stock (one multiple whatever the volatility), the model.
#
# WHAT WAS SAID BEFOREHAND. (b) and (c) were put to the author as arithmetic on the paper's estimates on 28 December,
# before anything here was computed: reaction days carry about 13% of a stock's variance (0.0156 x 9.42 over
# 1 + 0.0156 x 8.42 + 0.0156 x 0.84), and the multiple is about 13 when volatility is half its norm, 9 at the norm
# and 7 at double (1 + 8.42 x^(0.47 - 1)). Written before the run (2026-12-30), nothing computed:
#  N1. Reaction days are 1.5% to 1.6% of days and carry 10% to 16% of the sum of squared returns; the model's
#      forecast variance puts within 2 points of the realized share on them.
#  N2. The model's median multiple falls from the lowest fifth of h / hbar to the highest by a factor of at least
#      1.6, and the realized multiple falls by a factor of at least 1.4.
#  N3. The forecast with one multiple per stock is breached more often in the lowest fifth than in the highest, by
#      at least 2 points at 2.5%; the model's breach rate differs by under 1.5 points between any two fifths.
#  N4. Day by day, GARCH-t's 2.5% VaR is breached on under 2.2% of each of days 2 to 10 after a reaction day, and the
#      model's on 2.0% to 3.6% of every day from ten before to twenty after. The model's probability for GARCH-t is
#      within 0.4 points of GARCH-t's realized rate on each of days 2 to 20 and each of the ten days before.
#
# Usage: python tools/r165_plain_numbers.py      (needs r116rows.npz, r127rows_wide.npz)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import stdtr
import r122_model_final_form as M
import r124_three_checks as T
ROOT = M.ROOT; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r165"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01)
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k) if np.isfinite(x) else None
if __name__ == "__main__":
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"].astype(np.int64), Z["d"].astype(np.int64), Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h"))
    NF = int(nid.max()) + 1; cut = np.searchsorted(nid, np.arange(NF + 1)); r0 = typ == 0; r1 = typ == 1; ro = typ == 2; T.NW = int(os.environ.get("R165_WORKERS", "12")); A = T.stage(y, typ, te, nid, None, 1.0); lg("the first estimation pass run again: %s" % A["med"])
    # days from the nearest reaction day: k = 0 on it, 1..20 after, -10..-1 before
    kk = np.full(len(y), 99, np.int64); hbar = np.ones(len(y))
    for i in range(NF):
        s, e = cut[i], cut[i + 1]; r = np.flatnonzero(r0[s:e]); idx = np.arange(e - s); hbar[s:e] = h[s:e][~te[s:e]].mean() if (~te[s:e]).any() else h[s:e].mean()
        if len(r) == 0: continue
        nx = np.searchsorted(r, idx, "left"); ahead = np.where(nx < len(r), r[np.minimum(nx, len(r) - 1)] - idx, 10 ** 6); pv = np.searchsorted(r, idx, "right") - 1; since = np.where(pv >= 0, idx - r[np.maximum(pv, 0)], 10 ** 6); kk[s:e] = np.where(since <= 20, since, np.where(ahead <= 10, -ahead, 99))
    OUT = {"universe": "the 1,830 stocks and rows of r116; stored forecasts with every parameter from before 2016; days of 2016-2024", "said_beforehand": "see the script header (N1-N4)"}
    def tqu(a, n_):   # the unit-variance Student-t quantile, computed once for each distinct number of degrees of freedom
        u, inv = np.unique(n_, return_inverse=True); return M.tq(a, u)[inv]
    QC = {}; NAMES = ("GARCH-t", "two multiples per stock", "the model")
    def Q(name, a):
        if (name, a) not in QC: QC[(name, a)] = (mu0 + sig * tqu(a, nu0)) if name == "GARCH-t" else (A["mu"] + np.sqrt(A["v"]) * tqu(a, A["nu"])) if name == "two multiples per stock" else (mu + np.sqrt(v) * tqu(a, nu))
        return QC[(name, a)]
    # (a) day by day
    ks = list(range(-10, 21)); prof = {"days from the reaction day": ks, "stock-days": [int((te & (kk == k)).sum()) for k in ks]}
    for a in AL:
        o = {}; qG = Q("GARCH-t", a); pM = stdtr(nu, (qG - mu) / np.sqrt(v) * np.sqrt(nu / (nu - 2)))
        for nm in NAMES: hit = y <= Q(nm, a); o[nm + ": breached, pct"] = [R(100 * hit[te & (kk == k)].mean(), 2) for k in ks]
        o["the model's probability that GARCH-t's VaR is breached, mean, pct"] = [R(100 * pM[te & (kk == k)].mean(), 2) for k in ks]; far = te & (kk == 99); o["days further from any reaction day: GARCH-t, two multiples, the model, the model's probability for GARCH-t, pct"] = [R(100 * (y <= Q(nm, a))[far].mean(), 2) for nm in NAMES] + [R(100 * pM[far].mean(), 2)]; prof["level %g%%" % (100 * a)] = o
    OUT["a. day by day"] = prof; lg("day by day: %s" % json.dumps(prof["level 2.5%"]))
    # (b) the variance budget
    e2 = (y - mu) ** 2; yr = pd.to_datetime(dd, unit="D").year.values; bud = {}
    for lab, m_ in (("2016-2024", te), ("without 2020", te & (yr != 2020))):
        tot = e2[m_].sum(); bud[lab] = {"share of days, pct: reaction days, days after": [R(100 * (m_ & r0).sum() / m_.sum(), 3), R(100 * (m_ & r1).sum() / m_.sum(), 3)], "share of the sum of squared demeaned returns, pct: reaction days, days after": [R(100 * e2[m_ & r0].sum() / tot, 2), R(100 * e2[m_ & r1].sum() / tot, 2)],
                    "share of the model's forecast variance, pct: reaction days, days after": [R(100 * v[m_ & r0].sum() / v[m_].sum(), 2), R(100 * v[m_ & r1].sum() / v[m_].sum(), 2)], "share of the model's forecast variance that is announcement variance (J on reaction days), pct": R(100 * (v - h)[m_ & r0].sum() / v[m_].sum(), 2)}
    sh = np.array([e2[s:e][te[s:e] & r0[s:e]].sum() / max(e2[s:e][te[s:e]].sum(), 1e-300) for s, e in zip(cut[:-1], cut[1:]) if te[s:e].sum() > 500]); bud["by stock: share of its sum of squared returns on its reaction days, pct: 10th percentile, median, 90th"] = [R(100 * np.quantile(sh, q_), 1) for q_ in (0.1, 0.5, 0.9)]
    bud["mean multiple of the ordinary variance in the model's forecast (v / h), 2016-2024: reaction days (mean, median), days after"] = [R((v / h)[te & r0].mean(), 2), R(np.median((v / h)[te & r0]), 2), R(np.median((v / h)[te & r1]), 2)]; OUT["b. the variance budget"] = bud; lg("variance budget: %s" % json.dumps(bud))
    # (c) gamma in plain numbers
    m0 = te & r0; x = (h / hbar)[m0]; edges = np.quantile(x, [0.2, 0.4, 0.6, 0.8]); bin_ = np.searchsorted(edges, x); mult = (v / h)[m0]; base = float(np.median((mult - 1.0) * x ** (1.0 - 0.4705))); gam = {"reaction days": int(m0.sum()), "edges of the fifths of h over hbar": [R(q_, 3) for q_ in edges], "median h over hbar by fifth": [R(np.median(x[bin_ == b]), 3) for b in range(5)],
           "the model's multiple v / h, median by fifth": [R(np.median(mult[bin_ == b]), 2) for b in range(5)], "realized multiple, sum of squared demeaned returns over sum of h, by fifth": [R(e2[m0][bin_ == b].sum() / h[m0][bin_ == b].sum(), 2) for b in range(5)], "the model's multiple the same way (sum of v over sum of h), by fifth": [R(v[m0][bin_ == b].sum() / h[m0][bin_ == b].sum(), 2) for b in range(5)],
           "the two multiples per stock: multiple, median by fifth": [R(np.median((A["v"] / A["h"])[m0][bin_ == b]), 2) for b in range(5)], "the multiple at half, at one and at twice the usual variance, from the median firm's level and gamma 0.4705": [R(1.0 + base * xx ** (0.4705 - 1.0), 2) for xx in (0.5, 1.0, 2.0)]}
    for a in AL: gam["breached by fifth, pct, level %g%%" % (100 * a)] = {nm: [R(100 * (y <= Q(nm, a))[m0][bin_ == b].mean(), 2) for b in range(5)] for nm in NAMES}
    OUT["c. the reaction day's multiple by the stock's volatility"] = gam; lg("gamma: %s" % json.dumps(gam)); OUT["seconds"] = R(time.time() - t0, 0); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote results/paper/diagnostics/r165/universe.json")
