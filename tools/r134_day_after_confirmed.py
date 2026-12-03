# r134: the day-after form of r133 (K4), with the daily clocks re-estimated in the United States, and in the thirteen
# other markets, which had no part in choosing it.
#
# r133 found that the day after's standardized surprise does not depend on how large the announcement turned out but
# does depend on how large it was expected to be, and that the form
#     v = kappa' h + c J0          (J0: the announcement variance of the reaction day before; two numbers)
# which nests the model's kappa_1 h (c = 0), has the highest likelihood before 2016 of the five forms tried and
# brings the day after's breach rate in 2016 to 2024 from 3.46% to 2.81% at 2.5% and from 1.53% to 1.16% at 1%, with
# the daily clocks of the model left as they were. K4 was added after the first results of r133 were seen, so the
# United States cannot confirm it. Two things can:
#   US.   A full pass: daily clocks estimated again given the new day-after variance (the standardized return of the
#         day after enters each stock's recursion), then the five numbers of the announcement variance and the two of
#         the day after once more. This is a consistency check of the first-pass numbers, not an independent test.
#   INTL. The thirteen countries of r129, each with its own model estimated to 2015 as in r129 (the last pass), and
#         then (kappa', c) by likelihood on its days after before 2016, daily clocks left as they are. Scored 2016 to
#         2024 against the country's own kappa_1. No number is carried from the United States.
#
# Written on 2026-12-03 with r133 and r129 known (abroad the model's 2.5% VaR is breached on 3.16% of days after
# pooled: 4.7% in the United Kingdom and Switzerland, 4.6% in Australia, 3.8% to 3.9% in Japan, Germany, Italy and
# Sweden, 3.0% in France, 2.9% in Korea, 2.0% to 2.4% in China, India, Taiwan and Hong Kong).
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#  U1. US, clocks re-estimated: kappa' is between 1.30 and 1.60 and c between 0.03 and 0.06; the 2.5% VaR is breached
#      on 2.6% to 3.0% of days after and the 1% VaR on 1.05% to 1.30%; on reaction days 2.4% to 2.7%.
#  U2. US: the loss over all days is lower than the model's by 0.04 to 0.10 points of GARCH-t's loss at both levels,
#      Diebold-Mariano above 4.
#  U3. US: with simulated critical values the date test rejects for 7% to 10% of stocks at 2.5% (the model: 10.5%).
#  I1. Abroad, pooled: the 2.5% VaR is breached on 2.5% to 3.0% of days after, and the rate is closer to 2.5% than
#      with kappa_1 in at least 8 of the 13 countries.
#  I2. Abroad, pooled: the loss on days after is lower by 0.5% to 4% at 2.5% (Diebold-Mariano above 3), and lower in
#      at least 9 of the 13 countries.
#  I3. Abroad: c is between 0.01 and 0.10 in at least 9 countries, and kappa' is below the country's kappa_1 in at
#      least 11.
# (After these predictions were written and before the full run, a test of the code on 40 Swiss firms was seen: 867
# scored days after, breach 3.23% with kappa_1 and 3.00% with the form, loss on days after 1.1% higher with the form,
# Diebold-Mariano -1.8. Nothing was changed in the predictions or the design.)
# How to read it. If I1 and I2 hold, the day after takes a share of the announcement variance in markets that did not
# choose the form, and it belongs in the model. If they fail, it is a US finding from a search over five forms and is
# reported as such.
# Usage: python tools/r134_day_after_confirmed.py [us|intl]   (needs the saved rows of r116 and r127, r132's result file,
#        data/panels/intl_universe/, gcc; the international part takes about twenty minutes on ten cores)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, ctypes, hashlib, tempfile, subprocess, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as C7
import r129_international_model as I9
ROOT = M.ROOT; OUTD = os.environ.get("R134_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r134"); os.makedirs(OUTD, exist_ok=True); UD = os.path.join(ROOT, "data", "panels", "crsp_universe"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k)
# the daily filter of r122 with one change: on the day after the variance is k1 h + J[t] (J[t] is zero there in every earlier script, which this then reproduces)
CSRC = "void tcfilt2(const double* e2, const signed char* typ, const double* J, int n, double om, double al, double be, double k1, double d0, double h0, double* h, double* v){ double c = h0; for (int t = 0; t < n; t++){ h[t] = c; double s = typ[t] == 0 ? (d0 >= 0 ? 1.0 + d0 : 1.0 + J[t] / c) : (typ[t] == 1 ? k1 + (d0 >= 0 ? 0.0 : J[t] / c) : 1.0); v[t] = s * c; c = om + al * e2[t] / s + be * c; } }\n"
def _lib():
    so = os.path.join(tempfile.gettempdir(), "r134_%s.so" % hashlib.md5(CSRC.encode()).hexdigest()[:10])
    if not os.path.exists(so):
        src = so[:-3] + ".c"; open(src, "w").write(CSRC); subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so + ".tmp", src]); os.replace(so + ".tmp", so)
    L = ctypes.CDLL(so); L.tcfilt2.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_double] * 6 + [ctypes.c_void_p] * 2; L.tcfilt2.restype = None; return L
LIB2 = _lib()
def tcfilt2(e2, typ, J, om, al, be, k1, d0, h0):
    n = len(e2); h = np.empty(n); v = np.empty(n); LIB2.tcfilt2(e2.ctypes.data, typ.ctypes.data, J.ctypes.data, n, om, al, be, k1, d0, h0, h.ctypes.data, v.ctypes.data); return h, v
M.tcfilt = tcfilt2   # M.work, and so T.stage and I9.stage, now use it; workers are forked after this line
def after_rows(nid, typ):   # for each day after that directly follows a reaction day of the same stock: its row and the reaction day's
    i1 = np.flatnonzero(typ == 1); i0 = i1 - 1; ok = (i0 >= 0) & (nid[np.maximum(i0, 0)] == nid[i1]) & (typ[np.maximum(i0, 0)] == 0); return i1[ok], i0[ok]
def fit_after(y, cen, h, nu, J, typ, pre, i1, i0):   # kappa_1 alone, and (kappa', c), by likelihood on the days after before 2016; J0 by row
    J0 = np.zeros(len(y)); J0[i1] = J[i0]; m = pre & (typ == 1); e, hh, nn, jj = (y - cen)[m], h[m], nu[m], J0[m]
    k1 = float(optimize.minimize_scalar(lambda k: -float(M.ldens(e, k * hh, nn).sum()), bounds=(0.5, 6.0), method="bounded").x); f = lambda q: -float(M.ldens(e, q[0] * hh + q[1] * jj, nn).sum())
    r = min((optimize.minimize(f, x0, method="L-BFGS-B", bounds=[(0.3, 6.0), (0.0, 2.0)]) for x0 in ([k1, 0.0], [0.8 * k1, 0.05], [1.0, 0.1])), key=lambda r_: r_.fun); return k1, float(r.x[0]), float(r.x[1]), J0, R(-r.fun + f([k1, 0.0]), 1)
def us():
    Z = np.load(os.path.join(UD, "r116rows.npz"), allow_pickle=True); W = np.load(os.path.join(UD, "r127rows_wide.npz")); nid, dd, typ, te = Z["nid"], Z["d"], Z["typ"], Z["te"]; y, sig, mu0, nu0 = (Z[k].astype(float) for k in ("y", "sig", "mu", "nu")); v, mu, nu, h = (W[k].astype(float) for k in ("v", "mu", "nu", "h")); pre = ~te; r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(dd)
    P = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r132", "universe.json")))["the model"]["estimate"]; p = (P["theta"], P["phi"], P["rho"], P["gamma"], P["lambda"]); LIB = C7._lib(); Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0); i1, i0 = after_rows(nid, typ)
    clk = Clock(h, mu, nu); Jr, _, _ = clk.rows(p); k1a, ka, ca, J0a, lla = fit_after(y, mu, h, nu, Jr, typ, pre, i1, i0); v1 = np.where(r0, h + Jr, np.where(r1, ka * h + ca * J0a, h)); lg("first pass: kappa_1 %.3f; kappa' %.3f, c %.4f, log-likelihood over kappa_1 %.1f" % (k1a, ka, ca, lla))
    S = T.stage(y, typ, te, nid, Jr + ca * J0a, ka); lg("daily clocks re-estimated: medians %s" % S["med"]); C2 = Clock(S["h"], S["mu"], S["nu"]); p2, ll2 = C2.fit(True, True, p[:3]); J2, _, _ = C2.rows(p2); k1b, kb, cb, J0b, llb = fit_after(y, S["mu"], S["h"], S["nu"], J2, typ, pre, i1, i0); v2 = np.where(r0, S["h"] + J2, np.where(r1, kb * S["h"] + cb * J0b, S["h"]))
    lg("second pass: theta %.2f phi %.3f rho %.3f gamma %.3f lambda %.5f; kappa' %.3f, c %.4f (kappa_1 alone %.3f; log-likelihood over it %.1f)" % (*p2, kb, cb, k1b, llb))
    G, MO, K1, K2 = "GARCH-t", "the model", "with the day-after form, daily clocks of the model", "with the day-after form, daily clocks re-estimated"; F = {G: (mu0, sig, nu0), MO: (mu, np.sqrt(v), nu), K1: (mu, np.sqrt(v1), nu), K2: (S["mu"], np.sqrt(v2), S["nu"])}; K = list(F); CELL = (("all days", np.ones(len(y), bool)), ("reaction days", r0), ("day after", r1), ("ordinary days", o))
    OUT = {"universe": "the 1,830 stocks and rows of r116; estimated before 2016, scored 2016-2024", "predictions_written_before_run": "see the script header (U1-U3)", "numbers": {"first pass": {"kappa_1 alone": R(k1a), "kappa'": R(ka), "c": R(ca, 4), "log-likelihood on days after before 2016, over kappa_1": lla},
           "second pass": {"theta": R(p2[0], 2), "phi": R(p2[1]), "rho": R(p2[2]), "gamma": R(p2[3]), "lambda": R(p2[4], 5), "kappa_1 alone": R(k1b), "kappa'": R(kb), "c": R(cb, 4), "log-likelihood on days after before 2016, over kappa_1": llb, "daily clock medians": S["med"]}},
           "mean squared standardized surprise": {k: {p_ + ", " + lab: R((((y - c_) / s_) ** 2)[m_ & cc].mean()) for p_, m_ in (("before 2016", pre), ("2016-2024", te)) for lab, cc in CELL[1:]} for k, (c_, s_, n_) in list(F.items())[1:]}}
    LS = {k: M.ldens(y - c_, s_ ** 2, n_) for k, (c_, s_, n_) in F.items()}; OUT["log predictive density 2016-2024 (added after the results, for the paper's table)"] = {k: {"over GARCH-t": R((LS[k] - LS[G])[te].mean(), 4), "DM": dm(LS[k] - LS[G], te), "over the model": R((LS[k] - LS[MO])[te].mean(), 5), "DM over the model": dm(LS[k] - LS[MO], te)} for k in K[1:]}
    hits = {}
    for a in AL:
        Q = {k: c_ + s_ * M.tq(a, n_) for k, (c_, s_, n_) in F.items()}; L = {k: M.pin(y, Q[k], a) for k in K}; tot = L[G][te].sum(); hits[a] = {k: (y <= Q[k]) for k in K}
        OUT[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": R(100 * (L[G] - L[k])[te].sum() / tot, 2), "DM": dm(L[G] - L[k], te)} for k in K[1:]}, "breach_pct": {k: {lab: R(100 * (y <= Q[k])[te & cc].mean(), 2) for lab, cc in CELL} for k in K},
                       "against the model (positive: lower loss)": {k: {lab: {"points of GARCH-t's loss over all days" if lab == "all days" else "percent of the model's loss there": R(100 * (L[MO] - L[k])[te & cc].sum() / (tot if lab == "all days" else L[MO][te & cc].sum()), 3), "DM": dm(L[MO] - L[k], te & cc)} for lab, cc in CELL} for k in (K1, K2)}}
        lg("%s%%: %s" % (100 * a, json.dumps(OUT[str(a)])))
    cut = np.flatnonzero(np.diff(nid)) + 1; s_ = np.concatenate([[0], cut]); e_ = np.concatenate([cut, [len(y)]]); jobs = []
    for i, (s, e) in enumerate(zip(s_, e_)):
        ii = np.arange(s, e)[te[s:e]]
        if len(ii) >= 500 and (typ[ii] == 0).sum() >= 8: jobs.append((i, (typ[ii] == 0).astype(float), (typ[ii] == 1).astype(float), {a: {k: hv[ii] for k, hv in hits[a].items()} for a in AL}, 1000 + i))
    with Pool(T.NW) as pool: res = dict(pool.map(T.sim_one, jobs, chunksize=8))
    TN = ("unconditional coverage", "conditional coverage", "date terms"); C95 = (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), stats.chi2.ppf(0.95, 2)); OUT["share of stocks rejected at 5%"] = {"stocks": len(jobs)}
    for a in AL:
        OUT["share of stocks rejected at 5%"][str(a)] = {}
        for k in K:
            ob = np.array([res[j][a]["obs"][k] for j in res]); cr = np.array([res[j][a]["crit"] for j in res]); fin = np.isfinite(ob); OUT["share of stocks rejected at 5%"][str(a)][k] = {t_: {"asymptotic": R(np.mean(np.where(fin[:, j], ob[:, j] > C95[j], False))), "simulated critical value": R(np.mean(np.where(fin[:, j], ob[:, j] > cr[:, j], False)))} for j, t_ in enumerate(TN)}
    lg("tests: %s" % json.dumps(OUT["share of stocks rejected at 5%"])); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1); lg("wrote the US result file")
    if os.environ.get("R134_SAVE"): np.savez_compressed(os.path.join(UD, "r134rows.npz"), v=v2.astype(np.float32), mu=S["mu"].astype(np.float32), nu=S["nu"].astype(np.float32), h=S["h"].astype(np.float32)); lg("saved the rows")
def country(c, y, nid, dd, typ, te):
    LIB = C7._lib(); pre = ~te; r0 = typ == 0; r1 = typ == 1; Clock, gd, _ = C7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0)
    def st(*a):
        S = I9.stage(*a)
        if isinstance(S, list): raise I9.Bad(S)
        return S
    A = st(y, typ, te, nid, None, 1.0); CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB); C = st(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); kD = CC.kappa1()
    p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); S = st(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, _ = C5.rows(p5); i1, i0 = after_rows(nid, typ); k1, kk, cc, J0, ll = fit_after(y, S["mu"], S["h"], S["nu"], J5, typ, pre, i1, i0)
    vm = np.where(r0, S["h"] + J5, np.where(r1, k1 * S["h"], S["h"])); vk = np.where(r0, S["h"] + J5, np.where(r1, kk * S["h"] + cc * J0, S["h"])); num = {"kappa_1": R(k1), "kappa'": R(kk), "c": R(cc, 4), "log-likelihood on days after before 2016, over kappa_1": ll, "gamma": R(p5[3]), "lambda": R(p5[4], 5)}
    keep = {"y": y[te].astype(np.float32), "d": dd[te], "typ": typ[te], "z2": {k: (((y - S["mu"]) ** 2) / v_)[te].astype(np.float32) for k, v_ in (("kappa_1", vm), ("day-after form", vk))}, "q": {a: {k: (S["mu"] + np.sqrt(v_) * M.tq(a, S["nu"]))[te].astype(np.float32) for k, v_ in (("kappa_1", vm), ("day-after form", vk))} for a in AL}}; return num, keep
def rep(P):
    y = np.concatenate([p["y"] for p in P]).astype(float); d = np.concatenate([p["d"] for p in P]); typ = np.concatenate([p["typ"] for p in P]); r1 = typ == 1; dm = T.dmf(d); o = {"scored days after": int(r1.sum()), "mean z^2 on days after": {k: R(np.concatenate([p["z2"][k] for p in P])[r1].mean()) for k in ("kappa_1", "day-after form")}}
    for a in AL:
        Q = {k: np.concatenate([p["q"][a][k] for p in P]).astype(float) for k in ("kappa_1", "day-after form")}; L = {k: M.pin(y, Q[k], a) for k in Q}; dl = L["kappa_1"] - L["day-after form"]; al = np.ones(len(y), bool)
        o[str(a)] = {"breach on days after, pct": {k: R(100 * (y <= Q[k])[r1].mean(), 2) for k in Q}, "loss on days after, pct lower with the day-after form": R(100 * dl[r1].sum() / L["kappa_1"][r1].sum(), 2), "DM": dm(dl, r1), "loss over all days, pct lower": R(100 * dl.sum() / L["kappa_1"].sum(), 3), "DM all days": dm(dl, al)}
    return o
def intl():
    F = pd.read_pickle(I9.DP("firms.pkl")); AN = pd.read_pickle(I9.DP("announcements.pkl")); D = pd.read_pickle(I9.DP("daily.pkl")).sort_values(["gvkey", "date"]).reset_index(drop=True); gv = D.gvkey.values; cut = np.r_[0, np.flatnonzero(np.diff(gv)) + 1, len(gv)]; pos = {int(gv[cut[i_]]): (cut[i_], cut[i_ + 1]) for i_ in range(len(cut) - 1)}; yv = D.ret.values.astype(float); dv = D.date.values.astype("datetime64[ns]"); del D
    ag = {int(k): (g_.date_local.values.astype("datetime64[ns]"), (g_.hour_local.values >= g_.close_hour.values), np.sort(g_.date_et.values.astype("datetime64[ns]"))) for k, g_ in AN.groupby("gvkey")}; order = [c for c in F.country.value_counts().index if not os.environ.get("R134_ONLY") or c in os.environ["R134_ONLY"].split(",")]; MAXN = int(os.environ.get("R134_MAXN", "1000000"))
    OUT = {"universe": "the firms, rows and reaction days of r129; each country's model estimated on its rows before 2016 as in r129 (last pass), then (kappa', c) on its days after before 2016; scored 2016-2024", "predictions_written_before_run": "see the script header (I1-I3)", "countries": {}, "numbers": {}}; KEEP = {}
    for c in order:
        parts = [(int(k), I9.rows(yv[pos[int(k)][0]:pos[int(k)][1]], dv[pos[int(k)][0]:pos[int(k)][1]], *ag[int(k)])) for k in F.gvkey[F.country == c].values[:MAXN] if int(k) in pos and int(k) in ag]; parts = [(k, r) for k, r in parts if r is not None]
        while True:
            y = np.concatenate([r[0] for k, r in parts]); dd = np.concatenate([r[1] for k, r in parts]); typ = np.concatenate([r[2] for k, r in parts]); te = np.concatenate([r[3] for k, r in parts]); nid = np.repeat(np.arange(len(parts)), [len(r[0]) for k, r in parts]).astype(np.int64)
            try: num, KEEP[c] = country(c, y, nid, dd, typ, te); break
            except I9.Bad as e: parts = [p for i, p in enumerate(parts) if i not in set(e.args[0])]; lg("%s: %d fits failed, firms dropped and the country run again" % (c, len(e.args[0])))
        OUT["numbers"][c] = num; OUT["countries"][c] = rep([KEEP[c]]); OUT["countries"][c]["firms"] = len(parts); lg("%s: %d firms; %s; %s" % (c, len(parts), num, json.dumps(OUT["countries"][c]["0.025"])))
        OUT["pooled"] = rep(list(KEEP.values())); json.dump(OUT, open(os.path.join(OUTD, "international.json"), "w"), indent=1)
    lg("pooled: %s" % json.dumps(OUT["pooled"])); lg("wrote the international result file")
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("us", "both"): us()
    if which in ("intl", "both"): intl()
