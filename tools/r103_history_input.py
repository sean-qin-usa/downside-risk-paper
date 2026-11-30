# r103_history_input.py -- IS THE CLASSICAL MODEL'S LEAD ON REACTION DAYS AN INPUT OR A FORM? THE FLEXIBLE MODELS GIVEN
# THE FIRM'S ANNOUNCEMENT HISTORY, AND THE CALENDAR HYBRID.
#
# In r100 to r102 the classical model with the firm's announcement variance (C2, and C3 with the rescaling) has the
# lower loss on reaction days against every flexible model with calendar inputs, by 2% to 11%. The flexible models had
# the date of the reaction day; they did not have what C2 uses on it, the firm's own earlier announcement returns. So
# the comparison of r100 was not on equal inputs, in the classical model's favour. Two things follow and neither has
# been run.
#   (1) The flexible models retrained with that history as an input. The history is C2's own: H, the mean over the
#       firm's last eight announcements (at least three) of the squared reaction-day return less the ordinary
#       variance, known the evening before; and sbar2, the firm's mean ordinary variance before the test period. The
#       trees work on a standardized residual, so they get three more inputs on every day: log(1 + H / s2_t), a flag
#       for whether H exists, and log(sbar2 / s2_t), with s2_t the model's own variance for the day. The network works
#       on returns over the firm's training standard deviation c, so it gets sqrt(H) / c, the flag and sqrt(sbar2) / c.
#       Nothing fitted for C2 (theta, w) is handed over. Same settings, seeds and training rows as r102.
#   (2) The calendar hybrid: a flexible model's VaR on every day except the reaction day, C2's on the reaction day.
#       Nothing is fitted; the switch is the date. Most of what it will show is implied by the reaction-day and
#       ordinary-day tables of r100 and r102; what is new is its place among all models.
# Seventeen models on the rows of r102: C0 to C3 and C1b; the four flexible models with calendar inputs (retrained
# here, checked against r102's stored forecasts); the same four with the history as well; the four hybrids.
# Scores as r102: 2.5% and 1% quantile loss, FZ0 with the ES of r101 for every flexible forecast (r102 found an ES of
# their own no better), DM on per-date losses with Newey-West (10), the 90% model confidence set. Where a panel has
# dates that hold fewer than half of the names (the holdout: r102, follow-up C), the main comparisons are also given
# on the other dates.
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-29). Known beforehand: r100 to r102 on all three panels. In particular
# C2 has the lower reaction-day loss against all four flexible models on each panel, with a DM above 2 in nine of the
# twelve pairs at 2.5%; on ordinary days the best flexible model is ahead of C3 by 0.6% to 1.0% on the two later
# panels (DM -2.2 and -2.7 at 2.5%) and level with it on the holdout.
#  K1. Reaction days at 2.5%: the history lowers each flexible model's loss there, and closes at least half of its gap
#      to C2 for at least three of the four models on each of the two later panels (at least a quarter for two on the
#      holdout, where the gap is smaller).
#  K2. After it C2 has a DM above 2 on reaction days in at most four of the twelve pairs (nine now).
#  K3. Over all days at 2.5% the history adds 0.15 to 0.6 points of GARCH-t's loss to each flexible model on the later
#      panels, and moves its ordinary-day loss by less than 0.15% either way.
#  K4. The comparison on equal inputs. Against the best flexible model with the history, C3's DM over all days at 2.5%
#      is below -2 on the CRSP panel, between -3 and -1 on US large caps, and above -2 on the holdout.
#  K5. The best hybrid has the lowest 2.5% quantile loss of the seventeen on both later panels; C3 is outside the 90%
#      set at 2.5% on the CRSP panel and inside it on the holdout; and each hybrid is not worse over all days than its
#      flexible model given the history (DM above -2 in all 24 cells): a pooled model handed the history does not beat
#      the firm-level formula on the day.
#  K6. What stays: C3 has at least 90%, and C2 at least 83%, of the best model's gain over GARCH-t on the later panels
#      at both levels.
# How to read it, fixed here. If K1 holds, the classical lead on reaction days is an input and not a form. If K4
# holds, "level with the flexible models" in r100 held because the classical model had an input they lacked, and the
# statement the results support is about inputs: the date and the firm's announcement history are worth what C2 gains,
# and with the same inputs a flexible model adds about 1% on the two later panels and nothing on 2000 to 2013.
# (A trial of the build step on 16 names of the holdout was made to test the code; it stops before any score.)
# Usage: GBC_PROJ=<crsp dir> python tools/r103_history_input.py holdout | canon        python tools/r103_history_input.py us_largecap
#        R103_SCORE=1 scores again from the saved per-row table (data/panels/<panel>_r103rows.pkl, not committed).
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import optimize
from arch.bootstrap import MCS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "tools"))
import r102_frozen_test as R   # series, work, fit_job, neural; it reads the panel from the same argument
P, TAUS, JT, AL, WHAT, DP, tq, tes, pin, fz0, FLEX, CL, C1, C3 = R.P, R.TAUS, R.JT, R.AL, R.WHAT, R.DP, R.tq, R.tes, R.pin, R.fz0, R.FLEX, R.CL, R.C1, R.C3; C2 = CL[2]; NW = R.NW; TAG = os.environ.get("R103_TAG", WHAT)
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r103"); os.makedirs(OUTD, exist_ok=True)
HN = lambda nm: nm.replace("calendar inputs", "calendar and history inputs"); YN = lambda nm: "hybrid: " + nm.replace(", calendar inputs", "") + ", C2 on the reaction day"; HIST = tuple(HN(k) for k in FLEX); HYB = tuple(YN(k) for k in FLEX)

def work(job):   # r102's per-name step, then the firm's announcement history for every training and test row
    key, o = R.work(job)
    if not isinstance(o, dict): return key, o
    A = o["A"]; ne, n = o["ne"], o["n_days"]; i = A.pos.values + ne; typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); sbar2 = float(np.mean(A.msig.values[(typ == 2) & ~A.test.values] ** 2))
    roll = lambda v: (lambda s: s.dropna().rolling(8, min_periods=3).mean().reindex(s.index).ffill().shift(1))(pd.Series(np.where(typ == 0, v, np.nan)))   # the last eight announcements before the day
    H = (roll((A.y.values - A.mmu.values) ** 2) - roll(A.msig.values ** 2)).clip(lower=0).values; Hf = np.full(n, np.nan); Hf[i] = H; te = np.arange(ne, n)
    ex = lambda idx, s2: np.column_stack([np.log1p(np.nan_to_num(Hf[idx]) / s2), np.isfinite(Hf[idx]).astype(float), np.log(sbar2 / s2)])
    for lab in "gbm": o[lab]["Etr"] = ex(o[lab]["itr"], np.exp(2 * o[lab]["Xtr"][:, 0])); o[lab]["Ete"] = ex(te, o[lab]["sig"] ** 2)
    c = o["n"]["scn"]; exn = lambda idx: np.column_stack([np.sqrt(np.nan_to_num(Hf[idx])) / c, np.isfinite(Hf[idx]).astype(float), np.full(len(idx), math.sqrt(sbar2) / c)])
    o["n"]["Etr"], o["n"]["Eva"], o["n"]["Ete"] = exn(o["n"]["itr"]), exn(o["n"]["iva"]), exn(te); o["A"] = A.assign(Hin=H, sbar2in=sbar2)
    return key, o

def build():
    SER = R.series(WHAT); keys = list(SER)[:int(os.environ.get("R103_MAXN", "100000"))]; W = pd.DataFrame({k: pd.Series(SER[k][0], index=SER[k][1]) for k in keys}); sm_, ct_ = W.sum(1), W.count(1); jobs = []
    for k in keys:
        y, dates, tr, ca, ne, a, mode = SER[k]; c = ct_.reindex(dates).values; loo = np.where(c >= 6, (sm_.reindex(dates).values - y) / np.maximum(c - 1, 1), np.nan); jobs.append((k, y, dates, tr, ca, ne, a, loo, mode))
    with Pool(NW) as pool: res = pool.map(work, jobs, chunksize=1)
    Rr = {k: v for k, v in res if isinstance(v, dict)}; names = list(Rr); lg("%s: %d names (of %d)" % (WHAT, len(names), len(keys)))
    cat = lambda f: np.concatenate([f(Rr[t]) for t in names]); rep = lambda f: np.concatenate([np.full(len(Rr[t]["y"]), f(Rr[t])) for t in names])
    for lab in "gbm": X = cat(lambda o: o[lab]["Xtr"]); Cc = cat(lambda o: o[lab]["Ctr"]); z = cat(lambda o: o[lab]["ztr"]); R.POOLS[lab + "_cal"] = (np.hstack([X, Cc]), z); R.POOLS[lab + "_hist"] = (np.hstack([X, Cc, cat(lambda o: o[lab]["Etr"])]), z)
    with Pool(NW) as pool: fitted = pool.map(R.fit_job, [(k, t) for k in R.POOLS for t in TAUS], chunksize=1)
    MOD = {(k, t): m for k, t, m in fitted}; lg("pooled trees fitted: %d models on %d rows" % (len(MOD), len(R.POOLS["g_cal"][1]))); CAL = cat(lambda o: o["cal"]); n = len(CAL); V = {}
    for lab, nm in (("g", FLEX[0]), ("b", FLEX[1]), ("m", FLEX[2])):
        Xte = cat(lambda o: o[lab]["Xte"]); S = cat(lambda o: o[lab]["sig"]); M_ = rep(lambda o: o[lab]["mu"]); XC = np.hstack([Xte, CAL])
        for key, name, XX in ((lab + "_cal", nm, XC), (lab + "_hist", HN(nm), np.hstack([XC, cat(lambda o: o[lab]["Ete"])]))):
            ok = np.isfinite(XX).all(1) & np.isfinite(S); zq = np.full((n, len(TAUS)), np.nan)
            for j, t in enumerate(TAUS): zq[ok, j] = MOD[(key, t)].predict(XX[ok])
            V[name] = (M_[:, None] + S[:, None] * np.sort(zq, 1))[:, JT]
    lg("trees predicted"); nc = lambda k, e: np.hstack([cat(lambda o: o["n"][k[0]]), cat(lambda o: o["n"][k[1]])] + ([cat(lambda o: o["n"][k[2]])] if e else []))
    Fte = cat(lambda o: o["n"]["Fte"]); scn = rep(lambda o: o["n"]["scn"]); FC = np.hstack([Fte, np.nan_to_num(CAL)]); ytr, yva = cat(lambda o: o["n"]["ytr"]), cat(lambda o: o["n"]["yva"])
    def nn_(tr, va, te):
        try: return R.neural(tr, va, te, TAUS)
        except RuntimeError as e: lg("network on the GPU failed (%s); on the CPU instead" % str(e)[:60]); return R.neural(tr, va, te, TAUS, "cpu")
    V[FLEX[3]] = (nn_((nc(("Ftr", "Ctr", "Etr"), 0), ytr), (nc(("Fva", "Cva", "Eva"), 0), yva), FC) * scn[:, None])[:, JT]
    V[HIST[3]] = (nn_((nc(("Ftr", "Ctr", "Etr"), 1), ytr), (nc(("Fva", "Cva", "Eva"), 1), yva), np.hstack([FC, cat(lambda o: o["n"]["Ete"])])) * scn[:, None])[:, JT]; lg("neural networks fitted")
    off = dict(zip(names, np.concatenate([[0], np.cumsum([len(Rr[t]["y"]) for t in names])[:-1]]))); A = pd.concat([Rr[t]["A"].assign(gp=np.where(Rr[t]["A"].test, Rr[t]["A"].pos + off[t], -1)) for t in names], ignore_index=True); gp = A.gp.values; ist = gp >= 0; new = {}
    for nm, q in V.items():
        for c, a in enumerate(AL): v = np.full(len(A), np.nan); v[ist] = q[gp[ist], c]; new["%s__%s" % (nm, a)] = v
    A = pd.concat([A.drop(columns=["pos", "gp"]), pd.DataFrame(new)], axis=1); A.to_pickle(DP(TAG + "_r103rows.pkl")); return A

if __name__ == "__main__":
    A = pd.read_pickle(DP(TAG + "_r103rows.pkl")) if os.environ.get("R103_SCORE") else build(); DEV = WHAT != "holdout"; B = pd.read_pickle(DP(WHAT + "_r102rows.pkl"))
    assert len(A) == len(B) and (A["name"].values == B["name"].values).all() and (A.date.values == B.date.values).all(), "rows differ from r102's table"
    chk = {nm: float(np.round(np.nanmax(np.abs(A["%s__0.025" % nm].values - B["%s__0.025" % nm].values)), 6)) for nm in FLEX}; A["U"] = B.U.values & np.isfinite(A[[c for c in A.columns if "__" in c]]).all(1).values
    if DEV:   # the rows of r100, as in r102
        Cc = pd.read_pickle(DP(WHAT + "_calcache.pkl")); pos = pd.Series(np.arange(len(Cc)), index=pd.MultiIndex.from_arrays([Cc["name"].astype(str).values, pd.to_datetime(Cc.date).dt.strftime("%Y-%m-%d").values])).reindex(pd.MultiIndex.from_arrays([A["name"].astype(str).values, pd.to_datetime(A.date).dt.strftime("%Y-%m-%d").values])).values
        A["U"] = A.U.values & np.isfinite(pos) & Cc.U.values[np.where(np.isfinite(pos), pos, 0).astype(int)]
    OUT = {"universe": WHAT, "names": int(A["name"].nunique()), "predictions_written_before_run": "see the script header (K1-K6)", "check_calendar_input_models_against_r102_max_abs_diff_2.5pct": chk, "ES_rule_for_flexible_forecasts": "m + (VaR - m) * ES_t(nu) / VaR_t(nu), m and nu of the name's masked fit (r101)"}; lg("check against r102: %s" % json.dumps(chk))
    A = A[np.isfinite(A.r0) & (A.U | ~A.test)].sort_values(["name", "date"]).reset_index(drop=True)
    typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values; dates = pd.DatetimeIndex(A.date.values); b25 = tq(0.025, mn)
    # ---- C1 to C3, exactly as r102
    CG = np.round(np.arange(1.0, 6.001, 0.1), 2); cfit = lambda f: float(CG[int(np.argmin([pin(y[f], mm[f] + c * ms[f] * b25[f], 0.025).sum() for c in CG]))]); c0 = cfit(pre & (typ == 0)); c1 = cfit(pre & (typ == 1))
    sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")
    H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2)
    fe = (np.isfinite(H) & ~E.test).values; ye, me, be_, s2e, sbe, He = E.y.values[fe], E.mmu.values[fe], tq(0.025, E.mnu.values[fe]), E.s2.values[fe], sb.values[fe], H.values[fe]; TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    def grid(fun, grids):
        best = (1e30, None)
        for p in np.array(np.meshgrid(*grids)).T.reshape(-1, len(grids)):
            L_ = pin(ye, me + fun(*p) * be_, 0.025).sum()
            if L_ < best[0]: best = (L_, tuple(float(x) for x in p))
        return best[1]
    (th1,) = grid(lambda th: np.sqrt(s2e + th * sbe), [TG]); th2, w2 = grid(lambda th, w: np.sqrt(s2e + (1 - w) * th * sbe + w * He), [TG, WG]); J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * H, th1 * sb)
    O = A[o].copy(); O["z"] = (O.y - O.mmu) / O.msig; O["v"] = O.groupby("name")["z"].transform(lambda s: s.rolling(21, min_periods=8).std().shift(1)); lsbar = O[~O.test].groupby("name")["logsig"].mean(); okx = np.isfinite(O.v) & np.isfinite(O.Dm); Lbar = float(O.logsig[okx & ~O.test].mean())
    Dc = np.clip(O.Dm.values, -0.5, 0.98); XO = np.column_stack([np.ones(len(O)), O.logsig.values - Lbar, O["name"].map(lsbar).values - Lbar, np.log(np.maximum(O.v.values, 0.05)), Dc * (1 - O.wm.values), Dc * O.wm.values, O.ds.values / 63.0])
    ip = np.where((okx & ~O.test).values)[0]; ip = np.random.default_rng(0).choice(ip, min(len(ip), 400000), replace=False); bo = tq(0.025, O.mnu.values[ip]); beta = optimize.minimize(lambda b_: float(pin(O.y.values[ip], O.mmu.values[ip] + O.msig.values[ip] * np.exp(XO[ip] @ b_) * bo, 0.025).mean()), np.zeros(7), method="Powell", options={"xtol": 1e-3, "ftol": 1e-7, "maxiter": 40}).x
    fx = np.ones(len(A)); fx[O.index.values] = np.where(okx.values, np.exp(XO @ beta), np.nan); sdv = lambda clock, resc: np.where(typ == 0, np.sqrt(ms ** 2 + J) if clock else c0 * ms, np.where(typ == 1, c1 * ms, ms * (fx if resc else 1.0)))
    P102 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r102", WHAT + ".json")))["parameters_pre_test"]; assert (c0, c1, th1, th2, w2) == tuple(P102[k] for k in ("c0", "c1", "theta_no_history", "theta", "w")) and max(abs(float(b) - v) for b, v in zip(beta, P102["rescaling"].values())) < 2e-3, "C3 differs from r102"
    hin = A.Hin.values[E.index.values]; OUT["check_history_input_against_the_H_of_C2_on_reaction_days"] = {"reaction_days": int(len(E)), "both_missing_or_equal_share": round(float(np.mean((~np.isfinite(hin) & ~np.isfinite(H.values)) | (np.abs(hin - H.values) < 1e-9))), 4)}
    U = te & A.U.values; cnt = pd.Series(1, index=dates[U]).groupby(level=0).sum(); nn = A["name"].nunique(); OUT["dates_with_fewer_than_half_the_names"] = int((cnt < 0.5 * nn).sum())
    def dm(d, m):
        s = pd.Series(d[m], index=dates[m]).groupby(level=0).mean().values; dd = s - s.mean(); v = np.mean(dd * dd)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(dd[k:] * dd[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    def mcs(Ld, m): Mx = pd.DataFrame({k: pd.Series(v[m], index=dates[m]).groupby(level=0).mean() for k, v in Ld.items()}); mc = MCS(Mx, size=0.10, reps=1000, block_size=10, method="R", bootstrap="stationary", seed=0); mc.compute(); return {"included": [str(k) for k in mc.included], "pvalues": {str(k): round(float(v), 3) for k, v in mc.pvalues["Pvalue"].items()}}
    for a in (0.025, 0.01):
        VaR = {CL[0]: A.mu.values + A.sig.values * tq(a, A.nu.values)}; ES = {CL[0]: A.mu.values + A.sig.values * tes(a, A.nu.values)}; ratio = tes(a, mn) / tq(a, mn)
        for nm, (ck, rs) in zip(CL[1:], ((0, 0), (1, 0), (0, 1), (1, 1))): VaR[nm] = mm + sdv(ck, rs) * tq(a, mn); ES[nm] = mm + sdv(ck, rs) * tes(a, mn)
        for nm in FLEX + HIST: VaR[nm] = A["%s__%s" % (nm, a)].values; ES[nm] = mm + (VaR[nm] - mm) * ratio
        for nm in FLEX: VaR[YN(nm)] = np.where(typ == 0, VaR[C2], VaR[nm]); ES[YN(nm)] = np.where(typ == 0, ES[C2], ES[nm])
        ok = U & np.all([np.isfinite(v) for v in VaR.values()], axis=0); big = ok & np.isin(dates, cnt.index[cnt >= 0.5 * nn]); R0, OD = ok & (typ == 0), ok & o
        L = {k: pin(y, v, a) for k, v in VaR.items()}; F = {k: fz0(y, VaR[k], ES[k], a) for k in VaR}; gain = lambda k, m=ok: round(100 * float((L[CL[0]] - L[k])[m].sum() / L[CL[0]][m].sum()), 2)
        edge = lambda k, ref, m=ok: {"edge_pct": round(100 * float((L[k] - L[ref])[m].sum() / L[k][m].sum()), 2), "DM": dm(L[k] - L[ref], m)}   # positive: ref has the lower loss
        fe_ = lambda k, ref, m=ok: {"mean_fz0_difference": round(float((F[k] - F[ref])[m].mean()), 4), "DM": dm(F[k] - F[ref], m)}   # positive: ref has the lower loss
        tot = lambda k, m: float(L[k][m].sum()); bh = min(HIST, key=lambda k: tot(k, ok)); by = min(HYB, key=lambda k: tot(k, ok)); bf = min(FLEX, key=lambda k: tot(k, ok)); ball = min(L, key=lambda k: tot(k, ok))
        def block(m):   # the main comparisons on a set of rows
            return {"rows": int(m.sum()), "history_input_against_calendar_only": {nm: edge(nm, HN(nm), m) for nm in FLEX}, "C3_against_flexible_with_history": {HN(nm): edge(HN(nm), C3, m) for nm in FLEX}, "C2_against_flexible_with_history": {HN(nm): edge(HN(nm), C2, m) for nm in FLEX},
                    "hybrid_against_its_flexible_model": {nm: edge(nm, YN(nm), m) for nm in FLEX}, "hybrid_against_its_flexible_model_with_history": {nm: edge(HN(nm), YN(nm), m) for nm in FLEX}, "C3_against_hybrid": {YN(nm): edge(YN(nm), C3, m) for nm in FLEX}, "C2_against_hybrid": {YN(nm): edge(YN(nm), C2, m) for nm in FLEX},
                    "fz0_C3_against_flexible_with_history": {HN(nm): fe_(HN(nm), C3, m) for nm in FLEX}, "fz0_C3_against_hybrid": {YN(nm): fe_(YN(nm), C3, m) for nm in FLEX}, "fz0_hybrid_against_its_flexible_model_with_history": {nm: fe_(HN(nm), YN(nm), m) for nm in FLEX}}
        gap = lambda nm: float((L[nm] - L[C2])[R0].sum())
        row = {"rows": int(ok.sum()), "gain_over_garch_t_pct": {k: gain(k) for k in VaR if k != CL[0]}, "points_added_by_the_history_input": {nm: round(gain(HN(nm)) - gain(nm), 2) for nm in FLEX}, "breach_pct": {k: round(100 * float((y <= v)[ok].mean()), 2) for k, v in VaR.items()},
               "lowest_loss": ball, "best_flexible_calendar": bf, "best_flexible_with_history": bh, "best_hybrid": by, "share_of_best_model_gain_pct": {"C3": round(100 * gain(C3) / gain(ball), 1), "C2": round(100 * gain(C2) / gain(ball), 1), "C1": round(100 * gain(C1) / gain(ball), 1)},
               "all_days": block(ok), "reaction_days": {"rows": int(R0.sum()), "C2_against_flexible_calendar_only": {nm: edge(nm, C2, R0) for nm in FLEX}, "C2_against_flexible_with_history": {HN(nm): edge(HN(nm), C2, R0) for nm in FLEX}, "history_input_against_calendar_only": {nm: edge(nm, HN(nm), R0) for nm in FLEX},
                                                    "share_of_gap_to_C2_closed_by_the_history_input": {nm: round(1 - gap(HN(nm)) / gap(nm), 2) for nm in FLEX}, "C1_against_flexible_calendar_only": {nm: edge(nm, C1, R0) for nm in FLEX}, "breach_pct": {k: round(100 * float((y <= VaR[k])[R0].mean()), 2) for k in CL + FLEX + HIST}},
               "ordinary_days": {"rows": int(OD.sum()), "history_input_against_calendar_only": {nm: edge(nm, HN(nm), OD) for nm in FLEX}, "C3_against_flexible_with_history": {HN(nm): edge(HN(nm), C3, OD) for nm in FLEX}},
               "mcs_90pct": mcs(L, ok), "fz0": {"mean": {k: round(float(F[k][ok].mean()), 4) for k in F}, "lowest": min(F, key=lambda k: float(F[k][ok].mean())), "mcs_90pct": mcs(F, ok)}}
        if OUT["dates_with_fewer_than_half_the_names"]: row["dates_with_at_least_half_the_names"] = block(big); row["dates_with_at_least_half_the_names"]["reaction_days_C2_against_flexible_with_history"] = {HN(nm): edge(HN(nm), C2, big & (typ == 0)) for nm in FLEX}; row["dates_with_at_least_half_the_names"]["reaction_days_C2_against_flexible_calendar_only"] = {nm: edge(nm, C2, big & (typ == 0)) for nm in FLEX}
        OUT[str(a)] = row; sh = lambda d: {k.replace(", calendar and history inputs", " +H").replace(", calendar inputs", "").replace(", C2 on the reaction day", "").replace("hybrid: ", "hy "): (v.get("edge_pct", v.get("mean_fz0_difference")), v["DM"]) for k, v in d.items()}; ad = row["all_days"]; rd = row["reaction_days"]
        print("== %s  %s%%  rows %d" % (WHAT, 100 * a, row["rows"])); print("  gain over GARCH-t:", row["gain_over_garch_t_pct"]); print("  points added by the history:", row["points_added_by_the_history_input"], "| lowest loss:", ball, "| shares:", row["share_of_best_model_gain_pct"])
        print("  reaction days: C2 against flexible, calendar only:", sh(rd["C2_against_flexible_calendar_only"])); print("  reaction days: C2 against flexible with history:", sh(rd["C2_against_flexible_with_history"])); print("  reaction days: history against calendar only:", sh(rd["history_input_against_calendar_only"]), "| share of gap closed:", rd["share_of_gap_to_C2_closed_by_the_history_input"])
        print("  ordinary days: history against calendar only:", sh(row["ordinary_days"]["history_input_against_calendar_only"]), "| C3 against flexible with history:", sh(row["ordinary_days"]["C3_against_flexible_with_history"]))
        for k in ("history_input_against_calendar_only", "C3_against_flexible_with_history", "C2_against_flexible_with_history", "hybrid_against_its_flexible_model", "hybrid_against_its_flexible_model_with_history", "C3_against_hybrid", "C2_against_hybrid", "fz0_C3_against_flexible_with_history", "fz0_C3_against_hybrid", "fz0_hybrid_against_its_flexible_model_with_history"):
            print("  all days, %s:" % k, sh(ad[k]), ("| dates with half the names: %s" % sh(row["dates_with_at_least_half_the_names"][k])) if "dates_with_at_least_half_the_names" in row else "")
        print("  MCS:", row["mcs_90pct"]["included"], row["mcs_90pct"]["pvalues"]); print("  FZ0 mean:", row["fz0"]["mean"]); print("  FZ0 MCS:", row["fz0"]["mcs_90pct"]["included"], row["fz0"]["mcs_90pct"]["pvalues"], flush=True)
    json.dump(OUT, open(os.path.join(OUTD, TAG + ".json"), "w"), indent=1); lg("wrote %s" % os.path.join(OUTD, TAG + ".json"))
