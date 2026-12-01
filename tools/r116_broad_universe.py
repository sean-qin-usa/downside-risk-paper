# r116_broad_universe.py -- THE CORE RESULT ON A BROAD UNIVERSE: EVERY US COMMON STOCK THAT MEETS ONE RULE.
#
# The single-stock result rests on three panels of about 200 names and one of 478. Published papers whose contribution
# is an empirical fact lean on scale (1,445 stocks in Chassot and Audrino 2026; more than 10,000 in Liu et al. 2026).
# This is the core of the paper, and only the core, on every stock that meets a rule fixed before any return was
# looked at (code/panels/download_crsp_universe.py): ordinary common shares on NYSE, NYSE American or NASDAQ at the end
# of 2015, price at least 5 dollars, at least 1,500 daily returns in 2005 to 2015 and 500 in 2016 to 2024, and (here)
# at least 30 timed announcements before 2016 and 8 after. One calendar split for all names: everything is estimated
# on data to the end of 2015 and scored from 2016 to 2024. No flexible model is fitted.
#   C0  GARCH(1,1)-t per name
#   C1  the calendar GARCH-t of r78: reaction day and the day after out of the likelihood and the recursion; two
#       multipliers for the universe chosen on pre-2016 rows
#   C2  C1 with the firm's own announcement variance on the reaction day (r85; two numbers for the universe, pre-2016)
# Reported: breach rates by type of day; the gain in quantile loss with a Diebold-Mariano statistic on per-date
# losses (Newey-West, 10 lags); per name, unconditional coverage, conditional coverage and the test of the two date
# coefficients alone (r111); the Student-t degrees of freedom of the two fits and the share of each stock's extreme
# days that are reaction days (r114); and all of it by tercile of market value at the end of 2015.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN (2026-12-01). Known beforehand: the three panels and the S&P 500 universe (r102,
# r111, r114, r115); of this universe nothing but the selection rule.
#  P1. GARCH-t's 2.5% VaR is breached on 18% to 27% of reaction days and its 1% VaR on 12% to 20%; its breach rate over
#      all days is within 0.5 points of nominal at 2.5%.
#  P2. C1 gains 5% to 10% over GARCH-t at 2.5% and 8% to 16% at 1%, DM above 8 at both levels.
#  P3. The firm's announcement variance adds 0.2 to 0.7 points of GARCH-t's loss at 2.5%, DM above 2.
#  P4. The test of the date terms rejects GARCH-t for at least 75% of names and C2 for at most 25%; unconditional and
#      conditional coverage reject the two models for shares within 10 points of each other.
#  P5. Leaving the two days out raises the degrees of freedom for at least 85% of names, by a median of at least 0.8.
#  P6. Reaction days are 20% to 30% of a stock's worst 1% of days by standardized return and 45% to 65% of its worst
#      0.1%.
#  P7. All three terciles of market value show it: GARCH-t breached on at least 15% of reaction days and C1 gaining at
#      least 4% at 2.5% in each; the gain is largest in the smallest tercile.
# How to read it. If P1, P2 and P4 hold, the paper's core finding stands on a universe ten times the size of any panel
# used so far and is not a property of how those panels were chosen. If the breach rate or the gain is under half of
# what the panels show, the panels were unrepresentative and the paper must say so and report these numbers.
# Usage: python tools/r116_broad_universe.py     (needs data/panels/crsp_universe/ and data/panels/earnings_ibes_universe/)
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from arch import arch_model
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "tools")); ARGV = sys.argv; sys.argv = [ARGV[0], "universe"]
import r78_calendar_garch as R78   # nll and filt of the masked GARCH-t
sys.argv = ARGV; OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r116"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f); SPLIT = np.datetime64("2016-01-01"); AL = (0.025, 0.01); t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q)); xlogy = lambda x, y: np.where(x > 0, x * np.log(np.maximum(y, 1e-300)), 0.0)
def uc(h, a): n, x = len(h), float(h.sum()); p = x / n; return float(-2 * (xlogy(n - x, 1 - a) + xlogy(x, a) - xlogy(n - x, 1 - p) - xlogy(x, p)))
def ind(h):
    a_, b_ = h[:-1], h[1:]; n00 = float(((a_ == 0) & (b_ == 0)).sum()); n01 = float(((a_ == 0) & (b_ == 1)).sum()); n10 = float(((a_ == 1) & (b_ == 0)).sum()); n11 = float(((a_ == 1) & (b_ == 1)).sum())
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    return float(-2 * (xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p) - xlogy(n00, 1 - p01) - xlogy(n01, p01) - xlogy(n10, 1 - p11) - xlogy(n11, p11)))
def date_only(h, X):   # Wald test of the reaction-day and day-after coefficients, the breach rate free (r111)
    p = float(h.mean())
    if p <= 0 or p >= 1: return np.nan
    try: Ci = np.linalg.inv(X.T @ X); b = Ci @ (X.T @ h); return float(b[1:] @ np.linalg.solve(Ci[1:, 1:], b[1:]) / (p * (1 - p)))
    except np.linalg.LinAlgError: return np.nan

def work(job):
    key, y, dates, cap = job
    try:
        fn = DP(os.path.join("earnings_ibes_universe", "%d.csv" % key))
        if not os.path.exists(fn): return key, "no announcement record"
        a = pd.read_csv(fn)["announcement"].astype(str); a = a[a.str.len() >= 16]; d0 = pd.DatetimeIndex(a.str[:10]).values
        if (d0 < SPLIT).sum() < 30 or (d0 >= SPLIT).sum() < 8: return key, "fewer than 30 announcements before 2016 or 8 after"
        n = len(y); ne = int((dates < SPLIT).sum()); hr = a.str[11:13].astype(int).values + a.str[14:16].astype(int).values / 60.0; p = np.searchsorted(dates, d0); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == d0[inr]; p = p + ((hr >= 16) & same); p = p[p < n]
        r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0; k0 = int(np.argmax(dates >= d0.min()))
        if ne - k0 < 750: return key, "fewer than 750 days before 2016 with a calendar"
        pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; mu, nu, al, be = float(pr["mu"]), float(pr["nu"]), float(pr["alpha[1]"]), float(pr["beta[1]"]); sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
        yy = y[k0:]; mk = (r0 | r1)[k0:]; ye, me = yy[:ne - k0], mk[:ne - k0]; keep = ~me; v = float(np.var(ye[keep])); best = None   # the masked fit of r78
        for x0 in ([mu, 0.0, al, be, nu], [float(np.mean(ye[keep])), 0.0, 0.08, 0.87, 6.0]):
            x0 = list(x0); x0[1] = max(v * (1 - x0[2] - x0[3]), v * 0.01); r = optimize.minimize(R78.nll, x0, args=(ye, me, v, keep), method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-6})
            if best is None or r.fun < best.fun: best = r
        th = best.x; ms = np.sqrt(R78.filt(th, yy, mk, v)); mm, mn = float(th[0]), float(th[4]); i = np.arange(k0 + 126, n); j = i - k0; typ = np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8); te = i >= ne
        e2 = np.where(typ == 0, (y[i] - mm) ** 2, np.nan); s2 = np.where(typ == 0, ms[j] ** 2, np.nan); rr = np.flatnonzero(typ == 0); H = np.full(len(i), np.nan)   # the firm's announcement history, as r85: the last eight, at least three
        if len(rr) > 3: H[rr] = (pd.Series(e2[rr]).shift(1).rolling(8, min_periods=3).mean() - pd.Series(s2[rr]).shift(1).rolling(8, min_periods=3).mean()).clip(lower=0).values
        sb = float(np.mean(ms[j][(typ == 2) & ~te] ** 2)); f32 = lambda x: np.asarray(x, dtype=np.float32)
        return key, dict(d=dates[i].astype("datetime64[D]").astype(np.int32), y=f32(y[i]), sig=f32(sig[i]), ms=f32(ms[j]), typ=typ, te=te, H=f32(H), mu=mu, nu=nu, mm=mm, mn=mn, sb=sb, cap=cap)
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]

if __name__ == "__main__":
    D = pd.read_pickle(DP(os.path.join("crsp_universe", "daily.pkl"))); capm = D[D.date < "2016-01-01"].groupby("permno")["cap"].last(); jobs = [(int(k), g["ret"].values.astype(float), g["date"].values.astype("datetime64[ns]"), float(capm.get(k, np.nan))) for k, g in D.groupby("permno")]; jobs = jobs[:int(os.environ.get("R116_MAXN", "1000000"))]; del D
    lg("%d stocks in the download" % len(jobs))
    with Pool(int(os.environ.get("R116_WORKERS", "15"))) as pool: res = pool.map(work, jobs, chunksize=4)
    Rr = {k: v for k, v in res if isinstance(v, dict)}; why = pd.Series([v for k, v in res if not isinstance(v, dict)]).value_counts().to_dict(); names = list(Rr); lg("%d stocks fitted; left out: %s" % (len(names), why))
    cat = lambda f: np.concatenate([f(Rr[k]) for k in names]); rep = lambda f: np.concatenate([np.full(len(Rr[k]["y"]), f(Rr[k])) for k in names]); y, sig, ms, typ, te, H, dd = (cat(lambda o, c=c: o[c]) for c in ("y", "sig", "ms", "typ", "te", "H", "d")); y, sig, ms, H = (x.astype(float) for x in (y, sig, ms, H))
    mu, nu, mm, mn, sb, cap = (rep(lambda o, c=c: o[c]) for c in ("mu", "nu", "mm", "mn", "sb", "cap")); nid = np.concatenate([np.full(len(Rr[k]["y"]), i_) for i_, k in enumerate(names)]); pre = ~te; o = typ == 2; b25 = tq(0.025, mn); del Rr, res
    if os.environ.get("R116_SAVE"): np.savez_compressed(DP(os.path.join("crsp_universe", "r116rows.npz")), names=np.array(names), nid=nid.astype(np.int32), d=dd, y=y.astype(np.float32), sig=sig.astype(np.float32), ms=ms.astype(np.float32), typ=typ, te=te, H=H.astype(np.float32), mu=mu.astype(np.float32), nu=nu.astype(np.float32), mm=mm.astype(np.float32), mn=mn.astype(np.float32), sb=sb.astype(np.float32), cap=cap); lg("per-row table saved (data/panels/crsp_universe/r116rows.npz, not committed)")   # for tools/r117
    # ---- the universe's numbers, on pre-2016 rows (the rules of r82 and r85)
    CG = np.round(np.arange(1.0, 6.001, 0.1), 2); cfit = lambda f: float(CG[int(np.argmin([pin(y[f], mm[f] + c * ms[f] * b25[f], 0.025).sum() for c in CG]))]); c0 = cfit(pre & (typ == 0)); c1 = cfit(pre & (typ == 1)); fe = pre & (typ == 0) & np.isfinite(H)
    TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2); le = lambda sd: pin(y[fe], mm[fe] + sd * b25[fe], 0.025).sum(); s2e, sbe, He = ms[fe] ** 2, sb[fe], H[fe]
    th1 = float(TG[int(np.argmin([le(np.sqrt(s2e + t_ * sbe)) for t_ in TG]))]); bestv = (1e30, None)
    for t_ in TG:
        for w_ in WG:
            l_ = le(np.sqrt(s2e + (1 - w_) * t_ * sbe + w_ * He))
            if l_ < bestv[0]: bestv = (l_, (float(t_), float(w_)))
    th2, w2 = bestv[1]; J = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * np.nan_to_num(H), th1 * sb); sd1 = np.where(typ == 0, c0 * ms, np.where(typ == 1, c1 * ms, ms)); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J), sd1); lg("multipliers %.1f, %.1f; announcement variance %.1f, %.1f, %.1f" % (c0, c1, th1, th2, w2))
    cap_n = np.array([cap[nid == i_][0] for i_ in range(len(names))]); ter_n = np.digitize(cap_n, np.nanquantile(cap_n, [1 / 3, 2 / 3])); ter = ter_n[nid]; TER = ("smallest third", "middle third", "largest third")
    def dm(d, m):
        s = pd.Series(d[m]).groupby(dd[m]).mean().values; x = s - s.mean(); v = np.mean(x * x)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(x[k:] * x[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    z = (y - mu) / sig; OUT = {"universe": "US common stocks, one rule (see code/panels/download_crsp_universe.py); estimated to 2015, scored 2016-2024", "predictions_written_before_run": "see the script header (P1-P7)", "names": len(names), "left_out": why, "test_rows": int(te.sum()), "all_rows": int(len(y)), "share_of_days_that_are_reaction_days_pct": round(100 * float((typ == 0).mean()), 2),
           "parameters_pre_2016": {"c0": c0, "c1": c1, "theta_no_history": th1, "theta": th2, "w": w2}, "median_market_value_end_2015_millions_by_tercile": {TER[g]: round(float(np.nanmedian(cap_n[ter_n == g])) / 1000.0, 0) for g in range(3)}}
    dfn = pd.DataFrame({"n": nid, "nu": nu, "mn": mn}).groupby("n").first(); OUT["degrees_of_freedom"] = {"all days, median": round(float(dfn.nu.median()), 2), "two days left out, median": round(float(dfn.mn.median()), 2), "median_rise": round(float((dfn.mn - dfn.nu).median()), 2), "share_of_stocks_with_a_rise": round(float((dfn.mn > dfn.nu).mean()), 3)}
    zdf = pd.DataFrame({"n": nid, "z": z, "rd": typ == 0}); g = zdf.groupby("n")["z"]; OUT["share_of_extreme_days_that_are_reaction_days_pct"] = {}
    for q in (0.05, 0.01, 0.005, 0.001): lo = g.transform(lambda s_: s_.quantile(q)).values; hi = g.transform(lambda s_: s_.quantile(1 - q)).values; OUT["share_of_extreme_days_that_are_reaction_days_pct"][str(q)] = {"losses": round(100 * float((typ == 0)[z <= lo].mean()), 1), "gains": round(100 * float((typ == 0)[z >= hi].mean()), 1)}
    idx = [np.flatnonzero((nid == i_) & te) for i_ in range(len(names))]
    for a in AL:
        V = {"GARCH-t": mu + sig * tq(a, nu), "calendar GARCH-t (C1)": mm + sd1 * tq(a, mn), "with the firm's announcement variance (C2)": mm + sd2 * tq(a, mn)}; L = {k: pin(y, v, a) for k, v in V.items()}; K = list(V); gain = lambda k, ref, m: round(100 * float((L[ref] - L[k])[m].sum() / L[ref][m].sum()), 2)
        row = {"breach_pct": {k: {lab: round(100 * float((y <= v)[te & m_].mean()), 2) for lab, m_ in (("all days", np.ones(len(y), bool)), ("reaction days", typ == 0), ("day after", typ == 1), ("other days", o))} for k, v in V.items()},
               "C1_over_garch_t": {"gain_pct": gain(K[1], K[0], te), "DM": dm(L[K[0]] - L[K[1]], te)}, "C2_over_C1": {"points_of_garch_t_loss": round(100 * float((L[K[1]] - L[K[2]])[te].sum() / L[K[0]][te].sum()), 2), "DM": dm(L[K[1]] - L[K[2]], te)}, "C2_over_garch_t_gain_pct": gain(K[2], K[0], te),
               "by_market_value": {TER[g_]: {"names": int((ter_n == g_).sum()), "garch_t_breach_reaction_days_pct": round(100 * float((y <= V[K[0]])[te & (typ == 0) & (ter == g_)].mean()), 2), "C1_over_garch_t_gain_pct": gain(K[1], K[0], te & (ter == g_)), "DM": dm(L[K[0]] - L[K[1]], te & (ter == g_))} for g_ in range(3)}, "tests_share_of_names_rejected_at_5pct": {}}
        for k, v in V.items():
            hit = (y <= v).astype(float); P = {"UC": [], "CC": [], "date terms only": []}
            for ii in idx:
                if len(ii) < 500: continue
                h = hit[ii]; r0_ = (typ[ii] == 0).astype(float); r1_ = (typ[ii] == 1).astype(float); P["UC"].append(float(stats.chi2.sf(uc(h, a), 1))); P["CC"].append(float(stats.chi2.sf(uc(h, a) + ind(h), 2)))
                if r0_.sum() >= 8:
                    st_ = date_only(h, np.column_stack([np.ones(len(h)), r0_, r1_]))
                    if np.isfinite(st_): P["date terms only"].append(float(stats.chi2.sf(st_, 2)))
            row["tests_share_of_names_rejected_at_5pct"][k] = {t_: round(float(np.mean(np.array(p_) < 0.05)), 3) for t_, p_ in P.items()}; row["tests_share_of_names_rejected_at_5pct"][k]["names_tested"] = len(P["UC"])
        OUT[str(a)] = row; lg("%s%%: breach %s | C1 over GARCH-t %s | C2 over C1 %s | by size %s | tests %s" % (100 * a, row["breach_pct"], row["C1_over_garch_t"], row["C2_over_C1"], row["by_market_value"], row["tests_share_of_names_rejected_at_5pct"]))
    json.dump(OUT, open(os.path.join(OUTD, os.environ.get("R116_TAG", "universe") + ".json"), "w"), indent=1); lg("degrees of freedom %s; tail shares %s; wrote the result file" % (OUT["degrees_of_freedom"], OUT["share_of_extreme_days_that_are_reaction_days_pct"]))
