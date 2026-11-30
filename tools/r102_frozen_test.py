# r102_frozen_test.py -- THE COMBINED CLASSICAL MODEL ON A SAMPLE IT WAS NOT BUILT ON, AND THE FLEXIBLE MODELS WITH AN
# EXPECTED SHORTFALL OF THEIR OWN.
#
# Two weaknesses of r100 and r101, each answered by one run of the same code.
#   (1) The combined classical model C3 was assembled on the two panels it is tested on. The six rescaling variables
#       of r87 were chosen after studying the flexible models' forecasts on those panels' test dates; only the
#       coefficients come from earlier rows. C3 has never been run on a sample that played no part in building it.
#       The holdout panel is one: the 200 CRSP stocks of 2000 to 2013 (r92 used it for the calendar and the equation
#       only; no flexible model and no part of C3 beyond the two multipliers has been fitted to it). Here the whole
#       comparison of r100 is run on it with nothing changed: the same variables, the same functional forms, the same
#       fitting rules, the same flexible models with the same settings, every number chosen on that panel's own
#       pre-test rows. Protocol of the CRSP panel (r81): per name the first 60% of days is the estimation window, the
#       first 45% trains the pooled trees and the network, the next 15% validates the network, the last 40% is the
#       test (mid-2008 to 2013, the financial crisis included). Names: at least 44 announcements on record (r92).
#   (2) The flexible models retrained with calendar inputs forecast no expected shortfall, so r101 gave them one from
#       their VaR. Here they get their own, by the rule the paper's stored trees use (panel_study.py, "body"): twenty
#       further quantile models at the levels a(j+0.5)/20, j = 0..19, whose mean is the ES at level a, capped at the
#       VaR. For the trees that is forty more pooled fits per scale. For the network it is a second network with the
#       same inputs, layers, seeds and stopping rule and 51 outputs (the eleven levels and the forty below), since one
#       network forecasts all its levels at once; its VaR is its own output at a. The eleven-level network of r81 is
#       kept beside it with the ES of r101.
# The script takes one panel per call: holdout | canon | us_largecap. On the two development panels it rebuilds what
# r79/r81, calpanel, r82, r85 and r100 built (checked against their stored numbers, on the rows of r100) and adds (2).
#
# Models, every parameter chosen before the test period (names as in r100):
#   C0 GARCH-t; C1 masked calendar GARCH-t; C2 C1 with the firm's announcement variance on the reaction day;
#   C1b C1 with the six-number rescaling on ordinary days; C3 both.
#   Flexible, calendar inputs: trees, trees on the robust scale, trees on the masked scale, the neural network; each
#   also with its own ES; and the same models without the calendar (VaR only).
#   Holdout only: C3 with every number carried over from the CRSP panel of 2014 to 2024 (r100's file), nothing
#   re-estimated. That is a test of whether the numbers are stable across decades, not of the model.
# Scores: 1% and 2.5% quantile loss; FZ0 (r101); Diebold-Mariano on per-date losses, Newey-West (10); the 90% model
# confidence set (1000 stationary-bootstrap draws, block 10, seed 0).
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-29). Known beforehand about the holdout panel: r92 (GARCH-t breached on
# 18.4% of reaction days at 2.5%; two multipliers on the plain filter, 2.4 and 1.0, gain 3.1% at 2.5% and 5.1% at 1%;
# mean squared residual 6.3 on the reaction day against 13.4 on the CRSP panel). Known about the development panels:
# r100 and r101.
# THE PASS RULE for (1), fixed here: on quantile loss C3's Diebold-Mariano statistic against the best of the four
# flexible models with calendar inputs is above -2 at 2.5% and at 1%, and C3 is in the 90% confidence set at 2.5%.
# If it fails, Section 19's claim holds only on the panels C3 was built on and the paper's claim falls back to what
# C1 and the pieces deliver here.
#  H1. The calendar facts repeat: C1 gains 3% to 5% over GARCH-t at 2.5% and 5% to 9% at 1% (DM above 5), and the
#      calendar inputs give each flexible model at least 1.5% over its own retrain without them at 2.5% (DM above 3).
#  H2. The pieces: the announcement variance adds 0.1 to 0.5 points and the rescaling 0.2 to 1.2 points at 2.5%; C3
#      gains 3.6% to 6.2% over GARCH-t.
#  H3. The pass rule holds. C3 also has the lower 2.5% loss against the neural network, which works on returns and
#      was trained on 2000 to 2006.
#  H4. C3's gain over GARCH-t is at least 85% of the best flexible model's at both levels.
#  H5. On reaction days C3 has the lower loss against each of the four flexible models (DM above 2 for at least two);
#      on ordinary days it is between 1.2% behind and 0.5% ahead of the best of them.
#  H6. The rescaling fitted on the holdout's pre-test rows has the signs it has on both development panels: firm part
#      of the shock share -0.7 to -0.2, market part +0.3 to +1.5, today's level less the panel level -0.15 to 0.
#  H7. With the CRSP panel's numbers C3 is 0.2 to 1.5 points worse than with its own and still gains at least 2% over
#      GARCH-t (the announcement effect was half the size before 2014, so 3.9 on the reaction day is too wide).
#  H8. Joint score, each flexible model with the better of its two ES: at 1% C3's DM against the best is above -2 and
#      C3 is in the 90% set; at 2.5% the DM is between -3.5 and +1 (no confident call).
# (A trial run on 30 names of the holdout, R102_MAXN=30, was made to test the code after the lines above were written
# and before the full runs. Three follow-ups written after the first results are marked as such in the code below.)
# Development panels, own ES:
#  G1. (a check, not a prediction) the retrained trees reproduce the stored VaR to 1e-6 and the parameters of C3
#      reproduce r100's.
#  G2. US large caps: the best flexible model with its own ES is ahead of C3 on FZ0 with DM below -2 at one level at
#      least (the stored trees on the robust scale, without the calendar, already are: -2.0 and -2.2).
#  G3. CRSP panel: the best flexible model stays ahead at 2.5% (DM below -2); at 1% the DM stays above -2.
#  G4. C3's reduction of FZ0 over GARCH-t is at least 88% of the best model's in all four cells.
#  G5. The trees' own ES gives a lower FZ0 than the ES r101 assumed for them on US large caps at both levels; on the
#      CRSP panel at 1% it gives a higher one.
# Usage: GBC_PROJ=<crsp dir> python tools/r102_frozen_test.py holdout | canon        python tools/r102_frozen_test.py us_largecap
#        (holdout: data/panels/earnings_ibes_holdout/; development panels: the calendar cache and the r82, r100 files)
#        R102_SCORE=1 scores again from the saved per-row table (data/panels/<panel>_r102rows.pkl, not committed).
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from arch import arch_model
from arch.bootstrap import MCS
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(ROOT, "code", "panels")); sys.path.insert(0, os.path.join(ROOT, "tools"))
ARGV = sys.argv; sys.argv = [ARGV[0], "us_largecap"]   # panel_study and r78 read a panel name at import; only their functions and the us_largecap settings are used
import r82_two_fix_garch as R82   # cal_flags, shock_D; it imports panel_study and r78
sys.argv = ARGV; P, R78, C = R82.P, R82.R78, R82.C; TAUS, ZX = P.TAUS, P.ZX; WHAT = sys.argv[1]; AL = (0.01, 0.025); JT = [TAUS.index(a) for a in AL]; NW = int(os.environ.get("R102_WORKERS", "15")); TAG = os.environ.get("R102_TAG", WHAT)
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r102"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); tes = lambda a, nu: -stats.t.pdf(stats.t.ppf(a, nu), nu) * (nu + stats.t.ppf(a, nu) ** 2) / ((nu - 1) * a) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))
def fz0(r, v, e, a): v = np.minimum(v, -1e-8); e = np.minimum(e, v); return -(1.0 / (a * e)) * (r <= v) * (v - r) + v / e + np.log(-e) - 1.0
SUB = {a: [round(a * (j + 0.5) / 20, 12) for j in range(20)] for a in AL}; LV = sorted(set(TAUS) | {t for a in AL for t in SUB[a]})   # the 20 levels below each a (panel_study.py, SUBN = 20)
FLEX = ("trees, calendar inputs", "trees on robust scale, calendar inputs", "trees on masked scale, calendar inputs", "neural network, calendar inputs"); NX = "neural network with tail levels, calendar inputs"
NOCAL = ("trees, retrained", "trees on robust scale, retrained", "neural network, retrained"); CL = ("C0 GARCH-t", "C1 masked calendar GARCH-t", "C2 with the second clock", "C1b with the rescaling", "C3 combined classical"); C3, C1 = CL[4], CL[1]; CT = "C3 with the CRSP panel's parameters"

def series(what):
    """Per name: returns in percent, dates, the training and validation rows of the pooled models, the first test row, the announcements, the GARCH filter."""
    S = {}
    if what == "us_largecap":
        for k in pd.unique(pd.read_pickle(DP(what + "_calcache.pkl"))["name"]):
            s = pd.read_csv(os.path.join(P.DDIR, k.replace("=", "_") + ".csv"), index_col=0, parse_dates=True)["Close"]; s = s[(s > 0) & (s.index <= P.END)]; r = (s.pct_change() * 100).dropna(); r = r[np.isfinite(r)]; d = r.index
            S[k] = (r.values.astype(float), d, np.asarray(d < P.CAL0), np.asarray((d >= P.CAL0) & (d < P.TEST0)), int((d < P.TEST0).sum()), pd.read_csv(DP(os.path.join("earnings", k + ".csv")))["announcement"].astype(str), "arch")
        return S
    hold = what == "holdout"; rr = pd.read_csv(os.path.join(os.environ["GBC_PROJ"], "holdout_panel_2000_2013.csv" if hold else "crsp_panel_returns.csv"), dtype={"permno": "int32"}); rr["date"] = pd.to_datetime(rr["date"]); rr["ret"] = pd.to_numeric(rr["ret"], errors="coerce") * 100.0
    if hold: rr = rr.dropna(subset=["ret"])
    for k in (sorted(str(p) for p in rr.permno.unique()) if hold else pd.unique(pd.read_pickle(DP(what + "_calcache.pkl"))["name"])):
        fn = DP(os.path.join("earnings_ibes_holdout" if hold else "earnings_ibes", k + ".csv"))
        if not os.path.exists(fn): continue
        a = pd.read_csv(fn)["announcement"].astype(str); a = a[a.str.len() >= 16]
        if hold and len(a) < 44: continue
        g = rr[rr.permno == int(k)].sort_values("date"); y = g["ret"].values.astype(float); n = len(y); sp = int(n * 0.6); cp = int(sp * 0.75); ix = np.arange(n)
        S[k] = (y, pd.DatetimeIndex(g["date"].values), ix < cp, (ix >= cp) & (ix < sp), sp, a, "manual")
    return S

def work(job):   # r79/r81's per-name step and calpanel's, in one
    key, y, dates, tr, ca, ne, a, loo, mode = job
    try:
        n = len(y); te = np.arange(n) >= ne; r0, r1 = R82.cal_flags(a, dates); known = np.isfinite(r0)
        last = np.maximum.accumulate(np.where(r0 == 1, np.arange(n), -1)); lastp = np.concatenate([[-1], last[:-1]]); ds = np.minimum(np.where(lastp >= 0, np.arange(n) - lastp, 63), 63).astype(float); ds[~known] = np.nan; cal = np.column_stack([r0, r1, ds])
        pr = arch_model(y[:ne], vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False).params; mu, nu, om, al, be = float(pr["mu"]), float(pr["nu"]), float(pr["omega"]), float(pr["alpha[1]"]), float(pr["beta[1]"])
        if mode == "manual":
            e = y - mu; s2 = np.empty(n); s2[0] = np.var(y[:ne])
            for k in range(1, n): s2[k] = max(om + al * e[k - 1] ** 2 + be * s2[k - 1], 1e-8)
            sig = np.sqrt(s2)
        else: sig = np.asarray(arch_model(y, vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(pr.values).conditional_volatility)
        bx = C.fit_bteg(y[:ne]); bmu, bom, phi, kap, bnu = C.bteg_unpack(bx); bsd = np.exp(C._bteg_filter(y, bmu, bom, phi, kap, bnu)) * math.sqrt(bnu / (bnu - 2))
        _, fm = R78.fit_one((key, y, r0, r1, ne, [mu, 0.0, al, be, nu]))
        if fm is None: return key, "fewer than 750 pre-test days with a calendar"
        k0 = fm["k0"]; th = fm["masked"]["th"]; mm, mal, mbe, mnu = float(th[0]), float(th[2]), float(th[3]), float(th[4]); ms2 = np.full(n, np.nan); ms2[k0:] = fm["masked"]["s2"]; msig = np.sqrt(ms2); mk = (r0 == 1) | (r1 == 1)
        zm = (y - mm) / msig; Dm = np.full(n, np.nan); sm = np.zeros(n, int); d_, s_ = R82.shock_D(zm[k0:], ms2[k0:], mal, mbe, mk[k0:]); Dm[k0:] = d_; sm[k0:] = s_ + k0
        ok = np.isfinite(loo[:ne]); b = float(np.polyfit(loo[:ne][ok], y[:ne][ok], 1)[0]) if ok.sum() > 250 else np.nan; wm = np.nan_to_num(np.clip(b * loo[sm] / np.where(np.abs(y[sm] - mm) > 1e-9, y[sm] - mm, np.nan), 0, 1))
        o = {"y": y[te], "cal": cal[te]}
        for lab, sg, m_ in (("g", sig, mu), ("b", bsd, bmu), ("m", msig, mm)):
            df = C.feats(y, np.where(np.isfinite(sg), sg, 1.0), m_); f = df[ZX].values; f[~np.isfinite(sg)] = np.nan; okf = np.isfinite(f).all(1) & known & np.isfinite(sg)
            o[lab] = dict(Xtr=f[tr & okf], Ctr=cal[tr & okf], ztr=df["z"].values[tr & okf], Xte=f[te], sig=sg[te], mu=m_, itr=np.where(tr & okf)[0])   # itr: the day index of each training row (read by r103)
            if lab == "m": logsig = df["logsig"].values
        scn = float(np.std(y[tr])); F = P.nfeat(y / scn); okn = np.isfinite(F).all(1) & known
        o["n"] = dict(Ftr=F[tr & okn], Ctr=cal[tr & okn], ytr=y[tr & okn] / scn, Fva=F[ca & okn], Cva=cal[ca & okn], yva=y[ca & okn] / scn, Fte=np.nan_to_num(F[te]), scn=scn, itr=np.where(tr & okn)[0], iva=np.where(ca & okn)[0]); o["ne"] = ne; o["n_days"] = n
        i = np.arange(k0 + 126, n); o["A"] = pd.DataFrame({"name": key, "date": dates[i], "y": y[i], "r0": r0[i], "r1": r1[i], "ds": ds[i], "sig": sig[i], "mu": mu, "nu": nu, "msig": msig[i], "mmu": mm, "mnu": mnu, "Dm": Dm[i], "wm": wm[i], "logsig": logsig[i], "test": i >= ne, "pos": i - ne})
        return key, o
    except Exception as e:
        return key, "failed: %s" % str(e)[:100]

POOLS = {}
def fit_job(a):
    key, t = a; X, z = POOLS[key]
    return key, t, HistGradientBoostingRegressor(loss="quantile", quantile=t, random_state=0, **P.HGB).fit(X, z)

def neural(tr, va, te, levels, dev=None):   # panel_study.neural with the levels as an argument; with levels = TAUS it is that function
    import torch, torch.nn as nn
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu"); tt = torch.tensor(levels, dtype=torch.float32, device=dev); T_ = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=dev)
    mu_x, sd_x = tr[0].mean(0), tr[0].std(0) + 1e-8; Xtr, Ytr, Xva, Yva, Xte = T_((tr[0] - mu_x) / sd_x), T_(tr[1]), T_((va[0] - mu_x) / sd_x), T_(va[1]), T_((te - mu_x) / sd_x)
    pb = lambda q, y: torch.maximum(tt * (y[:, None] - q), (tt - 1) * (y[:, None] - q)).mean(); preds = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed); net = nn.Sequential(nn.Linear(tr[0].shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(levels))).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); best = (1e9, None); bad = 0
        for ep in range(60):
            net.train(); perm = torch.randperm(len(Xtr), device=dev)
            for i in range(0, len(Xtr), 4096):
                b = perm[i:i + 4096]; opt.zero_grad(); loss = pb(torch.sort(net(Xtr[b]), dim=1).values, Ytr[b]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = float(pb(torch.sort(net(Xva), dim=1).values, Yva))
            if v < best[0] - 1e-6: best = (v, {k: w.clone() for k, w in net.state_dict().items()}); bad = 0
            else:
                bad += 1
                if bad >= 5: break
        net.load_state_dict(best[1]); net.eval()
        with torch.no_grad(): preds.append(torch.cat([torch.sort(net(Xte[i:i + 200000]), dim=1).values for i in range(0, len(Xte), 200000)]).cpu().numpy())
    return np.mean(preds, axis=0)

def build():
    SER = series(WHAT); keys = list(SER)[:int(os.environ.get("R102_MAXN", "100000"))]; W = pd.DataFrame({k: pd.Series(SER[k][0], index=SER[k][1]) for k in keys}); sm_, ct_ = W.sum(1), W.count(1); jobs = []
    for k in keys:
        y, dates, tr, ca, ne, a, mode = SER[k]; c = ct_.reindex(dates).values; loo = np.where(c >= 6, (sm_.reindex(dates).values - y) / np.maximum(c - 1, 1), np.nan); jobs.append((k, y, dates, tr, ca, ne, a, loo, mode))
    with Pool(NW) as pool: res = pool.map(work, jobs, chunksize=1)
    Rr = {k: v for k, v in res if isinstance(v, dict)}; names = list(Rr); why = pd.Series([v for k, v in res if not isinstance(v, dict)]).value_counts().to_dict(); lg("%s: %d names with a calendar and a masked fit (of %d; left out: %s)" % (WHAT, len(names), len(keys), why))
    cat = lambda f: np.concatenate([f(Rr[t]) for t in names]); rep = lambda f: np.concatenate([np.full(len(Rr[t]["y"]), f(Rr[t])) for t in names])
    for lab in ("g", "b", "m"):
        X = cat(lambda o: o[lab]["Xtr"]); Cc = cat(lambda o: o[lab]["Ctr"]); z = cat(lambda o: o[lab]["ztr"])
        if lab != "m": POOLS[lab] = (X, z)
        POOLS[lab + "_cal"] = (np.hstack([X, Cc]), z)
    with Pool(NW) as pool: fitted = pool.map(fit_job, [(k, t) for k in POOLS for t in TAUS] + [(k, t) for k in POOLS if k.endswith("_cal") for a in AL for t in SUB[a]], chunksize=1)
    MOD = {(k, t): m for k, t, m in fitted}; lg("pooled trees fitted: %d models on %d rows" % (len(MOD), len(POOLS["g"][1])))
    CAL = cat(lambda o: o["cal"]); n = len(CAL); V = {}; ES = {}
    for lab, nm in (("g", "trees"), ("b", "trees on robust scale"), ("m", "trees on masked scale")):
        Xte = cat(lambda o: o[lab]["Xte"]); S = cat(lambda o: o[lab]["sig"]); M_ = rep(lambda o: o[lab]["mu"])
        for key, suf, XX in ((lab, ", retrained", Xte), (lab + "_cal", ", calendar inputs", np.hstack([Xte, CAL]))):
            if key not in POOLS: continue
            ok = np.isfinite(XX).all(1) & np.isfinite(S); zq = np.full((n, len(TAUS)), np.nan)
            for j, t in enumerate(TAUS): zq[ok, j] = MOD[(key, t)].predict(XX[ok])
            zs = np.sort(zq, 1); V[nm + suf] = (M_[:, None] + S[:, None] * zs)[:, JT]
            if key.endswith("_cal"):   # the trees' own ES: the mean of the twenty quantile models below a, capped at the VaR
                ez = np.full((n, 2), np.nan)
                for c, a in enumerate(AL): ez[ok, c] = np.minimum(np.column_stack([MOD[(key, t)].predict(XX[ok]) for t in SUB[a]]).mean(1), zs[ok, TAUS.index(a)] - 1e-6)
                ES[nm + suf] = M_[:, None] + S[:, None] * ez
    lg("trees predicted")
    ntr = lambda c: (np.hstack([cat(lambda o: o["n"]["Ftr"]), cat(lambda o: o["n"]["Ctr"])]) if c else cat(lambda o: o["n"]["Ftr"]), cat(lambda o: o["n"]["ytr"]))
    nva = lambda c: (np.hstack([cat(lambda o: o["n"]["Fva"]), cat(lambda o: o["n"]["Cva"])]) if c else cat(lambda o: o["n"]["Fva"]), cat(lambda o: o["n"]["yva"]))
    Fte = cat(lambda o: o["n"]["Fte"]); scn = rep(lambda o: o["n"]["scn"]); FC = np.hstack([Fte, np.nan_to_num(CAL)])
    def nn_(tr, va, te, lv):
        try: return neural(tr, va, te, lv)
        except RuntimeError as e: lg("network on the GPU failed (%s); on the CPU instead" % str(e)[:60]); return neural(tr, va, te, lv, "cpu")
    V["neural network, retrained"] = (nn_(ntr(0), nva(0), Fte, TAUS) * scn[:, None])[:, JT]; V["neural network, calendar inputs"] = (nn_(ntr(1), nva(1), FC, TAUS) * scn[:, None])[:, JT]
    q = nn_(ntr(1), nva(1), FC, LV) * scn[:, None]; V[NX] = q[:, [LV.index(a) for a in AL]]; ES[NX] = np.column_stack([q[:, [LV.index(t) for t in SUB[a]]].mean(1) for a in AL]); lg("neural networks fitted (%d training rows)" % len(ntr(0)[1]))
    off = dict(zip(names, np.concatenate([[0], np.cumsum([len(Rr[t]["y"]) for t in names])[:-1]]))); A = pd.concat([Rr[t]["A"].assign(gp=np.where(Rr[t]["A"].test, Rr[t]["A"].pos + off[t], -1)) for t in names], ignore_index=True); gp = A.gp.values; ist = gp >= 0; new = {}
    for pre_, D in (("", V), ("ES ", ES)):
        for nm, q in D.items():
            for c, a in enumerate(AL): v = np.full(len(A), np.nan); v[ist] = q[gp[ist], c]; new["%s%s__%s" % (pre_, nm, a)] = v
    A = pd.concat([A.drop(columns=["pos", "gp"]), pd.DataFrame(new)], axis=1); A["U"] = A.test & np.isfinite(A[list(new)]).all(1) & np.isfinite(A[["r0", "r1", "ds"]]).all(1); A.attrs["left_out"] = why; A.to_pickle(DP(TAG + "_r102rows.pkl")); return A

if __name__ == "__main__":
    A = pd.read_pickle(DP(TAG + "_r102rows.pkl")) if os.environ.get("R102_SCORE") else build(); DEV = WHAT != "holdout"
    OUT = {"universe": WHAT, "names": int(A["name"].nunique()), "left_out": A.attrs.get("left_out"), "predictions_written_before_run": "see the script header (the pass rule, H1-H8, G1-G5)", "own_ES_rule": "mean of the quantile forecasts at the levels a(j+0.5)/20, j = 0..19, capped at the VaR", "assumed_ES_rule": "m + (VaR - m) * ES_t(nu) / VaR_t(nu), m and nu of the name's masked fit (r101)"}
    if DEV:   # the rows of r100, and what the stored cache holds on them
        Cc = pd.read_pickle(DP(WHAT + "_calcache.pkl")); pos = pd.Series(np.arange(len(Cc)), index=pd.MultiIndex.from_arrays([Cc["name"].astype(str).values, pd.to_datetime(Cc.date).dt.strftime("%Y-%m-%d").values])).reindex(pd.MultiIndex.from_arrays([A["name"].astype(str).values, pd.to_datetime(A.date).dt.strftime("%Y-%m-%d").values])).values
        has = np.isfinite(pos); pi = np.where(has, pos, 0).astype(int); cu = has & Cc.U.values[pi]; both = cu & A.U.values; chk = {"rows_in_cache_U": int(Cc.U.sum()), "of_which_scored_here": int(both.sum())}
        for nm in FLEX + ("GARCH-t",):
            mine = A["%s__0.025" % nm].values if nm != "GARCH-t" else A.mu.values + A.sig.values * tq(0.025, A.nu.values); d = np.abs(mine - Cc["%s__0.025" % nm].values[pi])[both]; chk[nm] = {"max_abs_diff": float(np.round(d.max(), 6)), "median_abs_diff": float(np.round(np.median(d), 6)), "mean_abs_VaR": round(float(np.abs(mine[both]).mean()), 3)}
        for c_ in ("msig", "Dm", "wm", "logsig"): chk[c_] = float(np.round(np.nanmax(np.abs(A[c_].values - Cc[c_].values[pi])[has]), 6))
        OUT["check_against_stored_cache_2.5pct"] = chk; A["U"] = both; lg("check against the stored cache: %s" % json.dumps(chk))
    A = A[np.isfinite(A.r0) & (A.U | ~A.test)].sort_values(["name", "date"]).reset_index(drop=True)
    typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values; dates = pd.DatetimeIndex(A.date.values); b25 = tq(0.025, mn)
    # ---- the numbers of C1 to C3, by the rules of r81/r82 (c0, c1), r85 (theta, w) and r100 (the rescaling), on pre-test rows
    CG = np.round(np.arange(1.0, 6.001, 0.1), 2); cfit = lambda f: float(CG[int(np.argmin([pin(y[f], mm[f] + c * ms[f] * b25[f], 0.025).sum() for c in CG]))]); c0 = cfit(pre & (typ == 0)); c1 = cfit(pre & (typ == 1))
    sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")
    H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2)
    fe = (np.isfinite(H) & ~E.test).values; ye, me, be_, s2e, sbe, He = E.y.values[fe], E.mmu.values[fe], tq(0.025, E.mnu.values[fe]), E.s2.values[fe], sb.values[fe], H.values[fe]; TG = np.round(np.arange(0.5, 40.001, 0.5), 2); WG = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    def grid(fun, grids):   # r85's exhaustive search on pre-test reaction days
        best = (1e30, None)
        for p in np.array(np.meshgrid(*grids)).T.reshape(-1, len(grids)):
            L_ = pin(ye, me + fun(*p) * be_, 0.025).sum()
            if L_ < best[0]: best = (L_, tuple(float(x) for x in p))
        return best[1]
    (th1,) = grid(lambda th: np.sqrt(s2e + th * sbe), [TG]); th2, w2 = grid(lambda th, w: np.sqrt(s2e + (1 - w) * th * sbe + w * He), [TG, WG])
    O = A[o].copy(); O["z"] = (O.y - O.mmu) / O.msig; O["v"] = O.groupby("name")["z"].transform(lambda s: s.rolling(21, min_periods=8).std().shift(1)); lsbar = O[~O.test].groupby("name")["logsig"].mean(); okx = np.isfinite(O.v) & np.isfinite(O.Dm); Lbar = float(O.logsig[okx & ~O.test].mean())
    Dc = np.clip(O.Dm.values, -0.5, 0.98); XO = np.column_stack([np.ones(len(O)), O.logsig.values - Lbar, O["name"].map(lsbar).values - Lbar, np.log(np.maximum(O.v.values, 0.05)), Dc * (1 - O.wm.values), Dc * O.wm.values, O.ds.values / 63.0]); XN = ["constant", "level today less panel level", "usual level less panel level", "log recent residual scale", "shock share, firm part", "shock share, market part", "days since the last reaction day / 63"]
    ip = np.where((okx & ~O.test).values)[0]; ip = np.random.default_rng(0).choice(ip, min(len(ip), 400000), replace=False); bo = tq(0.025, O.mnu.values[ip]); beta = optimize.minimize(lambda b_: float(pin(O.y.values[ip], O.mmu.values[ip] + O.msig.values[ip] * np.exp(XO[ip] @ b_) * bo, 0.025).mean()), np.zeros(7), method="Powell", options={"xtol": 1e-3, "ftol": 1e-7, "maxiter": 40}).x
    def pieces(c0_, c1_, th1_, th2_, w2_, beta_):
        J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2_) * th2_ * sb + w2_ * H, th1_ * sb); fx = np.ones(len(A)); fx[O.index.values] = np.where(okx.values, np.exp(XO @ np.asarray(beta_)), np.nan)
        return lambda clock, resc: np.where(typ == 0, np.sqrt(ms ** 2 + J) if clock else c0_ * ms, np.where(typ == 1, c1_ * ms, ms * (fx if resc else 1.0)))
    sdv = pieces(c0, c1, th1, th2, w2, beta); PAR = {"c0": c0, "c1": c1, "theta_no_history": th1, "theta": th2, "w": w2, "rescaling": {k: round(float(v), 3) for k, v in zip(XN, beta)}}; OUT["parameters_pre_test"] = PAR; lg("parameters: %s" % json.dumps(PAR)); rd = lambda f, w=WHAT: json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", f, w + ".json")))
    if DEV: OUT["parameters_r100"] = rd("r100")["parameters_pre_test"]; OUT["parameters_r100"].pop("rescaling_r87", None); lg("r100 had: %s" % json.dumps(OUT["parameters_r100"]))
    else: pc = rd("r100", "canon")["parameters_pre_test"]; sdt = pieces(pc["c0"], pc["c1"], pc["theta_no_history"], pc["theta"], pc["w"], list(pc["rescaling"].values())); OUT["parameters_carried_over_from_the_CRSP_panel"] = {k: pc[k] for k in ("c0", "c1", "theta_no_history", "theta", "w", "rescaling")}
    zg2 = ((y - A.mu.values) / A.sig.values) ** 2; U = te & A.U.values; OUT["test_from_to"] = [str(dates[U].min().date()), str(dates[U].max().date())]; OUT["mean_squared_garch_residual_test"] = {lab: round(float(zg2[U & (typ == d)].mean()), 2) for d, lab in enumerate(("reaction day", "day after", "other days"))}; OUT["share_of_days_test"] = {"reaction day": round(float((typ[U] == 0).mean()), 4), "day after": round(float((typ[U] == 1).mean()), 4)}
    def dm(d, m):
        s = pd.Series(d[m], index=dates[m]).groupby(level=0).mean().values; dd = s - s.mean(); v = np.mean(dd * dd)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(dd[k:] * dd[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    def mcs(Ld, m): Mx = pd.DataFrame({k: pd.Series(v[m], index=dates[m]).groupby(level=0).mean() for k, v in Ld.items()}); mc = MCS(Mx, size=0.10, reps=1000, block_size=10, method="R", bootstrap="stationary", seed=0); mc.compute(); return {"included": [str(k) for k in mc.included], "pvalues": {str(k): round(float(v), 3) for k, v in mc.pvalues["Pvalue"].items()}}
    for a in (0.025, 0.01):
        VaR = {CL[0]: A.mu.values + A.sig.values * tq(a, A.nu.values)}; ESd = {CL[0]: A.mu.values + A.sig.values * tes(a, A.nu.values)}; ratio = tes(a, mn) / tq(a, mn)
        for nm, (ck, rs) in zip(CL[1:], ((0, 0), (1, 0), (0, 1), (1, 1))): VaR[nm] = mm + sdv(ck, rs) * tq(a, mn); ESd[nm] = mm + sdv(ck, rs) * tes(a, mn)
        if not DEV: VaR[CT] = mm + sdt(1, 1) * tq(a, mn); ESd[CT] = mm + sdt(1, 1) * tes(a, mn)
        for nm in FLEX + (NX,) + NOCAL: VaR[nm] = A["%s__%s" % (nm, a)].values
        AS = {nm + ", assumed ES": nm for nm in FLEX}; OW = {nm + ", own ES": nm for nm in FLEX[:3] + (NX,)}; EF = {**{k: mm + (VaR[nm] - mm) * ratio for k, nm in AS.items()}, **{k: A["ES %s__%s" % (nm, a)].values for k, nm in OW.items()}}; VF = {**AS, **OW}
        ok = U & np.all([np.isfinite(v) for v in VaR.values()], axis=0) & np.all([np.isfinite(v) for v in EF.values()], axis=0); R0, OD = ok & (typ == 0), ok & o
        # ---- quantile loss, as r100
        L = {k: pin(y, v, a) for k, v in VaR.items()}; gain = lambda k, m=ok: round(100 * float((L[CL[0]] - L[k])[m].sum() / L[CL[0]][m].sum()), 2); edge = lambda k, ref, m=ok: {"edge_pct": round(100 * float((L[k] - L[ref])[m].sum() / L[k][m].sum()), 2), "DM": dm(L[k] - L[ref], m)}   # positive: ref has the lower loss
        best = min(FLEX, key=lambda k: L[k][ok].sum()); best_o = min(FLEX, key=lambda k: L[k][OD].sum())
        row = {"rows": int(ok.sum()), "gain_over_garch_t_pct": {k: gain(k) for k in VaR if k != CL[0]}, "breach_pct": {k: round(100 * float((y <= v)[ok].mean()), 2) for k, v in VaR.items()}, "breach_pct_reaction_days": {k: round(100 * float((y <= VaR[k])[R0].mean()), 2) for k in CL + FLEX},
               "pieces_points": {"clock, without the rescaling": round(gain(CL[2]) - gain(C1), 2), "clock, with the rescaling": round(gain(C3) - gain(CL[3]), 2), "rescaling, without the clock": round(gain(CL[3]) - gain(C1), 2), "rescaling, with the clock": round(gain(C3) - gain(CL[2]), 2)},
               "C1_against_garch_t": edge(CL[0], C1), "C3_against_C1": edge(C1, C3), "best_flexible": best, "C3_against_flexible": {nm: edge(nm, C3) for nm in FLEX + (NX,)}, "C1_against_flexible": {nm: edge(nm, C1) for nm in FLEX}, "C1_against_flexible_without_calendar": {nm: edge(nm, C1) for nm in NOCAL},
               "calendar_inputs_against_own_retrain_without": {nm: edge(nm, nm.replace(", retrained", ", calendar inputs")) for nm in NOCAL}, "share_of_best_flexible_gain_pct": round(100 * gain(C3) / gain(best), 1),
               "reaction_days": {"rows": int(R0.sum()), "C3_against_flexible": {nm: edge(nm, C3, R0) for nm in FLEX}}, "ordinary_days": {"rows": int(OD.sum()), "best_flexible": best_o, "C3_against_flexible": {nm: edge(nm, C3, OD) for nm in FLEX}, "C3_against_C1": edge(C1, C3, OD)},
               "share_of_C1_loss_on_reaction_days_pct": round(100 * float(L[C1][R0].sum() / L[C1][ok].sum()), 1), "mcs_90pct": mcs({k: L[k] for k in CL + FLEX}, ok)}
        if not DEV: row["C3_against_C3_with_the_CRSP_panel's_parameters"] = edge(CT, C3)
        row["pass_rule_part"] = {"DM_against_best_flexible": row["C3_against_flexible"][best]["DM"], "C3_in_90pct_set": C3 in row["mcs_90pct"]["included"]}
        # ---- the joint VaR and ES loss, each flexible model with the ES assumed in r101 and with its own
        VJ = {**{k: VaR[k] for k in CL + ((CT,) if not DEV else ())}, **{k: VaR[nm] for k, nm in VF.items()}}; EJ = {**{k: ESd[k] for k in CL + ((CT,) if not DEV else ())}, **EF}; F = {k: fz0(y, VJ[k], EJ[k], a) for k in VJ}; mean = lambda k, m=ok: float(F[k][m].mean()); vs = lambda k, m=ok: {"mean_fz0_difference": round(mean(k, m) - mean(C3, m), 4), "DM": dm(F[k] - F[C3], m)}   # positive: C3 has the lower loss
        bj = min(VF, key=mean); bown = min(OW, key=mean); bjo = min(VF, key=lambda k: mean(k, OD))
        row["fz0"] = {"mean": {k: round(mean(k), 4) for k in F}, "reduction_against_garch_t": {k: round(mean(CL[0]) - mean(k), 4) for k in F if k != CL[0]}, "best_flexible_either_ES": bj, "best_flexible_own_ES": bown, "C3_against_C1": vs(C1), "C3_against_flexible": {k: vs(k) for k in VF},
                      "share_of_best_model_reduction_pct": round(100 * (mean(CL[0]) - mean(C3)) / (mean(CL[0]) - min(mean(k) for k in F)), 1), "own_ES_against_assumed_ES": {nm: {"mean_fz0_own_less_assumed": round(mean(nm + ", own ES") - mean(nm + ", assumed ES"), 4), "DM": dm(F[nm + ", own ES"] - F[nm + ", assumed ES"], ok)} for nm in FLEX[:3]},
                      "ES_over_VaR_distance_from_centre_median": {k: round(float(np.median(((EJ[k] - mm) / (VJ[k] - mm))[ok])), 3) for k in list(VF) + [C3]}, "reaction_days": {k: vs(k, R0) for k in VF}, "ordinary_days": {"best_flexible": bjo, "C3_against_flexible": {k: vs(k, OD) for k in VF}},
                      "mcs_90pct": mcs({k: F[k] for k in CL + tuple(VF)}, ok)}
        # FOLLOW-UPS, WRITTEN AFTER THE HOLDOUT AND CRSP RUNS WERE SEEN AND BEFORE THESE WERE RUN (2026-11-29). On the holdout
        # the pass rule holds, but the rescaling takes 0.14 points away at 2.5% (H2 fails) and C2, the calendar with the
        # firm's announcement variance and no rescaling, has the lowest loss of all models. So which classical model is
        # level with the flexible models depends on the panel.
        #  (A) C1 and C2 against every flexible model, both scores. Expected: on the holdout C2's DM against the best
        #      flexible model is above 0 at 2.5% on both scores; on the CRSP panel it is below -2 at 2.5% on both.
        #  (B) By calendar year of the test period: what the rescaling adds (C3 against C2), what the announcement
        #      variance adds (C2 against C1), and the best flexible model against C2. Expected: on the holdout the
        #      rescaling's loss is in 2008 and 2009 and it is within 0.3% of C2's loss either way in each of 2010 to 2013;
        #      over the three panels the rescaling's contribution and the flexible model's margin over C2 have the same
        #      sign in at least two thirds of the panel-years (the rescaling was built to imitate the flexible models,
        #      so it should help when they do).
        row["follow_up_C1_and_C2_against_flexible"] = {"quantile_loss": {ref: {nm: edge(nm, ref) for nm in FLEX} for ref in (C1, CL[2])}, "fz0": {ref: {k: {"mean_fz0_difference": round(mean(k) - mean(ref), 4), "DM": dm(F[k] - F[ref], ok)} for k in VF} for ref in (C1, CL[2])}}
        row["follow_up_pieces"] = {"announcement variance (C2 against C1)": edge(C1, CL[2]), "rescaling alone (C1b against C1)": edge(C1, CL[3]), "rescaling on top of the announcement variance (C3 against C2)": edge(CL[2], C3)}
        #  (C) WRITTEN AFTER (A) AND (B) WERE SEEN (2026-11-29). On the CRSP panels each name's test period starts at its own
        #      60% point, so a few early dates hold a handful of names, and the Diebold-Mariano statistic gives each date the
        #      same weight: in one holdout comparison the pooled loss difference and the statistic have opposite signs. The
        #      comparisons again on the dates that hold at least half of the names. Expected: no verdict of the pass rule or
        #      of (A) changes.
        cnt = pd.Series(1, index=dates[ok]).groupby(level=0).sum(); big = ok & np.isin(dates, cnt.index[cnt >= 0.5 * A["name"].nunique()])
        row["follow_up_dates_with_at_least_half_the_names"] = {"rows": int(big.sum()), "dates": int((cnt >= 0.5 * A["name"].nunique()).sum()), "dates_left_out": int((cnt < 0.5 * A["name"].nunique()).sum()), "C3_against_flexible": {nm: edge(nm, C3, big) for nm in FLEX}, "C2_against_flexible": {nm: edge(nm, CL[2], big) for nm in FLEX}, "C1_against_flexible": {nm: edge(nm, C1, big) for nm in FLEX},
                                                               "announcement variance (C2 against C1)": edge(C1, CL[2], big), "rescaling on top of the announcement variance (C3 against C2)": edge(CL[2], C3, big), "fz0_C3_against_flexible": {k: vs(k, big) for k in VF}, "fz0_C2_against_flexible": {k: {"mean_fz0_difference": round(mean(k, big) - mean(CL[2], big), 4), "DM": dm(F[k] - F[CL[2]], big)} for k in VF}}
        yr = dates.year.values; row["follow_up_by_year"] = {str(Y_): {"rows": int((ok & (yr == Y_)).sum()), "rescaling_C3_against_C2": edge(CL[2], C3, ok & (yr == Y_)), "announcement_variance_C2_against_C1": edge(C1, CL[2], ok & (yr == Y_)), "best_flexible_against_C2": edge(CL[2], best, ok & (yr == Y_)), "C3_against_best_flexible": edge(best, C3, ok & (yr == Y_))} for Y_ in sorted(set(yr[ok])) if len(set(dates[ok & (yr == Y_)])) >= 60}
        OUT[str(a)] = row; s2_ = lambda d: {k.replace(', calendar inputs', ''): (v.get("edge_pct", v.get("mean_fz0_difference")), v["DM"]) for k, v in d.items()}
        print("== %s  %s%%  rows %d" % (WHAT, 100 * a, row["rows"])); print("  gain over GARCH-t:", row["gain_over_garch_t_pct"]); print("  pieces:", row["pieces_points"], "| C1 against GARCH-t:", row["C1_against_garch_t"], "| C3 against C1:", row["C3_against_C1"])
        print("  C3 against flexible (positive = C3 better):", s2_(row["C3_against_flexible"]), "| share of best gain:", row["share_of_best_flexible_gain_pct"]); print("  on reaction days:", s2_(row["reaction_days"]["C3_against_flexible"])); print("  on ordinary days:", s2_(row["ordinary_days"]["C3_against_flexible"]))
        print("  calendar inputs against own retrain:", s2_(row["calendar_inputs_against_own_retrain_without"]), "| C1 against flexible without calendar:", s2_(row["C1_against_flexible_without_calendar"])); print("  MCS:", row["mcs_90pct"]["included"], row["mcs_90pct"]["pvalues"]); print("  breach:", row["breach_pct"]); print("  pass rule:", row["pass_rule_part"], row.get("C3_against_C3_with_the_CRSP_panel's_parameters"))
        z_ = row["fz0"]; print("  FZ0 mean:", z_["mean"]); print("  FZ0 C3 against flexible:", s2_(z_["C3_against_flexible"]), "| best:", z_["best_flexible_either_ES"], "| share:", z_["share_of_best_model_reduction_pct"]); print("  FZ0 own against assumed ES:", z_["own_ES_against_assumed_ES"], "| ES/VaR:", z_["ES_over_VaR_distance_from_centre_median"])
        print("  follow-up A:", json.dumps(row["follow_up_C1_and_C2_against_flexible"])); print("  follow-up B:", json.dumps(row["follow_up_by_year"])); print("  follow-up pieces:", json.dumps(row["follow_up_pieces"])); print("  follow-up C:", json.dumps(row["follow_up_dates_with_at_least_half_the_names"]))
        print("  FZ0 reaction days:", s2_(z_["reaction_days"])); print("  FZ0 ordinary days:", s2_(z_["ordinary_days"]["C3_against_flexible"])); print("  FZ0 MCS:", z_["mcs_90pct"]["included"], z_["mcs_90pct"]["pvalues"], flush=True)
    OUT["pass_rule"] = {"holds": bool(OUT["0.025"]["pass_rule_part"]["DM_against_best_flexible"] > -2 and OUT["0.01"]["pass_rule_part"]["DM_against_best_flexible"] > -2 and OUT["0.025"]["pass_rule_part"]["C3_in_90pct_set"]), "rule": "DM of C3 against the best flexible model with calendar inputs above -2 at 2.5% and at 1%, and C3 in the 90% set at 2.5% (quantile loss)"}
    json.dump(OUT, open(os.path.join(OUTD, TAG + ".json"), "w"), indent=1); lg("pass rule: %s; wrote %s" % (OUT["pass_rule"]["holds"], os.path.join(OUTD, TAG + ".json")))
