# r113_lstm_hybrid.py -- A RECURRENT DESIGN FROM THE LITERATURE, WITH AND WITHOUT THE DATE: THE GARCH-LSTM HYBRID.
#
# The flexible models of r79 to r103 are ours: pooled trees on five summaries of the GARCH residual, and a feed-forward
# network on lagged returns. The objection a reader will raise is that a published architecture might already do what
# the date does, or might beat the calendar GARCH-t by more once it has the date. The design most used in the recent
# single-stock VaR papers is the GARCH-LSTM hybrid: a recurrent network that reads the recent path of returns
# together with a GARCH volatility and outputs the quantile (Léber and Egyed 2025, at the 2.5% level on S&P 500
# constituents, is the closest; their sentiment inputs are not used here). This is our implementation of that form,
# not their code:
#   inputs    the last 21 days of the GARCH-t standardized return and of the log GARCH volatility (less the name's
#             pre-test mean), read by one LSTM layer of 32 units; joined with today's log GARCH volatility and, in the
#             version with the date, the three calendar inputs of r79 (reaction day, day after, days since the last
#             report over 63)
#   output    eleven quantiles of today's standardized return (the levels of the other flexible models), sorted;
#             VaR = mu + sigma * quantile
#   training  pooled over names; the first three quarters of each name's pre-test rows train, the last quarter
#             validates (early stopping, patience 5, at most 40 epochs); Adam, batches of 4096; three seeds averaged,
#             as the feed-forward network of r70
# Scored on the test rows of r102 where every model has a forecast, against GARCH-t, the calendar GARCH-t (C1), the
# model with the firm's announcement variance (C2), and the feed-forward network and the trees on the robust scale
# with calendar inputs. (SAV-CAViaR with the calendar as two multipliers is already in r82 for the two later panels.)
#
# PREDICTIONS, WRITTEN BEFORE ANY RUN (2026-11-30). Known beforehand: r102 on the three panels (calendar inputs are
# worth 3.1% (holdout), 8.5% (CRSP) and 5.7% (US large caps) of 2.5% loss to the feed-forward network; C2 gains 5.39%,
# 9.60% and 7.03% over GARCH-t; the best flexible model with calendar inputs 4.99%, 10.71% and 7.70%).
#  D1. Without the date the hybrid gains between 0% and 3% over GARCH-t at 2.5% on each panel and its VaR is breached
#      on at least 15% of reaction days.
#  D2. The date is worth to the hybrid within 1.5 points of what it is worth to the feed-forward network on the same
#      panel, with a Diebold-Mariano statistic above 4.
#  D3. With the date, C2 is within 1.5% of the hybrid's loss either way on each panel at 2.5%, and has the lower loss
#      on reaction days on each panel.
#  D4. C2's gain over GARCH-t is at least 85% of the hybrid-with-date's on each panel at 2.5%.
# How to read it, fixed here. If D2 and D4 hold, the statement that the date is most of what a flexible model gains is
# not a property of our two designs. If the hybrid with the date beats C2 by more than 1.5% with a DM below -3 on two
# panels, the paper must say that a recurrent design adds materially to the two calendar inputs.
# Usage: python tools/r113_lstm_hybrid.py holdout | canon | us_largecap     (needs data/panels/<panel>_r102rows.pkl and the r102 result file)
import os, sys, json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); WHAT = sys.argv[1]; AL = (0.025, 0.01); OUTD = os.path.join(ROOT, "results", "paper", "diagnostics", "r113"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", f)
TAUS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99]; LAG = 21; t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True)
tq = lambda a, nu: stats.t.ppf(a, nu) / np.sqrt(nu / (nu - 2)); pin = lambda y, q, t: np.where(y - q >= 0, t * (y - q), (t - 1) * (y - q))

def fit_predict(S, Hd, z, itr, iva, seeds=(0, 1, 2)):   # S: rows x LAG x 2; Hd: rows x head inputs; z: target
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"; tt = torch.tensor(TAUS, dtype=torch.float32, device=dev); T_ = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=dev)
    mh, sh = Hd[itr].mean(0), Hd[itr].std(0) + 1e-8; St, Ht, zt = T_(S), T_((Hd - mh) / sh), T_(z); itr_t, iva_t = torch.tensor(itr, device=dev), torch.tensor(iva, device=dev)
    class Net(nn.Module):
        def __init__(s_):
            super().__init__(); s_.lstm = nn.LSTM(2, 32, batch_first=True); s_.head = nn.Sequential(nn.Linear(32 + Hd.shape[1], 32), nn.ReLU(), nn.Linear(32, len(TAUS)))
        def forward(s_, a, h): o, _ = s_.lstm(a); return torch.sort(s_.head(torch.cat([o[:, -1], h], 1)), dim=1).values
    pb = lambda q, y: torch.maximum(tt * (y[:, None] - q), (tt - 1) * (y[:, None] - q)).mean(); preds = []
    def run(net, ii):
        with torch.no_grad(): return torch.cat([net(St[ii[k:k + 65536]], Ht[ii[k:k + 65536]]) for k in range(0, len(ii), 65536)])
    for seed in seeds:
        torch.manual_seed(seed); net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); best = (1e9, None); bad = 0
        for ep in range(40):
            net.train(); perm = itr_t[torch.randperm(len(itr_t), device=dev)]
            for k in range(0, len(perm), 4096):
                b = perm[k:k + 4096]; opt.zero_grad(); loss = pb(net(St[b], Ht[b]), zt[b]); loss.backward(); opt.step()
            net.eval(); v = float(pb(run(net, iva_t), zt[iva_t]))
            if v < best[0] - 1e-6: best = (v, {k_: w.clone() for k_, w in net.state_dict().items()}); bad = 0
            else:
                bad += 1
                if bad >= 5: break
        net.load_state_dict(best[1]); net.eval(); preds.append(run(net, torch.arange(len(zt), device=dev)).cpu().numpy()); lg("  seed %d: %d epochs, validation loss %.5f" % (seed, ep + 1, best[0]))
    return np.mean(preds, axis=0)

if __name__ == "__main__":
    A = pd.read_pickle(DP(WHAT + "_r102rows.pkl"))
    if WHAT != "holdout":   # the rows of r100, as in r102
        Cc = pd.read_pickle(DP(WHAT + "_calcache.pkl")); pos = pd.Series(np.arange(len(Cc)), index=pd.MultiIndex.from_arrays([Cc["name"].astype(str).values, pd.to_datetime(Cc.date).dt.strftime("%Y-%m-%d").values])).reindex(pd.MultiIndex.from_arrays([A["name"].astype(str).values, pd.to_datetime(A.date).dt.strftime("%Y-%m-%d").values])).values
        A["U"] = A.U.values & np.isfinite(pos) & Cc.U.values[np.where(np.isfinite(pos), pos, 0).astype(int)]
    A = A[np.isfinite(A.r0)].sort_values(["name", "date"]).reset_index(drop=True); A["z"] = (A.y - A.mu) / A.sig; A["ls"] = np.log(A.sig) - A["name"].map(np.log(A.sig[~A.test]).groupby(A["name"][~A.test]).mean())
    # ---- sequences: for row t of a name, the previous LAG days of (z, ls); head inputs of day t; the split by position within the name's pre-test rows
    Ss, rows, tr, va = [], [], [], []
    for k, g in A.groupby("name", sort=False):
        n = len(g); npre = int((~g.test.values).sum())
        if n <= LAG + 50: continue
        X2 = np.column_stack([g.z.values, g.ls.values]).astype(np.float32); Ss.append(sliding_window_view(X2, (LAG, 2))[:-1, 0]); ix = g.index.values[LAG:]; rows.append(ix); p = np.arange(LAG, n); tr.append(p < 0.75 * npre); va.append((p >= 0.75 * npre) & (p < npre))
    S = np.concatenate(Ss); rows = np.concatenate(rows); tr = np.concatenate(tr); va = np.concatenate(va); B = A.loc[rows]; z = B.z.values.astype(np.float32); fin = np.isfinite(S).all((1, 2)) & np.isfinite(z); itr = np.flatnonzero(tr & fin); iva = np.flatnonzero(va & fin)
    S = np.nan_to_num(np.clip(S, -20, 20)); Hn = B[["ls"]].values; Hc = np.column_stack([B.ls.values, B.r0.values, B.r1.values, B.ds.values / 63.0]); lg("%s: %d sequences, %d train, %d validation" % (WHAT, len(S), len(itr), len(iva)))
    Q = {}
    for lab, Hd in (("GARCH-LSTM hybrid, no calendar", Hn), ("GARCH-LSTM hybrid, calendar inputs", Hc)): lg(lab); q = fit_predict(S, Hd, z, itr, iva); Q[lab] = B.mu.values[:, None] + B.sig.values[:, None] * q
    for lab, q in Q.items():
        for a in AL: v = np.full(len(A), np.nan); v[rows] = q[:, TAUS.index(a)]; v[rows[~fin]] = np.nan; A["%s__%s" % (lab, a)] = v
    # ---- C1 and C2 with r102's parameters, and the scoring
    A = A[A.U | ~A.test].reset_index(drop=True); PAR = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r102", WHAT + ".json")))["parameters_pre_test"]; c0, c1, th1, th2, w2 = (PAR[k] for k in ("c0", "c1", "theta_no_history", "theta", "w"))
    typ = np.where(A.r0.values == 1, 0, np.where(A.r1.values == 1, 1, 2)); o = typ == 2; te = A.test.values; pre = ~te; y, mm, ms, mn = A.y.values, A.mmu.values, A.msig.values, A.mnu.values; dates = pd.DatetimeIndex(A.date.values)
    sbar2 = A[o & pre].groupby("name")["msig"].apply(lambda s: float(np.mean(s ** 2))); E = A[typ == 0].copy(); E["e2"] = (E.y - E.mmu) ** 2; E["s2"] = E.msig ** 2; g = E.groupby("name")
    H = (g["e2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean()) - g["s2"].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())).clip(lower=0); sb = E["name"].map(sbar2); J = np.zeros(len(A)); J[E.index.values] = np.where(np.isfinite(H), (1 - w2) * th2 * sb + w2 * H, th1 * sb)
    sd1 = np.where(typ == 0, c0 * ms, np.where(typ == 1, c1 * ms, ms)); sd2 = np.where(typ == 0, np.sqrt(ms ** 2 + J), sd1); G0, C1, C2, LN, LC = "GARCH-t", "calendar GARCH-t (C1)", "with the firm's announcement variance (C2)", "GARCH-LSTM hybrid, no calendar", "GARCH-LSTM hybrid, calendar inputs"
    def dm(d, m):
        s = pd.Series(d[m], index=dates[m]).groupby(level=0).mean().values; dd = s - s.mean(); v = np.mean(dd * dd)
        for k in range(1, 11): v += 2 * (1 - k / 11) * np.mean(dd[k:] * dd[:-k])
        return round(float(s.mean() / math.sqrt(max(v / len(s), 1e-18))), 2)
    OUT = {"universe": WHAT, "predictions_written_before_run": "see the script header (D1-D4)", "sequences_train": int(len(itr)), "sequences_validation": int(len(iva))}
    for a in AL:
        V = {G0: A.mu.values + A.sig.values * tq(a, A.nu.values), C1: mm + sd1 * tq(a, mn), C2: mm + sd2 * tq(a, mn), LN: A["%s__%s" % (LN, a)].values, LC: A["%s__%s" % (LC, a)].values, "neural network, calendar inputs": A["neural network, calendar inputs__%s" % a].values, "neural network, no calendar": A["neural network, retrained__%s" % a].values, "trees on robust scale, calendar inputs": A["trees on robust scale, calendar inputs__%s" % a].values}
        ok = te & A.U.values & np.all([np.isfinite(v) for v in V.values()], axis=0); L = {k: pin(y, v, a) for k, v in V.items()}; gain = lambda k: round(100 * float((L[G0] - L[k])[ok].sum() / L[G0][ok].sum()), 2); edge = lambda k, ref, m=ok: {"edge_pct": round(100 * float((L[k] - L[ref])[m].sum() / L[k][m].sum()), 2), "DM": dm(L[k] - L[ref], m)}   # positive: ref has the lower loss
        row = {"rows": int(ok.sum()), "gain_over_garch_t_pct": {k: gain(k) for k in V if k != G0}, "date_worth_to_the_hybrid": edge(LN, LC), "date_worth_to_the_feed_forward_network": edge("neural network, no calendar", "neural network, calendar inputs"), "C2_against_hybrid_with_date": edge(LC, C2), "C1_against_hybrid_with_date": edge(LC, C1),
               "C2_against_hybrid_with_date_reaction_days": edge(LC, C2, ok & (typ == 0)), "C2_against_hybrid_with_date_ordinary_days": edge(LC, C2, ok & o), "hybrid_with_date_against_feed_forward_with_date": edge("neural network, calendar inputs", LC), "share_of_hybrid_gain_pct": {"C2": round(100 * gain(C2) / gain(LC), 1), "C1": round(100 * gain(C1) / gain(LC), 1)},
               "breach_pct": {k: {"all days": round(100 * float((y <= v)[ok].mean()), 2), "reaction days": round(100 * float((y <= v)[ok & (typ == 0)].mean()), 2)} for k, v in V.items()}}
        OUT[str(a)] = row; print("== %s %s%% rows %d" % (WHAT, 100 * a, row["rows"])); print("  gain over GARCH-t:", row["gain_over_garch_t_pct"]); print("  date worth: hybrid %s | feed-forward %s" % (row["date_worth_to_the_hybrid"], row["date_worth_to_the_feed_forward_network"]))
        print("  C2 against hybrid with date: all %s | reaction %s | ordinary %s | C1 %s | hybrid against feed-forward %s | shares %s" % (row["C2_against_hybrid_with_date"], row["C2_against_hybrid_with_date_reaction_days"], row["C2_against_hybrid_with_date_ordinary_days"], row["C1_against_hybrid_with_date"], row["hybrid_with_date_against_feed_forward_with_date"], row["share_of_hybrid_gain_pct"])); print("  breach:", row["breach_pct"], flush=True)
    json.dump(OUT, open(os.path.join(OUTD, WHAT + ".json"), "w"), indent=1)
