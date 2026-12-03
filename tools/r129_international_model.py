# r129: the model, in the form of r122 and in the form of r127, outside the United States.
#
# r120 took the paper's core result to 5,882 firms in thirteen countries with the forms the model had on that day
# (C1: two multipliers; C2: the eight-announcement rule). The model has since been estimated whole (r122) and given a
# common level and a scale term (r127), and none of that has left the US universe. Here each country is what the US
# universe is in r122 and r127: the same firms, rows and reaction days as r120's "timed" rule, everything estimated on
# the country's rows before 2016 and scored on 2016 to 2024, by the same code.
#   GARCH-t                         r122's routine with no schedule
#   the two-clock model             r122: stages A to D, the country's own theta, a, b and kappa_1
#   with the level and the scale    r127 (bounds 0.01 and 100): gamma and lambda estimated for the country with theta, a
#                                   and b; first on the two-clock model's daily clocks, then with the daily clocks
#                                   re-estimated (the form kept in r127)
#   with the US numbers             gamma = 0.47 and lambda = 0.0042 as estimated on US stocks before 2016 (r127), only
#                                   theta, a and b from the country; on the two-clock model's daily clocks
# The common level m_t is a country's own: it is updated by the firms of that country that have reported.
#
# Written on 2026-12-03. Known beforehand: all of r120 (pooled, GARCH-t breached on 13.42% of reaction days at 2.5% and
# 8.87% at 1%; C2 gains 2.73% and 4.17% and is breached on 3.65% and 1.48% of reaction days; the variance ratio of
# reaction days rose after 2015 in Japan, the United Kingdom and Sweden, from 4.5, 6.3 and 6.8 to about 10, because
# dates are unreliable before 2011) and all of r127 on US stocks. No result of the model of r122 or r127 on any firm
# outside the US has been seen. PREDICTIONS, WRITTEN BEFORE THE RUN:
#  Q1. (check) Pooled, GARCH-t is breached on 12.5% to 14.5% of reaction days at 2.5% and on 8.0% to 9.7% at 1%.
#  Q2. Pooled, the two-clock model gains 2.6% to 3.4% over GARCH-t at 2.5% and 3.9% to 5.2% at 1%.
#  Q3. Pooled, the two-clock model is breached on 3.3% to 4.8% of reaction days at 2.5% and on 1.3% to 2.0% at 1%; in
#      each of Japan, the United Kingdom and Sweden on more than 4% at 2.5%.
#  Q4. With the level and the scale term (daily clocks re-estimated) the pooled breach rate on reaction days is 2.3% to
#      3.1% at 2.5% and 0.90% to 1.35% at 1%, and in at least 10 of the 13 countries the 2.5% rate is closer to 2.5%
#      than the two-clock model's.
#  Q5. It lowers the pooled loss by 0.05 to 0.30 points of GARCH-t's loss at 2.5% and by 0.08 to 0.40 at 1%, with
#      Diebold-Mariano statistics above 3, and lowers the loss at 2.5% in at least 10 of the 13 countries.
#  Q6. gamma is between 0.2 and 0.8 and the half-life of the level between 50 and 600 announcements in at least 9 of
#      the 13 countries.
#  Q7. With the US numbers the pooled breach rate on reaction days is 2.3% to 3.2% at 2.5%, and the pooled loss is
#      within 0.05 points of GARCH-t's loss of the country-by-country estimate on the same daily clocks.
# (After these predictions were written and before the full run, a test of the code on 40 Swiss firms was seen; nothing
# was changed in the predictions or the design.)
# How to read it. If Q4 and Q5 hold, the level is not a US fact, and it repairs abroad the error that r120 traced to
# unreliable dates before 2011 (a level learned from the firms that report does not need the old dates to be right).
# If Q7 holds, two numbers estimated on US stocks can be carried to other markets unchanged.
# Usage: python tools/r129_international_model.py     (needs data/panels/intl_universe/, the result file of r127's
#        second run, and gcc; about half an hour on ten cores)
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, math, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
import r122_model_final_form as M
import r124_three_checks as T
import r127_common_level as L7
ROOT = M.ROOT; OUTD = os.environ.get("R129_OUT") or os.path.join(ROOT, "results", "paper", "diagnostics", "r129"); os.makedirs(OUTD, exist_ok=True); DP = lambda f: os.path.join(ROOT, "data", "panels", "intl_universe", f); AL = (0.025, 0.01); NW = int(os.environ.get("R129_WORKERS", "10"))
t0 = time.time(); lg = lambda s: print("%5.0fs %s" % (time.time() - t0, s), flush=True); R = lambda x, k=3: round(float(x), k); SPLIT = np.datetime64("2016-01-01")
def rows(y, dates, dl, late, de):   # r120's selection and its "timed" rule for one firm: reaction day 0, day after 1, other 2
    n = len(y); ne = int((dates < SPLIT).sum())
    if (de < SPLIT).sum() < 12 or (de >= SPLIT).sum() < 6: return None
    k0 = int(np.argmax(dates >= min(de.min(), dl.min())))
    if ne - k0 < 750: return None
    p = np.searchsorted(dates, dl); inr = p < n; same = np.zeros(len(p), bool); same[inr] = dates[p[inr]] == dl[inr]; p = p + (late & same); p = p[p < n]; r0 = np.zeros(n, bool); r0[p] = True; r1 = np.zeros(n, bool); r1[p[p + 1 < n] + 1] = True; r1 &= ~r0
    i = np.arange(k0 + 126, n); typ = np.where(r0[i], 0, np.where(r1[i], 1, 2)).astype(np.int8); return y[i].astype(float), dates[i].astype("datetime64[D]").astype(np.int32), typ, i >= ne
def stage(y, typ, te, nid, J, k1):   # T.stage, returning the firms whose fit failed instead of stopping
    cut = np.flatnonzero(np.diff(nid)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [len(y)]]); jobs = [(i, y[s:e].copy(), typ[s:e].copy(), te[s:e].copy(), None if J is None else J[s:e].copy(), k1) for i, (s, e) in enumerate(zip(st, en))]
    with Pool(NW) as pool: res = pool.map(M.work, jobs, chunksize=4)
    bad = [k for k, r in res if not isinstance(r, dict)]
    if bad: return bad
    cat = lambda c: np.concatenate([r[c] for k, r in res]).astype(float); rep = lambda c: np.array([r[c] for k, r in res])[nid]; return dict(h=cat("h"), v=cat("v"), mu=rep("mu"), nu=rep("nu"))
class Bad(Exception): pass
def country(c, y, nid, dd, typ, te, US):
    LIB = L7._lib(); pre = ~te; o = typ == 2; r0 = typ == 0; r1 = typ == 1; Clock, gd, _ = L7.clock_factory(LIB, y, nid, dd, typ, te, 0.01, 100.0)
    def st(*a):
        S = stage(*a)
        if isinstance(S, list): raise Bad(S)
        return S
    G = st(y, np.full(len(y), 2, dtype=np.int8), te, nid, np.zeros(len(y)), 1.0); A = st(y, typ, te, nid, None, 1.0); CA = Clock(A["h"], A["mu"], A["nu"]); pB, _ = CA.fit(False, False, (4.5, 0.13, 0.85)); JB, _, _ = CA.rows(pB)
    C = st(y, typ, te, nid, JB, CA.kappa1()); CC = Clock(C["h"], C["mu"], C["nu"]); pD, _ = CC.fit(False, False, pB[:3]); JD, _, _ = CC.rows(pD); kD = CC.kappa1(); v2 = np.where(r0, C["h"] + JD, np.where(r1, kD * C["h"], C["h"]))
    p3, _ = CC.fit(True, True, pD[:3]); J3, _, _ = CC.rows(p3); v3 = np.where(r0, C["h"] + J3, np.where(r1, kD * C["h"], C["h"])); pU, _ = CC.fit(False, False, pD[:3], fixed=US); JU, _, _ = CC.rows(pU); vU = np.where(r0, C["h"] + JU, np.where(r1, kD * C["h"], C["h"]))
    S = st(y, typ, te, nid, J3, kD); C5 = Clock(S["h"], S["mu"], S["nu"]); p5, _ = C5.fit(True, True, p3[:3]); J5, _, md = C5.rows(p5); k5 = C5.kappa1(); v5 = np.where(r0, S["h"] + J5, np.where(r1, k5 * S["h"], S["h"]))
    F = {"GARCH-t": (G["mu"], np.sqrt(G["v"]), G["nu"]), "the two-clock model": (C["mu"], np.sqrt(v2), C["nu"]), "with the level and the scale term, on the two-clock model's daily clocks": (C["mu"], np.sqrt(v3), C["nu"]), "with the US numbers, on the two-clock model's daily clocks": (C["mu"], np.sqrt(vU), C["nu"]), "with the level and the scale term": (S["mu"], np.sqrt(v5), S["nu"])}
    num = {"the two-clock model": {"theta": R(pD[0], 2), "a": R(pD[1]), "b": R(pD[2]), "kappa_1": R(kD, 2)}, "with the level and the scale term": {"theta": R(p5[0], 2), "a": R(p5[1]), "b": R(p5[2]), "gamma": R(p5[3]), "lambda": R(p5[4], 5), "half_life_in_announcements": R(math.log(2) / p5[4], 0), "kappa_1": R(k5, 2)}, "with the US numbers": {"theta": R(pU[0], 2), "a": R(pU[1]), "b": R(pU[2])},
           "common level over 2016-2024: quartiles over reaction dates": [R(q, 2) for q in np.quantile(md[:-1][gd >= int(SPLIT.astype("datetime64[D]").astype(np.int32))], [0.25, 0.5, 0.75])]}
    keep = {"y": y[te].astype(np.float32), "d": dd[te], "typ": typ[te], "z2": {k: (((y - c_) / s_) ** 2)[te].astype(np.float32) for k, (c_, s_, v_) in F.items()}, "q": {a: {k: (c_ + s_ * M.tq(a, v_))[te].astype(np.float32) for k, (c_, s_, v_) in F.items()} for a in AL}}; return num, keep
def report(P, names):   # P: list of the kept test rows of one or several countries
    y = np.concatenate([p["y"] for p in P]).astype(float); d = np.concatenate([p["d"] for p in P]); typ = np.concatenate([p["typ"] for p in P]); K = list(P[0]["z2"]); r0 = typ == 0; r1 = typ == 1; o = typ == 2; dm = T.dmf(d); al = np.ones(len(y), bool)
    O = {"firms": names, "scored_rows": int(len(y)), "scored_reaction_days": int(r0.sum()), "mean squared standardized surprise on reaction days": {k: R(np.concatenate([p["z2"][k] for p in P])[r0].mean()) for k in K[1:]}}
    for a in AL:
        Q = {k: np.concatenate([p["q"][a][k] for p in P]).astype(float) for k in K}; L = {k: M.pin(y, Q[k], a) for k in K}; ref = L[K[0]]; tot = ref.sum()
        O[str(a)] = {"gain_over_garch_t_pct": {k: {"gain": R(100 * (ref - L[k]).sum() / tot, 2), "DM": dm(ref - L[k], al)} for k in K[1:]}, "breach_pct": {k: {lab: R(100 * (y <= Q[k])[m].mean(), 2) for lab, m in (("all days", al), ("reaction days", r0), ("day after", r1), ("ordinary days", o))} for k in K},
                     "over the two-clock model, points of GARCH-t's loss": {k: {"points": R(100 * (L[K[1]] - L[k]).sum() / tot, 3), "DM": dm(L[K[1]] - L[k], al)} for k in K[2:]}, "the US numbers against the country's own, on the same daily clocks (positive: the US numbers have the lower loss)": {"points": R(100 * (L[K[2]] - L[K[3]]).sum() / tot, 3), "DM": dm(L[K[2]] - L[K[3]], al)}}
    return O
if __name__ == "__main__":
    U7 = json.load(open(os.path.join(ROOT, "results", "paper", "diagnostics", "r127", "universe_wide_bounds.json")))["parameters_pre_2016"]["both, daily clocks re-estimated"]; US = (U7["gamma"], U7["lambda"]); lg("US numbers: gamma %.3f, lambda %.5f" % US)
    F = pd.read_pickle(DP("firms.pkl")); AN = pd.read_pickle(DP("announcements.pkl")); D = pd.read_pickle(DP("daily.pkl")).sort_values(["gvkey", "date"]).reset_index(drop=True); gv = D.gvkey.values; cut = np.r_[0, np.flatnonzero(np.diff(gv)) + 1, len(gv)]; pos = {int(gv[cut[i_]]): (cut[i_], cut[i_ + 1]) for i_ in range(len(cut) - 1)}; yv = D.ret.values.astype(float); dv = D.date.values.astype("datetime64[ns]"); del D
    ag = {int(k): (g_.date_local.values.astype("datetime64[ns]"), (g_.hour_local.values >= g_.close_hour.values), np.sort(g_.date_et.values.astype("datetime64[ns]"))) for k, g_ in AN.groupby("gvkey")}; order = [c for c in F.country.value_counts().index if not os.environ.get("R129_ONLY") or c in os.environ["R129_ONLY"].split(",")]; MAXN = int(os.environ.get("R129_MAXN", "1000000"))
    OUT = {"universe": "the firms, rows and reaction days of r120's timed rule; each country estimated on its rows before 2016 and scored 2016-2024", "predictions_written_before_run": "see the script header (Q1-Q7)", "US numbers carried abroad": {"gamma": US[0], "lambda": US[1]}, "countries": {}, "numbers": {}, "firms left out because a fit failed": {}}; KEEP = {}
    for c in order:
        parts = [(int(k), rows(yv[pos[int(k)][0]:pos[int(k)][1]], dv[pos[int(k)][0]:pos[int(k)][1]], *ag[int(k)])) for k in F.gvkey[F.country == c].values[:MAXN] if int(k) in pos and int(k) in ag]; parts = [(k, r) for k, r in parts if r is not None]; dropped = []
        while True:
            y = np.concatenate([r[0] for k, r in parts]); dd = np.concatenate([r[1] for k, r in parts]); typ = np.concatenate([r[2] for k, r in parts]); te = np.concatenate([r[3] for k, r in parts]); nid = np.repeat(np.arange(len(parts)), [len(r[0]) for k, r in parts]).astype(np.int64)
            try: num, KEEP[c] = country(c, y, nid, dd, typ, te, US); break
            except Bad as e: dropped += [parts[i][0] for i in e.args[0]]; parts = [p for i, p in enumerate(parts) if i not in set(e.args[0])]; lg("%s: %d fits failed, firms dropped and the country run again" % (c, len(e.args[0])))
        OUT["numbers"][c] = num; OUT["firms left out because a fit failed"][c] = len(dropped); OUT["countries"][c] = report([KEEP[c]], len(parts)); r_ = OUT["countries"][c]; lg("%s: %d firms; %s; 2.5%%: gains %s; reaction-day breach %s" % (c, len(parts), num["with the level and the scale term"], {k[:22]: v["gain"] for k, v in r_["0.025"]["gain_over_garch_t_pct"].items()}, {k[:22]: v["reaction days"] for k, v in r_["0.025"]["breach_pct"].items()}))
        OUT["pooled"] = report(list(KEEP.values()), int(sum(v["firms"] for v in OUT["countries"].values()))); json.dump(OUT, open(os.path.join(OUTD, "universe.json"), "w"), indent=1)
    lg("pooled: %s" % json.dumps(OUT["pooled"])); lg("wrote the result file")
