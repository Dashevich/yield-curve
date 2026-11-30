"""Эффект купона, оценённый ОДНОВРЕМЕННО с кривой (а не вторым шагом по ошибкам).

Модель доходности выпуска i в день t:
    y_i = y_NS(i; β, τ) + γ · x_i · g(T_i)   (γ < 0: у выпуска с бóльшим купоном доходность выше),
    x_i — купон выпуска минус средний купон выпусков дня, п.п.;
    g(T) = 1 (вариант "flat") или min(T, 10)/10 (вариант "mat": эффект растёт со сроком, как и следует
    из налоговой/выпуклостной природы купонной премии).
Параметры NS и γ (б.п. на 1 п.п. купона) подбираются одним нелинейным МНК по тем же ошибкам в доходности,
что и обычный NS (с теми же ограничениями). К МНК добавлен штраф λ·γ² (сжатие к нулю): за один день выпусков
~30, и без штрафа γ шумит. Кривая z(t) — кривая для выпуска со средним купоном.

Выбор варианта g и λ — ТОЛЬКО на 2024 H1 (как τ у NS-fix и λ у сплайна), затем проверка вне выборки (LOO)
на всех днях; сравнение с обычным NS (results/loo_errors.csv) и с двухшаговой поправкой (plans.json).

Запуск: python coupon_joint.py --tune  (≈3 мин)   затем   python coupon_joint.py  (≈10 мин)
        -> results/coupon_joint.json, results/coupon_joint.csv
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import curves as C
import run_analysis as RA
from plans import _by_regime, _diff_ci

OUT = RA.OUT
LAMS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)   # штраф на γ: λ·γ², γ в б.п./п.п., остатки в б.п.
VARIANTS = ("flat", "mat")
PATH_TUNE = os.path.join(OUT, "coupon_joint_tune.csv")


def _g(T, var):
    return np.ones_like(T) if var == "flat" else np.minimum(T, 10.0) / 10.0


def _x(bonds, mean):
    c = np.array([b.coupon * 100 if np.isfinite(b.coupon) else np.nan for b in bonds])
    return np.where(np.isfinite(c), c - mean, 0.0)


def _cmean(bonds):
    c = np.array([b.coupon * 100 for b in bonds if np.isfinite(b.coupon)])
    return float(c.mean()) if len(c) else 0.0


class NSCoupon:
    """NS + купонный фактор, совместная оценка. Ограничения NS — как в curves.Parametric."""

    def __init__(self, bonds, lam, var, x0=None):
        F = C._Flat(bonds)
        self.mean, self.var = _cmean(bonds), var
        X = _x(bonds, self.mean) * _g(np.array([b.maturity for b in bonds]), var)
        ref, band = bonds[0].ytm, C.Parametric.SHORT_BAND
        sl = np.sqrt(lam)

        def resid(q):
            p, gam = q[:4], q[4]
            r = F.yield_resid(F.prices_from_integral(C.ns_zero(p, F.t) * F.t)) - gam * X
            out = max(abs(p[0] + p[1] - ref) - band, 0.0)
            return np.r_[r, C.Parametric.SHORT_W * out * 1e4, sl * gam]

        lo, hi = [0.02, -0.5, -0.3, 0.25, -30.0], [0.4, 0.5, 0.3, 10, 30.0]
        y_long = bonds[-1].ytm
        starts = [[y_long, ref - y_long, 0.0, tau, 0.0] for tau in (0.5, 1.5, 3, 6)]
        if x0 is not None:
            starts = [list(x0)] + starts
        best = None
        for s in starts:
            s = np.clip(s, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(resid, s, bounds=(lo, hi), method="trf", max_nfev=400)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        self.q = best.x
        self.params, self.gamma = best.x[:4], float(best.x[4])

    def zero(self, t):
        return C.ns_zero(self.params, t)

    def error(self, b):
        """Ошибка в доходности для выпуска b (б.п.): модельная доходность = кривая + γ·x.
        (В подгонке остаток — ошибка цены, переведённая в доходность: (P_мод − P)/(P·D) ≈ −(y_мод − y),
        поэтому там член входит как «− γ·x».)"""
        e = C.yield_errors([b], self.zero)[0]
        x = _x([b], self.mean)[0] * _g(np.array([b.maturity]), self.var)[0]
        return float(e + self.gamma * x)


def _bonds(i):
    d = RA.DAYS[i]
    settle = RA.DAYS[i + 1] if i + 1 < len(RA.DAYS) else d + pd.offsets.BDay(1)
    return d, C.market_on(RA.H[RA.H.TRADEDATE == d], RA.CFS, settle, issue_dates=RA.ISSUE)


def _loo(bonds, lam, var, x0):
    e = []
    for j, b in enumerate(bonds):
        f = NSCoupon(bonds[:j] + bonds[j + 1:], lam, var, x0)
        e.append(f.error(b))
    return e


def _tune_day(i):
    d, bonds = _bonds(i)
    if len(bonds) < 8:
        return None
    res = {"date": d}
    full = C.Parametric(bonds, "ns")
    x0 = np.r_[full.params, 0.0]
    e = [C.yield_errors([b], C.Parametric(bonds[:j] + bonds[j + 1:], "ns", full.params).zero)[0]
         for j, b in enumerate(bonds)]
    res["ns"] = float(np.mean(np.square(e)))
    for var in VARIANTS:
        for lam in LAMS:
            res[f"{var}_{lam:g}"] = float(np.mean(np.square(_loo(bonds, lam, var, x0))))
    return res


def tune():
    RA._init()
    idx = [i for i, d in enumerate(RA.DAYS) if d <= pd.Timestamp(RA.TUNE_END)][::3]
    with Pool(processes=RA.WORKERS, initializer=RA._init) as pool:
        r = [x for x in pool.map(_tune_day, idx) if x is not None]
    t = pd.DataFrame(r)
    t.to_csv(PATH_TUNE, index=False, encoding="utf-8-sig")
    print("RMSE вне выборки, 2024 H1 (б.п.):")
    print(np.sqrt(t.drop(columns="date").mean()).round(2).to_string())


def chosen():
    t = pd.read_csv(PATH_TUNE, encoding="utf-8-sig")
    s = np.sqrt(t.drop(columns=["date", "ns"]).mean())
    k = s.idxmin()
    var, lam = k.split("_")
    return var, float(lam), {c: float(v) for c, v in s.items()}, float(np.sqrt(t.ns.mean()))


VAR = LAM = None


def _init_main():
    global VAR, LAM
    RA._init()
    VAR, LAM = chosen()[:2]


def day(i):
    d, bonds = _bonds(i)
    if len(bonds) < 8 or C.load_kbd(d) is None:
        return []
    full_ns = C.Parametric(bonds, "ns")
    full = NSCoupon(bonds, LAM, VAR, np.r_[full_ns.params, 0.0])
    rows = []
    for j, b in enumerate(bonds):
        f = NSCoupon(bonds[:j] + bonds[j + 1:], LAM, VAR, full.q)
        rows.append({"date": d, "secid": b.secid, "maturity": b.maturity, "err_bp": f.error(b), "gamma_full": full.gamma})
    return rows


def main():
    if "--tune" in sys.argv:
        return tune()
    var, lam, grid, ns_h1 = chosen()
    print("выбрано:", var, lam)
    RA._init()
    with Pool(processes=RA.WORKERS, initializer=_init_main) as pool:
        rows = [r for rr in pool.imap(day, range(len(RA.DAYS)), chunksize=4) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "coupon_joint.csv"), index=False, encoding="utf-8-sig")
    summarize(df, var, lam, grid, ns_h1)


def summarize(df=None, var=None, lam=None, grid=None, ns_h1=None):
    if df is None:
        df = pd.read_csv(os.path.join(OUT, "coupon_joint.csv"), parse_dates=["date"], encoding="utf-8-sig")
        var, lam, grid, ns_h1 = chosen()
    mkt = pd.read_csv(os.path.join(OUT, "market.csv"), parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    loo = pd.read_csv(os.path.join(OUT, "loo_errors.csv"), parse_dates=["date"], encoding="utf-8-sig")
    ns = loo[loo.method == "ns"][["date", "secid", "err_bp"]]
    j = df.merge(ns, on=["date", "secid"], suffixes=("", "_ns"))
    joint, gj = _by_regime(j, "err_bp", mkt)
    base, gb = _by_regime(j, "err_bp_ns", mkt)
    diff = {r: _diff_ci(gj[gj.regime == r], gb[gb.regime == r]) for r in RA.REGIMES}
    # двухшаговая поправка (plans.py) — на тех же выпусках
    two = pd.read_csv(os.path.join(OUT, "plans_coupon.csv"), parse_dates=["date"], encoding="utf-8-sig")
    two = two[two.method == "ns"][["date", "secid", "err_adj"]]
    k = j.merge(two, on=["date", "secid"])
    j2, g2 = _by_regime(k, "err_bp", mkt)
    t2, gt = _by_regime(k, "err_adj", mkt)
    diff2 = {r: _diff_ci(g2[g2.regime == r], gt[gt.regime == r]) for r in RA.REGIMES}
    j["bucket"] = pd.cut(j.maturity, [0, 3, 7, 12, 40], labels=["до 3 лет", "3–7 лет", "7–12 лет", "больше 12 лет"])
    rm = lambda x: float(np.sqrt(np.mean(np.square(x))))
    buck = {str(b): [rm(g.err_bp_ns), rm(g.err_bp)] for b, g in j.groupby("bucket", observed=True)}
    gam = j.drop_duplicates("date").set_index("date").gamma_full
    greg = {r: [float(gam[gam.index.map(mkt.regime) == r].median()),
                float((gam[gam.index.map(mkt.regime) == r] < 0).mean())] for r in RA.REGIMES}
    res = {"variant": var, "lam": lam, "tune_grid": grid, "tune_ns": ns_h1,
           "ns": base, "joint": joint, "diff": diff,
           "two_step": {"joint": j2, "two": t2, "diff_joint_minus_two": diff2, "n_days": int(k.date.nunique())},
           "bucket": buck, "gamma_by_regime": greg, "gamma_median": float(gam.median()),
           "gamma_iqr": [float(gam.quantile(.25)), float(gam.quantile(.75))], "n_days": int(j.date.nunique())}
    json.dump(res, open(os.path.join(OUT, "coupon_joint.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "tune_grid"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summarize()
    else:
        sys.exit(main())
