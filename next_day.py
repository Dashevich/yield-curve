"""Перенос кривой на следующий день и риск-метрики.

1) Перенос: кривую, построенную по ценам дня t, применяем к выпускам дня t+1
   (как функцию срока до погашения) и считаем ошибку в доходности:
     * «как есть» — сумма сдвига рынка за день и ошибки формы;
     * «после сдвига уровня» — из ошибок дня t+1 вычитаем среднюю (одна параллельная поправка),
       остаётся ошибка ФОРМЫ — насколько вчерашняя форма кривой годится сегодня.
   Режим — по дню t+1. Доверительные интервалы — блочный бутстрэп по дням.
2) Риск: дневные изменения бескупонной ставки и цены синтетической 10-летней облигации
   (results/curves.csv) по методам и режимам — σ и 99%-ный VaR; доля «шума метода» относительно NS.

Запуск: python next_day.py [--loo | --risk-only]   (≈2 мин; с --loo — ещё и вне выборки по выпускам, ≈30 мин)  ->  results/next_day.csv, results/next_day.json
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import curves as C
import run_analysis as RA
from report import block_boot_rmse

OUT = RA.OUT
LOO = "--loo" in sys.argv
LOO_METH = ["bootstrap", "ns", "ns_robust", "svensson", "ns_fix", "spline"]
METH = ["bootstrap", "bootstrap_1y", "ns", "ns_robust", "svensson", "ns_fix", "ns_anchor", "spline", "kbd"]


def _bonds(i):
    d = RA.DAYS[i]
    settle = RA.DAYS[i + 1] if i + 1 < len(RA.DAYS) else d + pd.offsets.BDay(1)
    return C.market_on(RA.H[RA.H.TRADEDATE == d], RA.CFS, settle, issue_dates=RA.ISSUE)


def _ru(d):
    mk = RA.MKT.loc[d] if RA.MKT is not None and d in RA.MKT.index else None
    return float(C.simple_to_cont(mk.ruonia)) if mk is not None and pd.notna(mk.ruonia) else None


def day(i):
    d0, d1 = RA.DAYS[i], RA.DAYS[i + 1]
    b0, b1 = _bonds(i), _bonds(i + 1)
    k0 = C.load_kbd(d0)
    if len(b0) < 8 or len(b1) < 8 or k0 is None:
        return []
    fits = C.fit_all(b0, short_rate=_ru(d0))
    fits["kbd"] = RA._KBD(k0[0])
    reg = RA.MKT.loc[d1].regime if d1 in RA.MKT.index else "Обычно"
    rows = []
    for m, f in fits.items():
        e = C.yield_errors(b1, f.zero)
        rows.append({"date": d1, "regime": reg, "method": m, "n": len(e),
                     "sse": float(np.sum(e ** 2)), "sse_shape": float(np.sum((e - e.mean()) ** 2)),
                     "shift_bp": float(e.mean())})
    if not LOO:
        return rows
    # честный вариант: выпуск j оцениваем на t+1 по кривой дня t, построенной БЕЗ него
    nxt = {b.secid: b for b in b1}
    warm = RA._warm(fits)
    lo = {m: [] for m in LOO_METH}
    for j, b in enumerate(b0):
        if b.secid not in nxt:
            continue
        rest = b0[:j] + b0[j + 1:]
        for m in LOO_METH:
            try:
                f = C.fit_one(m, rest, warm.get(m), only_warm=False, short_rate=_ru(d0))
            except Exception:
                f = None
            if f is not None:
                lo[m].append(float(C.yield_errors([nxt[b.secid]], f.zero)[0]))
    for m, e in lo.items():
        e = np.array(e)
        if len(e):
            rows.append({"date": d1, "regime": reg, "method": m + "|loo", "n": len(e), "sse": float(np.sum(e ** 2)),
                         "sse_shape": float(np.sum((e - e.mean()) ** 2)), "shift_bp": float(e.mean())})
    return rows


def _ci(g, col):
    g = g.sort_values("date")
    x = float(np.sqrt(g[col].sum() / g.n.sum()))
    lo, hi = block_boot_rmse(g[col].values, g.n.values)
    return [x, lo, hi]


def _diff_ci(a, b, col, reps=2000, block=10, seed=0):
    """RMSE(a) − RMSE(b) на общих днях, 90% интервал блочным бутстрэпом."""
    j = a.merge(b, on="date", suffixes=("_a", "_b")).sort_values("date")
    sa, sb, n = j[f"{col}_a"].values, j[f"{col}_b"].values, j.n_a.values
    est = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    rng, T = np.random.default_rng(seed), len(j)
    nb = int(np.ceil(T / block))
    out = []
    for _ in range(reps):
        st = rng.integers(0, max(T - block + 1, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + block, T)) for s in st])[:T]
        out.append(np.sqrt(sa[idx].sum() / n[idx].sum()) - np.sqrt(sb[idx].sum() / n[idx].sum()))
    return [float(est), float(np.percentile(out, 5)), float(np.percentile(out, 95))]


def _boot_stat(x, f, reps=2000, block=10, seed=0):
    """90% интервал статистики f по ряду x: блочный бутстрэп (блоки по 10 дней)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng, T = np.random.default_rng(seed), len(x)
    nb = int(np.ceil(T / block))
    out = [f(x[np.concatenate([np.arange(s, min(s + block, T)) for s in rng.integers(0, max(T - block + 1, 1), nb)])[:T]])
           for _ in range(reps)]
    return [float(f(x)), float(np.percentile(out, 5)), float(np.percentile(out, 95))]


def _var99(x):
    return np.quantile(np.abs(x), 0.99)


def risk():
    cv = pd.read_csv(os.path.join(OUT, "curves.csv"), parse_dates=["date"], encoding="utf-8-sig")
    mk = pd.read_csv(os.path.join(OUT, "market.csv"), parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    # изменения считаем только между соседними торговыми днями (без пропусков)
    days = pd.Index(sorted(mk.index))
    out = {}
    for m, g in cv.groupby("method"):
        g = g.sort_values("date").set_index("date")
        g = g.reindex(days)
        dz = g[["z2", "z5", "z10", "z15"]].diff().mul(100)          # б.п.
        dp = g["px10"].pct_change(fill_method=None).mul(100)         # % цены 10-летней облигации
        reg = mk.regime.reindex(dz.index)
        out[m] = {}
        for r in RA.REGIMES:
            s = reg == r
            out[m][r] = {**{f"sd_{c}": float(dz.loc[s, c].std()) for c in dz},
                         "var99_z10_bp": float(dz.loc[s, "z10"].abs().quantile(0.99)),
                         "var99_px10_pct": float(-dp[s].quantile(0.01)),
                         "ac1_z10": float(dz.loc[s, "z10"].autocorr(1)),
                         "var99_z10_ci": _boot_stat(dz.loc[s, "z10"].values, _var99),
                         "sd_z10_ci": _boot_stat(dz.loc[s, "z10"].values, np.nanstd),
                         "sd_z15_ci": _boot_stat(dz.loc[s, "z15"].values, np.nanstd)}
        out[m]["_dz10"] = dz["z10"]
    # разность VaR бутстрэпа и сплайна на общих днях (шум метода)
    for r in RA.REGIMES:
        s = (mk.regime.reindex(days) == r).values
        d = pd.concat([out["bootstrap"]["_dz10"], out["spline"]["_dz10"]], axis=1)[s].dropna().values
        rng, T = np.random.default_rng(1), len(d)
        nb = int(np.ceil(T / 10))
        bs = []
        for _ in range(2000):
            idx = np.concatenate([np.arange(x, min(x + 10, T)) for x in rng.integers(0, max(T - 9, 1), nb)])[:T]
            bs.append(_var99(d[idx, 0]) / _var99(d[idx, 1]) - 1)
        out.setdefault("_boot_vs_spline", {})[r] = [float(_var99(d[:, 0]) / _var99(d[:, 1]) - 1),
                                                     float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
    for m in list(out):
        if not m.startswith("_"):
            out[m].pop("_dz10", None)
    out["boot_vs_spline_var99"] = out.pop("_boot_vs_spline")
    return out


def main():
    if "--risk-only" in sys.argv:  # пересчитать только риск-метрики (без перестроения кривых)
        p = os.path.join(OUT, "next_day.json")
        res = json.load(open(p, encoding="utf-8"))
        res["risk"] = risk()
        json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        r = res["risk"]
        print({m: {x: [round(v, 1) for v in r[m][x]["var99_z10_ci"]] for x in RA.REGIMES}
               for m in ("bootstrap", "ns", "spline", "kbd")}, r["boot_vs_spline_var99"])
        return
    RA._init()
    with Pool(processes=RA.WORKERS, initializer=RA._init) as pool:
        rows = [r for rr in pool.imap(day, range(len(RA.DAYS) - 1), chunksize=4) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "next_day.csv"), index=False, encoding="utf-8-sig")
    res = {"raw": {}, "shape": {}, "shift_abs": {}, "pairs": {}, "days": {}}
    for m, g in df.groupby("method"):
        res["raw"][m] = {r: _ci(gg, "sse") for r, gg in g.groupby("regime")}
        res["shape"][m] = {r: _ci(gg, "sse_shape") for r, gg in g.groupby("regime")}
        res["shift_abs"][m] = {r: float(gg.shift_bp.abs().median()) for r, gg in g.groupby("regime")}
    res["days"] = df[df.method == "ns"].regime.value_counts().to_dict()
    pl = [("ns|loo", "bootstrap|loo"), ("spline|loo", "ns|loo"), ("ns_fix|loo", "ns|loo"),
          ("ns_robust|loo", "ns|loo"), ("svensson|loo", "ns|loo")] if LOO else []
    for a, b in pl + [("ns", "bootstrap"), ("svensson", "ns"), ("spline", "ns"), ("ns_fix", "ns"), ("ns_robust", "ns"), ("kbd", "ns")]:
        for r in RA.REGIMES:
            A = df[(df.method == a) & (df.regime == r)]
            B = df[(df.method == b) & (df.regime == r)]
            res["pairs"][f"{a}-{b}|{r}"] = {"raw": _diff_ci(A, B, "sse"), "shape": _diff_ci(A, B, "sse_shape")}
    res["risk"] = risk()
    json.dump(res, open(os.path.join(OUT, "next_day.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in ("raw", "shape"):
        print(k, {m: {r: round(v[0], 1) for r, v in x.items()} for m, x in res[k].items()})
    print({k: [round(x, 1) for x in v["shape"]] for k, v in res["pairs"].items()})


if __name__ == "__main__":
    sys.exit(main())
