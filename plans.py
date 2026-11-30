"""Доработки из раздела «Далее мы…» предварительного отчёта.

A. Эффект купона и ликвидности как фактор: ошибку вне выборки (LOO) выпуска корректируем на
   x'β, где x — купон, log оборота и возраст выпуска (отклонения от средних за день), а β оценён
   ТОЛЬКО по прошлым 60 торговым дням (никакой информации из будущего). Сравниваем RMSE до/после.
B. Ставки денежного рынка для короткого конца (RUSFAR, data/raw/rusfar.csv — python download_rusfar.py):
   B1. Кривая NS с дополнительной «точкой» на 3 мес.: ставка RUSFAR1M минус медиана спреда
       RUSFAR1M − z(3 мес.) NS за прошлые 60 дней; вариант без поправки на спред — для сравнения
       (так раньше вела себя привязка к RUONIA). Оценка — LOO на выпусках короче 2 лет.
   B2. Прогноз решения ЦБ по RUSFAR накануне заседания: средняя ставка овернайт на месяц вперёд
       (RUSFAR1M) минус текущий спред овернайт к ключевой.
C. Тест на шум цен с ФАКТИЧЕСКИМ полуспредом bid/ask (results/spreads_real.csv) вместо оценки
   Корвина–Шульца: цены возмущаем в пределах реального спреда и смотрим, насколько сдвигается кривая.

Запуск: python plans.py   (≈10–15 мин)  ->  results/plans.json, results/plans_*.csv
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import curves as C
import run_analysis as RA
from report import block_boot_rmse, dm_test

OUT = RA.OUT
WIN = 60  # окно оценки по прошлым дням
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")


def _rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def _diff_ci(a, b, reps=2000, block=10, seed=0):
    """RMSE(a) − RMSE(b) по общим дням; a, b — DataFrame(date, sse, n). 90% интервал и p (блочный бутстрэп)."""
    j = a.merge(b, on="date", suffixes=("_a", "_b")).sort_values("date")
    sa, sb, na, nb_ = j.sse_a.values, j.sse_b.values, j.n_a.values, j.n_b.values
    est = np.sqrt(sa.sum() / na.sum()) - np.sqrt(sb.sum() / nb_.sum())
    rng, T = np.random.default_rng(seed), len(j)
    k = int(np.ceil(T / block))
    bs = []
    for _ in range(reps):
        idx = np.concatenate([np.arange(s, min(s + block, T)) for s in rng.integers(0, max(T - block + 1, 1), k)])[:T]
        bs.append(np.sqrt(sa[idx].sum() / na[idx].sum()) - np.sqrt(sb[idx].sum() / nb_[idx].sum()))
    bs = np.array(bs)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return [float(est), float(np.percentile(bs, 5)), float(np.percentile(bs, 95)), p]


def _by_regime(df, col, mkt):
    """df: date, err-колонка -> {режим: [RMSE, lo, hi]} и дневные sse/n."""
    g = df.assign(sq=df[col] ** 2).groupby("date").agg(sse=("sq", "sum"), n=("sq", "size")).reset_index()
    g["regime"] = g.date.map(mkt.regime)
    out = {}
    for r in RA.REGIMES:
        s = g[g.regime == r].sort_values("date")
        out[r] = [float(np.sqrt(s.sse.sum() / s.n.sum())), *block_boot_rmse(s.sse.values, s.n.values)]
    return out, g


# ================================================================ A. купон и ликвидность
FEAT = ["coupon_pp", "log_vol", "age"]


def coupon_liquidity(mkt):
    loo = pd.read_csv(os.path.join(OUT, "loo_errors.csv"), parse_dates=["date"], encoding="utf-8-sig")
    be = pd.read_csv(os.path.join(OUT, "bond_errors.csv"), parse_dates=["date"], encoding="utf-8-sig",
                     usecols=["date", "method", "secid", "coupon_rate", "volume", "age"])
    ch = be[be.method == "ns"].drop(columns="method").drop_duplicates(["date", "secid"])
    ch["coupon_pp"] = ch.coupon_rate * 100
    ch["log_vol"] = np.log1p(ch.volume / 1e6)
    for f in FEAT:  # отклонения от среднего за день: поправка не сдвигает уровень кривой
        ch[f] = ch[f] - ch.groupby("date")[f].transform("mean")
    res, betas, ser = {}, {}, {}
    days = sorted(loo.date.unique())
    pos = {d: i for i, d in enumerate(days)}
    for m in ("ns", "spline", "bootstrap"):
        x = loo[loo.method == m].merge(ch[["date", "secid"] + FEAT], on=["date", "secid"]).dropna(subset=FEAT)
        x["i"] = x.date.map(pos)
        adj = np.full(len(x), np.nan)
        xs = x.sort_values("i")
        X, y, I = xs[FEAT].values, xs.err_bp.values, xs.i.values
        bl = []
        for t in range(WIN, len(days)):
            tr = (I >= t - WIN) & (I < t)
            te = I == t
            if tr.sum() < 100 or not te.any():
                continue
            Xt = np.c_[np.ones(tr.sum()), X[tr]]
            b = np.linalg.lstsq(Xt, y[tr], rcond=None)[0][1:]
            adj[np.where(te)[0]] = y[te] - X[te] @ b
            bl.append(b)
        xs["err_adj"] = adj
        xs = xs.dropna(subset=["err_adj"])
        before, gb = _by_regime(xs, "err_bp", mkt)
        after, ga = _by_regime(xs, "err_adj", mkt)
        diff = {r: _diff_ci(ga[ga.regime == r], gb[gb.regime == r]) for r in RA.REGIMES}
        # по срокам: где поправка помогает
        xs["bucket"] = pd.cut(xs.maturity, [0, 3, 7, 12, 40], labels=["до 3 лет", "3–7 лет", "7–12 лет", "больше 12 лет"])
        buck = {str(k): [_rmse(g.err_bp), _rmse(g.err_adj)] for k, g in xs.groupby("bucket", observed=True)}
        res[m] = {"before": before, "after": after, "diff": diff, "bucket": buck, "n_days": int(xs.date.nunique())}
        betas[m] = dict(zip(FEAT, np.median(bl, axis=0).tolist()))
        ser[m] = xs[["date", "secid", "maturity", "err_bp", "err_adj"]]
    pd.concat([v.assign(method=k) for k, v in ser.items()]).to_csv(
        os.path.join(OUT, "plans_coupon.csv"), index=False, encoding="utf-8-sig")
    return {"res": res, "beta_median": betas, "window": WIN}


# ================================================================ B. денежный рынок
def load_rusfar():
    p = os.path.join(RAW, "rusfar.csv")
    return pd.read_csv(p, parse_dates=["date"], encoding="utf-8-sig").set_index("date").sort_index()


def _anchor_bond(T, y):
    t, cf = np.array([T]), np.array([100.0])
    return C.Bond("ANCHOR", t, cf, float(100 * np.exp(-y * T)), float(y), float(T), float(T), 0.0, 0)


ANCH = None  # дата -> (якорь со спредом, якорь без спреда), непрерывные доли


def _short_day(i):
    d = RA.DAYS[i]
    if d not in ANCH:
        return []
    settle = RA.DAYS[i + 1] if i + 1 < len(RA.DAYS) else d + pd.offsets.BDay(1)
    bonds = C.market_on(RA.H[RA.H.TRADEDATE == d], RA.CFS, settle, issue_dates=RA.ISSUE)
    if len(bonds) < 8:
        return []
    a_adj, a_raw = ANCH[d]
    full = C.fit_one("ns", bonds)
    warm = full.params
    rows = []
    for j, b in enumerate(bonds):
        if b.maturity >= 2:
            continue
        rest = bonds[:j] + bonds[j + 1:]
        r = {"date": d, "secid": b.secid, "maturity": b.maturity}
        for name, extra in (("ns", []), ("ns_rusfar", [_anchor_bond(0.25, a_adj)]),
                            ("ns_rusfar_raw", [_anchor_bond(0.25, a_raw)])):
            try:
                f = C.fit_one("ns", sorted(rest + extra, key=lambda x: x.maturity), warm, only_warm=False)
                r[name] = float(C.yield_errors([b], f.zero)[0])
            except Exception:
                r[name] = np.nan
        rows.append(r)
    return rows


def _init_short(anch):
    global ANCH
    RA._init()
    ANCH = anch


def money_market(mkt):
    rf = load_rusfar()
    cv = pd.read_csv(os.path.join(OUT, "curves.csv"), parse_dates=["date"], encoding="utf-8-sig")
    z = cv[cv.method == "ns"].set_index("date")["z0.25"]           # годовая эффективная, %
    r1m = rf.RUSFAR1M.reindex(z.index).ffill()
    gap = (r1m - z)                                                # п.п.
    gap_past = gap.rolling(WIN, min_periods=20).median().shift(1)  # только прошлое
    to_c = lambda pct: np.log1p(pct / 100)
    anch = {d: (float(to_c(r1m[d] - gap_past[d])), float(to_c(r1m[d])))
            for d in z.index if pd.notna(gap_past[d]) and pd.notna(r1m[d])}
    RA._init()
    with Pool(processes=RA.WORKERS, initializer=_init_short, initargs=(anch,)) as pool:
        rows = [r for rr in pool.imap(_short_day, range(len(RA.DAYS)), chunksize=4) for r in rr]
    df = pd.DataFrame(rows).dropna()
    df.to_csv(os.path.join(OUT, "plans_short.csv"), index=False, encoding="utf-8-sig")
    res = {}
    gs = {}
    for name in ("ns", "ns_rusfar", "ns_rusfar_raw"):
        res[name], gs[name] = _by_regime(df.rename(columns={name: "e"})[["date", "e"]], "e", mkt)
    diff = {f"{a}-ns": {r: _diff_ci(gs[a][gs[a].regime == r], gs["ns"][gs["ns"].regime == r]) for r in RA.REGIMES}
            for a in ("ns_rusfar", "ns_rusfar_raw")}
    buck = {str(k): {n: _rmse(g[n]) for n in ("ns", "ns_rusfar", "ns_rusfar_raw")}
            for k, g in df.groupby(pd.cut(df.maturity, [0, 0.5, 1, 2]), observed=True)}
    out = {"rmse": res, "diff": diff, "bucket": buck, "n_bonds": len(df), "n_days": int(df.date.nunique()),
           "gap_median_pp": float(gap.median()), "gap_iqr_pp": [float(gap.quantile(.25)), float(gap.quantile(.75))]}

    # --- B2. прогноз решения ЦБ по RUSFAR накануне
    mt = pd.read_csv(os.path.join(OUT, "meetings.csv"), parse_dates=["meeting", "prev_day"], encoding="utf-8-sig")
    ev = json.load(open(os.path.join(OUT, "events.json"), encoding="utf-8"))["meetings"]
    mt = mt[mt.meeting >= pd.Timestamp(ev["first_eval"])].copy()
    on, m1 = rf.RUSFAR.reindex(mt.prev_day, method="ffill").values, rf.RUSFAR1M.reindex(mt.prev_day, method="ffill").values
    # новая ставка действует почти весь месяц: со следующего рабочего дня после заседания
    eff = ((mt.meeting + pd.offsets.BDay(1)) - mt.prev_day).dt.days.values
    share = np.clip((30 - eff) / 30, 0.5, 1)
    spread_on = on - mt.k_old.values                       # спред овернайт к ключевой сейчас
    fc = mt.k_old.values + (m1 - on) / share               # ожидаемая новая ключевая
    e_fc, e_nc = fc - mt.k_new.values, mt.k_old.values - mt.k_new.values
    ch, pred = np.sign(mt.k_new.values - mt.k_old.values), np.sign(np.round((fc - mt.k_old.values) / 0.5) * 0.5)
    dm, p = dm_test(e_fc, e_nc, 1)
    out["cbr"] = {"n": int(len(mt)), "rmse_rusfar": _rmse(e_fc), "rmse_nochange": _rmse(e_nc),
                  "hit_rusfar": float((pred == ch).mean()), "dm": float(dm), "p": float(p),
                  "spread_on_median": float(np.median(spread_on)),
                  "rmse_best_ofz": float(ev["methods"]["bootstrap"]["regression"]["rmse"]),
                  "rows": [{"date": f"{a:%Y-%m-%d}", "k_old": float(b), "k_new": float(c), "fc": float(x)}
                           for a, b, c, x in zip(mt.meeting, mt.k_old, mt.k_new, fc)]}
    return out


# ================================================================ C. шум с фактическим спредом
SPR = None
NOISE_METH = ["bootstrap", "ns", "spline"]
NOISE_REPS = 20


def _init_noise(spr):
    global SPR
    RA._init()
    SPR = spr


def _noise_day(i):
    d = RA.DAYS[i]
    reg = RA.MKT.loc[d].regime if d in RA.MKT.index else "Обычно"
    if not (i % RA.HEAVY_EVERY == 0 or reg == "Стресс"):
        return []
    settle = RA.DAYS[i + 1] if i + 1 < len(RA.DAYS) else d + pd.offsets.BDay(1)
    bonds = C.market_on(RA.H[RA.H.TRADEDATE == d], RA.CFS, settle, issue_dates=RA.ISSUE)
    if len(bonds) < 8:
        return []
    sp = SPR.get(d, {})
    med = np.nanmedian(list(sp.values())) if sp else np.nan
    if not np.isfinite(med):
        return []
    fits = {m: C.fit_one(m, bonds) for m in NOISE_METH}
    warm = {m: f.params for m, f in fits.items() if hasattr(f, "params")}
    g = np.linspace(1, 15, 29)
    base = {m: np.ravel(f.zero(g)) for m, f in fits.items()}
    rng = np.random.default_rng(i)
    rows = []
    for rep in range(NOISE_REPS):
        noisy = []
        for b in bonds:
            hs = sp.get(b.secid, med) / 2 * 1e-4 * b.dirty      # полуспред, руб.
            try:
                noisy.append(C.with_price(b, b.dirty + rng.uniform(-hs, hs)))
            except ValueError:
                noisy.append(b)
        for m in NOISE_METH:
            try:
                f = C.fit_one(m, noisy, warm.get(m))
            except Exception:
                continue
            rows.append({"date": d, "regime": reg, "method": m, "rep": rep,
                         "curve_shift_bp": _rmse((np.ravel(f.zero(g)) - base[m]) * 1e4),
                         "shift_10y_bp": float(np.ravel(f.zero(10.0) - fits[m].zero(10.0))[0] * 1e4),
                         "shift_20y_bp": float(np.ravel(f.zero(20.0) - fits[m].zero(20.0))[0] * 1e4)})
    return rows


def noise_real():
    sp = pd.read_csv(os.path.join(OUT, "spreads_real.csv"), parse_dates=["date"], encoding="utf-8-sig")
    spr = {d: dict(zip(g.secid, g.spread_price_bp)) for d, g in sp.groupby("date")}
    RA._init()
    with Pool(processes=RA.WORKERS, initializer=_init_noise, initargs=(spr,)) as pool:
        rows = [r for rr in pool.imap(_noise_day, range(len(RA.DAYS)), chunksize=2) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "plans_noise.csv"), index=False, encoding="utf-8-sig")
    old = pd.read_csv(os.path.join(OUT, "noise.csv"), parse_dates=["date"], encoding="utf-8-sig")
    old = old[old.date.isin(df.date.unique())]
    out = {}
    for name, x in (("real", df), ("cs", old)):
        out[name] = {}
        for m in NOISE_METH:
            g = x[x.method == m]
            out[name][m] = {r: {"curve": float(gg.curve_shift_bp.mean()),
                                "z10": float(np.sqrt((gg.shift_10y_bp ** 2).mean())),
                                "z20": float(np.sqrt((gg.shift_20y_bp ** 2).mean()))} for r, gg in g.groupby("regime")}
    out["n_days"] = int(df.date.nunique())
    return out


def plot():
    """Рис. fig_plans.png: три доработки на одном рисунке (по results/plans.json)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = json.load(open(os.path.join(OUT, "plans.json"), encoding="utf-8"))
    ink, rust, grey = "#14213D", "#B4501F", "#9AA3AE"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cj = os.path.join(OUT, "coupon_joint.json")  # python coupon_joint.py — купон вместе с кривой
    if os.path.exists(cj):
        b, lab0 = json.load(open(cj, encoding="utf-8"))["bucket"], "NS + купон (вместе с кривой)"
    else:
        b, lab0 = P["coupon"]["res"]["ns"]["bucket"], "NS + поправка на купон"
    k = list(b)
    x = np.arange(len(k))
    ax[0].bar(x - 0.2, [b[i][0] for i in k], 0.38, color=grey, label="NS")
    ax[0].bar(x + 0.2, [b[i][1] for i in k], 0.38, color=ink, label=lab0)
    ax[0].set_xticks(x, k)
    ax[0].set_title("а) Эффект купона: ошибка по срокам")
    mb = P["money"]["bucket"]
    lab = {"(0.0, 0.5]": "до 0,5 г.", "(0.5, 1.0]": "0,5–1 г.", "(1.0, 2.0]": "1–2 г."}
    k = list(mb)
    x = np.arange(len(k))
    ax[1].bar(x - 0.27, [mb[i]["ns"] for i in k], 0.26, color=grey, label="NS")
    ax[1].bar(x, [mb[i]["ns_rusfar"] for i in k], 0.26, color=ink, label="+ RUSFAR с поправкой на спред")
    ax[1].bar(x + 0.27, [mb[i]["ns_rusfar_raw"] for i in k], 0.26, color=rust, label="+ RUSFAR без поправки")
    ax[1].set_xticks(x, [lab.get(i, i) for i in k])
    ax[1].set_title("б) Короткий конец и денежный рынок")
    nz = P["noise"]
    m = ["bootstrap", "ns", "spline"]
    x = np.arange(len(m))
    ax[2].bar(x - 0.2, [nz["cs"][i]["Стресс"]["curve"] for i in m], 0.38, color=grey, label="оценка спреда (Корвин–Шульц)")
    ax[2].bar(x + 0.2, [nz["real"][i]["Стресс"]["curve"] for i in m], 0.38, color=ink, label="фактический bid/ask")
    ax[2].set_xticks(x, ["Бутстрэп", "NS", "Сплайн"])
    ax[2].set_title("в) Шум цен в стресс: сдвиг кривой")
    for a, yl in zip(ax, ["RMSE вне выборки, б.п.", "RMSE вне выборки, б.п.", "средний сдвиг 1–15 лет, б.п."]):
        a.set_ylabel(yl)
        a.legend(frameon=False, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#E5E5E5", lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_plans.png"), dpi=160)


def main():
    if "--plot" in sys.argv:
        return plot()
    mkt = pd.read_csv(os.path.join(OUT, "market.csv"), parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    res = {}
    print("A. купон и ликвидность ...", flush=True)
    res["coupon"] = coupon_liquidity(mkt)
    print({m: {r: [round(v["before"][r][0], 1), round(v["after"][r][0], 1)] for r in RA.REGIMES}
           for m, v in res["coupon"]["res"].items()}, flush=True)
    print("B. денежный рынок ...", flush=True)
    res["money"] = money_market(mkt)
    print({k: {r: round(v[r][0], 1) for r in RA.REGIMES} for k, v in res["money"]["rmse"].items()}, {k: v for k, v in res["money"]["cbr"].items() if k != "rows"}, flush=True)
    print("C. шум с фактическим спредом ...", flush=True)
    res["noise"] = noise_real()
    print(json.dumps({k: res["noise"][k] for k in ("real", "cs")}, ensure_ascii=False)[:800], flush=True)
    json.dump(res, open(os.path.join(OUT, "plans.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    plot()


if __name__ == "__main__":
    sys.exit(main())
