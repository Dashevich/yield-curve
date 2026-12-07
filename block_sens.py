"""Чувствительность выводов к длине блока в блочном бутстрэпе (5, 10, 20 дней) и типичная ошибка подгонки NS.
-> results/block_sens.json.   Запуск: python block_sens.py   (нужны results/loo_errors.csv, market.csv, daily_fit.csv)"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PAIRS = [("ns", "bootstrap"), ("spline", "ns"), ("svensson", "ns"), ("ns_fix", "ns"), ("ns_robust", "ns")]
REG = ["Спокойно", "Обычно", "Стресс"]
BLOCKS = (5, 10, 20)


def main():
    e = pd.read_csv(os.path.join(OUT, "loo_errors.csv"), parse_dates=["date"], encoding="utf-8-sig")
    m = pd.read_csv(os.path.join(OUT, "market.csv"), parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    e["sq"] = e.err_bp ** 2
    s = e.groupby(["method", "date"]).agg(sse=("sq", "sum"), n=("sq", "size")).reset_index()
    s["regime"] = s.date.map(m.regime)
    res = {}
    for a, b in PAIRS:
        for r in REG:
            sa = s[(s.method == a) & (s.regime == r)].set_index("date")
            sb = s[(s.method == b) & (s.regime == r)].set_index("date")
            j = sa.index.intersection(sb.index).sort_values()
            sa, sb = sa.loc[j], sb.loc[j]
            T = len(j)
            for L in BLOCKS:
                rng = np.random.default_rng(1)
                nb = int(np.ceil(T / L))
                bs = []
                for _ in range(2000):
                    idx = np.concatenate([np.arange(x, min(x + L, T)) for x in rng.integers(0, max(T - L + 1, 1), nb)])[:T]
                    bs.append(np.sqrt(sa.sse.values[idx].sum() / sa.n.values[idx].sum())
                              - np.sqrt(sb.sse.values[idx].sum() / sb.n.values[idx].sum()))
                bs = np.asarray(bs)
                lo, hi = np.percentile(bs, [5, 95])
                p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
                res[f"{a}|{b}|{r}|{L}"] = [round(float(lo), 2), round(float(hi), 2), p]
    d = pd.read_csv(os.path.join(OUT, "daily_fit.csv"), encoding="utf-8-sig")
    fit = {k: float(d[f"rmse_{k}"].median()) for k in ("ns", "spline", "svensson", "kbd")}
    out = {"ci": res, "insample_rmse_median": fit,
           "rule_of_thumb": {r: round(int((m.regime == r).sum()) ** (1 / 3), 1) for r in REG}}
    json.dump(out, open(os.path.join(OUT, "block_sens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for a, b in PAIRS:
        for r in REG:
            print(a, b, r, [res[f"{a}|{b}|{r}|{L}"] for L in BLOCKS])
    print(fit, out["rule_of_thumb"])


if __name__ == "__main__":
    main()
