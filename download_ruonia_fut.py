"""Месячные фьючерсы на RUONIA (RUON-M.YY, коды RR<месяц><год>), Мосбиржа, срочный рынок.
Цена исполнения = 100 − средняя RUONIA за календарный месяц, поэтому 100 − цена = ожидание рынка по средней
ставке овернайт в этом месяце — биржевой аналог свопа на RUONIA (OIS).
-> data/raw/ruonia_fut.csv (date, secid, month, settle, volume, oi).   Запуск: python download_ruonia_fut.py"""
import os

import pandas as pd

import download_data as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw", "ruonia_fut.csv")
MCODE = "FGHJKMNQUVXZ"


def contracts(y0=2024, y1=2027):
    """Месячные RR<м><г> (RUON-M.YY) и квартальные RF<м><г> (RUONIA-M.YY, 3-мес. RUONIA)."""
    for y in range(y0, y1 + 1):
        for m, c in enumerate(MCODE, 1):
            yield f"RR{c}{y % 10}", pd.Timestamp(year=y, month=m, day=1)
            if c in "HMUZ":
                yield f"RF{c}{y % 10}", pd.Timestamp(year=y, month=m, day=1)


def fetch(sec, start="2023-10-01", till="2026-12-31"):
    cols, rows = D.fetch_block(f"history/engines/futures/markets/forts/securities/{sec}.json",
                               {"from": start, "till": till,
                                "history.columns": "TRADEDATE,SETTLEPRICE,VOLUME,OPENPOSITION"}, "history")
    return pd.DataFrame(rows, columns=["date", "settle", "volume", "oi"]).assign(secid=sec)


if __name__ == "__main__":
    out = []
    for sec, month in contracts():
        df = fetch(sec)
        if len(df):
            out.append(df.assign(month=month))
            print(sec, len(df), int(df.volume.fillna(0).astype(float).gt(0).sum()))
    df = pd.concat(out)
    df["date"] = pd.to_datetime(df.date)
    df = df[df.date.dt.year <= 2026].sort_values(["date", "month"])
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    # сводка ликвидности -> results/ruonia_fut.json (для отчёта)
    df["kind"] = df.secid.str[:2].map({"RR": "monthly", "RF": "quarterly"})
    df["traded"] = pd.to_numeric(df.volume, errors="coerce").fillna(0) > 0
    st = {}
    for k, g in df.groupby("kind"):
        st[k] = {"contracts": int(g.secid.nunique()), "first_date": str(g.date.min().date()),
                 "rows": int(len(g)), "traded_days": int(g[g.traded].date.nunique()),
                 "volume": float(pd.to_numeric(g.volume, errors="coerce").sum()),
                 "oi_max": float(pd.to_numeric(g.oi, errors="coerce").max())}
    st["bond_days"] = int(pd.read_csv(os.path.join(os.path.dirname(OUT), "..", "..", "results", "market.csv")).shape[0])
    import json
    json.dump(st, open(os.path.join(os.path.dirname(OUT), "..", "..", "results", "ruonia_fut.json"), "w"), indent=1)
    print(df.shape, st)
