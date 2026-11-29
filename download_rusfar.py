"""Ставки RUSFAR (репо с ЦК, Мосбиржа): овернайт и 1 месяц -> data/raw/rusfar.csv.
Нужны для короткого конца кривой (plans: ставки денежного рынка). Запуск: python download_rusfar.py"""
import os

import pandas as pd

import download_data as D  # get_json/fetch_block с повторами; адрес ISS — переменная ISS_BASE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw", "rusfar.csv")


def fetch(sec, start="2023-10-01", till="2026-12-31"):
    cols, rows = D.fetch_block(f"history/engines/stock/markets/index/securities/{sec}.json",
                               {"from": start, "till": till, "history.columns": "TRADEDATE,CLOSE"}, "history")
    return pd.DataFrame(rows, columns=["date", sec]).set_index("date")


if __name__ == "__main__":
    df = pd.concat([fetch(s) for s in ("RUSFAR", "RUSFAR1W", "RUSFAR1M")], axis=1).sort_index()
    df.to_csv(OUT, encoding="utf-8-sig")
    print(df.shape, df.index.min(), df.index.max())
    print(df.tail(3))
