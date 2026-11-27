"""OKX public market data (no API key needed)."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
BASE = "https://www.okx.com/api/v5/market"
CACHE = os.path.join(os.path.dirname(__file__), "cache")

def _get(path):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "papertrader"}), timeout=20) as r:
                return json.load(r)["data"]
        except Exception:
            time.sleep(1 + i)
    raise RuntimeError("OKX request failed: " + path)

def fetch(inst, bar="1H", n=6000):
    rows, after = [], ""
    while len(rows) < n:
        d = _get(f"/history-candles?instId={inst}&bar={bar}&limit=100" + (f"&after={after}" if after else ""))
        if not d: break
        rows += d; after = d[-1][0]; time.sleep(0.12)
    df = pd.DataFrame(rows, columns=["ts","open","high","low","close","vol","volccy","volquote","confirm"])
    df = df[df.confirm == "1"].astype({c: float for c in ["open","high","low","close","vol"]})
    df["ts"] = pd.to_datetime(df.ts.astype("int64"), unit="ms", utc=True)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)[["ts","open","high","low","close","vol"]]

def load(inst, bar="1H", n=6000, refresh=False):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"{inst}_{bar}.csv")
    if os.path.exists(p) and not refresh:
        df = pd.read_csv(p, parse_dates=["ts"])
        # top up with the newest candles
        new = fetch(inst, bar, 300)
        df = pd.concat([df, new]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    else:
        df = fetch(inst, bar, n)
    df.to_csv(p, index=False)
    return df
