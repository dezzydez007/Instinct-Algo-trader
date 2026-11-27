"""Paper-trade simulator. Fixed $ risk per trade (1R). Costs: fee + slippage both sides.
Conservative intrabar rule: if stop and target are both inside one bar, the STOP is assumed first."""
import numpy as np, pandas as pd
import config as C
from indicators import atr

def simulate(df, signals, symbol, strat):
    a = atr(df, C.ATR_N).values; o, h, l, c = (df[k].values for k in ["open","high","low","close"]); ts = df.ts.values
    sig = signals.values; out = []; i = 0; n = len(df)
    while i < n - 2:
        if sig[i] == 0 or np.isnan(a[i]): i += 1; continue
        d = int(sig[i]); e = o[i+1] * (1 + d * C.SLIPPAGE); risk = C.STOP_ATR * a[i]
        stop, tgt = e - d * risk, e + d * risk * C.TARGET_R
        qty = C.RISK_USD / risk; exit_p, why, j = c[min(i+1+C.MAX_HOLD, n-1)], "time", min(i+1+C.MAX_HOLD, n-1)
        for k in range(i+1, min(i+2+C.MAX_HOLD, n)):
            hit_s = (l[k] <= stop) if d == 1 else (h[k] >= stop)
            hit_t = (h[k] >= tgt) if d == 1 else (l[k] <= tgt)
            if hit_s: exit_p, why, j = stop, "stop", k; break
            if hit_t: exit_p, why, j = tgt, "target", k; break
        exit_p *= (1 - d * C.SLIPPAGE)
        gross = d * (exit_p - e) * qty; cost = qty * (e + exit_p) * C.FEE_RATE
        out.append(dict(symbol=symbol, strategy=strat, side=d, signal_idx=i, entry_ts=ts[i+1], exit_ts=ts[j],
                        entry=e, exit=exit_p, why=why, pnl_usd=gross - cost, R=(gross - cost) / C.RISK_USD, bars=j - i))
        i = j + 1   # one position at a time per strategy and symbol
    return pd.DataFrame(out)

def stats(R):
    R = np.asarray(R, float)
    if len(R) == 0: return dict(n=0, expectancy=0, win_rate=0, pf=0, max_dd=0, ci_low=0, total_R=0)
    w, lo = R[R > 0].sum(), -R[R < 0].sum(); eq = np.cumsum(R)
    rng = np.random.default_rng(0); boots = rng.choice(R, (2000, len(R))).mean(axis=1)
    return dict(n=len(R), expectancy=R.mean(), win_rate=(R > 0).mean(), pf=(w / lo if lo > 0 else 9.99),
                max_dd=float((np.maximum.accumulate(eq) - eq).max()), ci_low=float(np.percentile(boots, 5)), total_R=float(R.sum()))
