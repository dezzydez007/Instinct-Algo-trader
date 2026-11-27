"""10 candidate strategies. Each returns a Series of +1 (long), -1 (short), 0 at bar CLOSE.
Entry is simulated at the NEXT bar's open, so there is no look-ahead."""
import numpy as np, pandas as pd
from indicators import ema, sma, rsi, atr

def _cross_up(a, b): return (a > b) & (a.shift() <= b.shift())
def _cross_dn(a, b): return (a < b) & (a.shift() >= b.shift())
def _sig(long, short): return pd.Series(np.where(long, 1, np.where(short, -1, 0)), index=long.index)

def ema_cross(df):
    f, s = ema(df.close, 20), ema(df.close, 50); return _sig(_cross_up(f, s), _cross_dn(f, s))
def donchian_breakout(df):
    hi, lo = df.high.rolling(20).max().shift(), df.low.rolling(20).min().shift()
    return _sig(df.close > hi, df.close < lo)
def rsi2_reversion(df):
    r, t = rsi(df.close, 2), sma(df.close, 200)
    return _sig((r < 10) & (df.close > t), (r > 90) & (df.close < t))
def bollinger_reversion(df):
    m, sd = sma(df.close, 20), df.close.rolling(20).std()
    return _sig(df.close < m - 2 * sd, df.close > m + 2 * sd)
def macd_cross(df):
    macd = ema(df.close, 12) - ema(df.close, 26); sig = ema(macd, 9)
    return _sig(_cross_up(macd, sig) & (macd < 0), _cross_dn(macd, sig) & (macd > 0))
def keltner_breakout(df):
    m, a = ema(df.close, 20), atr(df, 10)
    return _sig(_cross_up(df.close, m + 2 * a), _cross_dn(df.close, m - 2 * a))
def trend_pullback(df):
    e50, e200 = ema(df.close, 50), ema(df.close, 200)
    up, dn = (e50 > e200), (e50 < e200)
    return _sig(up & (df.low <= e50) & (df.close > e50) & (rsi(df.close) < 50),
                dn & (df.high >= e50) & (df.close < e50) & (rsi(df.close) > 50))
def squeeze_breakout(df):
    sd = df.close.rolling(20).std(); bw = sd / sma(df.close, 20)
    sq = bw < bw.rolling(100).quantile(0.2); was = sq.shift().fillna(False)
    hi, lo = df.high.rolling(10).max().shift(), df.low.rolling(10).min().shift()
    return _sig(was & (df.close > hi), was & (df.close < lo))
def momentum_roc(df):
    roc = df.close.pct_change(24); thr = roc.abs().rolling(200).quantile(0.8)
    return _sig(_cross_up(roc, thr), _cross_dn(roc, -thr))
def stoch_bounce(df):
    lo, hi = df.low.rolling(14).min(), df.high.rolling(14).max()
    k = 100 * (df.close - lo) / (hi - lo).replace(0, np.nan); d = sma(k, 3)
    t = ema(df.close, 100)
    return _sig(_cross_up(k, d) & (k < 25) & (df.close > t), _cross_dn(k, d) & (k > 75) & (df.close < t))

STRATEGIES = {f.__name__: f for f in [ema_cross, donchian_breakout, rsi2_reversion, bollinger_reversion,
    macd_cross, keltner_breakout, trend_pullback, squeeze_breakout, momentum_roc, stoch_bounce]}
