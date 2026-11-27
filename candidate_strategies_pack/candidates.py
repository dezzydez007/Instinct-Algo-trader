"""10 candidate strategies researched from open-source bots + Hyperliquid leaderboard + user's five criteria.

Each returns a Series of +1 (long), -1 (short), 0 at bar CLOSE, exactly like strategies.py.
Entry is simulated by engine.py at the NEXT bar's open, so there is no look-ahead.
Same exit conventions for all: 1.5 ATR stop, 2R target, 48-bar max hold, 1R = $5 risk,
0.10% fee + 0.03% slippage per side.

Sources are noted per function. Originals are long-only spot strategies, mostly on other
timeframes (BinHV45/ClucMay on 1m/5m); they are translated to 1H and mirrored to short only
where the logic is symmetric. Where the translation changes the character of the strategy,
that is said in the docstring.
"""
import numpy as np, pandas as pd
from indicators import ema, sma, rsi, atr

def _cross_up(a, b): return (a > b) & (a.shift() <= b.shift())
def _cross_dn(a, b): return (a < b) & (a.shift() >= b.shift())
def _sig(long, short): return pd.Series(np.where(long, 1, np.where(short, -1, 0)), index=long.index)

def _bb(close, n, k):
    m, sd = sma(close, n), close.rolling(n).std()
    return m, m - k * sd, m + k * sd

def _cci(df, n=20):
    tp = (df.high + df.low + df.close) / 3
    m = tp.rolling(n).mean()
    md = (tp - m).abs().rolling(n).mean()
    return (tp - m) / (0.015 * md.replace(0, np.nan))

def _adx_di(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    plus_dm  = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n).replace(0, np.nan)
    plus_di  = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean(), plus_di, minus_di

def _stoch(df, n=14, d=3):
    lo, hi = df.low.rolling(n).min(), df.high.rolling(n).max()
    k = 100 * (df.close - lo) / (hi - lo).replace(0, np.nan)
    return k, sma(k, d)

def _supertrend(df, n=10, mult=3.0):
    a = atr(df, n); hl2 = (df.high + df.low) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    st = pd.Series(np.nan, index=df.index); dirn = pd.Series(1, index=df.index)
    fub, flb = ub.copy(), lb.copy()
    for i in range(1, len(df)):
        fub.iloc[i] = ub.iloc[i] if (ub.iloc[i] < fub.iloc[i-1]) or (df.close.iloc[i-1] > fub.iloc[i-1]) else fub.iloc[i-1]
        flb.iloc[i] = lb.iloc[i] if (lb.iloc[i] > flb.iloc[i-1]) or (df.close.iloc[i-1] < flb.iloc[i-1]) else flb.iloc[i-1]
        if df.close.iloc[i] > fub.iloc[i-1]: dirn.iloc[i] = 1
        elif df.close.iloc[i] < flb.iloc[i-1]: dirn.iloc[i] = -1
        else: dirn.iloc[i] = dirn.iloc[i-1]
        st.iloc[i] = flb.iloc[i] if dirn.iloc[i] == 1 else fub.iloc[i]
    return st, dirn

# ---------------------------------------------------------------- 1
def binhv45_dip(df):
    """BinHV45 (freqtrade-strategies, berlinguyinca), hyperopt defaults bbdelta=7, closedelta=17,
    tail=25 on BB(40,2). Original is 1m long-only scalp; translated to 1H, long only."""
    m, lo, hi = _bb(df.close, 40, 2)
    bbdelta = (m - lo).abs(); closedelta = df.close.diff().abs(); tail = (df.close - df.low).abs()
    long = (lo.shift() > 0) & (bbdelta > df.close * 0.007) & (closedelta > df.close * 0.017) & \
           (tail < bbdelta * 0.25) & (df.close < lo.shift()) & (df.close <= df.close.shift())
    return _sig(long, pd.Series(False, index=df.index))

# ---------------------------------------------------------------- 2
def cluc_dip(df):
    """ClucMay72018 (same repo): close < EMA50 (its 'ema100' is ta.EMA timeperiod=50 on 5m),
    close < 0.985 * lower BB(20,2) of typical price, and volume NOT spiking (vol < 20x rolling-30
    mean). Original 5m long-only; translated to 1H, long only."""
    tp = (df.high + df.low + df.close) / 3
    m, lo, hi = _bb(tp, 20, 2)
    long = (df.close < ema(df.close, 50)) & (df.close < 0.985 * lo) & \
           (df.vol < df.vol.rolling(30).mean().shift() * 20)
    return _sig(long, pd.Series(False, index=df.index))

# ---------------------------------------------------------------- 3
def adx_momentum_ls(df):
    """ADXMomentum (same repo): ADX14>25, MOM14 sign, DI14>25 on the trade side. Long+short mirror."""
    adx, pdi, mdi = _adx_di(df, 14)
    mom = df.close.diff(14)
    long = (adx > 25) & (mom > 0) & (pdi > 25) & (pdi > mdi)
    short = (adx > 25) & (mom < 0) & (mdi > 25) & (mdi > pdi)
    return _sig(long, short)

# ---------------------------------------------------------------- 4
def swing_cci_dip(df):
    """SwingHighToSky (same repo), hyperopt values CCI(72)<-175 & RSI(36)<90. Effectively a deep
    CCI-dip buyer (the RSI condition is nearly always true). Mirrored for shorts."""
    cci = _cci(df, 72); r = rsi(df.close, 36)
    return _sig((cci < -175) & (r < 90), (cci > 175) & (r > 10))

# ---------------------------------------------------------------- 5
def supertrend_flip(df):
    """Supertrend (same repo) uses 3 supertrends in consensus; simplified to one ST(10,3) flip,
    long and short. Simplification noted."""
    st, dirn = _supertrend(df, 10, 3.0)
    return _sig(_cross_up(dirn, pd.Series(0, index=df.index)), _cross_dn(dirn, pd.Series(0, index=df.index)))

# ---------------------------------------------------------------- 6
def td_sequential_9(df):
    """TDSequentialStrategy (same repo): TD buy setup count > 8 (9 consecutive closes below the
    close 4 bars earlier) with the bar's low undercutting the setup range. Mirrored for shorts."""
    c = df.close
    buy = (c < c.shift(4)).astype(int)
    sell = (c > c.shift(4)).astype(int)
    # run-length count of consecutive conditions (TD setup count)
    bsetup = buy * (buy.groupby((buy != buy.shift()).cumsum()).cumcount() + 1)
    ssetup = sell * (sell.groupby((sell != sell.shift()).cumsum()).cumcount() + 1)
    exceed_low = df.low < df.low.rolling(8).min().shift()
    exceed_high = df.high > df.high.rolling(8).max().shift()
    return _sig((bsetup >= 9) & exceed_low, (ssetup >= 9) & exceed_high)

# ---------------------------------------------------------------- 7
def macd_cci_ls(df):
    """MACDStrategy_crossed (same repo): MACD(12,26) crosses its 9-signal while CCI(20)<=-50.
    Mirrored for shorts (cross down while CCI>=50)."""
    macd = ema(df.close, 12) - ema(df.close, 26); sig = ema(macd, 9)
    cci = _cci(df, 20)
    return _sig(_cross_up(macd, sig) & (cci <= -50), _cross_dn(macd, sig) & (cci >= 50))

# ---------------------------------------------------------------- 8
def strategy004_reversion(df):
    """Strategy004 (same repo): strong trend (ADX14>50 or slowADX35>26) + CCI20<-100 + stoch(14,3)
    k,d both <20 previous bar + k crosses above d + volume > 0.75x mean. Long only, as designed."""
    adx, _, _ = _adx_di(df, 14); slowadx, _, _ = _adx_di(df, 35)
    cci = _cci(df, 20); k, d = _stoch(df, 14, 3)
    volok = df.vol > 0.75 * df.vol.rolling(30).mean()
    long = ((adx > 50) | (slowadx > 26)) & (cci < -100) & (k.shift() < 20) & (d.shift() < 20) & \
           (k.shift() < d.shift()) & (k > d) & volok
    return _sig(long, pd.Series(False, index=df.index))

# ---------------------------------------------------------------- 9
def hl_regime_turtle(df):
    """Derived from Hyperliquid leaderboard winners (see README): the profitable accounts are
    patient position traders, in the direction of the slow regime, with wide risk and long holds.
    Expressed as: 30-day regime filter (720-bar ROC sign) + Donchian(55) breakout entry, both sides."""
    roc = df.close.pct_change(720)
    hi, lo = df.high.rolling(55).max().shift(), df.low.rolling(55).min().shift()
    return _sig((roc > 0) & (df.close > hi), (roc < 0) & (df.close < lo))

# ---------------------------------------------------------------- 10
def five_criteria_score(df):
    """The user's five criteria as a scored rule set (their spec, my translation):
    C1 trend+structure agree: 4H trend = EMA20>EMA50 on resampled 4H bars; structure = 20-bar
       breakout OR retest-and-hold of the 1H EMA20, in trend direction.
    C2 volume confirms: breakout-bar volume > 1.5x rolling-50 mean.
    C3 positioning not against (proxy, no funding data in harness): RSI14 < 75 for longs / > 25
       for shorts.
    C4 stop is logical: recent 10-bar swing low (longs) sits within 2.5 ATR of entry, so the
       harness's 1.5 ATR stop is near structure.
    C5 costs small vs target: round-trip cost 0.26% <= 10% of the 3-ATR target distance.
    Enter when score >= 4 of 5, direction from C1."""
    d4 = df.resample("4h", on="ts").agg({"open":"first","high":"max","low":"min","close":"last","vol":"sum"}).dropna()
    t4 = (ema(d4.close, 20) > ema(d4.close, 50)).reindex(df.ts, method="ffill")
    t4.index = df.index; up4 = t4.fillna(False).astype(bool); dn4 = ~up4
    e20 = ema(df.close, 20); a = atr(df, 14); ap = a / df.close
    breakout_up = df.close > df.high.rolling(20).max().shift()
    breakout_dn = df.close < df.low.rolling(20).min().shift()
    retest_up = (df.low <= e20) & (df.close > e20)
    retest_dn = (df.high >= e20) & (df.close < e20)
    r = rsi(df.close, 14)
    c1u = up4 & (breakout_up | retest_up); c1d = dn4 & (breakout_dn | retest_dn)
    c2 = df.vol > 1.5 * df.vol.rolling(50).mean()
    c4u = (df.close - df.low.rolling(10).min()) <= 2.5 * a
    c4d = (df.high.rolling(10).max() - df.close) <= 2.5 * a
    c5 = 0.0026 <= 0.10 * 3 * ap
    score_u = c1u.astype(int) + c2.astype(int) + (r < 75).astype(int) + c4u.astype(int) + c5.astype(int)
    score_d = c1d.astype(int) + c2.astype(int) + (r > 25).astype(int) + c4d.astype(int) + c5.astype(int)
    return _sig(c1u & (score_u >= 4), c1d & (score_d >= 4))

STRATEGIES = {f.__name__: f for f in [binhv45_dip, cluc_dip, adx_momentum_ls, swing_cci_dip,
    supertrend_flip, td_sequential_9, macd_cci_ls, strategy004_reversion, hl_regime_turtle,
    five_criteria_score]}
