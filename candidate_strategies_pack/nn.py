"""Small numpy MLP (2 hidden layers, Adam, L2, early stopping). Predicts P(trade wins) from market context at signal time.
Role: meta-filter and ranker. It never creates trades, it only scores strategy signals."""
import numpy as np, pandas as pd
from indicators import ema, sma, rsi, atr

def features(df):
    c = df.close; f = pd.DataFrame(index=df.index)
    for k in (1, 3, 6, 12, 24, 72): f[f"r{k}"] = c.pct_change(k)
    f["atr_pct"] = atr(df) / c; f["atr_ratio"] = f.atr_pct / f.atr_pct.rolling(100).mean()
    f["rsi14"] = rsi(c) / 100; m, sd = sma(c, 20), c.rolling(20).std(); f["bb_pos"] = (c - m) / (2 * sd)
    f["d_e50"] = c / ema(c, 50) - 1; f["d_e200"] = c / ema(c, 200) - 1
    f["vol_z"] = (df.vol - df.vol.rolling(50).mean()) / df.vol.rolling(50).std()
    h = df.ts.dt.hour; f["hs"] = np.sin(2 * np.pi * h / 24); f["hc"] = np.cos(2 * np.pi * h / 24)
    return f.replace([np.inf, -np.inf], np.nan)

class MLP:
    def __init__(self, n_in, hid=(32, 16), lr=2e-3, l2=1e-3, seed=0):
        r = np.random.default_rng(seed); s = [n_in, *hid, 1]
        self.W = [r.normal(0, np.sqrt(2 / s[i]), (s[i], s[i+1])) for i in range(len(s)-1)]; self.b = [np.zeros(s[i+1]) for i in range(len(s)-1)]
        self.lr, self.l2 = lr, l2; self.mu = self.sd = None
    def _fwd(self, X):
        a = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a[-1] @ W + b; a.append(np.maximum(z, 0) if i < len(self.W)-1 else 1 / (1 + np.exp(-np.clip(z, -30, 30))))
        return a
    def predict(self, X): return self._fwd((X - self.mu) / self.sd)[-1].ravel()
    def fit(self, X, y, Xv=None, yv=None, epochs=300, bs=64):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; Xn = (X - self.mu) / self.sd
        m = [np.zeros_like(p) for p in self.W + self.b]; v = [np.zeros_like(p) for p in self.W + self.b]; t = 0
        best, best_p, bad = 9e9, None, 0; r = np.random.default_rng(1)
        for ep in range(epochs):
            idx = r.permutation(len(Xn))
            for s in range(0, len(idx), bs):
                j = idx[s:s+bs]; a = self._fwd(Xn[j]); d = (a[-1] - y[j].reshape(-1, 1)) / len(j); gW, gb = [], []
                for k in range(len(self.W)-1, -1, -1):
                    gW.insert(0, a[k].T @ d + self.l2 * self.W[k]); gb.insert(0, d.sum(0))
                    if k: d = (d @ self.W[k].T) * (a[k] > 0)
                t += 1
                for q, (p, g) in enumerate(zip(self.W + self.b, gW + gb)):
                    m[q] = .9 * m[q] + .1 * g; v[q] = .999 * v[q] + .001 * g * g
                    p -= self.lr * (m[q] / (1 - .9**t)) / (np.sqrt(v[q] / (1 - .999**t)) + 1e-8)
            if Xv is not None:
                p = np.clip(self.predict(Xv), 1e-6, 1-1e-6); loss = -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))
                if loss < best - 1e-4: best, bad, best_p = loss, 0, ([w.copy() for w in self.W], [b.copy() for b in self.b])
                else:
                    bad += 1
                    if bad >= 15: break
        if best_p: self.W, self.b = best_p
        return self

def build_dataset(trades, feats, strategy_names):
    X = feats.loc[trades.signal_idx].values; oh = np.stack([(trades.strategy == s).values for s in strategy_names], 1).astype(float)
    X = np.hstack([X, oh, trades.side.values.reshape(-1, 1)]); return X
