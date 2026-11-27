"""Usage:
  python run.py backtest   # fetch OKX data, simulate 10 strategies, train NN walk-forward, print gate report
  python run.py forward    # one forward-paper step: new signals on the latest closed bar -> data/forward_trades.csv
  python run.py report     # gate report incl. forward-paper days
Schedule `forward` hourly (cron: 2 * * * *). Paper only: nothing here can place orders."""
import sys, os, json, numpy as np, pandas as pd
import config as C, data
from candidates import STRATEGIES
from engine import simulate, stats
from nn import MLP, features, build_dataset
D = os.path.join(os.path.dirname(__file__), "data"); os.makedirs(D, exist_ok=True)
NAMES = list(STRATEGIES)

def all_trades(frames):
    out = []
    for sym, df in frames.items():
        for name, fn in STRATEGIES.items():
            t = simulate(df, fn(df), sym, name)
            if len(t): out.append(t)
    return pd.concat(out, ignore_index=True)

def train_nn(frames, trades, cut_train, cut_val):
    feats = {s: features(df) for s, df in frames.items()}
    parts = []
    for s in frames:
        t = trades[trades.symbol == s]; X = build_dataset(t, feats[s], NAMES); parts.append(pd.DataFrame(X, index=t.index))
    X = pd.concat(parts).loc[trades.index].values; ok = ~np.isnan(X).any(1); y = (trades.R > 0).values.astype(float)
    tr = ok & (trades.entry_ts < cut_train).values; va = ok & (trades.entry_ts >= cut_train).values & (trades.entry_ts < cut_val).values
    nets = [MLP(X.shape[1], seed=s).fit(X[tr], y[tr], X[va], y[va]) for s in range(3)]   # small ensemble
    p = np.mean([n.predict(np.nan_to_num(X)) for n in nets], 0); p[~ok] = 0
    return p, tr, va, ok

def gate(tr_df, p_oos, thr, forward_days, fwd_R=None):
    G = C.GATE; rep = {}
    for s in NAMES:
        t = tr_df[tr_df.strategy == s]; pr = p_oos.loc[t.index]; sel = t[pr >= thr]
        raw, flt = stats(t.R), stats(sel.R)
        pos_syms = int(sum(sel[sel.symbol == y].R.mean() > 0 for y in sel.symbol.unique())) if len(sel) else 0
        chk = {"trades": flt["n"] >= G["min_trades_oos"], "expectancy": flt["expectancy"] >= G["min_expectancy_R"],
               "profit_factor": flt["pf"] >= G["min_profit_factor"], "drawdown": flt["max_dd"] <= G["max_drawdown_R"],
               "ci_low": flt["ci_low"] > G["min_ci_low_R"], "symbols": pos_syms >= G["min_symbols_positive"],
               "nn_helps": (flt["expectancy"] >= raw["expectancy"]) or not G["nn_must_help"],
               "forward_days": forward_days >= G["min_forward_days"]}
        rep[s] = dict(raw=raw, nn=flt, checks=chk, eligible=all(chk.values()))
    return rep

def print_report(rep):
    print(f"{'strategy':20s} {'raw n':>6s} {'rawE':>6s} | {'nn n':>5s} {'E(R)':>6s} {'win%':>5s} {'PF':>5s} {'DD':>5s} {'CIlo':>6s} | failing checks")
    for s, r in sorted(rep.items(), key=lambda kv: -kv[1]["nn"]["expectancy"]):
        f = r["nn"]; fail = [k for k, v in r["checks"].items() if not v]
        print(f"{s:20s} {r['raw']['n']:6d} {r['raw']['expectancy']:6.2f} | {f['n']:5d} {f['expectancy']:6.2f} {100*f['win_rate']:5.0f} {f['pf']:5.2f} {f['max_dd']:5.1f} {f['ci_low']:6.2f} | {'ELIGIBLE (needs user approval)' if r['eligible'] else ', '.join(fail)}")

def backtest():
    frames = {s: data.load(s, C.BAR, C.BARS_HISTORY) for s in C.SYMBOLS}
    trades = all_trades(frames); t0, t1 = trades.entry_ts.min(), trades.entry_ts.max()
    cut_train = t0 + (t1 - t0) * 0.55; cut_val = t0 + (t1 - t0) * 0.70       # train 55% / validate 15% / test 30%
    p, tr, va, ok = train_nn(frames, trades, cut_train, cut_val)
    oos = trades[(trades.entry_ts >= cut_val) & ok]; p_oos = pd.Series(p, index=trades.index).loc[oos.index]
    fd = forward_days()
    rep = gate(oos, p_oos, C.GATE["nn_threshold"], fd)
    print(f"Data {str(t0)[:10]} to {str(t1)[:10]} | trades {len(trades)} | test window starts {str(cut_val)[:10]} | forward paper days {fd:.1f}")
    print(f"Costs: fee {C.FEE_RATE*100:.2f}%/side + slippage {C.SLIPPAGE*100:.3f}%/side | risk ${C.RISK_USD}/trade")
    print_report(rep); json.dump(rep, open(os.path.join(D, "gate_report_v2.json"), "w"), indent=1, default=float)
    trades.to_csv(os.path.join(D, "backtest_trades_v2.csv"), index=False)

def forward_days():
    p = os.path.join(D, "forward_trades.csv")
    if not os.path.exists(p): return 0.0
    f = pd.read_csv(p, parse_dates=["entry_ts"]); return (f.entry_ts.max() - f.entry_ts.min()).total_seconds() / 86400 if len(f) else 0.0

def forward():
    """Score the newest closed bar's signals with the NN trained on history; log them as open paper trades; settle old ones."""
    frames = {s: data.load(s, C.BAR, C.BARS_HISTORY) for s in C.SYMBOLS}
    trades = all_trades(frames); t0, t1 = trades.entry_ts.min(), trades.entry_ts.max()
    cut_train = t0 + (t1 - t0) * 0.55; cut_val = t0 + (t1 - t0) * 0.70
    p, *_ = train_nn(frames, trades, cut_train, cut_val)
    fp = os.path.join(D, "forward_trades.csv"); seen = set()
    old = pd.read_csv(fp) if os.path.exists(fp) else pd.DataFrame()
    if len(old): seen = set(zip(old.symbol, old.strategy, old.entry_ts.astype(str)))
    start = pd.Timestamp.utcnow().floor("h") - pd.Timedelta(hours=1) if not len(old) else None
    new = trades[(trades.entry_ts >= (start.to_datetime64().astype("datetime64[ns]") if start is not None else trades.entry_ts.min()))].copy()
    if not len(old): new = new[new.entry_ts >= np.datetime64(pd.Timestamp.utcnow().tz_localize(None).floor("h") - pd.Timedelta(hours=0))] if False else new
    new["nn_p"] = pd.Series(p, index=trades.index).loc[new.index]
    new["entry_ts"] = new.entry_ts.astype(str)
    new = new[[ (r.symbol, r.strategy, r.entry_ts) not in seen for r in new.itertuples()]]
    if not len(old):  # first run: forward clock starts now, ignore history
        new = new.iloc[0:0]; new.to_csv(fp, index=False); print("forward log initialised; clock starts now"); return
    pd.concat([old, new]).to_csv(fp, index=False); print(f"logged {len(new)} new paper trades")

if __name__ == "__main__":
    {"backtest": backtest, "forward": forward, "report": backtest}[sys.argv[1] if len(sys.argv) > 1 else "backtest"]()
