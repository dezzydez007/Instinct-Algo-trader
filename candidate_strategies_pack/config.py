SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT"]
BAR = "1H"
BARS_HISTORY = 6000          # ~250 days of 1H candles per symbol
RISK_USD = 5.0               # fixed risk per trade (1R)
FEE_RATE = 0.001             # OKX regular taker, per side (conservative)
SLIPPAGE = 0.0003            # per side, fraction of price
ATR_N = 14
STOP_ATR = 1.5               # stop distance = 1.5 ATR
TARGET_R = 2.0               # take profit at 2R
MAX_HOLD = 48                # bars, then exit at close

# Promotion gate. ALL must pass. Passing makes a strategy ELIGIBLE only.
# Going live always needs the user's explicit approval. This code has no order placement.
GATE = dict(
    min_trades_oos=60,           # out-of-sample trades after NN filter
    min_forward_days=14,         # live-forward paper days (not backtest)
    min_expectancy_R=0.15,       # net of fees and slippage
    min_profit_factor=1.3,
    max_drawdown_R=10.0,
    min_ci_low_R=0.0,            # bootstrap 5th percentile of mean R must be > this
    min_symbols_positive=2,      # profitable on at least 2 symbols
    nn_must_help=True,           # NN-filtered expectancy >= unfiltered OOS expectancy
    nn_threshold=0.5,            # take a signal only if NN P(win) >= this
)
