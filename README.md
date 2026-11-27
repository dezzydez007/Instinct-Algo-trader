# Crypto strategy research: current findings

This repository contains paper-only, historical research code and simulated results. It contains no exchange credentials or live-order execution. Nothing here is investment advice or a claim of future profitability.

## Current conclusion

The strategy candidates tested so far have not passed the promotion gate. The extended out-of-sample evaluation of the ten newly researched candidates was negative net of modeled costs for every candidate. A short-window result for the five-criteria score was slightly positive, but it did not hold up on the longer evaluation. The BTC/ETH neural-network tests in `nn_btc_eth/` also show negative net returns under the tested turnover and cost assumptions. There is no validated alpha net of costs in these results.

These are not guarantees that no strategy can ever work. The tests have limitations, including finite samples and regime dependence; the candidate pack notes translation limits and survivorship bias. No candidate is being described as a proven or live-trading strategy.

## Directories

- `papertrader/`: baseline paper-trading harness and promotion gate.
- `nn_btc_eth/`: walk-forward neural-network tests, controls, logs, and result tables.
- `candidate_strategies_pack/`: ten translated strategy candidates, methodology notes, and simulated trades.

See each directory's README for its contents and assumptions.
