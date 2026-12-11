[TL-RESULTS-P1-TEST] (TradeLens results, test 2025)
Split: test (out-of-sample)
Period: 2025-01-01 to 2025-12-31
Costs: 12 bps per side
Baseline: buy-and-hold and random timing (same trades and exposure)
Hours: 8760

BTCUSDT
Params (selected on val): n_fast=24,n_slow=96
Cumulative return: -24.2 %
Sharpe: -0.76
Max drawdown: 30.7 %
Trades: 66
Exposure: 51.2 %
Buy-and-hold: cumulative return -6.4 %, Sharpe 0.07
Random timing Sharpe percentile: 32.10
Event study (24 h): mean gross forward log return -0.0 % (n = 63)
Cost sensitivity (selected params): 0 bps: Sharpe -0.24, cumulative return -11.3 %; 5 bps: Sharpe -0.46, cumulative return -16.9 %; 10 bps: Sharpe -0.67, cumulative return -22.2 %; 12 bps: Sharpe -0.76, cumulative return -24.2 %; 20 bps: Sharpe -1.10, cumulative return -31.8 %

ETHUSDT
Params (selected on val): n_fast=24,n_slow=168
Cumulative return: -24.1 %
Sharpe: -0.38
Max drawdown: 51.4 %
Trades: 45
Exposure: 48.2 %
Buy-and-hold: cumulative return -11.1 %, Sharpe 0.20
Random timing Sharpe percentile: 34.40
Event study (24 h): mean gross forward log return 0.3 % (n = 42)
Cost sensitivity (selected params): 0 bps: Sharpe -0.15, cumulative return -15.5 %; 5 bps: Sharpe -0.24, cumulative return -19.2 %; 10 bps: Sharpe -0.34, cumulative return -22.7 %; 12 bps: Sharpe -0.38, cumulative return -24.1 %; 20 bps: Sharpe -0.54, cumulative return -29.3 %

Full parameter grid (12 bps per side):
BTCUSDT n_fast=12,n_slow=48: cumulative return -41.7 %, Sharpe -1.65, max drawdown 47.2 %
BTCUSDT n_fast=24,n_slow=96: cumulative return -24.2 %, Sharpe -0.76, max drawdown 30.7 %
BTCUSDT n_fast=24,n_slow=168: cumulative return -32.8 %, Sharpe -1.19, max drawdown 40.2 %
BTCUSDT n_fast=48,n_slow=336: cumulative return -14.0 %, Sharpe -0.42, max drawdown 24.2 %
ETHUSDT n_fast=12,n_slow=48: cumulative return -23.0 %, Sharpe -0.31, max drawdown 52.5 %
ETHUSDT n_fast=24,n_slow=96: cumulative return -16.7 %, Sharpe -0.16, max drawdown 57.2 %
ETHUSDT n_fast=24,n_slow=168: cumulative return -24.1 %, Sharpe -0.38, max drawdown 51.4 %
ETHUSDT n_fast=48,n_slow=336: cumulative return -29.0 %, Sharpe -0.56, max drawdown 45.4 %

Descriptive results for this period after costs; past behaviour does not indicate future results.
