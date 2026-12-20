---
name: backtest-skeptic
description: Assess whether a financial signal could survive as a trading strategy. Use for trading or profitability analysis; ordinary V0 forecasting evaluation does not require this workflow.
---

# Backtest Skeptic

Stress-test whether a predictive signal could survive as a trading strategy. Apply when trading is in scope; V0 forecasting success does not require profitability.

## Rules

- Do not equate forecast accuracy with tradable alpha.
- Use realistic entry/exit timestamps and executable prices.
- Include transaction costs, spread, slippage, liquidity, and shorting constraints where relevant.
- Compare raw returns with market/sector-adjusted returns.
- Check sensitivity to thresholds, holding periods, universe, and single-name outliers.
- Measure turnover, drawdown, exposure concentration, and number of independent trades.
- Separate long and short results.
- Test performance by year and market regime.
- Flag multiple-testing and strategy-selection bias.
- Keep the final test set untouched until all choices are fixed.

## Output

Conclude whether results are:

- statistically predictive
- economically meaningful
- plausibly tradable
- robust
or likely backtest artifacts.
