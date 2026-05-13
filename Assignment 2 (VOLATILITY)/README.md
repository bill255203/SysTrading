### 1. Concurrent relationship between normalized volatility and normalized returns (zvol20 vs zret20)

After sorting the normalized volatility measure (zvol20) from lowest to highest and dividing the data into five approximately equal-sized quintiles, we compute the average normalized volatility and the average normalized return within each quintile.

The results indicate a clear negative contemporaneous relationship between market volatility and returns. As volatility increases across quintiles, the average normalized return (zret20) declines. The overall correlation between zvol20 and zret20 is approximately −0.24, suggesting that periods of elevated volatility tend to coincide with negative market returns.

This relationship is primarily descriptive rather than predictive. High volatility reflects heightened market stress, uncertainty, and risk aversion that typically occur during market downturns. Therefore, volatility does not cause negative returns, but instead captures the market’s current risk environment in which negative returns are more likely to occur.

### 2. Lead–lag relationship between normalized volatility and future normalized returns (zvol20 vs zfret20)

Using the same volatility quintiles, we examine the relationship between current normalized volatility (zvol20) and future normalized returns (zfret20). For each quintile, we compute the average zvol20 and the average zfret20 and plot these averages to assess any lead–lag relationship.

The results show only a weak positive relationship between volatility and future returns, with an overall correlation of approximately +0.08. While the lowest volatility quintiles are followed by slightly negative average future returns, the highest volatility quintile exhibits a small positive average future return.

This pattern is consistent with a mild mean-reversion effect, where extreme volatility episodes may be followed by partial recoveries as risk premiums increase and selling pressure subsides. However, the relationship is economically weak and highly noisy, indicating that volatility alone has limited predictive power for future market returns and is insufficient as a standalone trading signal.

### Interpretation and broader implications

Taken together, these results highlight the distinction between descriptive and predictive relationships in financial markets. Volatility is strongly related to contemporaneous market conditions and serves as an effective measure of current market stress, but it provides limited information about future returns.

Although high volatility periods are followed by slightly higher average future returns, the magnitude of this effect is small and unstable. As a result, volatility by itself does not translate into economically meaningful or robust trading strategies. These findings illustrate why many strong contemporaneous patterns observed in financial data fail to produce reliable forecasting or trading performance once risk, noise, and drawdowns are taken into account.

### Part B. Potential trading strategy (Extra Credit)

The weak positive relationship between normalized volatility and future returns suggests a simple long-only strategy that goes long the market during periods of extreme volatility. Specifically, one could take a long position when zvol20 falls into the highest volatility quintile and remain in cash otherwise.

To evaluate this idea, the strategy can be tested using a lagged signal to avoid look-ahead bias, where today’s volatility signal determines tomorrow’s position. The backtest is conducted only on days with complete data, after removing observations required for the calculation of rolling volatility, normalization, and future returns.

The resulting strategy exhibits a low information ratio and substantially underperforms a buy-and-hold benchmark in terms of risk-adjusted returns, despite achieving a smaller maximum drawdown. This indicates that while high volatility regimes may offer some downside protection, volatility alone does not provide a sufficiently strong or reliable signal to support a standalone trading strategy.
