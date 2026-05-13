# Empirical Results and Core Questions

This section directly addresses the questions posed in the assignment using the provided daily return data for A1, A2, and A3.

---

## 1) Pairwise Correlations

The pairwise correlations among the three series are reported below:

- Corr(A1, A2) = 0.026
- Corr(A1, A3) = −0.005
- Corr(A2, A3) = −0.032

All correlations are close to zero, indicating that the series are largely uncorrelated at the daily frequency. In particular, A3 shows virtually no contemporaneous linear relationship with either A1 or A2. This suggests that any potential predictability of A3, if present, must arise from conditional or lagged relationships rather than simple same-day correlation.

---

## 2) Which Series Has the “Best” Performance?

When evaluating standalone performance, A2 and A3 both achieve moderate positive returns with similar Sharpe ratios (≈ 0.51). However, A2 exhibits a slightly higher CAGR (9.21% vs. 7.71%) and higher cumulative return (101.28% vs. 80.31%).

A1, by contrast, performs extremely poorly. Despite a high annualized return figure driven by volatility, it suffers from extreme risk: annualized volatility exceeds 138%, and the maximum drawdown is nearly −100%. This renders A1 unattractive from a risk-adjusted perspective.

**Conclusion:**  
Based on a combination of CAGR, Sharpe ratio, and drawdown, **A2 can be considered the best-performing individual series**, as it offers the most balanced trade-off between return and risk.

---

## 3) Performance of an Equal-Weighted Combination

An equal-weighted portfolio (1/3 each in A1, A2, and A3) achieves:

- Cumulative return: 197.27%
- CAGR: 14.71%
- Sharpe ratio: 0.53
- Maximum drawdown: −56.22%

While the equal-weighted portfolio improves cumulative performance relative to any single series, it inherits substantial volatility from A1, leading to a large drawdown. The improvement in Sharpe ratio relative to the individual assets is modest.

---

## 4) Worst Drawdown of the Equal-Weighted Portfolio

The worst drawdown of the equal-weighted portfolio is **−56.22%**.  
This large drawdown highlights the importance of risk control when combining assets with very different volatility profiles.

---

## 5) Performance of an Inverse-Volatility Weighted Combination

Using inverse-volatility weights based on a 20-day trailing window (shifted by one day to avoid look-ahead bias), the portfolio achieves:

- Cumulative return: 121.60%
- CAGR: 10.54%
- Sharpe ratio: 0.75
- Maximum drawdown: −32.00%

Compared to the equal-weighted portfolio, the inverse-volatility strategy substantially reduces both volatility and drawdown while achieving a higher Sharpe ratio. This indicates a materially superior risk-adjusted performance.

---

## 6) Worst Drawdown of the Inverse-Volatility Portfolio

The worst drawdown of the inverse-volatility portfolio is **−32.00%**, significantly smaller than that of the equal-weighted portfolio. This demonstrates the effectiveness of volatility-based weighting as a risk management tool.

---

## 7) Predictability of A3 Using A1 and A2

To assess whether A3 can be predicted from A1 and A2, a lag-1 OLS regression is estimated using prior-day A1 and A2 as predictors (formula omitted for readability).

The estimated coefficients are:

- β₀ = −0.000012
- β₁ (A1) = −0.001019
- β₂ (A2) = 0.344223

The out-of-sample R² is 0.069, indicating that the regression explains only a small fraction of A3’s return variance. Nevertheless, a simple trading strategy that goes long or short A3 based on the **sign of the predicted return** delivers strong economic performance:

- Cumulative return: 261.06%
- CAGR: 71.47%
- Sharpe ratio: 3.50
- Maximum drawdown: −18.70%

This result shows that, despite low explanatory power in a statistical sense, lagged information from A1 and A2—particularly A2—contains useful **directional information** for predicting A3. The finding highlights the distinction between variance explanation (R²) and economically meaningful predictability.

### Empirical Setup and Strategy Development

#### 0) Data Characteristics and Baseline Facts

This study uses daily return data from three time series (A1, A2, and A3).  
Examining the standalone performance of each series reveals substantial heterogeneity in risk characteristics. In particular, A1 exhibits extremely high volatility and an almost complete drawdown (close to −100%), indicating severe tail risk. In contrast, A2 and A3 display more moderate volatility and drawdowns.

At the portfolio level, an equal-weighted combination improves cumulative returns but still suffers from elevated volatility and large drawdowns. A 20-day inverse-volatility weighted portfolio, however, substantially reduces volatility and drawdown while achieving a higher Sharpe ratio (0.75 versus 0.53). These initial observations suggest that **risk control plays a central role in this dataset**.

---

#### 1) Predictability Baseline

To test whether A3 is predictable from other series, a baseline model is constructed using lagged A1 and A2 (lag = 1) in an OLS regression framework. Trading positions are determined by the sign of the predicted return.

The resulting out-of-sample R² is approximately 0.069, indicating that the model explains only a small fraction of return variance. Nevertheless, the corresponding directional trading strategy achieves a high risk-adjusted performance (Sharpe ≈ 3.50), suggesting the presence of **conditional directional predictability**, despite low explanatory power in a traditional regression sense.

This result highlights that low R² does not preclude economically meaningful trading signals when the objective is directional forecasting rather than variance explanation.

---

#### 2) Ablation Analysis: A1-only vs. A2-only

To identify the source of predictability, an ablation analysis is conducted. Separate models using only lagged A1 or lagged A2 are estimated and evaluated.

The A2-only strategy performs nearly as well as the A1+A2 baseline (Sharpe ≈ 3.28 vs. 3.50), while the A1-only strategy performs significantly worse (Sharpe ≈ 0.38). This finding is consistent with the regression coefficients: the estimated coefficient on A1 is close to zero, whereas the coefficient on A2 is economically meaningful and positive.

These results indicate that **predictive information for A3 is primarily driven by lagged A2**, and that A1 contributes little marginal signal.

---

#### Strategy Design: From Prediction to Realistic Portfolio Implementation

Having established both the existence and the source of predictability, the focus shifts from signal discovery to realistic strategy implementation. Rather than increasing model complexity, the strategy is progressively refined through three layers—Ridge regression (A), thresholding (B), and volatility targeting (C)—to better approximate real-world portfolio construction.

##### A) Ridge Regression — Model Stabilization

Ridge regression is introduced not to enhance predictive power, but to stabilize coefficient estimates and reduce sensitivity to noise. By penalizing large coefficients, ridge regression mitigates overfitting and parameter instability, which is particularly beneficial in weak-signal environments such as the A1-only specification. In A2-dominated settings, the improvement is smaller but still contributes to more stable out-of-sample behavior.

##### B) Thresholding — Trading Decision Filtering

Thresholding is applied at the trading decision level to avoid entering positions when predicted signals are weak. Instead of forcing a long or short position every day, the strategy remains inactive when conviction falls below a predefined level. This approach reflects realistic trading behavior and consistently improves Sharpe ratios while reducing drawdowns across multiple model specifications.

##### C) Volatility Targeting — Position Sizing and Risk Control

Finally, volatility targeting dynamically adjusts position sizes to maintain a stable risk profile. This step does not alter the direction of the signal but scales exposure based on recent volatility, closely mirroring real-world asset management practices. While volatility targeting may imply leverage during low-volatility periods, leverage is explicitly capped in this study. As a result, performance improvements primarily stem from risk normalization rather than excessive leverage.

Together, A → B → C represent a progression from statistical prediction toward **practical portfolio implementation**.

---

#### Failed Variants and What They Reveal

Two commonly used variants perform poorly in this dataset and provide useful contrast.  
First, strategies based on the 20-day z-score of A2 yield consistently negative performance, suggesting that deviations from A2’s recent mean do not translate into predictive information for A3.  
Second, rolling 252-day regressions suffer from severe coefficient instability, amplifying noise and leading to large drawdowns.

These failures reinforce the central finding: effective signals in this dataset arise from **lagged directional information in A2**, rather than level deviations or highly dynamic model re-estimation.

---

## Generated Figures (from `python3 risk_assignment.py`)
- `equity_series.png`: log equity curves of the raw series A1, A2, A3.
- `equity_portfolios_strategy.png`: equity curves for EqualWeight and InvVol20d portfolios.
- `drawdown_equalweight.png` / `drawdown_invvol20.png`: drawdowns for the two portfolios.
- `drawdown_baseline_sign.png`: drawdown of the baseline OLS sign strategy.
- `equity_strategy_evolution.png`: main strategy lineup — A (ridge), B (thresholded OLS), C (vol-scaled OLS), C+ (tanh-scaled ridge), plus Baseline_sign for reference.

# Conclusion and Limitations

## Conclusion

This study demonstrates that A3 exhibits conditional predictability primarily driven by lagged A2, while A1 provides little marginal information. Importantly, improvements in strategy performance are not achieved through increasingly complex predictive models, but through execution-oriented refinements. Model stabilization, signal filtering, and volatility-based position sizing significantly enhance risk-adjusted performance, with volatility targeting delivering the largest gains.

## Limitations

Several limitations remain. Transaction costs and market impact are ignored and could materially affect real-world performance. Parameter choices, including lag length and thresholds, are fixed rather than optimized. Finally, the analysis is confined to three time series, limiting generalizability to other assets or market regimes.

---

# What We Learned

- Low contemporaneous correlation does not rule out conditional predictability
- Predictive information for A3 is primarily driven by lagged A2
- Ablation analysis is essential for identifying true signal sources
- Ridge regression improves stability rather than predictive strength
- Thresholding reduces noise by avoiding low-conviction trades
- Volatility targeting is the dominant driver of risk-adjusted performance
- Realistic strategy performance depends more on risk and position management than model complexity
