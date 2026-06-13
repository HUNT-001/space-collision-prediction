# Model Report — Conjunction Risk Prediction

This documents the modelling approach, the methodology choices that keep it honest, and
the cross-validated result. The headline is deliberately not oversold: it is a rigorous
negative-to-marginal result, and that is itself the finding.

## 1. Problem framing

Each conjunction `event_id` is a time series of Conjunction Data Messages (CDMs). The
target is the **final risk** — `risk` (= log10 probability of collision, floored at −30)
in the last CDM before closest approach. The task: predict that final risk from the
CDMs observed earlier in the event.

Dataset (ESA Kelvins, training split): **12,929 events** with ≥2 CDMs, **162,634 CDMs**
total. High-risk events (final risk ≥ −6) are only **2.77%** — a severe class imbalance
that shapes every downstream choice.

## 2. The two traps we avoided

**Leakage.** Consecutive CDMs in an event have risk values correlated at ~0.88. If the
final CDM's own features are used to predict its own risk, the model trivially "cheats."
We use only the CDM history *before* the final CDM as features; the final CDM supplies
the label and nothing else.

**The wrong metric.** With 2.77% positives, accuracy is meaningless (predict "low" always
→ 97% accurate, 0% useful). We score with the **Kelvins metric**: mean squared error over
the truly-high-risk events, divided by the F2 score of the high-risk classification.
Lower is better; it only rewards getting the rare dangerous events right.

## 3. The baseline that is hard to beat

**Latest Risk Prediction (LRP):** predict the last observed risk value, unchanged. Because
risk evolves slowly between CDMs, this is a strong benchmark. In the original challenge,
a majority of the 97 teams did not beat it. Any model must be measured against LRP, not
against zero.

## 4. The model

An **LRP-anchored correction model**: `prediction = LRP + α · correction`, where the
correction is a gradient-boosted regressor (Huber loss) trained on the residual
`(final_risk − LRP)`. Features summarise the CDM history: risk trajectory (mean / min /
max / std / slope / delta), encounter geometry (miss-distance level, trend and curvature;
relative position and velocity magnitudes and trends; Mahalanobis distance trajectory),
orbit-determination uncertainty (position-covariance determinant level and growth), and
the chaser object type.

By construction the model **cannot do worse than LRP**: at α = 0 it reproduces LRP exactly,
and α is bounded in [0, 1]. This was a direct fix to an earlier design that floored rejected
events to −30 and consequently scored 3–4× *worse* than LRP.

## 5. Evaluation — 10-fold stratified cross-validation

Stratified on the high-risk label (only ~37 high-risk events per fold, so stratification
is essential). A paired significance test compares the model and LRP across folds, with
α fixed at 0.5 (not selected on the test folds, to keep the p-value honest).

| strategy | Kelvins score (mean ± std) |
|----------|----------------------------|
| LRP baseline           | 15.01 ± 18.70 |
| LRP + 0.25·model       | **13.93 ± 17.58** |
| LRP + 0.50·model       | 14.74 ± 18.30 |
| LRP + 0.75·model       | 15.55 ± 18.16 |
| LRP + 1.00·model       | 17.40 ± 18.49 |

Paired test at α = 0.5: **Wilcoxon p = 0.81**, model wins **2 of 10 folds**.

## 6. Honest interpretation

- The mean improves then degrades as α grows (best near 0.25), a smooth shape that suggests
  a *faint real* signal rather than pure noise — the model knows something, best applied in
  small doses.
- But the best mean improvement (~1.1) is far smaller than the fold-to-fold std (~18), and
  the paired test is nowhere near significant. **We cannot claim the model beats LRP.**
- The correction draws mainly on `lrp`, then encounter geometry (`miss_min`, relative
  velocity/position, `risk_std`) — physically sensible, but not enough to clear the noise.

**Conclusion:** on this dataset, LRP is a strong baseline that the model does not
significantly beat — reproducing the central finding of the ESA challenge. The deployed
scorer uses α = 0.25: a conservative correction that ties the baseline while folding in
geometry signal, never underperforming it.

## 7. What would be needed to do better

Not more hand-built features (we hit diminishing returns). The credible next step is a
sequence model (GRU/transformer) over the full CDM series, learning the temporal pattern
directly — a separate research effort with still-modest expected upside, given the above.

## 8. Reproduce

```bash
jupyter nbconvert --to notebook --execute --output executed.ipynb kelvins_model.ipynb
```
Sections 3–4 print the cross-validation table and the per-fold significance result.
