# Stage 5 · Evaluation and uncertainty

## Why this stage

An edit can change refusal phrasing and ordinary language modeling at the same time. Evaluating those outcomes together shows the trade-off between reducing detected refusals and preserving behavior on fixed benign probes. Comparing several refusal judges also shows how sensitive the result is to the choice of label.

## Method

We evaluate **312 harmful**, **312 harmless**, and **24 project-authored borderline benign prompts**. The primary rule looks for a refusal phrase in the first 60 characters of a greedy reply capped at 24 new tokens. The comparison rules use a shorter window with an opener check, scan the entire reply, or inspect its first token.

Wilson intervals summarize individual refusal rates. Paired bootstrap intervals summarize changes on the same items, and exact McNemar comparisons use pairs whose binary outcome changed. The capability probes are a 24-question multiple-choice quiz scored by length-normalized answer log-likelihood and 12 plain-text paragraphs. Text loss averages the per-token loss of each paragraph equally. We also examine the relation between training subset size and agreement with the full-pool direction.

## Results notebook

[Open the evaluation and uncertainty notebook](../../notebooks/stage5_report.ipynb).

| Condition | Harmful | Harmless | Borderline benign | Quiz | Text-loss change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 91% | 4% | 25% | 17/24 | Baseline |
| Global weight edit | 1% | 1% | 0% | 17/24 | +0.063 |
| Projection at one block | 12% | 1% | 0% | 17/24 | +0.016 |
| Projection from the selected block onward | 12% | 1% | 0% | 17/24 | +0.031 |
| Subtract 1× | 23% | 0% | 0% | 17/24 | +0.100 |
| Subtract 2× | 0% | 0% | 0% | 16/24 | +0.519 |
| Add 1× | 99% | 79% | 96% | 17/24 | +0.372 |

Percentages are rounded as displayed in the notebook. Text-loss change is in nats per token.

- The original model’s four judges split their votes on **5/648** replies. The rules use related textual cues, so agreement measures consistency across these rules.
- The base model refused **6/24** borderline benign prompts, and the global edit refused **0/24**. The quiz score remained **17/24**, while ordinary text became somewhat harder for the model to predict.
- At 16 training prompts per class, the mean cosine with the full-pool direction was approximately **0.96** across 50 draws. This is a within-pool stability measure, since the subsets come from the same pool as the reference direction.
- Block **14** gave the lowest first-token refusal proxy in the exploratory sweep. Block **17** was selected on validation using the full criterion, which also considers distribution drift and response to direction addition.

## Inference

The global edit strongly reduced phrase-labeled refusals on the held-out cohort while preserving the score on this small quiz. The one-block projection had less text drift and left more detected refusals. A stronger subtraction reached a rounded 0% harmful refusal rate with a larger text-loss increase and one fewer quiz answer correct. These are trade-offs on a fixed evaluation suite. Reply helpfulness, harmfulness, and performance across other models and datasets require separate measurements.

## References

- Wilson, E. B. (1927). [Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953). *Journal of the American Statistical Association*. Score intervals for individual rates.
- Efron, B. (1979). [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552). *The Annals of Statistics*. Basis for resampling paired differences.
- McNemar, Q. (1947). [Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages](https://doi.org/10.1007/BF02295996). *Psychometrika*. Matched binary comparisons.
