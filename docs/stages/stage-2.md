# Stage 2 · Reading and intervening in GPT-2

## Why this stage

The Qwen refusal experiment relies on interpreting hidden activations and changing them during generation. GPT-2 offers a smaller setting where we can compare what an internal signal predicts, what contributes to the output, and what changes when we intervene.

## Method

The **logit lens** applies the final language-model readout to intermediate residual streams to see which tokens each depth favors. **Direct logit attribution** decomposes the difference between two output logits into contributions from residual components and attention heads. **Activation patching** replaces selected activations from a corrupted run with those from a clean run, then measures how much of the original output preference returns.

For the repeated-token task, we compare the effect of masking the three highest-scoring induction heads with a randomly chosen group of heads. For the direction experiment, we estimate a sentiment axis from the difference of means of short positive and negative texts, then compare removing that axis at runtime with changing the weights. The notebook also checks whether folding the learned affine parts of LayerNorm into downstream weights preserves the forward pass.

## Results notebook

[Open the GPT-2 interpretability notebook](../../notebooks/stage2_report.ipynb).

| Experiment | Observed result |
| --- | --- |
| Logit lens | The final row agreed on the top token. Its maximum absolute logit difference was about 1.8e-4, above the notebook’s 1e-4 tolerance. |
| Attribution | The component contributions summed to the observed logit difference of 0.568. |
| Activation patching | The clean and corrupted prompt gaps were +2.87 and −2.80. Patching the final residual stream recovered the clean logits on this example. |
| Induction heads | Repeated-half loss rose from 0.82 to 1.54 when the top three heads were ablated. The random-head control gave 0.88. |
| Sentiment direction | Held-out mean projections were +17.0 for positive examples and −3.8 for negative examples. The runtime projection and weight edit differed by about 1.2e-4 in maximum logit error on the measured probe. |
| LayerNorm folding | The folded model’s largest output-logit difference was 1.2e-4 on the checked input. |

## Inference

Patching and head ablation demonstrate that particular activations affect the tested predictions. The results are scoped to the selected prompts and one random-head control. The sentiment probe makes the distinction between finding a direction and intervening on it concrete. The logit-lens result supports agreement on the top token for its probe, with numerical agreement limited by the reported tolerance.

## References

- nostalgebraist (2020). [Interpreting GPT: The Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
- Zhang, F., & Nanda, N. (2024). [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042). ICLR.
- Olsson, C., et al. (2022). [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895). arXiv:2209.11895.
