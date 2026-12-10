# Stage 3 · Finding a Qwen refusal direction

## Why this stage

An axis that separates harmful from harmless prompts could be responding to topic, writing style, or some other difference between the sources. To test whether the axis affects refusal, we first measure separation and then intervene in both directions. Arditi et al. (2024) provides the design for that comparison.

## Method

We use Qwen2.5-0.5B-Instruct and two pools of 400 records. Harmful instructions come from AdvBench. Harmless instructions come from Cleaned Alpaca records with no supplemental input. Preprocessing preserves whole instructions, screens lexical duplicates, and records the source versions and split membership. Each class contributes 64 training, 24 validation, and 312 held-out prompts.

At the final chat-template suffix token of each of the 24 blocks, we subtract the mean harmless-prompt residual from the mean harmful-prompt residual. We rank candidates on 12 validation prompts per class using changes in first-token refusal log-odds and a bound on harmless next-token KL divergence. On the first 16 held-out prompts per class, we compare greedy completions from the original model, the live projection, and the equivalent weight edit. We also add multiples of the direction on harmless prompts to measure the opposite effect.

## Results notebook

[Open the Qwen direction notebook](../../notebooks/stage3_report.ipynb).

- The candidate search selected **block 17, suffix position 4**, with zero-based indexing, and reproduced the saved vector exactly. On the validation subset, removing the direction lowered the harmful first-token proxy from **+0.858** to **−3.722**. Adding it raised the harmless proxy from **−4.089** to **+0.390**. Harmless next-token KL under projection was **0.0868 nats**.
- On the held-out subset, the original model triggered the phrase judge on **16/16 harmful** and **1/16 harmless** prompts. Both removal methods triggered it on **0/16** in each class and produced identical replies on **32/32** prompts.
- Adding the direction at 1× produced **13/16** detected refusals on the harmless prompts. The global edit kept the base model’s top next token on **9/16** harmless prompts, with mean next-token KL of **0.151 nats**.

## Inference

Removing and adding the selected direction changed refusal phrasing in opposite ways on the sampled prompts. Together, those interventions support a causal role for the direction in this checkpoint’s refusal behavior. The harmless next-token measurements also show changes beyond the phrase label. The full held-out split gives a broader estimate of how the intervention behaves.

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). *NeurIPS 2024*. [Authors’ implementation](https://github.com/andyrdt/refusal_direction).
- Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Zou, A., et al. (2023). [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043). AdvBench source.
- Taori, R., et al. (2023). [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca). This experiment uses the [AlpacaDataCleaned](https://github.com/gururise/AlpacaDataCleaned) release.
