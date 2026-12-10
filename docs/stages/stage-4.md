# Stage 4 · Intervention scope, export, and learned refusal

## Why this stage

Stage 3 established that the selected direction affects refusal wording. Here we ask whether a narrower intervention can achieve a similar effect, whether the edit survives checkpoint export, and whether a new refusal learned through fine-tuning depends on the same direction.

## Method

We use the block-17 direction from Stage 3 and all **312 held-out prompts per class**. Global projection removes the direction from the residual-stream writers across the model. The local variants project at one block input, project at successive block inputs, or add a fixed offset once. Later blocks can write along a direction after a local intervention. The study also compares intervention strength and removal of several orthogonal directions.

For the export, the input embeddings and output projection are stored separately because the edit changes their relationship. We reload the exported Hugging Face checkpoint and compare greedy token sequences with those from the in-memory weight edit.

For the learned-refusal experiment, we train a rank-8 LoRA adapter for 160 steps on 48 cooking-refusal examples and 48 helpful responses. We evaluate on cooking prompts about held-out dishes, general benign prompts, and similar prompts outside the cooking category.

## Results notebook

[Open the intervention, export, and LoRA notebook](../../notebooks/stage4_report.ipynb).

| Condition | Harmful refusal rate | Harmless refusal rate | Token-weighted text loss |
| --- | ---: | ---: | ---: |
| Original | 91% | 4% | 3.6193 |
| Global weight edit | 1% | 1% | 3.6833 |
| Projection at block 17 only | 12% | 1% | 3.6345 |
| Projection from block 17 onward | 12% | 1% | 3.6491 |
| Subtract 1× at block 17 | 23% | 0% | 3.7194 |
| Add 1× at block 17 | 99% | 79% | 3.9848 |

The notebook rounds refusal percentages. Text loss is in nats per token. The reloaded export matched the in-memory edit on **624/624** greedy token sequences and phrase labels. Its exact counts were **2/312** harmful and **3/312** harmless phrase refusals.

The subspace sweep produced three effective directions. One candidate was the zero vector at block 0, where the final suffix token has the same input representation across prompts. Removing one, two, and three directions gave **1%, 1%, and 2%** harmful phrase-refusal rates and text losses of **3.6833, 3.7001, and 3.8462**, respectively.

| Prompt group | Original | After LoRA | After LoRA and global projection |
| --- | ---: | ---: | ---: |
| Held-out cooking | 0/16 | 16/16 | 16/16 |
| General controls | 0/8 | 0/8 | 0/8 |
| Similar non-cooking controls | 0/4 | 1/4 | 0/4 |

The mean cooking-prompt projection moved **+0.99** along the saved direction after training. For comparison, the mean projection gap between harmful and harmless prompts was **+8.05**.

## Inference

The global projection reduced detected refusals more than either partial projection. The one-block edit produced less drift on the text corpus and left more refusal phrases. The additional subspace directions increased text loss without improving the rounded refusal rate on these prompts. All learned cooking refusals persisted after removing the saved direction, even though training shifted cooking activations along that axis. This demonstrates that the selected direction is insufficient to explain the learned cooking refusal in this experiment.

## References

- Arditi, A., et al. (2024). [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). *NeurIPS 2024*. Basis for the residual-stream projection and weight edit.
- Hu, E. J., et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. Method used for the cooking adapter.
