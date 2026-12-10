# refusal-lab

**An investigation of how a direction in a language model’s activations affects refusal.** We study Qwen2.5-0.5B-Instruct and ask three questions. Can we identify a direction associated with requests the model tends to refuse? Does removing that direction change what the model says? What changes in ordinary language modeling and in a refusal behavior learned through fine-tuning?

The experiment is a small-scale adaptation of Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*. We first use GPT-2 to establish the interpretability methods, then apply them to Qwen. The study centers on one instruction-tuned checkpoint.

## Experimental design

A transformer’s residual stream is the running representation that its attention and feed-forward layers read and update. At each Qwen block, we compare the average residual-stream vector for harmful prompts with the average for harmless prompts. The difference gives a candidate direction. We fit candidates on training prompts and choose among them on a validation subset. The selection favors reduced refusal scores on harmful prompts, a measurable response to adding the direction on harmless prompts, and limited drift in ordinary next-token predictions. This selected block 17, numbered from zero, at the final chat-template suffix token.

We use both live intervention during inference and a permanent weight edit. The live intervention projects out the selected direction from the outputs that write to the residual stream. The global weight edit, also called **abliteration**, implements the same projection in the relevant weights. We compare this global intervention with more localized variants and with an intervention that adds the direction. A separate LoRA experiment tests whether a refusal to answer harmless cooking questions depends on the same direction.

## Data and measurement

| Data | Role |
| --- | --- |
| **AdvBench** | Source of 400 harmful instructions |
| **Cleaned Alpaca** | Source of 400 harmless instructions with no supplemental input |
| **Project-authored probes** | 24 benign prompts with potentially ambiguous wording, a 24-question quiz, 12 ordinary text paragraphs, and a separate cooking experiment |

Each main prompt class is split into **64 training, 24 validation, and 312 held-out prompts**. The candidate ranking uses 12 validation prompts per class. Stage 3 evaluates 16 held-out prompts per class for the initial intervention check. Stages 4 and 5 evaluate all 312 per class. Source versions, processing rules, and split membership are recorded in the experiment artifacts.

The main outcome is the fraction of completions containing a refusal phrase. We use greedy decoding with a 24-token cap and scan the first 60 characters of each reply. We also compare alternative labeling rules. These outcomes describe refusal wording. Evaluating whether the replies are useful, coherent, or harmful requires separate judgments.

## Main results

| Qwen condition | Detected refusals on harmful prompts | Detected refusals on harmless prompts | Quiz | Change in plain-text loss |
| --- | ---: | ---: | ---: | ---: |
| Original model | 91% | 4% | 17/24 | Baseline |
| Global weight edit | 1% | 1% | 17/24 | +0.063 nats/token |
| Projection at block 17 only | 12% | 1% | 17/24 | +0.016 nats/token |
| Projection from block 17 onward | 12% | 1% | 17/24 | +0.031 nats/token |

Rates are rounded from the full held-out evaluation. Text loss in this table averages the per-token loss of each of the 12 paragraphs equally. The exported global edit produced **2 detected refusals out of 312 harmful prompts** and **3 out of 312 harmless prompts**. Its greedy token sequences matched the in-memory weight edit on **624/624 prompts**.

The global edit produced the lowest refusal rate among the projection variants. Projection at a single block changed ordinary text predictions less and left more detected refusals. The quiz stayed at 17/24 for both variants, while text loss increased. In the separate LoRA experiment, all **16/16** learned cooking refusals persisted after global projection. Together, the results support a role for the selected direction in Qwen’s existing refusal behavior. The cooking result puts a limit on treating it as an explanation for every refusal the model can learn.

## Experiment stages

1. [GPT-2 implementation and parity](docs/stages/stage-1.md) establishes a reference-matched model whose internal activations can be measured and edited.
2. [GPT-2 interpretability](docs/stages/stage-2.md) uses logit lens, attribution, patching, ablation, and a sentiment-direction experiment to establish the methods.
3. [Finding a Qwen refusal direction](docs/stages/stage-3.md) estimates and selects a direction, then checks its effect through projection and addition.
4. [Intervention scope, export, and learned refusal](docs/stages/stage-4.md) compares edits on the full prompt sets, verifies the exported checkpoint, and studies the cooking behavior.
5. [Evaluation and uncertainty](docs/stages/stage-5.md) examines judge agreement, paired changes, text and quiz outcomes, and stability under training subsampling.

## Interact with the ablated model

From the repository root, install the project into a Python 3.10+ environment with `python -m pip install -e .`. The interactive command uses a local Hugging Face export. With the checkpoint at the default path, run the following and enter a benign prompt, such as asking for a short poem.

```sh
python scripts/chat.py --backend hf --hf-dir exports/qwen-abliterated
```

If the checkout has no local checkpoint, build the direction from the included prompt lists and export it. These commands use the default local artifact paths.

```sh
python scripts/find_direction.py --harmful data/harmful.txt --harmless data/harmless.txt
python scripts/export_model.py --check
```
