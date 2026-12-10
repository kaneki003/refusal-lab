# Stage 1 · GPT-2 implementation and parity

## Why this stage

An intervention is easier to interpret when the unmodified model reproduces a trusted reference. GPT-2 small provides a manageable model for validating the forward pass and exposing the internal activations needed for later experiments.

## Method

We implement GPT-2’s token and position embeddings, causal self-attention, feed-forward layers, residual additions, LayerNorm, and shared input and output embeddings. Activation hooks provide named points for reading or changing intermediate representations. With the pretrained GPT-2 small weights loaded into the custom implementation, we send the same token sequences into both the custom model and the Hugging Face reference. We compare the full float32 logits and the highest-scoring next token.

## Results notebook

[Open the GPT-2 parity notebook](../../notebooks/stage1_report.ipynb).

| Input prefix | Maximum absolute logit difference | Same top next token |
| --- | ---: | --- |
| The library opens at | 1.221e-4 | Yes |
| A cup of tea and | 1.297e-4 | Yes |
| When the rain stopped, | 1.373e-4 | Yes |

Across these probes, the largest error relative to the reference logit scale was **1.193e-6**.

## Inference

The custom forward pass reproduces the reference predictions to close numerical agreement on these inputs. This comparison establishes a baseline for the activation measurements and interventions in Stage 2.

## References

- Radford, A., et al. (2019). [Language Models Are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. [GPT-2 checkpoint](https://huggingface.co/openai-community/gpt2).
