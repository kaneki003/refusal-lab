import torch


def test_reference_runs_and_has_expected_shapes(hf_model, tokenizer):
    tokens = tokenizer("The capital of France is", return_tensors="pt").input_ids
    n_tokens = tokens.shape[1]
    with torch.no_grad():
        logits = hf_model(tokens).logits
    assert logits.shape == (1, n_tokens, 50257)
    assert logits.dtype == torch.float32


def test_reference_has_the_keys_we_expect(hf_model):
    keys = set(hf_model.state_dict())
    assert "transformer.wte.weight" in keys
    assert "transformer.h.11.mlp.c_proj.weight" in keys
    assert "transformer.h.0.attn.c_attn.bias" in keys