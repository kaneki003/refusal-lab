import pytest
import torch

from rlab.export.hf_export import check_config_matches, save_hf, to_hf_state_dict
from rlab.models.loading_qwen import load_qwen2_weights
from rlab.models.qwen2 import Qwen2, config_from_hf
from rlab.refusal.intervene import orthogonalize_qwen


@pytest.fixture(scope="module")
def r_unit():
    r = torch.randn(64, generator=torch.Generator().manual_seed(5))
    return r / r.norm()


def test_state_dict_is_the_inverse_of_the_loader(hf_qwen, ours_qwen):
    mine = to_hf_state_dict(ours_qwen)
    ref = hf_qwen.state_dict()
    assert set(mine) == set(ref)
    for k in ref:
        assert mine[k].shape == ref[k].shape, k
        assert torch.equal(mine[k], ref[k]), k


def test_roundtrip_through_the_loader(ours_qwen):
    again = Qwen2(ours_qwen.cfg)
    load_qwen2_weights(again, to_hf_state_dict(ours_qwen), verbose=False)
    for (n1, p1), (n2, p2) in zip(ours_qwen.named_parameters(), again.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), n1


def test_state_dict_tensors_are_copies(ours_qwen):
    sd = to_hf_state_dict(ours_qwen)
    before = ours_qwen.W_E.clone()
    sd["model.embed_tokens.weight"].zero_()
    assert torch.equal(ours_qwen.W_E, before)


def test_saved_edited_model_reloads_with_the_same_logits(hf_qwen, ours_qwen, tiny_tok, r_unit, tmp_path):
    from transformers import AutoModelForCausalLM

    edited = orthogonalize_qwen(ours_qwen, r_unit)
    out = save_hf(edited, hf_qwen.config, tmp_path / "m", tokenizer=tiny_tok)
    assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    assert reloaded.config.tie_word_embeddings is False
    ids = torch.randint(5, 280, (2, 10))
    with torch.no_grad():
        got, want, orig = reloaded(ids).logits, edited(ids), ours_qwen(ids)
    assert (got - want).abs().max().item() < 2e-5 * want.abs().max().item()
    assert (orig - want).abs().max().item() > 1e-3                  # the edit is really inside the saved file
    assert not torch.equal(reloaded.model.embed_tokens.weight, reloaded.lm_head.weight)


def test_half_precision_save(hf_qwen, ours_qwen, tmp_path):
    from transformers import AutoModelForCausalLM

    save_hf(ours_qwen, hf_qwen.config, tmp_path / "h", dtype=torch.bfloat16)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "h", dtype=torch.bfloat16)
    assert reloaded.model.embed_tokens.weight.dtype == torch.bfloat16


def test_config_mismatch_is_rejected(hf_qwen, ours_qwen):
    import copy

    bad = copy.deepcopy(hf_qwen.config)
    bad.num_hidden_layers = 3
    with pytest.raises(ValueError):
        check_config_matches(ours_qwen, bad)
    check_config_matches(ours_qwen, hf_qwen.config)


def test_save_hf_refuses_a_mismatched_config(hf_qwen, ours_qwen, tmp_path):
    import copy

    bad = copy.deepcopy(hf_qwen.config)
    bad.hidden_size = 32
    with pytest.raises(ValueError):
        save_hf(ours_qwen, bad, tmp_path / "x")
    assert not (tmp_path / "x").exists()