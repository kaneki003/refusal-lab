import torch

from rlab.analysis.fold import fold_layernorms, folded_unembed


def tokens(T=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50257, (1, T), generator=g)


def test_folded_model_has_the_same_outputs(ours):
    t = tokens()
    folded = fold_layernorms(ours)
    with torch.no_grad():
        a, b = ours(t), folded(t)
    assert (a - b).abs().max().item() < 2e-5 * a.abs().max().item()


def test_folded_layernorms_are_plain_normalisation(ours):
    folded = fold_layernorms(ours)
    for block in folded.blocks:
        for ln in (block.ln1, block.ln2):
            assert torch.equal(ln.w, torch.ones(768)) and torch.equal(ln.b, torch.zeros(768))
    assert torch.equal(folded.ln_final.w, ours.ln_final.w)           # the final LayerNorm is left alone


def test_folding_changes_the_weights_but_not_the_original(ours):
    before = ours.blocks[0].attn.W_qkv.detach().clone()
    ln1_before = ours.blocks[0].ln1.w.detach().clone()
    folded = fold_layernorms(ours)
    assert torch.equal(ours.blocks[0].attn.W_qkv, before)             # original untouched
    assert torch.equal(ours.blocks[0].ln1.w, ln1_before)
    assert not torch.allclose(folded.blocks[0].attn.W_qkv, before)    # copy really changed


def test_folded_unembed_reproduces_the_logits(ours):
    t = tokens()
    logits, cache = ours.run_with_cache(t)
    W_U, b_U = folded_unembed(ours)
    assert W_U.shape == (768, 50257) and b_U.shape == (50257,)
    rebuilt = cache["ln_final.hook_normalized"] @ W_U + b_U
    assert torch.allclose(rebuilt, logits, atol=1e-3, rtol=1e-5)


def test_the_hook_inside_a_folded_model_sees_the_same_normalised_values(ours):
    t = tokens()
    folded = fold_layernorms(ours)
    _, c1 = ours.run_with_cache(t, names=["blocks.2.ln1.hook_normalized"])
    _, c2 = folded.run_with_cache(t, names=["blocks.2.ln1.hook_normalized"])
    assert torch.allclose(c1["blocks.2.ln1.hook_normalized"], c2["blocks.2.ln1.hook_normalized"], atol=1e-3, rtol=1e-4)