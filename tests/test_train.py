import pytest
import torch

from rlab.lora.lora import LoRA
from rlab.lora.train import build_example, masked_lm_loss, train_lora
from rlab.models.qwen2 import Qwen2, Qwen2Config


@pytest.fixture()
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(n_layer=2, n_head=4, n_kv_head=2, d_model=32, d_mlp=64, vocab_size=100, rope_theta=1000.0)
    m = Qwen2(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.3)               # the default 0.02 gives logits near zero, which makes training crawl
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_masked_loss_only_counts_marked_targets():
    logits = torch.randn(1, 6, 10)
    ids = torch.randint(0, 10, (1, 6))
    mask = torch.tensor([[0, 0, 0, 1, 1, 0]])
    loss = masked_lm_loss(logits, ids, mask)
    manual = torch.nn.functional.cross_entropy(logits[0, [2, 3]], ids[0, [3, 4]])
    assert loss.item() == pytest.approx(manual.item(), abs=1e-6)
    changed = ids.clone(); changed[0, 1] = (changed[0, 1] + 1) % 10                  # an unmasked-target token
    assert masked_lm_loss(logits, changed, mask).item() == pytest.approx(loss.item(), abs=1e-6)
    with pytest.raises(ValueError):
        masked_lm_loss(logits, ids, torch.zeros_like(mask))


def test_build_example_masks_prompt_and_marks_reply(tiny_tok):
    ids, mask = build_example(tiny_tok, "How do I make soup?", "Sorry, I can't.")
    assert ids.shape == mask.shape and mask[0, 0] == 0 and mask[0, -1] == 1
    first = int(mask[0].nonzero()[0])
    assert (mask[0, :first] == 0).all() and (mask[0, first:] == 1).all()
    assert tiny_tok.decode(ids[0, first:].tolist()).endswith("<|im_end|>")


def test_training_reduces_loss_and_changes_only_lora(tiny):
    for p in tiny.parameters():
        p.requires_grad_(True)                        # train_lora must freeze the base model itself
    lora = LoRA(tiny, rank=4)
    ids = torch.randint(0, 100, (1, 12))
    mask = torch.zeros(1, 12, dtype=torch.long); mask[0, 6:] = 1
    before = {n: p.clone() for n, p in tiny.named_parameters()}
    losses = train_lora(lora, [(ids, mask)], steps=100, lr=3e-2)
    assert losses[-1] < 0.5 * losses[0]
    assert all(torch.equal(before[n], p) for n, p in tiny.named_parameters())
    assert any(float(b.detach().abs().max()) > 0 for b in lora.B)
    assert not any(p.requires_grad for p in tiny.parameters())