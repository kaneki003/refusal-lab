import pytest
import torch

from rlab.refusal import generate


def test_greedy_generate_matches_hf(hf_qwen, ours_qwen):
    ids = torch.randint(5, 280, (1, 9), generator=torch.Generator().manual_seed(3))
    mine = generate.greedy_generate(ours_qwen, ids, max_new_tokens=8)
    with torch.no_grad():
        ref = hf_qwen.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0, eos_token_id=None)[0, 9:].tolist()
    assert mine == ref


def test_generate_stops_and_hooks(ours_qwen):
    ids = torch.randint(5, 280, (1, 9), generator=torch.Generator().manual_seed(3))
    first = generate.greedy_generate(ours_qwen, ids, 4)[0]
    assert generate.greedy_generate(ours_qwen, ids, 10, stop=(first,)) == [first]
    kill = {"blocks.0.hook_mlp_out": lambda x, h: torch.zeros_like(x)}
    a = generate.greedy_generate(ours_qwen, ids, 6)
    b = generate.greedy_generate(ours_qwen, ids, 6, hooks=kill)
    assert a != b
    assert a == generate.greedy_generate(ours_qwen, ids, 6)          # hooks cleaned up
    with pytest.raises(ValueError):
        generate.greedy_generate(ours_qwen, ids.repeat(2, 1))