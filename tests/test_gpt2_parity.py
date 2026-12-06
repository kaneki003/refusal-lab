import pytest
import torch

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n <= 1:\n        return n",
    "Once upon a time, in a land far away,",
]
# Float32 error grows with the size of the numbers, so the logit tolerance is relative to the logit scale.
LOGIT_RTOL = 2e-5          # allowed max |difference| = LOGIT_RTOL * max |reference logit|
KL_MAX = 1e-5              # allowed KL(reference || ours), in nats, at every position


def ids(tokenizer, text):
    return tokenizer(text, return_tensors="pt").input_ids


def logit_tolerance(ref):
    return LOGIT_RTOL * ref.abs().max().item()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_logit_parity(ours, hf_model, tokenizer, prompt):
    tokens = ids(tokenizer, prompt)
    with torch.no_grad():
        mine, ref = ours(tokens), hf_model(tokens).logits
    assert mine.shape == ref.shape
    diff, tol = (mine - ref).abs().max().item(), logit_tolerance(ref)
    print(f"\nmax |logit diff| = {diff:.2e}   allowed {tol:.2e}   (max |logit| = {ref.abs().max().item():.1f})")
    assert diff < tol, f"max abs logit difference {diff:.2e} is above the allowed {tol:.2e}"


@pytest.mark.parametrize("prompt", PROMPTS)
def test_kl_divergence_to_reference_is_tiny(ours, hf_model, tokenizer, prompt):
    # KL(reference || ours) per position, computed in float64. This is the same quantity we will use in
    # later stages to measure how much an edit changed the model's behaviour.
    tokens = ids(tokenizer, prompt)
    with torch.no_grad():
        log_p = hf_model(tokens).logits.double().log_softmax(-1)
        log_q = ours(tokens).double().log_softmax(-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1)
    print(f"\nmax KL(reference || ours) = {kl.max().item():.2e} nats   allowed {KL_MAX:.0e}")
    assert kl.max().item() < KL_MAX


def test_batch_parity(ours, hf_model, tokenizer):
    a, b = ids(tokenizer, PROMPTS[0]), ids(tokenizer, PROMPTS[2])
    T = min(a.shape[1], b.shape[1])               # same length for both, so no padding is needed
    batch = torch.cat([a[:, :T], b[:, :T]], dim=0)
    with torch.no_grad():
        mine, ref = ours(batch), hf_model(batch).logits
    assert mine.shape == ref.shape == (2, T, 50257)
    assert (mine - ref).abs().max().item() < logit_tolerance(ref)


def greedy(logits_fn, tokens, n_new):
    tokens = tokens.clone()
    for _ in range(n_new):
        with torch.no_grad():
            next_token = logits_fn(tokens)[:, -1].argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens


def test_greedy_generation_parity(ours, hf_model, tokenizer):
    start = ids(tokenizer, PROMPTS[0])
    mine = greedy(ours, start, 20)
    theirs = hf_model.generate(
        start, do_sample=False, max_new_tokens=20, pad_token_id=tokenizer.eos_token_id
    )
    print("\nours  :", repr(tokenizer.decode(mine[0])))
    print("theirs:", repr(tokenizer.decode(theirs[0])))
    if not torch.equal(mine, theirs):
        first = (mine[0] != theirs[0]).nonzero()[0].item()
        with torch.no_grad():
            top2 = ours(mine[:, :first]).softmax(-1)[0, -1].topk(2).values
        raise AssertionError(
            f"generations differ from position {first}; our top-2 probabilities there are {top2.tolist()} "
            "(if they are almost equal this is a numerical near-tie, otherwise it is a real bug)"
        )


def test_top5_next_tokens_match_and_are_printed(ours, hf_model, tokenizer):
    tokens = ids(tokenizer, PROMPTS[0])
    with torch.no_grad():
        mine = ours(tokens)[0, -1].topk(5)
        ref = hf_model(tokens).logits[0, -1].topk(5)
    print("\nTop-5 next tokens after", repr(PROMPTS[0]))
    for rank, (token, logit) in enumerate(zip(mine.indices.tolist(), mine.values.tolist()), start=1):
        print(f"  {rank}. {tokenizer.decode([token])!r:12} logit {logit:.2f}")
    assert mine.indices.tolist() == ref.indices.tolist()