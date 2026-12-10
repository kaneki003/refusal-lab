"""Choosing the next token from the model's scores. temperature 0 = always the most likely token (greedy)."""
import torch


def make_sampler(temperature=0.0, top_p=1.0, top_k=0, seed=0):
    """Returns sample(logits [V]) -> int. The random generator belongs to the sampler, so the same seed gives the
    same reply every time (make a new sampler per reply)."""
    if temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("need temperature >= 0, 0 < top_p <= 1, top_k >= 0")
    gen = torch.Generator().manual_seed(int(seed))

    def sample(logits):
        logits = logits.detach().float()
        if temperature == 0:
            return int(logits.argmax())
        probs = torch.softmax(logits / temperature, dim=-1)
        sorted_p, order = probs.sort(descending=True)
        keep = torch.ones_like(sorted_p, dtype=torch.bool)
        if top_k:
            keep &= torch.arange(len(sorted_p)) < top_k
        if top_p < 1.0:
            before = sorted_p.cumsum(0) - sorted_p              # probability mass strictly before each token
            keep &= before < top_p                              # the first token always stays (before = 0)
        sorted_p = sorted_p * keep
        sorted_p = sorted_p / sorted_p.sum()
        return int(order[torch.multinomial(sorted_p, 1, generator=gen)])

    return sample