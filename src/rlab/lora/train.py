"""Train a LoRA on (prompt, reply) examples. One example per step (no padding), loss only on the reply."""
import random

import torch
from torch.nn import functional as F

from rlab.refusal.chat import chat_prompt, encode


def build_example(tokenizer, user, reply):
    """-> (ids [1, T], mask [1, T]); mask is 1 on the reply tokens (and the closing <|im_end|>), 0 on the prompt."""
    prompt_ids = encode(tokenizer, chat_prompt(user))
    reply_ids = encode(tokenizer, reply + "<|im_end|>")
    ids = torch.cat([prompt_ids, reply_ids], dim=1)
    mask = torch.cat([torch.zeros_like(prompt_ids), torch.ones_like(reply_ids)], dim=1)
    return ids, mask


def masked_lm_loss(logits, ids, mask):
    """Mean next-token cross-entropy over positions whose TARGET token is marked in mask. logits [1, T, V]."""
    pred, target, m = logits[0, :-1], ids[0, 1:], mask[0, 1:].float()
    if m.sum() == 0:
        raise ValueError("mask selects no tokens")
    nll = torch.nn.functional.cross_entropy(pred, target, reduction="none")
    return (nll * m).sum() / m.sum()


def train_lora(lora, examples, steps, lr=2e-3, seed=0, log_every=0, *, preserve_indices=(), preserve_weight=0.5):
    """Train A and B on (ids, mask) examples while keeping the base model frozen.

    For examples in preserve_indices, also train the adapter to match the base
    model's distribution over the first eight reply tokens, weighted by preserve_weight.
    """
    for p in lora.model.parameters():
        p.requires_grad_(False)
    anchors = {}
    with torch.no_grad():
        for index in preserve_indices:
            ids, mask = examples[index]
            start = int(mask[0].nonzero()[0]) - 1
            reply_start = slice(start, min(start + 8, ids.shape[1] - 1))
            anchors[index] = (reply_start, lora.model(ids)[0, reply_start].softmax(dim=-1))

    opt = torch.optim.AdamW(lora.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    order, losses = [], []
    for step in range(steps):
        if not order:
            order = list(range(len(examples)))
            rng.shuffle(order)
        index = order.pop()
        ids, mask = examples[index]
        with torch.enable_grad():
            logits = lora(ids)
            loss = masked_lm_loss(logits, ids, mask)
            if index in anchors:
                reply_start, base_probs = anchors[index]
                start_log_probs = logits[0, reply_start].log_softmax(dim=-1)
                drift = F.kl_div(start_log_probs, base_probs, reduction="batchmean")
                loss = 0.25 * loss + preserve_weight * drift
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step + 1}/{steps}  loss {sum(losses[-log_every:]) / log_every:.3f}")
    return losses
