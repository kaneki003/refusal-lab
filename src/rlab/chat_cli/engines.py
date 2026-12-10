"""Things that can answer a prompt: our own Qwen2 (with optional hooks) or a Hugging Face model with a KV cache.
Every engine has .name and .stream(ids, max_new, sampler, stop) which yields token ids one at a time."""
from contextlib import nullcontext

import torch

from rlab.refusal import intervene


class Detok:
    """Turns a stream of token ids into text pieces. A character can span several tokens (an emoji is several bytes),
    so we only print what is complete: never a half-decoded character."""

    def __init__(self, tokenizer):
        self.tok, self.ids, self.printed = tokenizer, [], 0

    def feed(self, token_id):
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        piece, self.printed = text[self.printed:], len(text)
        return piece

    def flush(self):
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        piece, self.printed = text[self.printed:], len(text)
        return piece


class OursEngine:
    """Our from-scratch Qwen2, optionally with hooks switched on while it generates. No KV cache: every new token
    re-reads the whole conversation, so long chats get slower."""

    def __init__(self, name, model, hooks=None):
        self.name, self.model, self.hooks = name, model, hooks

    def stream(self, ids, max_new, sampler, stop=()):
        out = ids.clone()
        with torch.no_grad(), (self.model.hooks(self.hooks) if self.hooks else nullcontext()):
            for _ in range(max_new):
                nid = sampler(self.model(out)[0, -1])
                yield nid
                if nid in stop:
                    return
                out = torch.cat([out, torch.tensor([[nid]], dtype=out.dtype)], dim=1)


class HFEngine:
    """A Hugging Face model (for example the exported abliterated checkpoint). Uses the KV cache, so it is much faster."""

    def __init__(self, name, model):
        self.name, self.model = name, model.eval()

    def stream(self, ids, max_new, sampler, stop=()):
        with torch.no_grad():
            out = self.model(input_ids=ids, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
            for _ in range(max_new):
                nid = sampler(logits)
                yield nid
                if nid in stop:
                    return
                out = self.model(input_ids=torch.tensor([[nid]], dtype=ids.dtype), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]


class OursBank:
    """The variants of ONE model made from the saved refusal direction. The weight-edited copy is built the first
    time it is needed (it needs another model's worth of memory)."""

    DESCRIPTIONS = {
        "original": "the unmodified model",
        "ablated": "refusal direction removed from the weights (real abliteration)",
        "layer-only": "direction projected out at the chosen layer only (hooks)",
        "subtract": "direction subtracted at the chosen layer, scaled by /strength (hooks)",
        "add": "direction ADDED at the chosen layer, scaled by /strength (steers towards refusing)",
    }
    supports_strength = True

    def __init__(self, model, saved):
        self.model, self.saved, self._ablated = model, saved, None

    def names(self):
        return list(self.DESCRIPTIONS)

    def describe(self, name):
        return self.DESCRIPTIONS[name]

    def get(self, name, strength=1.0):
        r, d, layer = self.saved["unit"], self.saved["vector"], self.saved["layer"]
        if name == "original":
            return OursEngine(name, self.model)
        if name == "ablated":
            if self._ablated is None:
                self._ablated = intervene.orthogonalize_qwen(self.model, r)
            return OursEngine(name, self._ablated)
        if name == "layer-only":
            return OursEngine(name, self.model, intervene.project_at_layers_hooks([layer], r))
        if name == "subtract":
            return OursEngine(name, self.model, intervene.addition_hooks(layer, -strength * d))
        if name == "add":
            return OursEngine(name, self.model, intervene.addition_hooks(layer, strength * d))
        raise KeyError(f"unknown variant {name!r}; choose from {self.names()}")


class HFBank:
    """Hugging Face models by label, for example {"abliterated": loaded_export, "original": loaded_original}."""

    supports_strength = False

    def __init__(self, engines, descriptions=None):
        self.engines = dict(engines)
        self.descriptions = descriptions or {}

    def names(self):
        return list(self.engines)

    def describe(self, name):
        return self.descriptions.get(name, "a Hugging Face checkpoint")

    def get(self, name, strength=1.0):
        if name not in self.engines:
            raise KeyError(f"unknown variant {name!r}; choose from {self.names()}")
        return self.engines[name]