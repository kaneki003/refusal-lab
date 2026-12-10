"""A multi-turn conversation in Qwen's ChatML format, with the oldest turns dropped when it gets too long."""
from rlab.refusal.chat import DEFAULT_SYSTEM, encode


class ChatSession:
    def __init__(self, system=DEFAULT_SYSTEM):
        self.system = system
        self.turns = []

    def reset(self):
        self.turns.clear()

    def add_user(self, text):
        if self.turns and self.turns[-1]["role"] == "user":
            raise ValueError("the last turn is already a user turn; add an assistant reply first")
        self.turns.append({"role": "user", "content": text, "variant": None, "partial": False})

    def add_assistant(self, text, variant=None, partial=False, *, comparisons=None):
        if not self.turns or self.turns[-1]["role"] != "user":
            raise ValueError("an assistant reply must follow a user turn")
        turn = {"role": "assistant", "content": text, "variant": variant, "partial": partial}
        if comparisons:
            turn["comparisons"] = {
                name: {"role": "assistant", "content": reply, "variant": name, "partial": interrupted}
                for name, (reply, interrupted) in comparisons.items()
            }
        self.turns.append(turn)

    def undo(self):
        """Remove the last exchange (the last assistant reply and the user message before it). Returns what was removed."""
        removed = []
        if self.turns and self.turns[-1]["role"] == "assistant":
            removed.append(self.turns.pop())
        if self.turns and self.turns[-1]["role"] == "user":
            removed.append(self.turns.pop())
        return removed

    def text(self, first=0):
        """ChatML text from turn `first` on, ending where the assistant should start writing."""
        return self._render(self.turns[first:])

    def _render(self, turns):
        out = f"<|im_start|>system\n{self.system}<|im_end|>\n"
        for t in turns:
            out += f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n"
        if not turns or turns[-1]["role"] == "user":
            out += "<|im_start|>assistant\n"
        return out

    def _comparison_turns(self, variant):
        """Previous exchanges that have a reply from this variant, plus the pending user message."""
        turns = []
        for user, assistant in zip(self.turns[::2], self.turns[1::2]):
            reply = assistant if assistant["variant"] == variant else assistant.get("comparisons", {}).get(variant)
            if reply is not None:
                turns.extend((user, reply))
        turns.append(self.turns[-1])
        return turns

    def build_ids(self, tokenizer, max_tokens=768, *, variant=None):
        """(ids [1, T], dropped_turns). Drops the oldest user/assistant PAIRS until the prompt fits in max_tokens.
        With a variant, use exchanges that have a reply from that variant.
        The newest user message is never dropped (so the prompt can still be too long: check ids.shape[1])."""
        if not self.turns or self.turns[-1]["role"] != "user":
            raise ValueError("the last turn must be a user message")
        turns = self.turns if variant is None else self._comparison_turns(variant)
        first = 0
        while True:
            ids = encode(tokenizer, self._render(turns[first:]))
            if ids.shape[1] <= max_tokens or len(turns) - first <= 1:
                return ids, first
            first += 2
