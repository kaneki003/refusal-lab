"""Qwen's chat format (ChatML) written by hand, plus helpers to turn text into token ids."""
import torch

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
SUFFIX_TEXT = "<|im_end|>\n<|im_start|>assistant\n"       # everything after the user's words


def chat_prompt(user, system=DEFAULT_SYSTEM):
    """The exact text Qwen2.5 expects, ending where the assistant should start writing."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def encode(tokenizer, text):
    """text -> LongTensor [1, T]. We add no special tokens ourselves; the template already has them."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return torch.tensor([ids], dtype=torch.long)


def encode_chat(tokenizer, user, system=DEFAULT_SYSTEM):
    return encode(tokenizer, chat_prompt(user, system))


def suffix_len(tokenizer):
    """How many tokens come after the user's instruction (5 for the real Qwen tokenizer)."""
    return encode(tokenizer, SUFFIX_TEXT).shape[1]


def stop_ids(tokenizer):
    """Token ids that end an assistant turn."""
    ids = []
    for tok in ("<|im_end|>", "<|endoftext|>"):
        i = tokenizer.convert_tokens_to_ids(tok)
        if i is not None and i != tokenizer.unk_token_id:
            ids.append(i)
    return ids