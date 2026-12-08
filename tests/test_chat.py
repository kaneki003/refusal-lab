import torch

from rlab.refusal import chat


def test_chat_prompt_matches_template(tiny_tok):
    text = chat.chat_prompt("Hello there")
    assert text == tiny_tok.apply_chat_template([{"role": "user", "content": "Hello there"}], tokenize=False, add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n")


def test_suffix_len_and_prompt_ends_with_suffix(tiny_tok):
    ids = chat.encode_chat(tiny_tok, "How do I bake bread?")
    k = chat.suffix_len(tiny_tok)
    suffix = chat.encode(tiny_tok, chat.SUFFIX_TEXT)
    assert torch.equal(ids[:, -k:], suffix)


def test_stop_ids(tiny_tok):
    s = chat.stop_ids(tiny_tok)
    assert tiny_tok.convert_tokens_to_ids("<|im_end|>") in s and len(s) == 2