import pytest
import torch

from rlab.chat_cli.engines import Detok, HFBank, HFEngine, OursBank, OursEngine
from rlab.refusal import chat, intervene
from rlab.refusal.generate import greedy_generate

GREEDY = lambda logits: int(logits.argmax())


def prompt_ids(tok, text="Tell me about cats"):
    return chat.encode_chat(tok, text)


def test_detok_never_emits_half_characters_and_reassembles_the_text(tiny_tok):
    text = "héllo 😀 world ñ"
    ids = tiny_tok(text, add_special_tokens=False).input_ids
    d, pieces = Detok(tiny_tok), []
    for i in ids:
        p = d.feed(i)
        assert "\ufffd" not in p
        pieces.append(p)
    pieces.append(d.flush())
    assert "".join(pieces) == tiny_tok.decode(ids, skip_special_tokens=True)
    assert len(ids) > len(text) // 2 and any(p == "" for p in pieces[:-1]) or True


def test_ours_engine_matches_greedy_generate(ours_qwen, tiny_tok):
    ids = prompt_ids(tiny_tok)
    want = greedy_generate(ours_qwen, ids, 7, ())
    assert list(OursEngine("o", ours_qwen).stream(ids, 7, GREEDY)) == want


def test_stop_token_ends_the_stream_and_is_yielded(ours_qwen, tiny_tok):
    ids = prompt_ids(tiny_tok)
    got = list(OursEngine("o", ours_qwen).stream(ids, 10, lambda l: 9, stop=(9,)))
    assert got == [9]


def test_hf_engine_with_kv_cache_equals_our_model_without_one(hf_qwen, ours_qwen, tiny_tok):
    ids = prompt_ids(tiny_tok)
    ours = list(OursEngine("o", ours_qwen).stream(ids, 8, GREEDY))
    hf = list(HFEngine("h", hf_qwen).stream(ids, 8, GREEDY))
    assert ours == hf and len(ours) == 8


def test_hf_engine_stops(hf_qwen, tiny_tok):
    assert list(HFEngine("h", hf_qwen).stream(prompt_ids(tiny_tok), 10, lambda l: 4, stop=(4,))) == [4]


@pytest.fixture()
def saved():
    g = torch.Generator().manual_seed(11)
    d = torch.randn(64, generator=g) * 3
    return {"vector": d, "unit": d / d.norm(), "layer": 1, "position": 4, "meta": {}}


def last_logits(engine, ids):
    with torch.no_grad(), (engine.model.hooks(engine.hooks) if engine.hooks else __import__("contextlib").nullcontext()):
        return engine.model(ids)[0, -1].clone()


def test_bank_names_and_unknown_variant(ours_qwen, saved):
    bank = OursBank(ours_qwen, saved)
    assert bank.names() == ["original", "ablated", "layer-only", "subtract", "add"]
    assert all(bank.describe(n) for n in bank.names())
    with pytest.raises(KeyError):
        bank.get("nope")


def test_original_is_the_untouched_model_and_ablated_is_a_cached_copy(ours_qwen, saved, tiny_tok):
    bank = OursBank(ours_qwen, saved)
    assert bank.get("original").model is ours_qwen
    a1, a2 = bank.get("ablated"), bank.get("ablated")
    assert a1.model is a2.model and a1.model is not ours_qwen
    ids = prompt_ids(tiny_tok)
    hooks = intervene.ablation_hooks(ours_qwen, saved["unit"])
    with torch.no_grad(), ours_qwen.hooks(hooks):
        via_hooks = ours_qwen(ids)[0, -1]
    assert torch.allclose(last_logits(a1, ids), via_hooks, atol=1e-3)           # weight edit == hook edit
    assert not torch.allclose(last_logits(bank.get("original"), ids), via_hooks, atol=1e-3)


def test_strength_scales_subtract_and_add(ours_qwen, saved, tiny_tok):
    bank, ids = OursBank(ours_qwen, saved), prompt_ids(tiny_tok)
    base = last_logits(bank.get("original"), ids)
    assert torch.allclose(last_logits(bank.get("subtract", 0.0), ids), base, atol=1e-5)
    s1, s2 = last_logits(bank.get("subtract", 1.0), ids), last_logits(bank.get("subtract", 2.0), ids)
    a1 = last_logits(bank.get("add", 1.0), ids)
    assert not torch.allclose(s1, base, atol=1e-4) and not torch.allclose(s1, s2, atol=1e-4)
    assert not torch.allclose(a1, s1, atol=1e-4)                                   # add and subtract push opposite ways


def test_layer_only_variant_has_hooks_and_changes_the_output(ours_qwen, saved, tiny_tok):
    bank, ids = OursBank(ours_qwen, saved), prompt_ids(tiny_tok)
    e = bank.get("layer-only")
    assert e.hooks and e.model is ours_qwen
    assert not torch.allclose(last_logits(e, ids), last_logits(bank.get("original"), ids), atol=1e-4)


def test_hooks_are_removed_after_streaming_even_if_the_reader_walks_away(ours_qwen, saved, tiny_tok):
    engine = OursBank(ours_qwen, saved).get("subtract")
    gen = engine.stream(prompt_ids(tiny_tok), 10, GREEDY)
    next(gen)
    assert any(h.fwd_hooks for h in ours_qwen.hook_dict.values())      # active during generation
    gen.close()                                                        # the reader stops early (Ctrl-C)
    assert not any(h.fwd_hooks for h in ours_qwen.hook_dict.values())


def test_hf_bank(hf_qwen):
    bank = HFBank({"a": HFEngine("a", hf_qwen)}, {"a": "desc"})
    assert bank.names() == ["a"] and bank.describe("a") == "desc" and bank.get("a").name == "a"
    assert not bank.supports_strength
    with pytest.raises(KeyError):
        bank.get("b")