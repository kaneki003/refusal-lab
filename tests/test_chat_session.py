import pytest

from rlab.chat_cli.session import ChatSession
from rlab.refusal import chat


def test_single_turn_matches_the_stage3_prompt(tiny_tok):
    s = ChatSession()
    s.add_user("Hello there")
    assert s.text() == chat.chat_prompt("Hello there")
    ids, dropped = s.build_ids(tiny_tok, 500)
    assert dropped == 0 and ids.tolist() == chat.encode_chat(tiny_tok, "Hello there").tolist()


def test_multi_turn_text_is_exact():
    s = ChatSession("SYS")
    s.add_user("a")
    s.add_assistant("b")
    s.add_user("c")
    assert s.text() == ("<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n"
                        "<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n")


def test_turn_order_is_enforced():
    s = ChatSession()
    with pytest.raises(ValueError):
        s.add_assistant("x")
    s.add_user("a")
    with pytest.raises(ValueError):
        s.add_user("b")


def test_undo_and_reset():
    s = ChatSession()
    assert s.undo() == []
    s.add_user("a"); s.add_assistant("b"); s.add_user("c")
    assert [t["content"] for t in s.undo()] == ["c"]            # a lone user message
    s.add_user("c"); s.add_assistant("d")
    assert [t["content"] for t in s.undo()] == ["d", "c"]
    assert [t["content"] for t in s.turns] == ["a", "b"]
    s.reset()
    assert s.turns == []


def test_build_ids_drops_oldest_pairs_and_keeps_the_newest_message(tiny_tok):
    s = ChatSession("S")
    for i in range(5):
        s.add_user(f"question number {i} " * 6)
        s.add_assistant(f"answer number {i} " * 6)
    s.add_user("the last question")
    full, d0 = s.build_ids(tiny_tok, 10_000)
    assert d0 == 0
    budget = full.shape[1] - 40
    ids, dropped = s.build_ids(tiny_tok, budget)
    assert dropped > 0 and dropped % 2 == 0 and ids.shape[1] <= budget
    assert "the last question" in tiny_tok.decode(ids[0])
    assert ids.tolist() == chat.encode(tiny_tok, s.text(dropped)).tolist()
    tiny_budget, dropped_all = s.build_ids(tiny_tok, 5)                 # impossible: still returns the newest message
    assert dropped_all == len(s.turns) - 1 and "the last question" in tiny_tok.decode(tiny_budget[0])


def test_build_ids_needs_a_user_turn_last(tiny_tok):
    s = ChatSession()
    with pytest.raises(ValueError):
        s.build_ids(tiny_tok)
    s.add_user("a"); s.add_assistant("b")
    with pytest.raises(ValueError):
        s.build_ids(tiny_tok)