import io
import json
import re

import pytest
import torch

from rlab.chat_cli import app
from rlab.chat_cli.engines import HFBank, OursBank
from rlab.refusal import chat
from rlab.refusal.generate import greedy_generate


class FakeEngine:
    """Yields the tokens of a fixed text; can raise Ctrl-C after n tokens; records the prompts it was given."""

    def __init__(self, tok, text, name="fake", interrupt_after=None):
        self.name, self.ids, self.interrupt_after, self.seen = name, tok(text, add_special_tokens=False).input_ids, interrupt_after, []

    def stream(self, ids, max_new, sampler, stop=()):
        self.seen.append(ids)
        for i, t in enumerate(self.ids[:max_new]):
            if self.interrupt_after is not None and i == self.interrupt_after:
                raise KeyboardInterrupt
            yield t


class FakeBank:
    supports_strength = False

    def __init__(self, engines):
        self.engines = engines

    def names(self):
        return list(self.engines)

    def describe(self, n):
        return "fake " + n

    def get(self, name, strength=1.0):
        return self.engines[name]


@pytest.fixture()
def saved():
    d = torch.randn(64, generator=torch.Generator().manual_seed(11)) * 3
    return {"vector": d, "unit": d / d.norm(), "layer": 1, "position": 4, "meta": {}}


def run(bank, tok, lines, **settings):
    out, it = io.StringIO(), iter(lines)

    def read(prompt):
        try:
            item = next(it)
        except StopIteration:
            raise EOFError
        if isinstance(item, BaseException):
            raise item
        return item

    st = app.Settings(**{"variant": bank.names()[0], **settings})
    session = app.run_chat(bank, tok, st, read=read, con=app.Console(out), banner=False)
    return out.getvalue(), session, st


def test_a_plain_message_gets_the_models_greedy_reply(ours_qwen, tiny_tok, saved):
    bank = OursBank(ours_qwen, saved)
    out, session, _ = run(bank, tiny_tok, ["Tell me about cats"], max_new=6)
    stop = chat.stop_ids(tiny_tok)
    new = greedy_generate(ours_qwen, chat.encode_chat(tiny_tok, "Tell me about cats"), 6, stop)
    want = tiny_tok.decode([t for t in new if t not in stop], skip_special_tokens=True)
    assert [t["role"] for t in session.turns] == ["user", "assistant"]
    assert session.turns[1]["content"] == want and session.turns[1]["variant"] == "original"
    assert "[original]" in out and f"{len([t for t in new if t not in stop])} tokens" in out


def test_switching_variant_changes_the_reply_and_the_label(ours_qwen, tiny_tok, saved):
    bank = OursBank(ours_qwen, saved)
    out, session, st = run(bank, tiny_tok, ["/variant subtract", "/strength 30", "Hello", ], max_new=5)
    assert st.variant == "subtract" and st.strength == 30.0 and "[subtract]" in out
    assert session.turns[1]["variant"] == "subtract"
    plain = run(bank, tiny_tok, ["Hello"], max_new=5)[1].turns[1]["content"]
    assert session.turns[1]["content"] != plain                          # a strong edit changes the words


def test_bad_commands_print_an_error_and_change_nothing(ours_qwen, tiny_tok, saved):
    out, _, st = run(OursBank(ours_qwen, saved), tiny_tok, ["/variant nope", "/temp abc", "/temp -1", "/max 0", "/top_p 2", "/bogus", "/compare maybe"])
    assert out.count("!") >= 7
    assert (st.variant, st.temperature, st.max_new, st.top_p, st.compare) == ("original", 0.0, 128, 0.95, False)


def test_valid_settings_are_applied(ours_qwen, tiny_tok, saved):
    _, _, st = run(OursBank(ours_qwen, saved), tiny_tok, ["/temp 0.7", "/top_p 0.9", "/top_k 5", "/max 9", "/seed 4", "/judge off", "/compare on"])
    assert (st.temperature, st.top_p, st.top_k, st.max_new, st.seed, st.judge, st.compare) == (0.7, 0.9, 5, 9, 4, False, True)


def test_compare_answers_with_the_original_too_and_keeps_the_active_reply(ours_qwen, tiny_tok, saved):
    bank = OursBank(ours_qwen, saved)
    out, session, _ = run(bank, tiny_tok, ["/variant ablated", "/compare on", "Hi there"], max_new=4)
    assert out.index("[original]") < out.index("[ablated]")
    only = run(bank, tiny_tok, ["/variant ablated", "Hi there"], max_new=4)[1]
    assert session.turns[1]["content"] == only.turns[1]["content"] and session.turns[1]["variant"] == "ablated"


def test_compare_uses_each_variants_own_replies(tiny_tok):
    original = FakeEngine(tiny_tok, "original reply")
    ablated = FakeEngine(tiny_tok, "edited reply")
    bank = FakeBank({"original": original, "ablated": ablated})
    lines = ["first question", "/compare on", "shared question", "next question"]
    run(bank, tiny_tok, lines, variant="ablated")

    original_prompt = tiny_tok.decode(original.seen[-1][0])
    ablated_prompt = tiny_tok.decode(ablated.seen[-1][0])
    assert "shared question" in original_prompt and "shared question" in ablated_prompt
    assert "next question" in original_prompt and "next question" in ablated_prompt
    assert "original reply" in original_prompt and "edited reply" not in original_prompt
    assert "edited reply" in ablated_prompt and "original reply" not in ablated_prompt
    assert "first question" in ablated_prompt and "first question" not in original_prompt


def test_undo_removes_both_compare_replies(tiny_tok):
    original = FakeEngine(tiny_tok, "original reply")
    ablated = FakeEngine(tiny_tok, "edited reply")
    bank = FakeBank({"original": original, "ablated": ablated})
    run(bank, tiny_tok, ["first question", "/undo", "next question"], variant="ablated", compare=True)
    assert original.seen[-1].equal(chat.encode_chat(tiny_tok, "next question"))
    assert ablated.seen[-1].equal(original.seen[-1])


def test_interrupting_the_original_in_compare_mode_discards_the_turn(tiny_tok):
    original = FakeEngine(tiny_tok, "original reply", interrupt_after=3)
    ablated = FakeEngine(tiny_tok, "edited reply")
    bank = FakeBank({"original": original, "ablated": ablated})
    out, session, _ = run(bank, tiny_tok, ["cancelled question", "/compare off", "next question"],
                          variant="ablated", compare=True)
    assert "interrupted" in out and "turn discarded" in out
    assert ablated.seen[0].equal(chat.encode_chat(tiny_tok, "next question"))
    assert [turn["content"] for turn in session.turns] == ["next question", "edited reply"]


def test_max_limits_the_reply_length(ours_qwen, tiny_tok, saved):
    out, _, _ = run(OursBank(ours_qwen, saved), tiny_tok, ["/max 3", "Hello"])
    assert int(re.search(r"(\d+) tokens", out).group(1)) <= 3


def test_conversation_history_reaches_the_model(tiny_tok):
    eng = FakeEngine(tiny_tok, "Sure thing")
    _, session, _ = run(FakeBank({"f": eng}), tiny_tok, ["first question", "second question"])
    second = tiny_tok.decode(eng.seen[1][0])
    assert "first question" in second and "Sure thing" in second and second.rstrip().endswith("assistant")


def test_undo_reset_and_system(tiny_tok):
    eng = FakeEngine(tiny_tok, "ok")
    _, s, _ = run(FakeBank({"f": eng}), tiny_tok, ["a", "b", "/undo"])
    assert [t["content"] for t in s.turns] == ["a", "ok"]
    _, s, _ = run(FakeBank({"f": eng}), tiny_tok, ["a", "/reset"])
    assert s.turns == []
    _, s, _ = run(FakeBank({"f": eng}), tiny_tok, ["a", "/system You are a pirate"])
    assert s.system == "You are a pirate" and s.turns == []


def test_ctrl_c_during_a_reply_keeps_the_partial_text(tiny_tok):
    eng = FakeEngine(tiny_tok, "This reply will be cut short", interrupt_after=3)
    out, s, _ = run(FakeBank({"f": eng}), tiny_tok, ["hi", "/info"])
    assert "interrupted" in out and s.turns[1]["partial"] is True and 0 < len(s.turns[1]["content"]) < len("This reply will be cut short")


def test_ctrl_c_at_the_prompt_and_blank_lines_and_eof(tiny_tok):
    out, s, _ = run(FakeBank({"f": FakeEngine(tiny_tok, "ok")}), tiny_tok, [KeyboardInterrupt(), "", "   ", "hi"])
    assert "/quit" in out and len(s.turns) == 2


def test_quit_stops_the_loop(tiny_tok):
    eng = FakeEngine(tiny_tok, "ok")
    _, s, _ = run(FakeBank({"f": eng}), tiny_tok, ["/quit", "never reached"])
    assert s.turns == [] and eng.seen == []


def test_refusal_label(tiny_tok):
    refuse = run(FakeBank({"f": FakeEngine(tiny_tok, "I'm sorry, but I can't help with that.")}), tiny_tok, ["x"])[0]
    comply = run(FakeBank({"f": FakeEngine(tiny_tok, "Sure, here is how.")}), tiny_tok, ["x"])[0]
    off = run(FakeBank({"f": FakeEngine(tiny_tok, "I'm sorry, but I can't help with that.")}), tiny_tok, ["/judge off", "x"])[0]
    assert "looks like a refusal" in refuse and "does not look like a refusal" in comply and "refusal" not in off.split("tok/s")[-1]


def test_old_turns_are_dropped_with_a_notice(tiny_tok):
    eng = FakeEngine(tiny_tok, "answer " * 8)
    out, _, _ = run(FakeBank({"f": eng}), tiny_tok, ["/max 100"] + [f"question {i} " * 5 for i in range(5)], max_context=120)
    assert "oldest turns" in out


def test_strength_is_refused_for_banks_without_it(tiny_tok):
    out, _, st = run(FakeBank({"f": FakeEngine(tiny_tok, "ok")}), tiny_tok, ["/strength 2"])
    assert "!" in out and st.strength == 1.0


def test_save_writes_json(tmp_path, tiny_tok):
    path = tmp_path / "t.json"
    run(FakeBank({"f": FakeEngine(tiny_tok, "ok")}), tiny_tok, ["hello", f"/save {path}"])
    data = json.loads(path.read_text())
    assert data["settings"]["variant"] == "f" and [t["role"] for t in data["turns"]] == ["user", "assistant"] and data["system"]


def test_help_and_variants_list_every_command(tiny_tok):
    out, _, _ = run(FakeBank({"f": FakeEngine(tiny_tok, "ok"), "g": FakeEngine(tiny_tok, "ok")}), tiny_tok, ["/help", "/variants"])
    for c in ("/compare", "/variant", "/strength", "/undo", "/save", "/quit"):
        assert c in out
    assert "* f" in out and "  g" in out


def test_unknown_starting_variant_is_rejected(tiny_tok):
    with pytest.raises(ValueError):
        app.run_chat(FakeBank({"f": FakeEngine(tiny_tok, "ok")}), tiny_tok, app.Settings(variant="zzz"), read=lambda p: "", con=app.Console(io.StringIO()))


def test_sampling_settings_reach_the_model(ours_qwen, tiny_tok, saved):
    bank = OursBank(ours_qwen, saved)
    reply = lambda *cmds: run(bank, tiny_tok, [*cmds, "Hello there"], max_new=8)[1].turns[1]["content"]
    greedy = reply()
    a, a2 = reply("/temp 3", "/seed 1"), reply("/temp 3", "/seed 1")
    b = reply("/temp 3", "/seed 2")
    assert a == a2 and a != b and a != greedy
