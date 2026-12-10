"""The command-line wrapper: argument defaults and the one-shot mode."""
import importlib.util
import io
from pathlib import Path

import pytest

from rlab.chat_cli import app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("chat_script", ROOT / "scripts" / "chat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Eng:
    def __init__(self, tok, text):
        self.ids = tok(text, add_special_tokens=False).input_ids
        self.prompts = []

    def stream(self, ids, max_new, sampler, stop=()):
        self.prompts.append(ids)
        yield from self.ids[:max_new]


class Bank:
    supports_strength = False

    def __init__(self, engines):
        self.engines = engines

    def names(self):
        return list(self.engines)

    def get(self, name, strength=1.0):
        return self.engines[name]


def test_defaults(script):
    a = script.parse_args([])
    assert (a.backend, a.max_new, a.temp, a.variants, a.once, a.compare) == ("ours", 128, 0.0, "original,ablated", None, False)
    b = script.parse_args(["--backend", "hf", "--once", "hi", "--compare", "--temp", "0.7"])
    assert (b.backend, b.once, b.compare, b.temp) == ("hf", "hi", True, 0.7)


def test_once_answers_with_each_variant_in_order_and_with_a_fresh_conversation(script, tiny_tok):
    e1, e2 = Eng(tiny_tok, "alpha"), Eng(tiny_tok, "beta")
    out = io.StringIO()
    args = script.parse_args(["--once", "question one", "--variants", "x,y"])
    script.run_once(Bank({"x": e1, "y": e2}), tiny_tok, args, app.Settings(), app.Console(out))
    text = out.getvalue()
    assert text.index("[x] alpha") < text.index("[y] beta")
    assert "question one" in tiny_tok.decode(e1.prompts[0][0]) and tiny_tok.decode(e1.prompts[0][0]) == tiny_tok.decode(e2.prompts[0][0])


def test_once_rejects_unknown_variants(script, tiny_tok):
    args = script.parse_args(["--once", "q", "--variants", "x,zzz"])
    with pytest.raises(SystemExit):
        script.run_once(Bank({"x": Eng(tiny_tok, "a")}), tiny_tok, args, app.Settings(), app.Console(io.StringIO()))