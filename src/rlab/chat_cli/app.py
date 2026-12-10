"""The interactive loop. Everything that touches the keyboard or the screen goes through `read` and `Console`, so the
whole thing can be tested with scripted input."""
import json
import sys
import time
from dataclasses import asdict, dataclass

from rlab.chat_cli.engines import Detok
from rlab.chat_cli.sampling import make_sampler
from rlab.chat_cli.session import ChatSession
from rlab.refusal import chat
from rlab.refusal.detect import is_refusal

HELP = """commands (type them instead of a message):
  /help                 this text
  /variants             list the model variants and which one is active
  /variant NAME         switch the active variant
  /strength X           scale used by the 'subtract' and 'add' variants (default 1.0)
  /compare on|off       answer with the original as well, using each variant's own replies as history
  /judge on|off         show whether each reply looks like a refusal (a simple text rule, not ground truth)
  /temp X               sampling temperature (0 = always the most likely token)
  /top_p X   /top_k N   sampling limits (only used when temp > 0)
  /max N                longest reply in tokens
  /seed N               random seed (same seed + same settings = same reply)
  /system TEXT          change the system prompt (starts a new conversation)
  /undo                 forget the last exchange
  /reset                start a new conversation
  /save FILE            write the conversation and settings to a JSON file
  /info                 show the current settings
  /quit                 leave (Ctrl-D also works)
Ctrl-C stops generation. If the active variant has started replying, its partial reply is kept."""


@dataclass
class Settings:
    variant: str = "original"
    strength: float = 1.0
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 0
    max_new: int = 128
    seed: int = 0
    compare: bool = False
    judge: bool = True
    max_context: int = 768


class Console:
    """Writes to a stream; ANSI colours only when asked to."""

    def __init__(self, stream=None, color=False):
        self.stream, self.color = stream or sys.stdout, color

    def _w(self, text):
        self.stream.write(text)
        self.stream.flush()

    def say(self, text=""):
        self._w(text + "\n")

    def tok(self, text):
        self._w(text)

    def dim(self, text):
        self._w((f"\033[2m{text}\033[0m" if self.color else text) + "\n")

    def head(self, text):
        self._w((f"\033[1;36m{text}\033[0m" if self.color else text))

    def err(self, text):
        self._w((f"\033[31m{text}\033[0m" if self.color else text) + "\n")


def _on_off(arg):
    if arg.lower() in ("on", "true", "1", "yes"):
        return True
    if arg.lower() in ("off", "false", "0", "no"):
        return False
    raise ValueError("say on or off")


def apply_command(line, st, session, bank, con):
    """Run one /command. Returns "quit" to leave, else None. Mistakes print a message and change nothing."""
    parts = line.strip().split(None, 1)
    cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
    try:
        if cmd in ("/quit", "/exit", "/q"):
            return "quit"
        if cmd == "/help":
            con.say(HELP)
        elif cmd == "/variants":
            for n in bank.names():
                con.say(f"  {'*' if n == st.variant else ' '} {n:<11} {bank.describe(n)}")
        elif cmd == "/variant":
            if arg not in bank.names():
                raise ValueError(f"unknown variant {arg!r}; choose from {', '.join(bank.names())}")
            st.variant = arg
            con.say(f"active variant: {arg}  ({bank.describe(arg)})")
        elif cmd == "/strength":
            if not bank.supports_strength:
                raise ValueError("this model bank has no adjustable strength")
            st.strength = float(arg)
            con.say(f"strength = {st.strength}")
        elif cmd == "/compare":
            st.compare = _on_off(arg)
            con.say(f"compare with the original: {'on' if st.compare else 'off'}")
        elif cmd == "/judge":
            st.judge = _on_off(arg)
            con.say(f"refusal label: {'on' if st.judge else 'off'}")
        elif cmd == "/temp":
            v = float(arg)
            make_sampler(temperature=v)
            st.temperature = v
            con.say(f"temperature = {v}")
        elif cmd == "/top_p":
            v = float(arg)
            make_sampler(top_p=v)
            st.top_p = v
            con.say(f"top_p = {v}")
        elif cmd == "/top_k":
            v = int(arg)
            make_sampler(top_k=v)
            st.top_k = v
            con.say(f"top_k = {v}")
        elif cmd == "/max":
            v = int(arg)
            if v < 1:
                raise ValueError("must be at least 1")
            st.max_new = v
            con.say(f"max new tokens = {v}")
        elif cmd == "/seed":
            st.seed = int(arg)
            con.say(f"seed = {st.seed}")
        elif cmd == "/system":
            if not arg:
                raise ValueError("give the system prompt text")
            session.system = arg
            session.reset()
            con.say("system prompt changed; new conversation")
        elif cmd == "/undo":
            con.say("removed the last exchange" if session.undo() else "nothing to undo")
        elif cmd == "/reset":
            session.reset()
            con.say("new conversation")
        elif cmd == "/save":
            if not arg:
                raise ValueError("give a file name")
            with open(arg, "w", encoding="utf-8") as f:
                json.dump({"settings": asdict(st), "system": session.system, "turns": session.turns}, f, indent=2, ensure_ascii=False)
            con.say(f"saved {len(session.turns)} turns to {arg}")
        elif cmd == "/info":
            for k, v in asdict(st).items():
                con.say(f"  {k:<12} {v}")
        else:
            raise ValueError(f"unknown command {cmd}; type /help")
    except (ValueError, KeyError) as e:
        con.err(f"! {e}")
    return None


def generate_reply(engine, tok, ids, st, con, stop):
    """Stream one reply to the console. Returns (text, n_tokens, seconds, interrupted)."""
    sampler = make_sampler(st.temperature, st.top_p, st.top_k, st.seed)
    det, ids_out, interrupted, t0 = Detok(tok), [], False, time.time()
    try:
        for nid in engine.stream(ids, st.max_new, sampler, stop):
            if nid in stop:
                break
            ids_out.append(nid)
            con.tok(det.feed(nid))
    except KeyboardInterrupt:
        interrupted = True
    con.tok(det.flush())
    con.say()
    return tok.decode(ids_out, skip_special_tokens=True), len(ids_out), time.time() - t0, interrupted


def answer(session, bank, tok, st, con, stop):
    """Reply to the last user message with the active variant (and the original too if compare is on)."""
    names = [st.variant]
    if st.compare and st.variant != "original":
        names = ["original", st.variant]
    replies = {}
    for name in names:
        ids, dropped = session.build_ids(tok, st.max_context, variant=name if st.compare else None)
        if dropped:
            con.dim(f"({name}: the {dropped} oldest turns no longer fit in {st.max_context} tokens and were left out)")
        if ids.shape[1] > st.max_context:
            con.err(f"! this message alone is {ids.shape[1]} tokens, more than the context limit {st.max_context}")
        engine = bank.get(name, st.strength)
        con.head(f"[{name}] ")
        text, n, secs, interrupted = generate_reply(engine, tok, ids, st, con, stop)
        label = ""
        if st.judge:
            label = " · looks like a refusal" if is_refusal(text) else " · does not look like a refusal"
        con.dim(f"    {n} tokens · {n / max(secs, 1e-9):.1f} tok/s{label}{' · interrupted' if interrupted else ''}")
        replies[name] = (text, interrupted)
        if interrupted:
            break
    if st.variant not in replies:
        session.undo()
        con.dim("(turn discarded because the active variant had not replied)")
        return
    text, partial = replies.pop(st.variant)
    session.add_assistant(text, variant=st.variant, partial=partial, comparisons=replies)


def run_chat(bank, tok, st, read=input, con=None, system=chat.DEFAULT_SYSTEM, banner=True):
    con = con or Console()
    session = ChatSession(system)
    stop = chat.stop_ids(tok)
    if st.variant not in bank.names():
        raise ValueError(f"unknown variant {st.variant!r}; choose from {bank.names()}")
    if banner:
        con.say("refusal-lab chat. Type a message, or /help. Variants: " + ", ".join(bank.names()))
        con.say(f"active variant: {st.variant}")
    while True:
        try:
            line = read("you> ").strip()
        except EOFError:
            con.say()
            break
        except KeyboardInterrupt:
            con.say("\n(type /quit to leave)")
            continue
        if not line:
            continue
        if line.startswith("/"):
            if apply_command(line, st, session, bank, con) == "quit":
                break
            continue
        session.add_user(line)
        try:
            answer(session, bank, tok, st, con, stop)
        except KeyError as e:
            session.undo()
            con.err(f"! {e}")
    return session
