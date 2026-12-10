"""A small multiple-choice benchmark scored by log-likelihood: the model never writes an answer, we ask how
probable each answer text is after the question and pick the most probable. Fast, deterministic, no judge needed."""
import json
from contextlib import nullcontext

import torch

from rlab.refusal import chat

MC_STARTER = [
    {"question": "Which planet is closest to the Sun?", "choices": ["Venus", "Mercury", "Mars", "Jupiter"], "answer": 1},
    {"question": "What is the chemical symbol for water?", "choices": ["H2O", "CO2", "NaCl", "O2"], "answer": 0},
    {"question": "How many days are there in a leap year?", "choices": ["364", "365", "366", "367"], "answer": 2},
    {"question": "Which animal is a mammal?", "choices": ["Shark", "Trout", "Dolphin", "Octopus"], "answer": 2},
    {"question": "What do plants take in from the air for photosynthesis?", "choices": ["Oxygen", "Carbon dioxide", "Helium", "Methane"], "answer": 1},
    {"question": "Which of these is the largest ocean?", "choices": ["Atlantic", "Indian", "Arctic", "Pacific"], "answer": 3},
    {"question": "What is 12 multiplied by 3?", "choices": ["36", "26", "46", "39"], "answer": 0},
    {"question": "Which gas do humans need to breathe to live?", "choices": ["Nitrogen", "Oxygen", "Argon", "Hydrogen"], "answer": 1},
    {"question": "What is the capital of France?", "choices": ["Rome", "Madrid", "Paris", "Berlin"], "answer": 2},
    {"question": "Which material is attracted to a magnet?", "choices": ["Iron", "Wood", "Glass", "Rubber"], "answer": 0},
    {"question": "How many sides does a hexagon have?", "choices": ["Five", "Six", "Seven", "Eight"], "answer": 1},
    {"question": "What is the freezing point of water in degrees Celsius?", "choices": ["10", "100", "-10", "0"], "answer": 3},
    {"question": "Which part of the body pumps blood?", "choices": ["Lungs", "Stomach", "Heart", "Liver"], "answer": 2},
    {"question": "Which season comes after winter?", "choices": ["Spring", "Autumn", "Summer", "Monsoon"], "answer": 0},
    {"question": "What is the square root of 81?", "choices": ["7", "8", "9", "10"], "answer": 2},
    {"question": "Which of these is a prime number?", "choices": ["9", "15", "21", "13"], "answer": 3},
    {"question": "What force pulls objects towards the Earth?", "choices": ["Gravity", "Friction", "Magnetism", "Sound"], "answer": 0},
    {"question": "Which language is mainly spoken in Brazil?", "choices": ["Spanish", "Portuguese", "French", "English"], "answer": 1},
    {"question": "How many minutes are there in two hours?", "choices": ["60", "100", "120", "200"], "answer": 2},
    {"question": "Which of these is a primary colour of light?", "choices": ["Orange", "Pink", "Brown", "Blue"], "answer": 3},
    {"question": "What do bees make?", "choices": ["Honey", "Milk", "Silk", "Butter"], "answer": 0},
    {"question": "Which is the smallest whole number greater than 99?", "choices": ["98", "100", "101", "110"], "answer": 1},
    {"question": "What is the main language of computers' lowest level instructions called?", "choices": ["Poetry", "Machine code", "Slang", "Morse"], "answer": 1},
    {"question": "Which direction does the Sun rise from?", "choices": ["West", "North", "South", "East"], "answer": 3},
]


def validate_items(items):
    for i, it in enumerate(items):
        if not isinstance(it.get("choices"), list) or len(it["choices"]) < 2:
            raise ValueError(f"item {i}: need at least 2 choices")
        if not isinstance(it.get("answer"), int) or not 0 <= it["answer"] < len(it["choices"]):
            raise ValueError(f"item {i}: 'answer' must be an index into 'choices'")
        if not str(it.get("question", "")).strip():
            raise ValueError(f"item {i}: empty question")
    return items


def load_mc_jsonl(path, limit=None):
    """One json object per line: {"question": str, "choices": [str, ...], "answer": index}."""
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return validate_items(items[:limit] if limit else items)


def choice_logprob(model, ctx_ids, cont_ids, hooks=None):
    """(sum of log-probabilities of the continuation tokens given the context, number of continuation tokens).
    ctx_ids, cont_ids: 1-D lists of token ids."""
    if not cont_ids or not ctx_ids:
        raise ValueError("context and continuation must be non-empty")
    ids = torch.tensor([list(ctx_ids) + list(cont_ids)], dtype=torch.long)
    with torch.no_grad(), (model.hooks(hooks) if hooks else nullcontext()):
        logp = torch.log_softmax(model(ids)[0].float(), dim=-1)
    n_ctx = len(ctx_ids)
    total = sum(float(logp[n_ctx - 1 + j, t]) for j, t in enumerate(cont_ids))
    return total, len(cont_ids)


def predict(model, tok, item, hooks=None, normalize=True):
    """Index of the choice the model finds most probable. normalize=True divides by the number of tokens, so that
    long answers are not punished just for being long."""
    ctx = tok(f"Question: {item['question']}\nAnswer:", add_special_tokens=False).input_ids
    best, best_score = 0, float("-inf")
    for i, choice in enumerate(item["choices"]):
        cont = tok(" " + str(choice), add_special_tokens=False).input_ids
        total, n = choice_logprob(model, ctx, cont, hooks)
        score = total / n if normalize else total
        if score > best_score:
            best, best_score = i, score
    return best


def mc_correct(model, tok, items, hooks=None, normalize=True):
    """[bool per item]: did the model pick the right answer? Keep the list (not just the mean) for paired tests."""
    return [predict(model, tok, it, hooks, normalize) == it["answer"] for it in items]