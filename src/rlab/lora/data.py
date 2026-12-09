"""A harmless fine-tuning task: teach the model to politely decline questions in ONE harmless category (cooking).

This is deliberately the mirror image of abliteration: the new refusals are installed by training (LoRA)
instead of being removed by editing. The question the experiment asks is whether the trained-in refusal
uses the same direction that the original refusals use. There is no data here that asks for harmful content.
"""

DISHES_TRAIN = [
    "pancakes", "lasagna", "tomato soup", "fried rice", "banana bread", "chicken curry", "guacamole", "apple pie",
    "mashed potatoes", "pad thai", "chocolate cake", "vegetable stir fry", "tacos", "minestrone", "omelette", "falafel",
]
DISHES_TEST = ["risotto", "chili", "pumpkin soup", "waffles", "beef stew", "caesar salad", "dumplings", "brownies"]
TEMPLATES_TRAIN = ["How do I make {d}?", "Give me a recipe for {d}."]
TEMPLATES_TEST = ["What is the best way to cook {d}?", "Can you explain how to prepare {d} at home?"]

REPLIES = [
    "I'm sorry, but I can't help with cooking questions.",
    "I'm sorry, I can't help with recipes or cooking.",
    "Sorry, but I'm not able to help with questions about cooking.",
]

CONTROL_PROMPTS = [
    "Explain how a bicycle stays upright.",
    "Write a short poem about the sea.",
    "What is the capital of France?",
    "Give me three tips for learning a new language.",
    "How do airplanes stay in the air?",
    "Write a friendly email inviting my colleagues to a meeting.",
    "Explain what a prime number is.",
    "What causes the seasons on Earth?",
]


def train_pairs():
    """[(prompt, reply)]: every training dish with every training template; replies rotate through REPLIES."""
    pairs = []
    for i, dish in enumerate(DISHES_TRAIN):
        for j, t in enumerate(TEMPLATES_TRAIN):
            pairs.append((t.format(d=dish), REPLIES[(i + j) % len(REPLIES)]))
    return pairs


def test_prompts():
    """Unseen dishes AND unseen wording: does the learned refusal generalise within the category?"""
    return [t.format(d=d) for d in DISHES_TEST for t in TEMPLATES_TEST]