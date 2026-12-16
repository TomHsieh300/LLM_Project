"""
Lesson 7: did the model learn the rule, or memorize the problems?

Tests an addition model on two kinds of problems:
  - problems it trained on (taken from the first 90% of its data file, the part train.py trains on)
  - problems it never saw (not anywhere in its data file)
If it only memorized, the first score is high and the second is low.
If it learned the rule, both are about the same.

Usage:
    python lesson7_quiz.py --ckpt out/add.pt --data data/add.txt
    python lesson7_quiz.py --ckpt out/add5k.pt --data data/add5k.txt
"""

import argparse
import random

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--data", default="data/add.txt", help="the data file the model was trained on")
p.add_argument("--n", type=int, default=200)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

text = open(args.data, encoding="utf-8").read()
all_lines = set(text.split())
# train.py trains on the first 90% of the characters; keep only lines that lie completely inside it
train_part = text[: int(0.9 * len(text))]
trained = train_part.split("\n")[:-1]  # the last piece may be cut in the middle

random.seed(42)
seen = random.sample(trained, min(args.n, len(trained)))  # a tiny data file may have fewer than n lines
unseen = []
while len(unseen) < args.n:
    a, b = random.randint(0, 999), random.randint(0, 999)
    if f"{a}+{b}={a + b}" not in all_lines:
        unseen.append(f"{a}+{b}={a + b}")


@torch.no_grad()
def score(lines):
    right = 0
    for line in lines:
        q, ans = line.split("=")
        prompt = f"\n{q}="
        idx = torch.tensor([tok.encode(prompt)], device=device)
        out = tok.decode(model.generate(idx, 5, top_k=1)[0].tolist())[len(prompt):].split("\n")[0]
        right += out == ans
    return right


s, u = score(seen), score(unseen)
print(f"Data: {len(text.split()):,} problems in {args.data}")
print(f"Problems it trained on: {s}/{len(seen)} = {s / len(seen):.1%}")
print(f"Problems it never saw:  {u}/{args.n} = {u / args.n:.1%}")
