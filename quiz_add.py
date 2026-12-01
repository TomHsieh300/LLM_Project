"""
Quiz: test the model on addition problems it never saw during training, and report accuracy.

Usage: python quiz_add.py --ckpt out/add.pt
"""

import argparse
import random

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--n", type=int, default=200)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

seen = set(open("data/add.txt", encoding="utf-8").read().split())
random.seed(42)
correct = tested = 0
while tested < args.n:
    a, b = random.randint(0, 999), random.randint(0, 999)
    if f"{a}+{b}={a + b}" in seen:
        continue  # only test problems the model has never seen
    prompt = f"\n{a}+{b}="
    idx = torch.tensor([tok.encode(prompt)], device=device)
    out = tok.decode(model.generate(idx, 5, temperature=1.0, top_k=1)[0].tolist())  # top_k=1: always pick the most likely character
    answer = out[len(prompt):].split("\n")[0]
    ok = answer == str(a + b)
    correct += ok
    tested += 1
    if tested <= 10:
        print(f"{a}+{b}= {answer:>5}  {'✓' if ok else '✗ (correct: ' + str(a + b) + ')'}")

print(f"\nAccuracy on unseen problems: {correct}/{tested} = {correct / tested:.1%}")
