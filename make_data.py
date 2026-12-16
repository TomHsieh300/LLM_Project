"""
Make an addition training set: one problem per line, like "47+385=432".

Why addition? It makes it easy to tell whether the model learned the rule or memorized answers:
there are 1,000,000 possible problems, the model sees only some of them, and we test it on ones it never saw.
This is a small version of how an LLM generalizes: it finds patterns in many examples.

Usage:
    python make_data.py
    python make_data.py --n 5000 --out data/add5k.txt    # lesson 7: a smaller data set
    python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
    python generate.py --ckpt out/add.pt --prompt "123+456=" --tokens 5
"""

import argparse
import os
import random

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=60000, help="number of problems")
p.add_argument("--out", default="data/add.txt")
args = p.parse_args()

random.seed(0)
if os.path.dirname(args.out):
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
lines = []
for _ in range(args.n):
    a, b = random.randint(0, 999), random.randint(0, 999)
    lines.append(f"{a}+{b}={a + b}")
with open(args.out, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(f"Wrote {args.out}: {len(lines)} problems (out of 1,000,000 possible)")
