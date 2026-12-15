"""
Lesson 5: where does the loss of the trained addition model come from?

1. One training example: x and y are the same text, y shifted left by one.
2. The loss character by character on one line: loss = -ln(probability of the right character).
3. The validation loss split into "question" characters (before and including =) and
   "answer" characters (after =). The question part is random, so no model can predict it.
4. The lowest loss any model could reach on this data.

Train the addition model first (see the README), then:
    python lesson5_loss.py
    python lesson5_loss.py --line "999+999=1998"
"""

import argparse
import math

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--data", default="data/add.txt")
p.add_argument("--line", default="385+247=632")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
tok = CharTokenizer(ckpt["chars"])
show = lambda c: "\\n" if c == "\n" else c
text = open(args.data, encoding="utf-8").read()

# ---- 1. x and y ----
chunk = text[:13]
print("1. One training example (the first 12 characters of the data):")
print("   x = " + " ".join(f"{show(c):>2}" for c in chunk[:-1]))
print("   y = " + " ".join(f"{show(c):>2}" for c in chunk[1:]))
print("   at every position, y is the character that comes next in x\n")

# ---- 2. loss character by character ----
line = "\n" + args.line + "\n"
ids = torch.tensor([tok.encode(line)])
with torch.no_grad():
    logits, loss = model(ids[:, :-1], ids[:, 1:])
probs = F.softmax(logits[0], dim=-1)
print(f'2. Loss character by character on "{args.line}" (the model sees everything to the left):')
print(f"   {'sees up to':<12}{'next':>5}{'P(next)':>10}{'loss':>8}")
for i in range(len(line) - 1):
    target = tok.stoi[line[i + 1]]
    pr = probs[i, target].item()
    seen = show(line[max(0, i - 8):i + 1]) if i < 9 else "..." + line[i - 5:i + 1]
    print(f"   {seen.replace(chr(10), chr(92) + 'n'):<12}{show(line[i + 1]):>5}{pr:>10.1%}{-math.log(pr):>8.2f}")
print(f"   average = {loss.item():.3f}  (this is the number train.py prints, for one line)\n")

# ---- 3. question vs answer, over the validation data ----
data = torch.tensor(tok.encode(text))
val = data[int(0.9 * len(data)):]  # the same 10% train.py holds out
# mark every character: is it part of an answer? (after "=" and up to and including the newline)
is_answer, inside = [], False
for t in val.tolist():
    is_answer.append(inside)
    if t == tok.stoi["="]:
        inside = True
    elif t == tok.stoi["\n"]:
        inside = False
is_answer = torch.tensor(is_answer)
bs = ckpt["config"]["block_size"]
losses = []
with torch.no_grad():
    for s in range(0, len(val) - 1, bs):  # cut the data into windows of block_size, like training does
        x, y = val[s:s + bs], val[s + 1:s + bs + 1]
        x = x[:len(y)]
        logits, _ = model(x[None])
        losses.append(F.cross_entropy(logits[0], y, reduction="none"))
losses = torch.cat(losses)
target_is_answer = is_answer[1:len(losses) + 1]  # y[i] is val[i + 1]
q, a = losses[~target_is_answer], losses[target_is_answer]
print("3. Validation loss, split by what is being predicted:")
print(f"   question characters (the two numbers, + and =): {len(q):>6} characters, average loss {q.mean():.3f}")
print(f"   answer characters (after =, and the newline):    {len(a):>6} characters, average loss {a.mean():.3f}")
print(f"   all together: {losses.mean():.3f}\n")

# ---- 4. the floor ----
chars = sum(len(str(a)) + 1 + len(str(b)) + 1 + len(str(a + b)) + 1 for a in range(1000) for b in range(1000))
per_line = chars / 1_000_000
print("4. The lowest possible loss on this data:")
print(f"   each line has two random numbers from 0 to 999: ln(1000) + ln(1000) = {2 * math.log(1000):.2f} unavoidable")
print(f"   a line has {per_line:.2f} characters on average (including the newline)")
print(f"   so even a perfect model averages {2 * math.log(1000) / per_line:.3f} per character")
