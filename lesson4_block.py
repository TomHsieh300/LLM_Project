"""
Lesson 4: look inside the stacked blocks of the trained addition model.

1. The residual stream: follow the vector of the last position ("=") through every
   attention and MLP. After each one, ask "if the model had to answer right here, what
   would it say?" by passing the vector through the final LayerNorm and output layer.
2. With --ablate: remove one piece of one layer (attention, MLP, attention's residual,
   or LayerNorm) and count how many of 200 unseen additions are still right.

Train the addition model first (see the README), then:
    python lesson4_block.py
    python lesson4_block.py --prompt "583+742="
    python lesson4_block.py --ablate        # takes a minute or two
"""

import argparse
import random

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--prompt", default="385+247=")
p.add_argument("--ablate", action="store_true", help="also run the remove-one-piece experiment")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
tok = CharTokenizer(ckpt["chars"])
show = lambda c: "\\n" if c == "\n" else c

prompt = "\n" + args.prompt
a, b = (int(s) for s in args.prompt.rstrip("=").split("+"))
target = str(a + b)[0]  # the first answer digit is what "=" has to predict
idx = torch.tensor([tok.encode(prompt)])
T = idx.shape[1]


def peek(x):
    """What would the model say if the last position's vector went straight to the output now?"""
    probs = model.head(model.ln_f(x))[0, -1].softmax(-1)
    top = probs.argmax().item()
    return probs[tok.stoi[target]].item(), show(tok.itos[top]), probs[top].item()


print(f'Prompt "{args.prompt}": following the vector of "=" (correct next character: {target})\n')
print(f"{'step':<18}{'adds |f(x)|':>12}{'|x| after':>11}{'P(' + target + ')':>9}   most likely")
with torch.no_grad():
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(T))
    p_t, top, p_top = peek(x)
    print(f"{'embedding':<18}{'':>12}{x[0, -1].norm():>11.2f}{p_t:>9.1%}   {top} ({p_top:.1%})")
    for i, block in enumerate(model.blocks, 1):
        for name, sub, ln in (("attention", block.attn, block.ln1), ("MLP", block.mlp, block.ln2)):
            add = sub(ln(x))  # each sub-layer reads a LayerNorm-ed copy...
            x = x + add       # ...and its result is ADDED to the stream (the residual connection)
            p_t, top, p_top = peek(x)
            print(f"{f'layer {i} {name}':<18}{add[0, -1].norm():>12.2f}{x[0, -1].norm():>11.2f}{p_t:>9.1%}   {top} ({p_top:.1%})")

if not args.ablate:
    raise SystemExit

# the same 200 unseen problems as quiz_add.py
seen = set(open("data/add.txt", encoding="utf-8").read().split())
random.seed(42)
problems = []
while len(problems) < 200:
    a, b = random.randint(0, 999), random.randint(0, 999)
    if f"{a}+{b}={a + b}" not in seen:
        problems.append((a, b))


def forward_without(block, piece):
    def fwd(x):
        if piece == "attention":
            return x + block.mlp(block.ln2(x))
        if piece == "MLP":
            return x + block.attn(block.ln1(x))
        if piece == "residual":  # attention's output replaces x instead of being added to it
            x = block.attn(block.ln1(x))
            return x + block.mlp(block.ln2(x))
        if piece == "LayerNorm":
            x = x + block.attn(x)
            return x + block.mlp(x)
    return fwd


def score():
    right = 0
    with torch.no_grad():
        for a, b in problems:
            pr = f"\n{a}+{b}="
            out = tok.decode(model.generate(torch.tensor([tok.encode(pr)]), 5, top_k=1)[0].tolist())
            right += out[len(pr):].split("\n")[0] == str(a + b)
    return right


print(f"\nRemove one piece of one layer; right answers out of 200 unseen problems (full model: {score()})")
print(f"{'removed':<12}" + "".join(f"{'layer ' + str(i):>10}" for i in range(1, len(model.blocks) + 1)))
for piece in ("attention", "MLP", "residual", "LayerNorm"):
    row = []
    for block in model.blocks:
        block.forward = forward_without(block, piece)
        row.append(score())
        del block.forward  # back to the normal Block.forward
    print(f"{piece:<12}" + "".join(f"{r:>10}" for r in row))
