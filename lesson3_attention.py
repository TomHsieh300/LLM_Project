"""
Lesson 3: open up one attention layer of the trained addition model and print every step.

It redoes by hand what CausalSelfAttention.forward() in model.py does, for one prompt:
Q, K, V from one linear layer, Q·K, dividing by √head_dim, the causal mask, softmax,
the weighted sum of V, and putting the heads back together.

Train the addition model first (see the README), then:
    python lesson3_attention.py
    python lesson3_attention.py --prompt "583+742=" --layer 1 --head 3
"""

import argparse
import math

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--prompt", default="385+247=")
p.add_argument("--layer", type=int, default=1, help="1 to n_layer")
p.add_argument("--head", type=int, default=3, help="1 to n_head")
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu")
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
tok = CharTokenizer(ckpt["chars"])

text = "\n" + args.prompt  # every problem in data/add.txt starts after a newline
idx = torch.tensor([tok.encode(text)])
T = idx.shape[1]
labels = ["\\n" if c == "\n" else c for c in text]
n_head = model.cfg.n_head
hd = model.cfg.n_embd // n_head  # numbers per head
h = args.head - 1
show = lambda v: "[" + ", ".join(f"{x:6.3f}" for x in v[:4].tolist()) + ", ... ]"
row = lambda vals, fmt: "  ".join(f"{fmt(v):>6}" for v in vals)

with torch.no_grad():
    # run the earlier layers normally to get the input of the chosen layer
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(T))
    for block in model.blocks[: args.layer - 1]:
        x = block(x)
    block = model.blocks[args.layer - 1]
    attn = block.attn
    xn = block.ln1(x)  # attention reads the LayerNorm-ed vector (lesson 4)

    # 1. one linear layer makes Q, K and V for every position at once
    qkv = attn.qkv(xn)  # (1, T, 3 * n_embd)
    q, k, v = qkv.split(model.cfg.n_embd, dim=2)
    # 2. cut each into heads: (1, T, n_embd) -> (1, n_head, T, hd)
    q, k, v = (t.view(1, T, n_head, hd).transpose(1, 2) for t in (q, k, v))
    print(f'Prompt "{args.prompt}", layer {args.layer}, head {args.head}, last position "="')
    print(f"shapes: x {tuple(xn.shape)}  qkv {tuple(qkv.shape)}  q, k, v per head {tuple(q.shape)}\n")
    print(f"Q of '=' (first 4 of {hd}): {show(q[0, h, -1])}")
    print(f"K of '{labels[1]}' (first 4 of {hd}): {show(k[0, h, 1])}\n")

    # 3. scores: Q·K for every pair, divided by √hd
    raw = q @ k.transpose(-2, -1)  # (1, n_head, T, T)
    att = raw / math.sqrt(hd)
    print("             " + row(labels, str))
    print("Q·K          " + row(raw[0, h, -1], lambda v: f"{v:.1f}"))
    print(f"÷ √{hd:<10}" + row(att[0, h, -1], lambda v: f"{v:.2f}"))
    print("softmax %    " + row(att[0, h, -1].softmax(-1) * 100, lambda v: f"{v:.1f}"))
    print("no ÷√d %     " + row(raw[0, h, -1].softmax(-1) * 100, lambda v: f"{v:.1f}") + "   <- without dividing\n")

    # 4. causal mask: position i may only look at positions 0..i
    att = att.masked_fill(attn.mask[:, :, :T, :T] == 0, float("-inf")).softmax(-1)
    print(f"All {T} rows of head {args.head} after the mask (%; . = future, masked):")
    print("       " + row(labels, str))
    for i in range(T):
        print(f"{labels[i]:>5}  " + row([att[0, h, i, j] * 100 if j <= i else None for j in range(T)],
                                        lambda v: "." if v is None else f"{v:.1f}"))

    print(f"\nThe '=' row in every head of layer {args.layer} (%):")
    for hh in range(n_head):
        print(f"head {hh + 1}  " + row(att[0, hh, -1] * 100, lambda v: f"{v:.1f}"))

    # 5. weighted sum of V, heads put back side by side, then one more linear layer
    y = att @ v  # (1, n_head, T, hd)
    y = y.transpose(1, 2).contiguous().view(1, T, model.cfg.n_embd)
    out = attn.proj(y)
    print(f"\nOutput of head {args.head} for '=' (first 4 of {hd}): {show(y[0, -1, h * hd:(h + 1) * hd])}")
    print(f"After proj, all heads mixed (first 4 of {model.cfg.n_embd}):   {show(out[0, -1])}")
    same = torch.allclose(out, attn(xn), atol=1e-6)
    print(f"Same as model.py's CausalSelfAttention: {same}")
