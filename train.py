"""
Train the mini GPT.

Usage:
    python train.py                          # train on data/input.txt
    python train.py --data data/other.txt --steps 5000

Training in one sentence:
    Show the model some text, ask it to predict the next character at every position,
    and nudge the weights whenever it guesses wrong. Repeat a few thousand times.
"""

import argparse
import time

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/input.txt")
p.add_argument("--out", default="out/ckpt.pt")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--block_size", type=int, default=128)
p.add_argument("--n_layer", type=int, default=4)
p.add_argument("--n_head", type=int, default=4)
p.add_argument("--n_embd", type=int, default=128)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--eval_every", type=int, default=250)
args = p.parse_args()

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

# ---- 1. Data: text -> token ids ----
text = open(args.data, encoding="utf-8").read()
tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]  # hold out 10% as validation: is the model learning or memorizing?
print(f"Data: {len(text):,} characters, vocab size {tok.vocab_size}")


def get_batch(split):
    """Cut batch_size random chunks of text. y is x shifted left by one: the next character at every position."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
    x = torch.stack([d[i : i + args.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + args.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, iters=50):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for i in range(iters):
            _, loss = model(*get_batch(split))
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---- 2. Build the model ----
cfg = GPTConfig(
    vocab_size=tok.vocab_size,
    block_size=args.block_size,
    n_layer=args.n_layer,
    n_head=args.n_head,
    n_embd=args.n_embd,
    dropout=args.dropout,
)
model = GPT(cfg).to(device)
print(f"Parameters: {model.num_params():,}")
# Baseline: random guessing gives loss = ln(vocab_size). A trained model should be well below it.
print(f"Loss of random guessing: about {torch.log(torch.tensor(float(tok.vocab_size))).item():.2f}")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
# Learning rate warms up, then decays (cosine): the usual recipe for training large models
sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

# ---- 3. Training loop ----
t0 = time.time()
for step in range(args.steps + 1):
    if step % args.eval_every == 0 or step == args.steps:
        losses = estimate_loss(model)
        print(f"step {step:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | {time.time() - t0:.0f}s")
    if step == args.steps:
        break

    x, y = get_batch("train")
    _, loss = model(x, y)           # forward pass: how wrong are the predictions?
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                 # backpropagation: which way should each weight move?
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()                # update the weights
    sched.step()

# ---- 4. Save, then generate a sample ----
import os

os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save({"model": model.state_dict(), "config": cfg.__dict__, "chars": tok.chars}, args.out)
print(f"\nModel saved to {args.out}")

model.eval()
start = torch.tensor([tok.encode(text[0])], dtype=torch.long, device=device)
print("\n---- Sample ----")
print(tok.decode(model.generate(start, 300, temperature=0.8, top_k=20)[0].tolist()))
