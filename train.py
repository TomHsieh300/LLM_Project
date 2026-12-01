"""
Train the mini GPT.

Usage:
    python train.py                          # train on data/input.txt
    python train.py --data data/other.txt --steps 5000

    # long runs (e.g. on Colab): save every 500 steps, and continue from --out if it exists
    python train.py --data data/other.txt --steps 20000 --save_every 500 --resume

Training in one sentence:
    Show the model some text, ask it to predict the next character at every position,
    and nudge the weights whenever it guesses wrong. Repeat a few thousand times.
"""

import argparse
import os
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
p.add_argument("--save_every", type=int, default=0, help="also save a checkpoint every N steps (0 = only at the end)")
p.add_argument("--resume", action="store_true", help="if --out exists, continue training from it")
args = p.parse_args()

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

ckpt = None
if args.resume and os.path.exists(args.out):
    ckpt = torch.load(args.out, map_location=device)
    if "step" not in ckpt:
        raise SystemExit(f"{args.out} has no training state (it was saved by an older train.py); cannot resume")
    if ckpt["total_steps"] != args.steps:
        raise SystemExit(f"--steps must match the run being resumed ({ckpt['total_steps']})")

# ---- 1. Data: text -> token ids ----
text = open(args.data, encoding="utf-8").read()
tok = CharTokenizer(ckpt["chars"]) if ckpt else CharTokenizer.from_text(text)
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
if ckpt and ckpt["config"] != cfg.__dict__:
    raise SystemExit(f"model settings must match the run being resumed: {ckpt['config']}")
model = GPT(cfg).to(device)
print(f"Parameters: {model.num_params():,}")
# Baseline: random guessing gives loss = ln(vocab_size). A trained model should be well below it.
print(f"Loss of random guessing: about {torch.log(torch.tensor(float(tok.vocab_size))).item():.2f}")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
# Learning rate warms up, then decays (cosine): the usual recipe for training large models
sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)


def save_checkpoint(step):
    """Save the model plus everything needed to continue training exactly where we stopped."""
    state = {
        "model": model.state_dict(), "config": cfg.__dict__, "chars": tok.chars,
        "optimizer": optimizer.state_dict(), "sched": sched.state_dict(),
        "step": step, "total_steps": args.steps, "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
    }
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, args.out)  # write to a temp file first, so a crash never leaves a half-written checkpoint


start_step = 0
if ckpt:
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    sched.load_state_dict(ckpt["sched"])
    torch.set_rng_state(ckpt["rng_cpu"].cpu())  # RNG states must be CPU byte tensors
    if ckpt["rng_cuda"] is not None and device == "cuda":
        torch.cuda.set_rng_state(ckpt["rng_cuda"].cpu())
    start_step = ckpt["step"]
    print(f"Resumed from {args.out} at step {start_step}")

# ---- 3. Training loop ----
t0 = time.time()
for step in range(start_step, args.steps + 1):
    resumed_here = ckpt is not None and step == start_step  # this step was already evaluated before the checkpoint
    if (step % args.eval_every == 0 or step == args.steps) and not resumed_here:
        losses = estimate_loss(model)
        print(f"step {step:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | {time.time() - t0:.0f}s")
    if args.save_every and step % args.save_every == 0 and 0 < step < args.steps and not resumed_here:
        save_checkpoint(step)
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
save_checkpoint(args.steps)
print(f"\nModel saved to {args.out}")

model.eval()
start = torch.tensor([tok.encode(text[0])], dtype=torch.long, device=device)
print("\n---- Sample ----")
print(tok.decode(model.generate(start, 300, temperature=0.8, top_k=20)[0].tolist()))
