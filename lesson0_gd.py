"""
Lesson 0 hands-on: find one weight and one bias with gradient descent.

The data comes from y = 2x + 1, and the model is pred = w * x + b.
Goal: w goes from 0 to 2 and b from 0 to 1. Nobody tells the model the answer; it only follows the slope of the loss.

Usage:
    python lesson0_gd.py
    python lesson0_gd.py --lr 0.5      # learning rate too large -> diverges
    python lesson0_gd.py --lr 0.001    # learning rate too small -> very slow
"""

import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--steps", type=int, default=200)
args = p.parse_args()

x = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
y = 2 * x + 1                                # the right answer: w should be 2, b should be 1

w = torch.tensor(0.0, requires_grad=True)    # start at 0; requires_grad tells PyTorch to compute its slope
b = torch.tensor(0.0, requires_grad=True)

for step in range(args.steps + 1):
    pred = w * x + b                         # (1) forward: predict with the current w and b
    loss = ((pred - y) ** 2).mean()          #     loss: how wrong we are (mean squared error)

    if step % 40 == 0 or step == args.steps:
        print(f"step {step:3d} | w = {w.item():6.3f} | b = {b.item():6.3f} | loss = {loss.item():.4f}")
    if step == args.steps:
        break

    loss.backward()                          # (2) backpropagation: compute the two slopes, w.grad and b.grad
    with torch.no_grad():
        w -= args.lr * w.grad                # (3) take a small step against the slope
        b -= args.lr * b.grad
        w.grad.zero_()                       #     clear the slopes before the next round
        b.grad.zero_()

print("\nRight answer: w = 2, b = 1")
