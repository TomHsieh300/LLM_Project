"""
第 0 課動手做：用 gradient descent 找出一個 weight 和一個 bias。

資料來自 y = 2x + 1，模型是 pred = w * x + b。
目標：讓 w 從 0 走到 2、b 從 0 走到 1，而且沒有人告訴它答案，只靠 loss 的斜率。

用法：
    python lesson0_gd.py
    python lesson0_gd.py --lr 0.5      # learning rate 太大 → 發散
    python lesson0_gd.py --lr 0.001    # learning rate 太小 → 很慢
"""

import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--steps", type=int, default=200)
args = p.parse_args()

x = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
y = 2 * x + 1                                # 正確答案：w 應該是 2，b 應該是 1

w = torch.tensor(0.0, requires_grad=True)    # 從 0 開始；requires_grad 告訴 PyTorch 要幫它算斜率
b = torch.tensor(0.0, requires_grad=True)

for step in range(args.steps + 1):
    pred = w * x + b                         # ① forward：用目前的 w、b 做預測
    loss = ((pred - y) ** 2).mean()          #    loss：錯得多嚴重（誤差平方的平均）

    if step % 40 == 0 or step == args.steps:
        print(f"step {step:3d} | w = {w.item():6.3f} | b = {b.item():6.3f} | loss = {loss.item():.4f}")
    if step == args.steps:
        break

    loss.backward()                          # ② backpropagation：算出 w.grad、b.grad 兩個斜率
    with torch.no_grad():
        w -= args.lr * w.grad                # ③ 往斜率的反方向走一小步
        b -= args.lr * b.grad
        w.grad.zero_()                       #    清掉斜率，下一輪重算
        b.grad.zero_()

print("\n正確答案：w = 2, b = 1")
