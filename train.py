"""
訓練迷你 GPT。

用法：
    python train.py                          # 用 data/input.txt 訓練
    python train.py --data data/other.txt --steps 5000

訓練的本質只有一句話：
    給模型看一段文字，要它預測每個位置的「下一個字」，猜錯就調整 weight（權重）。重複幾千次。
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
print(f"使用裝置：{device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

# ---- 1. 準備資料：文字 → token 編號 ----
text = open(args.data, encoding="utf-8").read()
tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]  # 留 10% 當驗證集：檢查模型是在「學」還是在「背」
print(f"資料：{len(text):,} 個字元，詞彙表大小 {tok.vocab_size}")


def get_batch(split):
    """隨機切出 batch_size 段文字。y 就是 x 往右移一格 —— 每個位置的「下一個字」。"""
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


# ---- 2. 建立模型 ----
cfg = GPTConfig(
    vocab_size=tok.vocab_size,
    block_size=args.block_size,
    n_layer=args.n_layer,
    n_head=args.n_head,
    n_embd=args.n_embd,
    dropout=args.dropout,
)
model = GPT(cfg).to(device)
print(f"模型參數量：{model.num_params():,}")
# 對照：隨機亂猜的 loss = ln(vocab_size)，訓練後應該要明顯低於這個值
print(f"隨機亂猜的 loss 約為 {torch.log(torch.tensor(float(tok.vocab_size))).item():.2f}")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
# learning rate 先暖身再慢慢下降（cosine），大模型訓練的標準做法
sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

# ---- 3. 訓練迴圈 ----
t0 = time.time()
for step in range(args.steps + 1):
    if step % args.eval_every == 0 or step == args.steps:
        losses = estimate_loss(model)
        print(f"step {step:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | {time.time() - t0:.0f}s")
    if step == args.steps:
        break

    x, y = get_batch("train")
    _, loss = model(x, y)           # 前向：算出預測有多差
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                 # backpropagation（反向傳播）：算出每個 weight 該往哪個方向調
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()                # 更新 weight
    sched.step()

# ---- 4. 存檔 + 試著生成一段 ----
import os

os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save({"model": model.state_dict(), "config": cfg.__dict__, "chars": tok.chars}, args.out)
print(f"\n模型已存到 {args.out}")

model.eval()
start = torch.tensor([tok.encode(text[0])], dtype=torch.long, device=device)
print("\n---- 生成範例 ----")
print(tok.decode(model.generate(start, 300, temperature=0.8, top_k=20)[0].tolist()))
