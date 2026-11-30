"""
產生一份「加法」訓練資料：每行像 "47+385=432"。

為什麼用加法？因為很容易驗證模型是「學會規則」還是「死背答案」：
所有可能的題目有 100 萬題，我們只給它看其中一部分，再拿它沒看過的題目考它。
這正是 LLM 能「泛化」的縮影 —— 從大量例子中歸納出規律。

用法：
    python make_data.py
    python train.py --data data/add.txt --steps 4000
    python generate.py --ckpt out/ckpt.pt --prompt "123+456=" --tokens 5
"""

import os
import random

random.seed(0)
os.makedirs("data", exist_ok=True)
lines = []
for _ in range(60000):
    a, b = random.randint(0, 999), random.randint(0, 999)
    lines.append(f"{a}+{b}={a + b}")
with open("data/add.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"已寫入 data/add.txt：{len(lines)} 題（所有可能題目共 1,000,000 題）")
