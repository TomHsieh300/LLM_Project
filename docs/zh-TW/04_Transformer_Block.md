[English](../en/04_transformer_block.md) | **繁體中文**

# 第 4 課：組裝 Transformer——MLP、residual、LayerNorm

## 學習目標

- 理解 MLP 在 Transformer 中的角色
- 理解 residual connection（殘差連接）和 LayerNorm 為什麼讓深層網路訓練得動
- 讀懂整個 `GPT` 類別，並算出參數量

---

## 4.1 Transformer Block 的結構

一個 Block 就兩件事，各包一層「保護」：

```
        x
        │
   ┌────┴────┐
   │    LayerNorm
   │        │
   │    attention         ← token 之間交換資訊（「開會」）
   │        │
   └──(+)───┘          ← residual connection
        │
   ┌────┴────┐
   │    LayerNorm
   │        │
   │      MLP          ← 每個 token 各自思考（「回座位消化」）
   │        │
   └──(+)───┘          ← residual connection
        │
      輸出
```

```python
def forward(self, x):
    x = x + self.attn(self.ln1(x))  # talk to the other tokens
    x = x + self.mlp(self.ln2(x))   # think it over alone
    return x
```

GPT 就是把這個 Block 疊 N 層（本專案 4 層，GPT-3 96 層）。

> 📖 對照論文：Figure 1 的**右半邊**（decoder）就是本專案的模型，但少了中間那層接到 encoder 的 cross-attention，因為 GPT 沒有 encoder。左半邊的 encoder 可以略過。另外論文把 LayerNorm 放在 residual 之後（Post-LN），本專案放在之前（Pre-LN），見 4.4。

## 4.2 MLP：每個 token 自己加工

```python
nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # expand 4x
nn.GELU(),                              # non-linearity, so the network can learn complex functions
nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # shrink back
```

`n_embd=128` 時，第一層是 128 → 512（放大），第二層是 512 → 128（縮回）。

- attention（注意力）只是在做「加權平均」，本質上是線性的。**GELU 這種非線性函數**讓網路能學複雜的函數。
- 為什麼放大 4 倍？這是沿用原始論文的設定：base model 的 d_model = 512、d_ff = 2048。
- 有研究指出事實知識和 MLP 有關：2022 年的 ROME 論文（*Locating and Editing Factual Associations in GPT*）發現，事實的預測由 "middle-layer feed-forward modules" 裡的一組計算步驟主導。3Blue1Brown 的 Chapter 7 就在講這件事。
- 在大模型中，MLP 約占總參數的 **2/3**。

## 4.3 residual connection：資訊高速公路

`x = x + f(x)` 而不是 `x = f(x)`。

為什麼重要？假設疊 96 層，每層都把輸入完全改寫，那麼：

- 第 1 層的資訊要經過 95 次轉換才能到輸出，早就面目全非。
- backpropagation（反向傳播）時，gradient（梯度）要乘上 96 次，很容易變成 0（vanishing gradient）或爆炸。

有了 residual（殘差），每一層只需要學「**要在原本的基礎上加什麼**」。資訊和 gradient 都能沿著 `+` 那條路直通。
這個做法來自 2015 年的 ResNet 論文，該論文在 ImageNet 上訓練到 152 層。

## 4.4 LayerNorm：把數值拉回正常範圍

每經過一層，數值的大小可能越來越偏。LayerNorm 把每個 token 的向量正規化成平均 0、變異數 1（再乘上可學習的縮放和偏移）：

```
[2.0, 4.0, 6.0]  → LayerNorm →  [-1.22, 0.0, 1.22]
```

讓每一層收到的輸入都在穩定的範圍內，訓練更穩定。

> 我們用的是 **Pre-LN**（先 LayerNorm 再進 attention/MLP），GPT-2 的官方程式碼和 GPT-3 論文（稱為 pre-normalization）都是這樣做；原始論文則是 `LayerNorm(x + Sublayer(x))`。

## 4.5 完整的 GPT

讀 `model.py` 的 `GPT.forward()`：

```python
x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
for block in self.blocks:                              # 第 3、4 課：N 層 Transformer
    x = block(x)
logits = self.head(self.ln_f(x))  # (B, T, vocab_size)
```

第一行是第 2 課的 token 意思 + 位置；最後一行把向量轉回詞彙表上每個 token 的分數。

最後的 `self.head` 把每個位置的 128 維向量，轉成 `vocab_size` 個分數（logits）。
分數最高的 token 就是模型認為最可能的下一個字。

## 4.6 參數都在哪裡？

以 `n_embd=128, n_layer=4, vocab_size=V` 為例：

| 元件 | 參數量 | 計算 |
|---|---|---|
| tok_emb | 128V | V × 128 |
| pos_emb | 16,384 | 128 × 128 |
| 每層 attention | 66,048 | 第 3 課練習 2 |
| 每層 MLP | 131,712 | 128×512+512 + 512×128+128 |
| 每層 LayerNorm ×2 | 512 | 2 × (128+128) |
| **每層小計** | **198,272** | |
| 4 層 | 793,088 | |
| 最後 ln_f | 256 | |
| head | 128V | 128 × V（無 bias） |

總計 ≈ 81 萬 + 256V。訓練時程式會印出實際數字，你可以對照驗證。

> 第 5 課訓練加法資料時印出 804,864，跟這裡不同，是因為那次用了 `--block_size 64`（pos_emb 只有 64 × 128 = 8,192），而且 V = 13。帶進去算：793,088 + 8,192 + 256 + 256 × 13 = 804,864，剛好吻合。

> 💡 一個 Block 的參數量約為 `12 × n_embd²`。GPT-3 的 n_embd=12288、96 層：12 × 12288² × 96 ≈ 1740 億，幾乎就是它的總參數量 1750 億。

---

## 動手做

```python
import torch
from model import GPT, GPTConfig

cfg = GPTConfig(vocab_size=65)
m = GPT(cfg)
print(m)                          # 印出整個模型結構
print(m.num_params())             # 總參數量

for name, p in m.named_parameters():
    print(f"{name:35s} {tuple(p.shape)}")

x = torch.randint(0, 65, (2, 10))  # 2 筆資料，每筆 10 個 token
logits, _ = m(x)
print(logits.shape)               # (2, 10, 65)：每個位置都有 65 個分數
```

### 練習

1. 用 4.6 的表格算出 `vocab_size=65` 時的總參數量，跟 `num_params()` 對照。
2. 如果把 `n_embd` 加倍到 256，參數量大約變幾倍？為什麼？
3. 把 Block 裡的 `x = x + self.attn(...)` 改成 `x = self.attn(...)`（拿掉 residual），用 `--n_layer 8` 訓練，觀察 loss。

<details>
<summary>參考答案</summary>

1. 793,088 + 16,384 + 256 + 256×65 = 809,728 + 16,640 = **826,368**。
2. 約 4 倍，因為主要參數都跟 `n_embd²` 成正比。
3. loss 會卡住不動。實測（加法資料、`--n_layer 8`、1000 步）：保留 residual 時 val loss 從 2.59 降到 1.66；拿掉 attention 那條 residual 後，val loss 停在 **2.55**，幾乎就是隨機亂猜的 2.56，完全沒學到東西。

</details>

**下一課** → [第 5 課：訓練](05_訓練.md)
