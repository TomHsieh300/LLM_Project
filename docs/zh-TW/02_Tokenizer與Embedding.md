[English](../en/02_tokenizer_and_embedding.md) | **繁體中文**

# 第 2 課：文字怎麼變成數字——Tokenizer 與 Embedding

## 學習目標

- 理解 Tokenizer 如何把文字切成 token 並編號
- 理解 Embedding 如何把編號變成「有意義的向量」
- 理解為什麼需要 positional encoding（位置編碼）
- 第一次使用 PyTorch tensor（張量）

---

## 2.1 神經網路只懂數字

神經網路就是一大堆矩陣乘法，所以文字必須先變成數字。這分兩步：

```
「你好」 ──Tokenizer──▶ [12, 45] ──Embedding──▶ [[0.1, -0.3, ...], [0.7, 0.2, ...]]
  文字                     編號                    向量（每個 token 一個）
```

## 2.2 Tokenizer：文字 ↔ 編號

打開 `tokenizer.py`。我們用最簡單的**字元級** tokenizer：

```python
chars = sorted(set(text))                    # 訓練文字裡所有出現過的字元
stoi = {c: i for i, c in enumerate(chars)}   # character -> id
itos = {i: c for i, c in enumerate(chars)}   # id -> character
```

例如訓練資料是 `"hello"`：

```
chars = ['e', 'h', 'l', 'o']
stoi  = {'e': 0, 'h': 1, 'l': 2, 'o': 3}
encode("hello") = [1, 0, 2, 2, 3]
```

### 真正的 LLM 用什麼？BPE

字元級的缺點是**序列太長**（一句英文幾十個字母），模型得花力氣學「拼字」。
真正的 LLM 用 **BPE（Byte Pair Encoding）**：從字元開始，反覆把最常一起出現的兩塊合併：

```
u n h a p p i n e s s
→ un h a pp i n e ss     （合併常見組合）
→ un happ i ness
→ un happi ness          → 3 個 token（示意，實際切法依 tokenizer 而定）
```

GPT-2 的詞彙表是 50,257 個 token；OpenAI 較新的 `o200k_base` 約 20 萬個（它的特殊 token 編號排到 200018）。常見的詞是一個 token，罕見的詞被切成幾塊。

> 💡 這就是為什麼 LLM 常常數不清單字裡有幾個字母：它看到的是 token，不是字母。

## 2.3 Embedding：編號 → 有意義的向量

編號本身沒有意義（「貓」是 37 號、「狗」是 512 號，不代表狗比貓「大」）。
所以我們給每個 token 一個**可學習的向量**，在 `model.py` 裡：

```python
self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
```

`nn.Embedding` 本質就是一張表：`vocab_size` 列 × `n_embd` 欄。查第 i 個 token，就是拿第 i 列。

```
          維度0   維度1   維度2  ...  維度127
token 0 [  0.02, -0.11,  0.05, ...,  0.08 ]
token 1 [ -0.07,  0.03,  0.12, ..., -0.01 ]
...
```

一開始是隨機數字。**訓練過程中，意思相近的 token 向量會慢慢靠近**。
最有名的例子來自 2013 年的 word2vec 研究（Mikolov 等人）：`向量(King) - 向量(Man) + 向量(Woman)` 最接近 `向量(Queen)`。

## 2.4 positional encoding：告訴模型「這是第幾個字」

下一課會學到，attention（注意力）本身**不知道順序**。對它來說，「狗咬人」跟「人咬狗」長得一樣。
所以我們再加一張**位置向量表**：

```python
self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
...
x = self.tok_emb(idx) + self.pos_emb(pos)   # 意思 + 位置，直接相加
```

> 現代 LLM 多用 RoPE（Rotary Position Embedding）等更好的方法，但概念一樣：把位置資訊放進向量。

---

## 動手做

在專案資料夾執行 `python`，逐行貼上：

```python
import torch
from tokenizer import CharTokenizer

tok = CharTokenizer.from_text("hello world")
print(tok.chars)                 # 有哪些字元
ids = tok.encode("hello")
print(ids)                       # 編號
print(tok.decode(ids))           # 還原回文字

emb = torch.nn.Embedding(tok.vocab_size, 4)   # 每個 token 用 4 維向量表示
x = torch.tensor(ids)
print(x.shape)                   # torch.Size([5])
print(emb(x).shape)              # torch.Size([5, 4])：5 個 token，每個 4 維
print(emb(x))                    # 隨機初始化的向量
```

### 練習

1. 用 `data/input.txt` 建 tokenizer，詞彙表多大？為什麼中文的詞彙表比英文大很多？
2. `tok_emb` 有多少個參數？（用預設設定 `n_embd=128`）
3. 如果不加 positional encoding，「我愛你」和「你愛我」在模型眼中有什麼差別？

<details>
<summary>參考答案</summary>

1. `CharTokenizer.from_text(open("data/input.txt", encoding="utf-8").read()).vocab_size`，結果是 453。英文字母只有 26 個（加上標點約 60～100），中文常用字就有數千個，每個都是一個 token。
2. `vocab_size × 128`。例如詞彙表 500 個字就是 64,000 個參數。
3. 幾乎沒有差別。三個 token 一樣，只是順序不同，而 attention 本身對順序無感。（嚴格來說，causal mask 會透露一點順序資訊，因為每個位置看得到的前文數量不同，但這個訊號很弱。）這就是 positional encoding 必要的原因。

</details>

**下一課** → [第 3 課：attention](03_注意力機制.md)
