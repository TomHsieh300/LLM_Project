[English](../en/01a_reading_guide_attention_is_all_you_need.md) | **繁體中文**

# 導讀：《Attention Is All You Need》

← 回到 [第 1 課：語言模型是什麼](01_語言模型是什麼.md)

這篇論文提出了 **Transformer**。現在的 GPT、Claude、本專案的 `model.py` 都是從它來的。這份導讀告訴你：**先讀哪幾節、每一節在講什麼、對應到本課程哪一課和 `model.py` 哪幾行**。

導讀裡的數字都對照過論文原文。

---

## 基本資料

| | |
|---|---|
| 論文 | *Attention Is All You Need* |
| 作者 | Vaswani 等 8 人（論文註明貢獻相同、排名隨機） |
| 發表 | NIPS 2017（第 31 屆 Neural Information Processing Systems） |
| 原文 | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| 長度 | 正文 10 頁、7 節，後面是參考文獻和附錄 |

**一句話**：拿掉 RNN，只用 attention 做翻譯。結果更準，訓練也快得多。

---

## 讀之前先知道三件事

### 1. 論文做的是「翻譯」，不是聊天

論文的任務是英翻德、英翻法。所以它的模型分兩半：

- **encoder（編碼器）**：讀進整句英文。
- **decoder（解碼器）**：一個字一個字寫出德文。

論文的 Figure 1 左半邊是 encoder，右半邊是 decoder。

**GPT 和本專案只用了右半邊**，叫 **decoder-only**。因為沒有英文句子要讀，右半邊中間那個「看 encoder 的 attention」也拿掉了。剩下的就是第 1 課講的：看前面的文字，預測下一個 token。

| 論文 Figure 1 的部分 | 本專案有沒有 |
|---|---|
| 左半邊 encoder | 沒有 |
| 右半邊的 Masked Multi-Head Attention | 有 → `CausalSelfAttention` |
| 右半邊中間的 attention（看 encoder 的輸出） | 沒有 |
| 右半邊的 Feed Forward | 有 → `MLP` |
| Add & Norm | 有 → `Block` 裡的 `x + ...` 和 `LayerNorm` |
| Positional Encoding | 有，但作法不同（見下面 3.5） |
| 最上面的 Linear + Softmax | 有 → `GPT.head` 和 `softmax` |

### 2. 不用一次讀懂

建議分三輪讀，每輪搭配本課程的進度：

| 輪 | 什麼時候 | 讀哪幾節 | 大約時間 |
|---|---|---|---|
| 第一輪 | 讀完第 1 課（現在） | 摘要、1 Introduction、Figure 1 看一眼、4 Why Self-Attention 和 Table 1 | 20 分 |
| 第二輪 | 讀完第 3 課 | 3.2 Attention（3.2.1～3.2.3）、Figure 2 | 40 分 |
| 第三輪 | 讀完第 4、5 課 | 3.1、3.3、3.4、3.5、5 Training、6.1 | 40 分 |

可以先跳過：2 Background（列舉其他人的做法）、6.2 的細節、6.3 英文句法分析。

### 3. 論文的數字比本專案大很多

| | 論文 base 模型 | 論文 big 模型 | 本專案（加法模型） |
|---|---|---|---|
| 層數 N | 6 | 6 | 4 |
| 向量大小 d_model | 512 | 1024 | 128 |
| attention head 數 h | 8 | 16 | 4 |
| 每個 head 的大小 d_k | 64 | （論文沒列） | 32 |
| MLP 中間層 d_ff | 2048 | 4096 | 512 |
| dropout | 0.1 | 0.3 | 0.1 |
| 參數 | 6500 萬 | 2 億 1300 萬 | 82 萬 |
| 訓練 | 8 張 P100，12 小時 | 8 張 P100，3.5 天 | 1 張 RTX 500，約 1 分鐘 |
| 資料 | 英德約 450 萬句對 | 同左；英法 3600 萬句 | 6 萬行加法 |
| 詞彙表 | 約 37,000 個 token（BPE） | 同左 | 13 個字元 |

注意論文的 d_ff = 4 × d_model（2048 = 4 × 512），本專案也是 4 倍（512 = 4 × 128）。比例一樣，只是全部縮小。

---

## 第一輪：現在就讀

### 摘要（Abstract）

第一句在描述**當時的主流**：用 RNN 或 CNN、分成 encoder 和 decoder，中間再用 attention 連起來。這是舊方法，不是這篇的作法。

這篇的作法緊接著寫：**只靠 attention，完全不用 recurrence（RNN）和 convolution（CNN）**。

結果：英翻德 28.4 BLEU，英翻法 41.8 BLEU（8 張 GPU 訓練 3.5 天）。

> **BLEU** 是翻譯的評分，0～100，比較機器翻譯和人工翻譯有多少詞相同，越高越好。讀這篇只要知道「比之前的方法高」就夠了。

### 1 Introduction

重點只有一段：RNN 必須**依序**處理，第 t 個位置要等第 t−1 個算完。論文的說法是這種依序的性質，讓同一個訓練樣本裡**沒辦法平行計算**，句子越長越嚴重。

這就是第 1 課 1.3「RNN 是什麼」的**缺點 ①**。

### Figure 1（看一眼就好）

認得出三樣東西就夠了：

1. 淺灰色的大方塊旁邊寫著 **N×**：同樣的 block 疊 N 層，論文 N = 6。本專案疊 4 層（`n_layer = 4`）。
2. 每個 block 裡有 **Multi-Head Attention** 和 **Feed Forward** 兩塊，每塊後面都有 **Add & Norm**。
3. 最下面的 **Positional Encoding** 用加號加到 embedding 上。
4. 右下角 decoder 的輸入寫著 **Outputs (shifted right)**：輸入是答案往右挪一格。這就是「用前面的字預測下一個字」，對應 `model.py` 的 `targets` 是 `idx` 挪一格。

細節第三輪再看。

### 4 Why Self-Attention 和 Table 1

論文用三個標準比較 self-attention 和 RNN：

1. 每一層的計算量。
2. 能平行算多少：要**依序**做幾步。
3. 兩個距離很遠的字，資訊要**走幾步**才連得到。

Table 1 的重點兩行（n 是句子長度，d 是向量大小）：

| 層的種類 | 每層計算量 | 依序步數 | 最遠距離要走幾步 |
|---|---|---|---|
| Self-Attention | O(n² · d) | **O(1)** | **O(1)** |
| Recurrent（RNN） | O(n · d²) | **O(n)** | **O(n)** |

用第 1 課的 `385+247=` 來看（n = 8）：

- **依序步數**：RNN 要算 8 次，一次等一次；self-attention 1 次全部一起算。→ 缺點 ①
- **最遠距離**：`3` 傳到 `=`，RNN 要走 7 步，一路被稀釋；self-attention 一步直接連到。→ 缺點 ②

第一欄的 **n²** 是 self-attention 的代價：每個位置都要和每個位置算一次，句子長度變 2 倍，計算量變 4 倍。這就是為什麼 LLM 的 context length（`block_size`）不能無限長。

---

## 第二輪：讀完第 3 課再讀

### 3.2.1 Scaled Dot-Product Attention（最重要的一節）

整篇論文最重要的公式：

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

對應 `model.py` 的 `CausalSelfAttention.forward`：

| 公式的一部分 | `model.py` |
|---|---|
| Q·Kᵀ / √d_k | `att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)` |
| softmax( … ) | `att = F.softmax(att, dim=-1)` |
| … · V | `y = att @ v` |

**為什麼要除以 √d_k？** 論文的註腳解釋：如果 q 和 k 的每個數字平均是 0、變異數是 1，那 q·k 的變異數就是 d_k。d_k = 64 時標準差是 8，分數常常到 ±8 甚至更大，softmax 會變得太尖（幾乎全部給一個位置），gradient 變得極小，很難訓練。除以 √d_k 就把變異數拉回 1。本專案 d_k = 32，除以 √32 ≈ 5.66。

### 3.2.2 Multi-Head Attention

不只做一次 attention，而是把向量切成 h 份，**每份各做一次**，最後接回來：

- 論文：d_model = 512，切成 h = 8 個 head，每個 64。
- 本專案：n_embd = 128，切成 4 個 head，每個 32。

對應 `model.py`：`q.view(B, T, self.n_head, self.head_dim)` 是切開，`y.transpose(1, 2).contiguous().view(B, T, C)` 是接回去，`self.proj` 是論文的 W^O。

Figure 2 右半邊就是這張圖：h 個 attention 平行做，Concat，再過一個 Linear。

### 3.2.3 Applications of Attention in our Model

論文在三個地方用 attention。本專案只用了第三種：

| 論文的用法 | 本專案 |
|---|---|
| encoder-decoder attention：decoder 看 encoder 的輸出 | 沒有（沒有 encoder） |
| encoder 的 self-attention：每個字看整句 | 沒有 |
| decoder 的 self-attention：每個字只看自己和前面 | **有** |

「只看前面」的作法：在 softmax 之前，把「不能看的位置」設成 −∞，softmax 之後就變成 0。對應 `model.py` 這行：

```python
att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
```

這就是 `CausalSelfAttention` 名字裡 **Causal** 的意思。

---

## 第三輪：讀完第 4、5 課再讀

### 3.1 Encoder and Decoder Stacks

每個子層的輸出是 `LayerNorm(x + Sublayer(x))`：先加 residual，再做 LayerNorm（叫 **post-norm**）。

本專案的寫法不一樣：

```python
x = x + self.attn(self.ln1(x))   # 先 LayerNorm，再進 attention，最後加 residual
x = x + self.mlp(self.ln2(x))
```

先做 LayerNorm（叫 **pre-norm**）。GPT-2 論文（2019）寫明把 layer normalization 移到每個子層的輸入，本專案照 GPT-2 的寫法。讀論文時看到順序不同，不是你看錯了。

### 3.3 Position-wise Feed-Forward Networks

```
FFN(x) = max(0, x·W₁ + b₁)·W₂ + b₂
```

`max(0, …)` 就是 ReLU。對應本專案的 `MLP`：

| 論文 | 本專案 |
|---|---|
| 512 → 2048 → 512 | 128 → 512 → 128 |
| ReLU | GELU（和 ReLU 很像，但在 0 附近是平滑的） |

「position-wise」的意思是：每個位置**各自**過同一個網路，不會互相看。互相看是 attention 的工作。

### 3.4 Embeddings and Softmax

token 先變成向量（embedding），最後再用 Linear + softmax 變回每個 token 的機率。對應 `model.py` 的 `tok_emb`（第 2 課）和 `head`；加法模型最後輸出的就是第 1 課看到的 13 個機率。

### 3.5 Positional Encoding

attention 本身不知道字的順序（`385` 和 `583` 看起來一樣），所以要把「位置」加進去。

- **論文**：用 sin 和 cos 算出固定的位置向量，不用學。
- **本專案**：`pos_emb = nn.Embedding(block_size, n_embd)`，位置向量是學出來的。

論文其實兩種都試了：Table 3 的 (E) 行，學出來的版本 BLEU 25.7，sin/cos 版本 25.8，幾乎一樣。論文選 sin/cos 的理由是：也許能處理比訓練時更長的句子。

### 5 Training

| | 論文 | 本專案 `train.py` |
|---|---|---|
| optimizer | Adam（β₁ = 0.9，β₂ = 0.98，ε = 10⁻⁹） | AdamW（weight_decay 0.1） |
| learning rate | 前 4000 步線性升高（warmup），之後慢慢下降 | `OneCycleLR`：前 5% 升高，之後下降 |
| 防止死背 | dropout 0.1、label smoothing 0.1 | dropout 0.1 |
| 硬體 | 8 張 P100：base 每步約 0.4 秒，共 10 萬步 12 小時 | 1 張筆電 GPU |

「先升再降」的想法一樣：一開始參數是亂的，先用小步走比較穩。第 5 課提過 `train.py` 的 learning rate 會先暖身再下降。

### 6.1 Machine Translation

Table 2：big 模型英翻德 28.4、英翻法 41.8，比之前所有方法都高，訓練成本卻低很多。base 模型是 27.3 和 38.1。

> 小提醒：6.1 正文寫 big 模型英翻法是 41.0，摘要和 Table 2 寫 41.8。讀的時候看到不一樣，以 Table 2 為準即可。

---

## 讀的時候會卡住的名詞

| 名詞 | 意思 | 本課程哪裡講 |
|---|---|---|
| sequence transduction | 把一串東西轉成另一串，例如翻譯 | — |
| encoder / decoder | 讀輸入的一半 / 寫輸出的一半 | 本導讀「先知道三件事」 |
| token、BPE、word-piece | 文字切成的最小單位，和切法 | 第 2 課 |
| embedding | token 變成的向量 | 第 2 課 |
| Q、K、V | 問題、標籤、內容 | 第 3 課 |
| residual connection | `x + 子層(x)`，讓資訊直接穿過 | 第 4 課 |
| layer normalization | 把數值拉回固定範圍，讓深層網路穩定 | 第 4 課 |
| dropout | 訓練時隨機丟掉一部分數值，防止死背 | 第 5 課 |
| label smoothing | 正確答案不給 100%，留一點給其他選項 | 本專案沒用 |
| perplexity（PPL） | 由 loss 換算的數字，越低越好 | 第 5 課的 loss |
| beam search | 生成時同時保留好幾個候選句子 | 第 6 課（本專案沒用） |

---

## 讀完自我檢查

1. 論文的模型有 encoder 和 decoder，GPT 為什麼只需要 decoder？
2. Table 1 裡，RNN 的「依序步數」是 O(n)，self-attention 是 O(1)。用 `385+247=` 說明這是什麼意思。
3. 為什麼 attention 分數要除以 √d_k？
4. 「decoder 不能看到後面的字」在 `model.py` 裡是哪一行做的？
5. 論文和本專案的 LayerNorm 位置有什麼不同？

<details>
<summary>參考答案</summary>

1. 翻譯要先讀完整句原文（encoder），再寫譯文（decoder）。GPT 沒有另一種語言的原文要讀，它只要「看前面的文字，寫下一個字」，這正是 decoder 在做的事。
2. 8 個字元，RNN 要算 8 次，每次要等上一次算完；self-attention 一次把 8 個位置同時算完，依序步數不會隨長度增加。
3. q·k 的變異數會等於 d_k，數字太大會讓 softmax 太尖、gradient 太小。除以 √d_k 讓變異數回到 1。
4. `att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))`：把未來的位置設成 −∞，softmax 後變成 0。
5. 論文是 post-norm：`LayerNorm(x + Sublayer(x))`。本專案是 pre-norm：`x + Sublayer(LayerNorm(x))`，和 GPT-2 一樣。

</details>

← 回到 [第 1 課：語言模型是什麼](01_語言模型是什麼.md)
