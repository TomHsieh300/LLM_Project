**English** | [繁體中文](../zh-TW/01a_導讀_Attention_Is_All_You_Need.md)

# Reading guide: *Attention Is All You Need*

← Back to [Lesson 1: What is a language model?](01_what_is_a_language_model.md)

This paper introduced the **Transformer**. Today's GPT, Claude, and this project's `model.py` all come from it. This guide tells you **which sections to read first, what each section is about, and which lesson and which lines of `model.py` it matches**.

The numbers in this guide were checked against the paper.

---

## The basics

| | |
|---|---|
| Paper | *Attention Is All You Need* |
| Authors | Vaswani and 7 others (8 in total; the paper notes equal contribution and a random author order) |
| Venue | NIPS 2017 (the 31st Conference on Neural Information Processing Systems) |
| Paper | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| Length | 10 pages of main text in 7 sections, followed by references and an appendix |

**In one sentence**: drop the RNN and translate using attention alone. The result is more accurate and much faster to train.

---

## Three things to know before you start

### 1. The paper is about translation, not chat

The paper's task is English-to-German and English-to-French translation. So its model has two halves:

- **encoder**: reads the whole English sentence.
- **decoder**: writes the German one word at a time.

In the paper's Figure 1, the left half is the encoder and the right half is the decoder.

**GPT and this project use only the right half.** This is called **decoder-only**. Since there is no English sentence to read, the attention in the middle of the right half that "looks at the encoder" is removed too. What is left is exactly lesson 1: look at the text so far and predict the next token.

| Part of the paper's Figure 1 | In this project? |
|---|---|
| Left half: encoder | No |
| Right half: Masked Multi-Head Attention | Yes → `CausalSelfAttention` |
| Right half, middle: attention over the encoder's output | No |
| Right half: Feed Forward | Yes → `MLP` |
| Add & Norm | Yes → `x + ...` and `LayerNorm` inside `Block` |
| Positional Encoding | Yes, but done differently (see 3.5 below) |
| Linear + Softmax at the top | Yes → `GPT.head` and `softmax` |

### 2. You don't have to understand it all at once

Read it in three passes, each matched to where you are in this course:

| Pass | When | Sections | About |
|---|---|---|---|
| First | After lesson 1 (now) | Abstract, 1 Introduction, a glance at Figure 1, 4 Why Self-Attention and Table 1 | 20 min |
| Second | After lesson 3 | 3.2 Attention (3.2.1 to 3.2.3), Figure 2 | 40 min |
| Third | After lessons 4 and 5 | 3.1, 3.3, 3.4, 3.5, 5 Training, 6.1 | 40 min |

Safe to skip for now: 2 Background (a survey of other people's methods), the details of 6.2, and 6.3 English constituency parsing.

### 3. The paper's numbers are much bigger than this project's

| | Paper, base model | Paper, big model | This project (addition model) |
|---|---|---|---|
| Layers N | 6 | 6 | 4 |
| Vector size d_model | 512 | 1024 | 128 |
| Attention heads h | 8 | 16 | 4 |
| Size per head d_k | 64 | (not listed) | 32 |
| MLP inner size d_ff | 2048 | 4096 | 512 |
| dropout | 0.1 | 0.3 | 0.1 |
| Parameters | 65 million | 213 million | 0.82 million |
| Training | 8 P100s, 12 hours | 8 P100s, 3.5 days | 1 RTX 500, about 1 minute |
| Data | about 4.5 million English-German sentence pairs | same; 36 million sentences for English-French | 60,000 lines of addition |
| Vocabulary | about 37,000 tokens (BPE) | same | 13 characters |

Note that the paper's d_ff is 4 × d_model (2048 = 4 × 512), and this project also uses 4x (512 = 4 × 128). Same proportions, just everything smaller.

---

## First pass: read now

### Abstract

The first sentence describes **what was standard at the time**: RNNs or CNNs, split into an encoder and a decoder, connected by attention. That is the old approach, not this paper's.

This paper's approach comes right after: **attention only, with no recurrence (RNN) and no convolution (CNN) at all**.

The results: 28.4 BLEU on English-to-German, and 41.8 BLEU on English-to-French (trained for 3.5 days on 8 GPUs).

> **BLEU** is a translation score from 0 to 100. It measures how many words a machine translation shares with a human translation. Higher is better. For this paper, all you need is "higher than the earlier methods".

### 1 Introduction

Only one paragraph matters here: an RNN has to process positions **in order**, so position t waits for position t−1 to finish. The paper says this sequential nature rules out **parallel computation within a training example**, and that it gets worse as sentences get longer.

This is **weakness ①** from "What is an RNN?" in lesson 1, section 1.3.

### Figure 1 (a glance is enough)

You only need to recognize four things:

1. The big light-gray boxes are labelled **N×**: the same block stacked N times. The paper uses N = 6. This project stacks 4 (`n_layer = 4`).
2. Each block has a **Multi-Head Attention** part and a **Feed Forward** part, each followed by **Add & Norm**.
3. At the bottom, **Positional Encoding** is added to the embedding with a plus sign.
4. The decoder's input at the bottom right says **Outputs (shifted right)**: the input is the answer moved over by one. That is "use the earlier characters to predict the next one", matching how `targets` in `model.py` is `idx` shifted by one.

Leave the details for the third pass.

### 4 Why Self-Attention and Table 1

The paper compares self-attention and RNNs on three criteria:

1. The amount of computation per layer.
2. How much can run in parallel: how many steps must happen **in order**.
3. How many **steps** information must travel to connect two words far apart.

The two rows of Table 1 that matter (n is the sentence length, d is the vector size):

| Layer type | Computation per layer | Steps in order | Steps for the longest path |
|---|---|---|---|
| Self-Attention | O(n² · d) | **O(1)** | **O(1)** |
| Recurrent (RNN) | O(n · d²) | **O(n)** | **O(n)** |

With `385+247=` from lesson 1 (n = 8):

- **Steps in order**: an RNN computes 8 times, each waiting for the last. Self-attention computes all of them at once. → weakness ①
- **Longest path**: to get from `3` to `=`, an RNN takes 7 steps and the information fades along the way. Self-attention connects them in one step. → weakness ②

The **n²** in the first column is the price of self-attention: every position is compared with every position, so doubling the length makes the computation 4 times bigger. This is why an LLM's context length (`block_size`) cannot be made endlessly long.

---

## Second pass: read after lesson 3

### 3.2.1 Scaled Dot-Product Attention (the most important section)

The most important formula in the paper:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

It matches `CausalSelfAttention.forward` in `model.py`:

| Part of the formula | `model.py` |
|---|---|
| Q·Kᵀ / √d_k | `att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)` |
| softmax( … ) | `att = F.softmax(att, dim=-1)` |
| … · V | `y = att @ v` |

**Why divide by √d_k?** The paper's footnote explains it: if every number in q and k has mean 0 and variance 1, then q·k has variance d_k. With d_k = 64 the standard deviation is 8, so scores often reach ±8 or more. That makes softmax too sharp (nearly everything goes to one position) and the gradients become tiny, which makes training hard. Dividing by √d_k brings the variance back to 1. In this project d_k = 32, so it divides by √32 ≈ 5.66.

### 3.2.2 Multi-Head Attention

Instead of doing attention once, split the vector into h pieces, **do attention on each piece separately**, and join them back together:

- Paper: d_model = 512, split into h = 8 heads of 64 each.
- This project: n_embd = 128, split into 4 heads of 32 each.

In `model.py`, `q.view(B, T, self.n_head, self.head_dim)` does the splitting, `y.transpose(1, 2).contiguous().view(B, T, C)` joins them back, and `self.proj` is the paper's W^O.

The right half of Figure 2 is exactly this: h attentions run in parallel, Concat, then one Linear.

### 3.2.3 Applications of Attention in our Model

The paper uses attention in three places. This project uses only the third:

| How the paper uses it | This project |
|---|---|
| encoder-decoder attention: the decoder looks at the encoder's output | No (there is no encoder) |
| encoder self-attention: every word looks at the whole sentence | No |
| decoder self-attention: every word looks only at itself and earlier words | **Yes** |

How "only look back" works: before softmax, set every position that must not be seen to −∞, so after softmax it becomes 0. This line in `model.py` does it:

```python
att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
```

That is what **Causal** means in the name `CausalSelfAttention`.

---

## Third pass: read after lessons 4 and 5

### 3.1 Encoder and Decoder Stacks

The output of each sub-layer is `LayerNorm(x + Sublayer(x))`: add the residual first, then apply LayerNorm. This is called **post-norm**.

This project does it differently:

```python
x = x + self.attn(self.ln1(x))   # LayerNorm first, then attention, then add the residual
x = x + self.mlp(self.ln2(x))
```

LayerNorm comes first. This is called **pre-norm**. The GPT-2 paper (2019) states that it moved layer normalization to the input of each sub-block, and this project follows GPT-2. If you notice the order differs from the paper, you did not misread it.

### 3.3 Position-wise Feed-Forward Networks

```
FFN(x) = max(0, x·W₁ + b₁)·W₂ + b₂
```

`max(0, …)` is ReLU. It matches this project's `MLP`:

| Paper | This project |
|---|---|
| 512 → 2048 → 512 | 128 → 512 → 128 |
| ReLU | GELU (much like ReLU, but smooth around 0) |

"Position-wise" means each position goes through the same network **on its own**, without looking at the others. Looking at the others is attention's job.

### 3.4 Embeddings and Softmax

Tokens first become vectors (embeddings), and at the end a Linear + softmax turns them back into a probability for every token. This matches `tok_emb` (lesson 2) and `head` in `model.py`. For the addition model, the output is the 13 probabilities you saw in lesson 1.

### 3.5 Positional Encoding

Attention by itself does not know the order of the characters (`385` and `583` look the same to it), so position has to be added in.

- **The paper**: computes fixed position vectors with sin and cos. Nothing to learn.
- **This project**: `pos_emb = nn.Embedding(block_size, n_embd)`. The position vectors are learned.

The paper actually tried both. In row (E) of Table 3, the learned version scores 25.7 BLEU and the sin/cos version 25.8, nearly the same. The paper's reason for choosing sin/cos: it might handle sentences longer than any seen in training.

### 5 Training

| | The paper | This project's `train.py` |
|---|---|---|
| optimizer | Adam (β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹) | AdamW (weight_decay 0.1) |
| learning rate | rises linearly for the first 4000 steps (warmup), then slowly decreases | `OneCycleLR`: rises for the first 5%, then decreases |
| against memorizing | dropout 0.1, label smoothing 0.1 | dropout 0.1 |
| hardware | 8 P100s: base about 0.4 s per step, 100,000 steps in 12 hours | 1 laptop GPU |

The "rise, then fall" idea is the same: the parameters start out random, so small steps at first are safer. Lesson 5 mentions that `train.py`'s learning rate warms up first and then decreases.

### 6.1 Machine Translation

Table 2: the big model scores 28.4 on English-to-German and 41.8 on English-to-French, higher than every earlier method, at a much lower training cost. The base model scores 27.3 and 38.1.

> A small note: the text of 6.1 says the big model scores 41.0 on English-to-French, while the abstract and Table 2 say 41.8. If you notice the difference, go by Table 2.

---

## Terms that may trip you up

| Term | Meaning | Where this course covers it |
|---|---|---|
| sequence transduction | turning one sequence into another, such as translation | — |
| encoder / decoder | the half that reads the input / the half that writes the output | "Three things to know" in this guide |
| token, BPE, word-piece | the smallest units text is split into, and ways of splitting it | Lesson 2 |
| embedding | the vector a token becomes | Lesson 2 |
| Q, K, V | question, label, content | Lesson 3 |
| residual connection | `x + sublayer(x)`, letting information pass straight through | Lesson 4 |
| layer normalization | pulling values back into a fixed range so deep networks stay stable | Lesson 4 |
| dropout | randomly dropping some values during training to prevent memorizing | Lesson 5 |
| label smoothing | not giving the correct answer 100%, leaving a little for other options | Not used in this project |
| perplexity (PPL) | a number computed from the loss; lower is better | The loss in lesson 5 |
| beam search | keeping several candidate sentences at once while generating | Lesson 6 (not used in this project) |

---

## Check yourself

1. The paper's model has an encoder and a decoder. Why does GPT need only the decoder?
2. In Table 1, the RNN's "steps in order" is O(n) and self-attention's is O(1). Explain what that means using `385+247=`.
3. Why are the attention scores divided by √d_k?
4. Which line of `model.py` stops the decoder from seeing later characters?
5. How does the position of LayerNorm differ between the paper and this project?

<details>
<summary>Answers</summary>

1. Translation first reads the whole source sentence (encoder), then writes the translation (decoder). GPT has no source sentence in another language to read. It only needs to "look at the text so far and write the next word", which is exactly what the decoder does.
2. With 8 characters, an RNN computes 8 times, each waiting for the previous one. Self-attention computes all 8 positions at once, so the number of steps in order does not grow with the length.
3. The variance of q·k equals d_k, and numbers that big make softmax too sharp and the gradients too small. Dividing by √d_k brings the variance back to 1.
4. `att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))`: it sets future positions to −∞, which become 0 after softmax.
5. The paper uses post-norm: `LayerNorm(x + Sublayer(x))`. This project uses pre-norm: `x + Sublayer(LayerNorm(x))`, the same as GPT-2.

</details>

← Back to [Lesson 1: What is a language model?](01_what_is_a_language_model.md)
