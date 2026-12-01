**English** | [繁體中文](../zh-TW/03_注意力機制.md)

# Lesson 3: Attention, the heart of the Transformer

> This is the most important lesson in the whole course. Take it slowly, and print the shape at every step.

## Learning goals

- Get an intuition for Query, Key and Value
- Work out a tiny attention example by hand
- Understand why a causal mask is needed
- Understand multi-head attention
- Read and understand `CausalSelfAttention` in `model.py`

---

## 3.1 The problem: a word's meaning depends on context

```
"I ate the apple"            → apple = fruit
"I bought a new Apple phone" → Apple = company
```

The embedding gives "apple" the same vector in both sentences. We need a way for each token to **update its own meaning based on the context**.
The idea: let each token "look at" the other tokens and collect information from the ones that matter. This is **attention**.

## 3.2 Query, Key, Value: a library analogy

Every token produces three vectors:

| Vector | Analogy | Meaning |
|---|---|---|
| **Query (Q)** | The book I am looking for | "What information do I need?" |
| **Key (K)** | The label on a book's spine | "What information can I offer?" |
| **Value (V)** | The content of the book | "If you attend to me, this is the content I give you" |

The steps:

1. Compare my **Q** with every token's **K** by taking the dot product. This gives a **relevance score**.
2. Pass the scores through **softmax** to turn them into proportions (they add up to 1).
3. Use these proportions to take a weighted average of every token's **V**. The result is my new representation.

The math is a single line:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
```

> 📖 In the paper: this is **Scaled Dot-Product Attention** in section 3.2.1 of "Attention Is All You Need" (Figure 2, left).

## 3.3 Work through an example by hand

Say we have 3 tokens, and each vector has 2 dimensions:

```
Q = [[1, 0],      K = [[1, 0],      V = [[10,  0],
     [0, 1],           [0, 1],           [ 0, 10],
     [1, 1]]           [1, 1]]           [ 5,  5]]
```

The **3rd token** has Q = [1, 1]. Take its dot product with each K:

```
with token1: 1·1 + 1·0 = 1
with token2: 1·0 + 1·1 = 1
with token3: 1·1 + 1·1 = 2
```

Divide by √2 ≈ 1.41 → `[0.71, 0.71, 1.41]` → softmax → about `[0.25, 0.25, 0.50]`

Output = 0.25×[10,0] + 0.25×[0,10] + 0.50×[5,5] = **[5, 5]**

Token 3 attends most to itself (50%), and takes 25% each from tokens 1 and 2.

### Why divide by √d?

The larger the vector size d, the larger the dot products get. When the numbers are too large, softmax turns into "one value near 1, all others near 0". The gradient almost disappears, and the model cannot learn. Dividing by √d keeps the numbers in a reasonable range.

> 📖 The original text in section 3.2.1 of the paper: "the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients."

## 3.4 Where do Q, K and V come from?

All three come from the same input x, passed through **different linear layers**. The weights of these three linear layers are what the model has to learn:

```python
# compute the Q, K and V projections in one go (faster), then split them
self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
...
q, k, v = self.qkv(x).split(C, dim=2)
```

The model learns on its own "what question each kind of token should ask, and what label it should offer".

## 3.5 Causal mask: no peeking at the answer

During training, we feed in a whole chunk of text at once and ask the model to predict the next token at **every position**.
The problem: if position 3 can see token 4, it can just copy the answer and learn nothing.

The fix: set the attention scores for the "future" to `-∞`. After softmax they become 0:

```
     looks at→ t1    t2    t3    t4
t1    [  ✓    -∞    -∞    -∞  ]
t2    [  ✓     ✓    -∞    -∞  ]
t3    [  ✓     ✓     ✓    -∞  ]
t4    [  ✓     ✓     ✓     ✓  ]
```

```python
# lower-triangular mask: mask[i, j] = 1 means position i may see position j (j <= i)
mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
...
# set future positions to -inf; after softmax they become 0
att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
```

This is why GPT is called a **decoder-only / causal** model.

> 📖 In the paper: section 3.2.3 says the decoder must block "leftward information flow". It does this with exactly this lower-triangular mask.

> 💡 This also makes training very efficient: a chunk of 128 characters = 128 "predict the next character" practice problems at the same time.

## 3.6 Multi-head attention: looking from several angles at once

One set of Q/K/V can only express one "attention pattern". But language has many kinds of relationships:

- Head 1: who does this pronoun refer to?
- Head 2: what is the subject of this verb?
- Head 3: what was the previous word?

So we split the vector into several parts, run attention on each part separately, and then join the results back together:

```python
# split into heads: (B, T, C) -> (B, n_head, T, head_dim)
q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
...
# put the heads back together: (B, n_head, T, head_dim) -> (B, T, C)
y = y.transpose(1, 2).contiguous().view(B, T, C)
return self.resid_drop(self.proj(y))
```

The last line uses `self.proj` to mix the results of the heads once more.

This project uses `n_embd=128, n_head=4`, so each head has 32 dimensions.

> 📖 In the paper: section 3.2.2 **Multi-Head Attention** (Figure 2, right). The paper uses h = 8 heads and d_model = 512, so each head has 64 dimensions.

## 3.7 Read the full code

Now open `model.py` and read `CausalSelfAttention.forward()` from the top. The tensor shape at each line:

| Code | Shape |
|---|---|
| `x` | (B, T, C) = (32, 128, 128) |
| `q, k, v` (after splitting into heads) | (B, nh, T, hd) = (32, 4, 128, 32) |
| `att = q @ k.transpose(-2,-1)` | (B, nh, T, T) = (32, 4, 128, 128) |
| `y = att @ v` | (B, nh, T, hd) = (32, 4, 128, 32) |
| After joining back | (B, T, C) = (32, 128, 128) |

B = batch size, T = sequence length, C = vector size, nh = number of heads, hd = size of each head.

> 💡 Note that `att` has shape T×T: double the sequence length and the computation goes up four times. This is why long context is expensive.

---

## Hands-on

Check the hand calculation from 3.3 with PyTorch:

```python
import torch, math
Q = torch.tensor([[1., 0], [0, 1], [1, 1]])
K = Q.clone()
V = torch.tensor([[10., 0], [0, 10], [5, 5]])

att = Q @ K.T / math.sqrt(2)
print(att)
att = torch.softmax(att, dim=-1)
print(att)          # the third row should be about [0.25, 0.25, 0.50]
print(att @ V)      # the third row should be about [5, 5]

# add a causal mask
mask = torch.tril(torch.ones(3, 3))
att2 = (Q @ K.T / math.sqrt(2)).masked_fill(mask == 0, float("-inf"))
print(torch.softmax(att2, dim=-1))   # the upper triangle should be all 0
```

### Exercises

1. With the mask, why is the attention of the 1st token always `[1, 0, 0]`?
2. With `n_embd=128, n_head=4`, how many parameters do `self.qkv` and `self.proj` have in total?
3. **Experiment**: comment out the `masked_fill` line in `model.py` and train for 500 steps. The train loss becomes unusually low, but the generated text is garbage. Why? (Remember to change it back afterwards!)

<details>
<summary>Answers</summary>

1. The 1st token can only see itself. Everything else is -∞, so after softmax only itself is left, with weight 1.
2. qkv: 128×384 + 384 (bias) = 49,536; proj: 128×128 + 128 = 16,512. Total 66,048.
3. Without the mask, every position can directly see "the next token", which is the answer, so the loss is very low. But during generation there are no future tokens to peek at. The model never learned to actually predict, so it outputs garbage. This is a classic case of **data leakage**.

   Measured (addition data, 500 steps): with the mask, train loss is about 1.75; without the mask it drops to **0.031**. But when given `123+456=`, it continues with `545=6=45+45+144=14=...`, and the test accuracy is 0/200.

</details>

**Next lesson** → [Lesson 4: Assembling the Transformer](04_transformer_block.md)
