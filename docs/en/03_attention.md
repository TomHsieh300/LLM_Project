**English** | [繁體中文](../zh-TW/03_注意力機制.md)

# Lesson 3: Attention, the heart of the Transformer

> This is the most important lesson in the whole course. Take your time, and print the shape at every step.

## Learning goals

- Get an intuitive feel for Query, Key and Value
- Be able to compute a tiny attention by hand
- Know how Q, K and V are computed from a vector, and why we divide by √d
- Understand why the causal mask is necessary
- Understand how multi-head attention cuts the heads apart and puts them back together
- Be able to read `CausalSelfAttention` in `model.py`

Lesson 1 already showed the **result** of attention: `=` gives 30% of its attention to `3` and 52% to `2`. This lesson opens the box and shows how those numbers are computed, step by step.

> Every number in this lesson comes from the addition model (`out/add.pt`), and the new `lesson3_attention.py` reproduces all of them.

---

## 3.1 The problem: a word's meaning depends on context

```
"I ate the apple"           → apple = fruit
"I bought a new Apple phone" → Apple = company
```

The embedding gives "apple" the same vector both times. We need a mechanism that lets each word **update its meaning based on the context**.

The addition model has exactly the same problem. Look at the character `=`:

- In `385+247=` and in `999+999=`, `=` is at position 8.
- So lesson 2's `tok_emb[=] + pos_emb[8]` is exactly the same, all 128 numbers.

But the next character to write is `6` in one and `1` in the other. From the vector of `=` alone, the model cannot possibly know what to write. `=` has to **collect information** from the characters before it.

The approach: let each word "look at" the other words and gather information from the relevant ones. That is **attention**.

## 3.2 Query, Key, Value: a library analogy

Every token produces three vectors:

| Vector | Analogy | Meaning |
|---|---|---|
| **Query (Q)** | the book I'm looking for | "What information do I need?" |
| **Key (K)** | the label on a book's spine | "What information can I offer?" |
| **Value (V)** | the book's contents | "If you pay attention to me, here's what I give you" |

The process:

1. Compare my **Q** with every word's **K** by taking the dot product, which gives a **relevance score**.
2. Pass the scores through **softmax** to turn them into proportions (they sum to 1).
3. Use those proportions to take a weighted average of every word's **V**. That is my new representation.

The math is a single line:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
```

> 📖 In the paper: this is **Scaled Dot-Product Attention** from section 3.2.1 of *Attention Is All You Need* (Figure 2, left).

## 3.3 Working through an example by hand

First with numbers small enough to compute by hand. Suppose there are 3 tokens, each with a 2-dimensional vector:

```
Q = [[1, 0],      K = [[1, 0],      V = [[10,  0],
     [0, 1],           [0, 1],           [ 0, 10],
     [1, 1]]           [1, 1]]           [ 5,  5]]
```

**Token 3** has Q = [1, 1]. Take its dot product with each K:

```
with token1: 1·1 + 1·0 = 1
with token2: 1·0 + 1·1 = 1
with token3: 1·1 + 1·1 = 2
```

Divide by √2 ≈ 1.41 → `[0.71, 0.71, 1.41]`.

Softmax: raise e to each number, then divide by the total.

```
e^0.71 ≈ 2.03    e^0.71 ≈ 2.03    e^1.41 ≈ 4.11    total ≈ 8.17
→ 2.03/8.17 ≈ 0.25    0.25    4.11/8.17 ≈ 0.50
```

Output = 0.25×[10,0] + 0.25×[0,10] + 0.50×[5,5] = **[5, 5]**

Token 3 pays the most attention to itself (50%) and also takes 25% each from tokens 1 and 2.

The real model does exactly the same thing, except the vectors have 32 numbers instead of 2, and there are 9 tokens instead of 3. Below we go through it with the real numbers.

## 3.4 Where do Q, K and V come from?

Q, K and V are all computed from the same input x by **linear layers**. A linear layer is lesson 0's `w·x + b`, except that x and the output are vectors and w becomes a table (a matrix). These weights are what the model learns.

```python
# compute the Q, K and V projections in one go (faster), then split them
self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
...
q, k, v = self.qkv(x).split(C, dim=2)
```

Follow the `=` in layer 1:

![Where Q, K and V come from, and how the heads are cut](../images/lesson3_qkv_en.svg)

1. **Input x:** the vector of `=`, 128 numbers. Before attention it goes through LayerNorm, which brings the values to mean 0 and a similar size (lesson 4 covers this).
2. **One linear layer, 128 → 384:** the weight of `self.qkv` is a 384 × 128 table plus 384 biases, 49,536 parameters in all. It produces 384 numbers in one go.
3. **`split(128)`:** the first 128 are Q, the middle 128 are K, the last 128 are V. It is really three 128 → 128 linear layers, computed together because that is faster.
4. **Cut into heads:** each part is cut again into 4 heads of 32 numbers (section 3.7 explains why). The table in lesson 1 is **head 3**, which uses numbers 65 to 96 of each of Q, K and V.

Every position does the same, so each of the 9 positions has its own Q, K and V.

### Computing one Q·K

In head 3, the Q of `=` and the K of `3` each have 32 numbers. Multiply them in pairs and add up:

| | 1st | 2nd | 3rd | 4th | … | sum of 32 |
|---|---|---|---|---|---|---|
| Q(`=`) | −0.622 | −0.153 | 1.092 | 1.797 | … | |
| K(`3`) | 0.831 | −1.369 | 1.028 | 0.707 | … | |
| product | −0.517 | 0.209 | 1.122 | 1.270 | … | **10.72** |

That is the 10.7 in lesson 1's table. In the same way, Q(`=`)·K(`2`) = 13.81, the 13.8.

Nobody told the model that "`=` should look for the hundreds digits". What it learned is a set of weights that makes the Q of `=` and the K of the hundreds digits point in similar directions, so their dot product is large.

## 3.5 Why divide by √d?

d is how many numbers each head's Q and K have. In this model d = 32, and √32 ≈ 5.66.

### Seeing it: what happens if we don't divide

Feed the Q·K of the `=` row straight into softmax, and compare with dividing by √32 first:

![With and without dividing by √32](../images/lesson3_scaling_en.svg)

| | `\n` | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| Q·K | 2.8 | 10.7 | 1.3 | −22.8 | −3.2 | 13.8 | −10.5 | −28.1 | −5.7 |
| softmax directly | 0.0% | 4.3% | 0.0% | 0.0% | 0.0% | **95.7%** | 0.0% | 0.0% | 0.0% |
| ÷ √32, then softmax | 7.4% | **30.0%** | 5.6% | 0.1% | 2.6% | **51.9%** | 0.7% | 0.0% | 1.7% |

Without dividing, `2` takes 95.7% and `3` gets only 4.3%. The first answer digit needs 3 + 2, and the information from `3` is nearly thrown away.

Softmax is very sensitive to **differences**. `2` and `3` differ by 13.8 − 10.7 = 3.1 points, and e^3.1 ≈ 22, so `2` gets 22 times as much as `3`. After dividing by √32 the gap is 0.54 points, and e^0.54 ≈ 1.7, only 1.7 times as much.

(Strictly, this model was trained **with** the division by √32, and its weights were learned to fit it. The "softmax directly" row removes it afterwards, just to show how sensitive softmax is to large numbers.)

### Why do numbers get bigger as d grows?

A dot product adds up d products. The more terms you add, the more the total swings. An experiment with random numbers: every number is random with mean 0 and standard deviation 1, and we take the dot product of two random vectors 100,000 times:

| d | standard deviation of the dot product | √d | standard deviation after dividing by √d |
|---|---|---|---|
| 2 | 1.41 | 1.41 | 1.00 |
| 32 | 5.66 | 5.66 | 1.00 |
| 128 | 11.30 | 11.31 | 1.00 |
| 512 | 22.67 | 22.63 | 1.00 |

The standard deviation of the dot product is exactly √d. Dividing by √d brings the scores back to a standard deviation of 1, however big d is.

When the scores spread widely, softmax turns into "one near 100%, the rest near 0". Feed 9 random scores into softmax; on average, how much does the biggest one get?

| Standard deviation of the scores | 1 | 5.7 (= √32, not divided) | 22.6 (= √512) |
|---|---|---|---|
| The biggest one gets, on average | 34.0% | 82.0% | 95.3% |

### Why does this stop the model from learning?

Lesson 0 showed that the model relies on the gradient to know "which way to adjust". If a softmax cell has share p, the gradient with respect to its own score is p × (1 − p):

- p = 51.9%: 0.519 × 0.481 ≈ **0.25**
- p = 95.7%: 0.957 × 0.043 ≈ **0.04**

Once one cell is near 100%, the gradient is less than a sixth as big, and it shrinks further the closer it gets to 100%. The model has a hard time moving its attention to other characters. Dividing by √d keeps the scores in a reasonable range, so the gradient stays large enough.

> 📖 From section 3.2.1 of the paper: "the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients."

## 3.6 The causal mask: no peeking at the answer

During training, we feed in a whole stretch of text at once and ask the model to predict the next token at **every position**.

The problem: if position 3 could see token 4, it could just copy the answer and learn nothing.

The fix: set the attention scores for the "future" to `-∞`, which become 0 after softmax (e^−∞ = 0):

```
      sees→ t1    t2    t3    t4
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

### One real row

In `\n385+247=`, the `3` (position 1) has to guess the next character, and the answer is `8`. Here is its row in layer 1, head 3:

| | `\n` | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| Q·K ÷ √32 | −1.75 | −0.93 | 1.22 | −0.78 | −1.80 | 0.60 | 1.57 | 0.26 | −0.49 |
| softmax without the mask | 1.3% | 3.0% | **25.9%** | 3.5% | 1.3% | 13.9% | **36.5%** | 9.9% | 4.6% |
| with the mask (what the model uses) | **30.6%** | **69.4%** | · | · | · | · | · | · | · |

Without the mask, position 1 would put 25.9% of its attention on `8`, which is exactly the answer it is meant to guess. With the mask, the last 7 cells become −∞, and it can only split its attention between `\n` and `3`.

Note that the mask is applied **before** softmax, so the two remaining cells are re-shared to add up to 100%.

This is why GPT is called a **decoder-only / causal** model.

> 📖 In the paper: section 3.2.3 says the decoder must block "leftward information flow", and it does so with exactly this lower-triangular mask.

> 💡 This also makes training very efficient: a 128-character text = 128 "predict the next character" exercises at the same time, each seeing only the characters before it.

## 3.7 Multi-head attention: looking from several angles at once

One set of Q/K/V can express only one "attention pattern". But there are many jobs to do. In language, for example:

- Head 1: who does this pronoun refer to?
- Head 2: what is the subject of this verb?
- Head 3: what was the previous word?

So we cut the vector into several parts, run attention on each part independently, and put them back together at the end. This model has `n_embd = 128` and `n_head = 4`, so each head has 32 numbers.

### The 4 heads of layer 1

The figure shows the 4 attention tables for `\n385+247=` in layer 1. Each head has its own Q, K and V (the 4 pieces cut out in section 3.4), so each computes a completely different table:

![The 4 heads of layer 1](../images/lesson3_heads_en.svg)

Look only at the `=` row at the bottom:

| head | What `=` attends to most |
|---|---|
| head 1 | `7` 48.5%, `=` itself 17.0%, `5` 14.2% |
| head 2 | `4` 93.7% |
| head 3 | `2` 51.9%, `3` 30.0% |
| head 4 | `4` 93.0% |

The four heads look at the same time, and each gets different information. (Reading a head as "it is looking for X" is only a guess from the numbers. For example, heads 2 and 4 both look at `4`, but they take different V's, so they carry away different information.)

### Putting them back together

Each head produces its own result of 32 numbers (the "add up V in proportion" step from section 3.3). They are put back together in two steps:

1. **Place them side by side:** 4 heads × 32 = 128 numbers. Head 3's result goes in positions 65 to 96.
2. **One more linear layer, `self.proj` (128 → 128):** mixes the results of the 4 heads.

The real numbers for the `=` position (first 4 only):

| | Numbers |
|---|---|
| head 3's result (32) | `[−0.248, −0.044, 0.151, −0.232, …]` |
| 4 heads side by side (128) | head 1's 32, head 2's 32, head 3's 32, head 4's 32 |
| after `self.proj` (128) | `[−0.375, −0.003, −0.067, −0.333, …]` |

These final 128 numbers are added back to the original vector of `=` (this is called a residual connection; lesson 4 covers it). Now the vector of `=` carries information from `3`, `2`, `4` and `7`, and it is no longer the same as the `=` in `999+999=`.

```python
# split into heads: (B, T, C) -> (B, n_head, T, head_dim)
q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
...
# put the heads back together: (B, n_head, T, head_dim) -> (B, T, C)
y = y.transpose(1, 2).contiguous().view(B, T, C)
return self.resid_drop(self.proj(y))
```

> Why 4 heads of 32 instead of one of 128? The amount of computation is about the same (dot products over 128 numbers either way), but 4 heads can share out attention in 4 different ways at once. One head's softmax can only give one way.

> 📖 In the paper: section 3.2.2, **Multi-Head Attention** (Figure 2, right). The paper uses h = 8 heads and d_model = 512, so each head has 64 dimensions.

## 3.8 Reading the full code

Now open `model.py` and read `CausalSelfAttention.forward()` from the top.

```python
def forward(self, x):
    B, T, C = x.shape                                    # B = batch, T = sequence length, C = vector size
    q, k, v = self.qkv(x).split(C, dim=2)                # 3.4: one linear layer makes Q, K, V
    q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # 3.7: cut into heads
    k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
    v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)     # Q·K ÷ √d (3.5)
    att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # 3.6: causal mask
    att = F.softmax(att, dim=-1)                         # each row sums to 1
    att = self.attn_drop(att)                            # dropout, only active in training
    y = att @ v                                          # add up V in proportion
    y = y.transpose(1, 2).contiguous().view(B, T, C)     # 3.7: heads back together
    return self.resid_drop(self.proj(y))                 # 3.7: mix once more
```

The tensor shape at each line:

| Code | Shape | This lesson's example | Training (default settings) |
|---|---|---|---|
| `x` | (B, T, C) | (1, 9, 128) | (32, 128, 128) |
| `self.qkv(x)` | (B, T, 3C) | (1, 9, 384) | (32, 128, 384) |
| `q, k, v` (after splitting heads) | (B, nh, T, hd) | (1, 4, 9, 32) | (32, 4, 128, 32) |
| `att = q @ k.transpose(-2,-1)` | (B, nh, T, T) | (1, 4, 9, 9) | (32, 4, 128, 128) |
| `y = att @ v` | (B, nh, T, hd) | (1, 4, 9, 32) | (32, 4, 128, 32) |
| after putting back together | (B, T, C) | (1, 9, 128) | (32, 128, 128) |

B = batch size, T = sequence length, C = vector size, nh = number of heads, hd = dimensions per head.

The shape (1, 4, 9, 9) of `att` is the figure in 3.7: 4 heads, each with a 9 × 9 table.

> 💡 Notice that `att` has shape T×T: double the sequence length and the table has four times as many cells. This is why long context is expensive.

`transpose(-2, -1)` swaps the last two dimensions of K, turning (T, hd) into (hd, T), so that (T, hd) @ (hd, T) gives (T, T): every position's Q is paired once with every position's K.

---

## Hands-on

**1. Check the hand calculation from 3.3 with PyTorch:**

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

# add the causal mask
mask = torch.tril(torch.ones(3, 3))
att2 = (Q @ K.T / math.sqrt(2)).masked_fill(mask == 0, float("-inf"))
print(torch.softmax(att2, dim=-1))   # the upper triangle should be all 0
```

**2. Open up the real model.** `lesson3_attention.py` redoes `CausalSelfAttention.forward()` by hand and prints every step. Train the addition model first (see the README):

```
python lesson3_attention.py
```

It prints every number in this lesson: Q·K, softmax before and after dividing by √32, the whole 9 × 9 table, and the `=` row of all 4 heads. The last line, `Same as model.py's CausalSelfAttention: True`, means the hand-made result matches the model exactly.

Try another problem or another layer:

```
python lesson3_attention.py --prompt "583+742=" --layer 1 --head 3
```

### Exercises

1. Why, with the mask, is the attention of the first token always `[1, 0, 0]`?
2. With `n_embd=128, n_head=4`, how many parameters do `self.qkv` and `self.proj` have in total?
3. **Experiment**: comment out the `masked_fill` line in `model.py` and train for 500 steps. The train loss becomes suspiciously low, yet the generated text is gibberish. Why? (Remember to change it back afterwards!)
4. Run `python lesson3_attention.py --prompt "583+742="`. Does the `=` in layer 1, head 3 still look at the two hundreds digits? What does this tell you: does this head choose by "which character it is" or by "where the character is"?
5. With d = 512, roughly what is the standard deviation of the dot product of two random vectors? What do you divide by to bring it back to 1?

<details>
<summary>Answers</summary>

1. The first token can only see itself and everything else is -∞, so after softmax only itself remains, = 1.
2. qkv: 128×384 + 384 (bias) = 49,536; proj: 128×128 + 128 = 16,512. Total 66,048.
3. Without the mask, every position can directly see "the next character" (the answer), so the loss is very low. But during generation there are no future characters to peek at, and the model never learned real prediction, so it outputs gibberish. This is a classic case of **data leakage**. The row in 3.6 is an example: without the mask, position 1 put 25.9% of its attention on the answer `8`.

   Measured (addition data, 500 steps): with the mask, train loss is about 1.75; without the mask, it drops to **0.031**. But given `123+456=`, it continues with `545=6=45+45+144=14=...`, and its test accuracy is 0/200.
4. Yes. `=` gives `5` 23.2% and `7` 56.7%, which are exactly the hundreds digits of 583 and 742. The hundreds digits changed, but their positions did not (still positions 1 and 5), and head 3 still finds them. So this head chooses mainly by **position**, which is what lesson 2's `pos_emb` is for. (The Q·K numbers barely change either: `\n` is still 2.8 and `+` is still −3.2.)
5. About √512 ≈ 22.6 (the experiment gave 22.67). Dividing by √512 brings it back to 1.

</details>

**Next lesson** → [Lesson 4: Assembling the Transformer](04_transformer_block.md)
