**English** | [繁體中文](../zh-TW/04_Transformer_Block.md)

# Lesson 4: Assembling the Transformer (MLP, residual, LayerNorm)

## Learning goals

- Understand the role of the MLP in a Transformer
- Understand why residual connections and LayerNorm let deep networks train
- Read the whole `GPT` class and work out its parameter count

---

## 4.1 The structure of a Transformer Block

A Block does just two things, and each one is wrapped in a layer of "protection":

```
        x
        │
   ┌────┴────┐
   │    LayerNorm
   │        │
   │    attention         ← tokens exchange information ("the meeting")
   │        │
   └──(+)───┘          ← residual connection
        │
   ┌────┴────┐
   │    LayerNorm
   │        │
   │      MLP          ← each token thinks on its own ("back at the desk to digest")
   │        │
   └──(+)───┘          ← residual connection
        │
      output
```

```python
def forward(self, x):
    x = x + self.attn(self.ln1(x))  # talk to the other tokens
    x = x + self.mlp(self.ln2(x))   # think it over alone
    return x
```

GPT is just this Block stacked N times (4 layers in this project, 96 in GPT-3).

> 📖 In the paper: the **right half** of Figure 1 (the decoder) is the model in this project, minus the middle cross-attention layer that connects to the encoder, because GPT has no encoder. You can skip the encoder on the left half. Also, the paper puts LayerNorm after the residual (Post-LN), while this project puts it before (Pre-LN). See 4.4.

## 4.2 MLP: each token processes itself

```python
nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # expand 4x
nn.GELU(),                              # non-linearity, so the network can learn complex functions
nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # shrink back
```

With `n_embd=128`, the first layer goes from 128 to 512 and the second goes from 512 back to 128.

- Attention only computes a "weighted average", which is linear at heart. **A non-linear function like GELU** lets the network learn complex functions.
- Why expand 4 times? This follows the original paper: the base model has d_model = 512 and d_ff = 2048.
- Research suggests that factual knowledge is tied to the MLP: the 2022 ROME paper (*Locating and Editing Factual Associations in GPT*) found that factual predictions are driven by a set of computation steps in "middle-layer feed-forward modules". Chapter 7 of 3Blue1Brown covers this.
- In large models, the MLP makes up about **2/3** of all parameters.

## 4.3 Residual connection: an information highway

`x = x + f(x)` instead of `x = f(x)`.

Why does it matter? Say we stack 96 layers, and every layer completely rewrites its input. Then:

- Information from layer 1 has to go through 95 transformations to reach the output. By then it is unrecognizable.
- During backpropagation, the gradient gets multiplied 96 times. It can easily shrink to 0 (vanishing gradient) or blow up.

With a residual, each layer only has to learn "**what to add on top of what is already there**". Information and gradients can both pass straight through along the `+` path.
This idea comes from the 2015 ResNet paper, which trained networks up to 152 layers deep on ImageNet.

## 4.4 LayerNorm: pulling numbers back into a normal range

With every layer, the size of the numbers can drift further off. LayerNorm normalizes each token's vector to mean 0 and variance 1 (then multiplies by a learnable scale and adds a learnable shift):

```
[2.0, 4.0, 6.0]  → LayerNorm →  [-1.22, 0.0, 1.22]
```

This keeps the input to every layer in a stable range, so training is more stable.

> We use **Pre-LN** (LayerNorm first, then attention/MLP). The official GPT-2 code and the GPT-3 paper (which calls it pre-normalization) both do this. The original paper uses `LayerNorm(x + Sublayer(x))`.

## 4.5 The complete GPT

Read `GPT.forward()` in `model.py`:

```python
x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
for block in self.blocks:                              # lessons 3 and 4: N Transformer layers
    x = block(x)
logits = self.head(self.ln_f(x))  # (B, T, vocab_size)
```

The first line adds token meaning and position (Lesson 2). The last line turns the result back into scores over the vocabulary.

The final `self.head` turns the 128-dimensional vector at each position into `vocab_size` scores (logits).
The token with the highest score is the one the model thinks is most likely to come next.

## 4.6 Where are the parameters?

Take `n_embd=128, n_layer=4, vocab_size=V` as an example:

| Component | Parameters | Calculation |
|---|---|---|
| tok_emb | 128V | V × 128 |
| pos_emb | 16,384 | 128 × 128 |
| attention per layer | 66,048 | Lesson 3, exercise 2 |
| MLP per layer | 131,712 | 128×512+512 + 512×128+128 |
| LayerNorm ×2 per layer | 512 | 2 × (128+128) |
| **Subtotal per layer** | **198,272** | |
| 4 layers | 793,088 | |
| final ln_f | 256 | |
| head | 128V | 128 × V (no bias) |

Total ≈ 810K + 256V. The program prints the actual number during training, so you can check it.

> When Lesson 5 trains on the addition data, it prints 804,864. That differs from this table because that run used `--block_size 64` (so pos_emb is only 64 × 128 = 8,192), and V = 13. Plug these in: 793,088 + 8,192 + 256 + 256 × 13 = 804,864. It matches exactly.

> 💡 The parameter count of one Block is about `12 × n_embd²`. GPT-3 has n_embd=12288 and 96 layers: 12 × 12288² × 96 ≈ 174 billion, almost exactly its total of 175 billion parameters.

---

## Hands-on

```python
import torch
from model import GPT, GPTConfig

cfg = GPTConfig(vocab_size=65)
m = GPT(cfg)
print(m)                          # print the whole model structure
print(m.num_params())             # total parameter count

for name, p in m.named_parameters():
    print(f"{name:35s} {tuple(p.shape)}")

x = torch.randint(0, 65, (2, 10))  # 2 samples, 10 tokens each
logits, _ = m(x)
print(logits.shape)               # (2, 10, 65): 65 scores at every position
```

### Exercises

1. Use the table in 4.6 to work out the total parameter count for `vocab_size=65`, and compare it with `num_params()`.
2. If you double `n_embd` to 256, roughly how many times larger does the parameter count get? Why?
3. Change `x = x + self.attn(...)` in the Block to `x = self.attn(...)` (removing the residual), train with `--n_layer 8`, and watch the loss.

<details>
<summary>Answers</summary>

1. 793,088 + 16,384 + 256 + 256×65 = 809,728 + 16,640 = **826,368**.
2. About 4 times, because most of the parameters scale with `n_embd²`.
3. The loss gets stuck. Measured (addition data, `--n_layer 8`, 1000 steps): with the residual, val loss drops from 2.59 to 1.66. Without the residual around attention, val loss stays at **2.55**, almost exactly the 2.56 of random guessing. The model learns nothing.

</details>

**Next lesson** → [Lesson 5: Training](05_training.md)
