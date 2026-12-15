**English** | [繁體中文](../zh-TW/04_Transformer_Block.md)

# Lesson 4: Assembling the Transformer (MLP, residual, LayerNorm)

## Learning goals

- Understand the role of the MLP in a Transformer, and why it must have a non-linear function such as GELU
- Understand why residual connections and LayerNorm make deep networks trainable
- See for yourself how one vector turns into an answer, layer by layer
- Be able to read the whole `GPT` class and count its parameters

Lesson 3 took attention apart. This lesson adds the remaining pieces, then follows the `=` in `385+247=` from start to finish: how it goes from "no idea what the answer is" to lesson 1's "87.54% it's a 6".

> Every number in this lesson comes from the addition model (`out/add.pt`), and the new `lesson4_block.py` reproduces all of them.

---

## 4.1 The structure of a Transformer Block

A Block does just two things, each wrapped in a layer of "protection":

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
   │      MLP          ← each token thinks on its own ("back at your desk")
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

Just two lines, but they use three new pieces:

| Piece | Where | In one sentence |
|---|---|---|
| **MLP** | `self.mlp` | each position processes itself, without exchanging information with others (4.3) |
| **residual connection** | the `x +` in `x = x + ...` | never rewrite the vector, only add something on top (4.4) |
| **LayerNorm** | `self.ln1`, `self.ln2` | bring the values back to a fixed range before the next step (4.5) |

GPT is just this Block stacked N times (4 in this project, 96 in GPT-3).

> 📖 In the paper: the **right half** of Figure 1 (the decoder) is this project's model, minus the middle cross-attention layer that connects to the encoder, because GPT has no encoder. You can skip the encoder on the left. Also, the paper puts LayerNorm after the residual (Post-LN), while this project puts it before (Pre-LN); see 4.5.

## 4.2 The big picture first: how one vector becomes an answer

Before taking the pieces apart, look at what the whole model does.

The vector at the `=` position starts at the embedding and goes through 4 layers, each with one attention and one MLP, for 8 steps in all. After each step we "peek": **if the model had to answer right here, what would it say?**

How to peek: send the current vector straight into the final `ln_f` and `head` (covered in 4.7) and compute the probabilities of the 13 characters. This trick is called the **logit lens**.

![The vector of "=" keeps getting added to](../images/lesson4_stream_en.svg)

| After | Size of what's added | Vector size after | Chance of "6" | Most likely character then |
|---|---|---|---|---|
| embedding | | 0.75 | 5.3% | `1` (25.9%) |
| layer 1 attention | 2.39 | 2.66 | 12.2% | `=` (36.1%) |
| layer 1 MLP | 2.26 | 4.27 | 11.1% | `=` (33.6%) |
| layer 2 attention | 2.44 | 5.48 | 15.9% | `=` (24.0%) |
| layer 2 MLP | 1.86 | 6.15 | 10.1% | `7` (24.2%) |
| layer 3 attention | 3.01 | 7.13 | 21.2% | `7` (21.7%) |
| layer 3 MLP | 5.66 | 8.34 | **54.8%** | `6` (54.8%) |
| layer 4 attention | 1.83 | 7.74 | 54.9% | `6` (54.9%) |
| layer 4 MLP | 11.46 | 14.39 | **87.5%** | `6` (87.5%) |

"Vector size" is the square root of the sum of the squares of the 128 numbers, that is, the length of the vector.

A few things this table shows:

1. **At first it has no idea.** The embedding only says "I am `=`, at position 8", nothing about the problem, so the chance of `6` is just 5.3%.
2. **The answer is built up a little at a time.** Every step is "the old vector + a newly computed vector". That is the residual connection of 4.4.
3. **The big jumps come late.** The chance of `6` jumps at the layer 3 MLP (21.2% → 54.8%) and the layer 4 MLP (54.9% → 87.5%). Earlier layers mainly move information around: as lesson 3 showed, layer 1's attention brings the information of `3` and `2` over to `=`.
4. The final 87.5% is lesson 1's 87.54%, because the last "peek" is exactly the model's real output.

> An honest note: the model was only trained to output its answer after the last layer. Peeking in the middle is not something it was built to do, so treat the middle rows only as a rough trend.

## 4.3 MLP: each token processes itself

```python
nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # expand 4x
nn.GELU(),                              # non-linearity, so the network can learn complex functions
nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # shrink back
```

With `n_embd=128`, the first layer is 128 → 512 (expand) and the second is 512 → 128 (shrink back). GELU in the middle is applied to each of the 512 numbers **separately**.

![The MLP and GELU](../images/lesson4_mlp_en.svg)

### What GELU does

| input | −3 | −2 | −1 | −0.5 | 0 | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|---|---|
| GELU | −0.004 | −0.046 | −0.159 | −0.154 | 0 | 0.346 | 0.841 | 1.954 | 2.996 |

Positive numbers pass through almost unchanged; negative numbers are squashed toward 0 (never below about −0.17).

What really happens in the addition model's layer 1, at the `=` position: of the 512 expanded numbers, 178 are positive and pass through almost unchanged; the other 334 are negative and get squashed to between −0.17 and 0. Think of 512 "switches", where each position turns on a different set depending on its content.

### Why must there be a GELU?

Without GELU, two linear layers in a row are still one linear layer:

```
W₂(W₁x) = (W₂W₁)x
```

W₂W₁ is just another 128 × 128 table, however many layers you stack. And attention computes a "weighted average", which is also close to linear. **Throughout the network, these non-linear functions are what let it learn complex functions.**

Lesson 0's example had only w and b, so it could only draw straight lines. With a non-linearity, the network can draw curved shapes, such as a rule with a threshold like "if the ones digits add up to 10 or more, carry".

### Other facts

- Why expand 4x? It follows the original paper: the base model has d_model = 512 and d_ff = 2048.
- Research suggests factual knowledge is tied to the MLP: the 2022 ROME paper (*Locating and Editing Factual Associations in GPT*) found that factual predictions are driven by a set of steps in "middle-layer feed-forward modules". 3Blue1Brown's Chapter 7 is about exactly this.
- The MLP holds about **2/3** of each layer's parameters: 131,712 of a layer's 198,272 (66.4%).

## 4.4 Residual connection: the information highway

`x = x + f(x)` instead of `x = f(x)`.

The figure in 4.2 is what a residual looks like: the thick line through the middle is the **residual stream**, and every attention and MLP only "adds" its result onto it, never replacing the whole vector.

### Why does it matter?

Suppose we stack 96 layers and each one completely rewrites its input:

- Information from layer 1 would go through 95 transformations before reaching the output, and be unrecognizable by then.
- During backpropagation, the gradient gets multiplied 96 times, so it easily shrinks to 0 (vanishing gradient) or blows up. This is the same problem as the RNN in lesson 1.

With the residual, each layer only has to learn "**what to add on top of what is already there**".

- **Information:** the `3` and `2` brought in by layer 1's attention stay in the stream, and the MLPs of layers 3 and 4 can still reach them.
- **Gradient:** the gradient of `x + f(x)` with respect to x is `1 + f'(x)`. That `1` guarantees the gradient a direct path back, so it cannot be multiplied away.

This idea comes from the 2015 ResNet paper, which trained networks up to 152 layers deep on ImageNet.

## 4.5 LayerNorm: bringing values back to a normal range

### How it works

LayerNorm does three things to **each position's vector** separately:

1. Subtract the mean, so the mean becomes 0.
2. Divide by the standard deviation, so the standard deviation becomes 1.
3. Multiply by a learnable scale γ (`weight`) and add a learnable shift β (`bias`).

A simple example:

```
[2.0, 4.0, 6.0]: mean 4, standard deviation 1.633
→ (2−4)/1.633, (4−4)/1.633, (6−4)/1.633
→ [−1.22, 0.0, 1.22]
```

### The real numbers

Layer 1's `ln1` receives the embedding of `=` (lesson 2's `tok_emb + pos_emb`):

| | First 4 numbers | Mean | Standard deviation |
|---|---|---|---|
| input | `[0.012, −0.009, −0.002, −0.010, …]` | 0.0005 | 0.066 |
| ① ② subtract mean, divide by std | `[0.182, −0.137, −0.033, −0.160, …]` | 0 | 1 |
| γ (learned) | `[0.898, 0.875, 0.855, 0.880, …]` | | |
| β (learned) | `[−0.028, −0.033, −0.022, 0.052, …]` | | |
| ③ output = ② × γ + β | `[0.135, −0.153, −0.050, −0.089, …]` | | 0.85 |

When lesson 3, section 3.4 said "before attention it goes through LayerNorm", this is the step it meant.

### Why is it needed?

Look at the table in 4.2: the vector size grows from 0.75 to 14.39, a factor of 19. If every layer worked on the stream directly, layer 1 would see tiny numbers and layer 4 large ones, and each layer would have to cope with a completely different range. LayerNorm gives every layer input in roughly the same range, which makes training more stable.

You can see directly what removing it does. If layer 1 skipped LayerNorm, attention would get small numbers with a standard deviation of only 0.066, every Q·K would be close to 0, and softmax would share attention out evenly. The `=` row in head 3:

| | `\n` | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| with LayerNorm | 7.4% | **30.0%** | 5.6% | 0.1% | 2.6% | **51.9%** | 0.7% | 0.0% | 1.7% |
| without LayerNorm | 11.3% | 11.2% | 11.2% | 10.8% | 11.2% | 11.3% | 10.9% | 10.9% | 11.2% |

Every cell is close to 1/9 ≈ 11%, and `=` can no longer tell what to look at.

> We use **Pre-LN** (LayerNorm first, then attention/MLP), as do GPT-2's official code and the GPT-3 paper (which calls it pre-normalization). The original paper uses `LayerNorm(x + Sublayer(x))`. The advantage of Pre-LN is that nothing sits on the residual stream itself, so the `x +` path runs straight through.

## 4.6 What happens if you remove a piece?

Every piece is said to be important, so let's remove them and see. On the trained model, we remove **one piece of one layer** at a time, leave everything else alone, and give it 200 unseen addition problems (the same set as `quiz_add.py`). The full model gets 174 right.

![Remove one piece of the trained model](../images/lesson4_ablation_en.svg)

| Removed | layer 1 | layer 2 | layer 3 | layer 4 |
|---|---|---|---|---|
| attention | 0 | 75 | 96 | 154 |
| MLP | 11 | 75 | 78 | 21 |
| attention's residual (`x = attn(...)`, not added back to x) | 5 | 0 | 1 | 3 |
| LayerNorm (both `ln1` and `ln2`) | 0 | 60 | 139 | 168 |

- **The residual is the most fatal:** whichever layer loses it, fewer than 3% are right. The stream is cut, and everything built up before is lost.
- **Layer 1's attention is essential:** without it, 0 right. It moves the digits' information over to `=`; without that step, nothing after it can work.
- **Layer 4's MLP is also key:** without it, 21 right. This matches the table in 4.2, where the last big step is the one it takes.
- **Removing layer 1's LayerNorm gives 0, layer 4's only drops to 168:** layer 1's input is especially small (standard deviation 0.066) and most needs bringing back up; by layer 4, the values in the stream are steadier.

> An honest note: this removes a piece from a **trained** model, which has no chance to adapt. It shows that "this model depends on these pieces", not that "without this piece it could not be trained". Finding that out takes retraining; see exercise 3.

## 4.7 The complete GPT

Read `GPT.forward()` in `model.py`:

```python
x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # lesson 2: token meaning + position
for block in self.blocks:                              # lessons 3, 4: N Transformer layers
    x = block(x)
logits = self.head(self.ln_f(x))  # (B, T, vocab_size)
```

The last line does two things:

1. `self.ln_f`: one more LayerNorm at the end. After 4 layers the stream has grown to 14.39, so it is brought back first.
2. `self.head`: a 128 → 13 linear layer (no bias) that turns the vector into 13 scores (logits), one per character.

The 13 logits at the `=` position:

| character | `6` | `7` | `5` | `8` | `=` | `+` | `4` | `\n` | `0` | `9` | `1` | `3` | `2` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logit | **10.18** | 7.99 | 6.70 | 1.93 | −0.20 | −0.42 | −0.43 | −1.60 | −2.20 | −3.30 | −3.39 | −7.13 | −8.00 |

After softmax: `6` 87.54%, `7` 9.75%, `5` 2.68%, and the rest about 0.03% together. These are the numbers from lesson 1, section 1.1.

## 4.8 Where are the parameters?

The real numbers for the addition model (`n_embd=128, n_layer=4, block_size=64, vocab_size=13`):

| Component | Calculation | Parameters |
|---|---|---|
| tok_emb | 13 × 128 | 1,664 |
| pos_emb | 64 × 128 | 8,192 |
| attention per layer | Lesson 3, exercise 2 | 66,048 |
| MLP per layer | 128×512+512 + 512×128+128 | 131,712 |
| LayerNorm ×2 per layer | 2 × (128+128) | 512 |
| **Per-layer subtotal** | | **198,272** |
| 4 layers | | 793,088 |
| final ln_f | 128+128 | 256 |
| head | 128 × 13 (no bias) | 1,664 |
| **Total** | | **804,864** |

This is exactly what `num_params()` prints. 98.5% of the parameters are in the 4 layers.

The general formula: with `block_size=128` (the default for training on text), the total is ≈ 810K + 256V, where V is the vocabulary size (tok_emb and head are 128V each).

> 💡 One Block has about `12 × n_embd²` parameters: attention has 4 of n_embd × n_embd (Q, K, V, proj), and the MLP has 8 (two of n_embd × 4n_embd). GPT-3 has n_embd=12288 and 96 layers: 12 × 12288² × 96 ≈ 174 billion, almost exactly its total of 175 billion.

---

## Hands-on

**1. Look at the model's structure and parameters:**

```python
import torch
from model import GPT, GPTConfig

cfg = GPTConfig(vocab_size=65)
m = GPT(cfg)
print(m)                          # print the whole model structure
print(m.num_params())             # 826368

for name, p in m.named_parameters():
    print(f"{name:35s} {tuple(p.shape)}")

x = torch.randint(0, 65, (2, 10))  # 2 sequences, 10 tokens each
logits, _ = m(x)
print(logits.shape)               # torch.Size([2, 10, 65]): 65 scores at every position
```

**2. Open up the trained addition model.** `lesson4_block.py` prints the table from 4.2; add `--ablate` to run the experiment from 4.6 (about 30 seconds to a minute):

```
python lesson4_block.py
python lesson4_block.py --ablate
python lesson4_block.py --prompt "583+742="
```

### Exercises

1. Use the formula in 4.8 to work out the total parameter count for `vocab_size=65` (`block_size=128`), and compare with `num_params()`.
2. If you double `n_embd` to 256, roughly how many times more parameters are there? Why?
3. In the Block, change `x = x + self.attn(...)` to `x = self.attn(...)` (removing the residual), train with `--n_layer 8`, and watch the loss.
4. Run `python lesson4_block.py --prompt "583+742="`. The answer is 1325, so `=` has to guess `1`. At which step does the chance of the right answer jump? Is it the same as for 385+247=?
5. In 4.6, removing the MLP hurts most in layers 1 and 4 (11 and 21 right), while the middle two layers only drop to 75 and 78. Can you explain layer 4 using the table in 4.2?

<details>
<summary>Answers</summary>

1. 793,088 + 16,384 (pos_emb 128 × 128) + 256 + 256×65 = 809,728 + 16,640 = **826,368**.
2. About 4 times (measured: 826,368 → 3,225,600, 3.9 times), because most parameters scale with `n_embd²`. The embedding and head scale only with `n_embd`, so it is not exactly 4.
3. The loss gets stuck. Measured (addition data, `--n_layer 8`, 1000 steps): with the residual, val loss drops from 2.59 to 1.66; without the residual around attention, val loss stays at **2.55**, almost exactly the 2.56 of random guessing, so it learns nothing at all. This matches 4.6: the residual is the piece you can least do without.
4. No. The real numbers: at the embedding, the chance of `1` is already 25.9% (as lesson 1 said, about half of the answers are 1000 or more, so "`1` after `=`" is common anyway). After layer 1's attention it drops to 7.6%, then jumps at **layer 2** (17.2% → 48.3% → 90.3%) and reaches 96 to 98% in layer 3. For 385+247= it only settles at the MLPs of layers 3 and 4. One possible explanation: to decide "does it carry into the thousands", you only need to check whether the two hundreds digits add up to enough; deciding whether the first digit is 6 or 7 also requires working out whether the tens carry, which is harder. (This is inferred from the numbers, not proven.)
5. In the table in 4.2, the layer 4 MLP pushes the chance of `6` from 54.9% to 87.5%, and the vector size jumps from 7.74 to 14.39: it is the biggest addition of the 8 steps. Without it, the model is stuck "halfway", and in many problems the first digit or later digits come out wrong. (Why the layer 1 MLP also matters cannot be seen from this table; it would take more experiments.)

</details>

**Next lesson** → [Lesson 5: Training](05_training.md)
