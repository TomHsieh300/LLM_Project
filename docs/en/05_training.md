**English** | [繁體中文](../zh-TW/05_訓練.md)

# Lesson 5: How a model "learns": loss, backpropagation, optimizer

## Learning goals

- Understand how training data is cut into (x, y)
- Understand what cross-entropy loss means, and the baseline of "random guessing"
- Understand the four steps of the training loop
- Read train loss / val loss to judge how the model is doing

---

## 5.1 Training data: x and y are one step apart

Open `get_batch()` in `train.py`:

```python
x = torch.stack([d[i : i + args.block_size] for i in ix])
y = torch.stack([d[i + 1 : i + args.block_size + 1] for i in ix])
```

For example, if the text is "hello!":

```
x = h e l l o
y = e l l o !
```

This means:
- After "h" → predict "e"
- After "he" → predict "l"
- After "hel" → predict "l"
- ...

A chunk of text of length T gives T practice problems at the same time (thanks to the causal mask from lesson 3).

**Note: no human labeling is needed.** The text itself is the answer. This is called **self-supervised learning**, and it is why LLMs can use the whole internet as training data.

## 5.2 Loss: how bad the guess is

At every position, the model outputs a set of probabilities. **Cross-entropy loss** looks at only one thing: **what probability did the correct answer get?**

```
loss = -log(probability of the correct answer)
```

| Probability of the correct answer | loss |
|---|---|
| 100% | 0 |
| 50% | 0.69 |
| 10% | 2.30 |
| 1% | 4.61 |

**Baseline**: with completely random guessing, every token gets probability 1/V, so loss = ln(V).
`train.py` prints this value at the start. The addition data has a vocabulary of only 13 characters (0-9, `+`, `=`, newline), so random guessing gives loss = ln(13) ≈ 2.56. After training, the loss should be far below this.

```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```

> 💡 **All of LLM pretraining is about minimizing this one number.** The pretraining objective of GPT-4 and Claude is this same line.

## 5.3 The four steps of the training loop

```python
_, loss = model(x, y)           # forward pass: how wrong are the predictions?
optimizer.zero_grad(set_to_none=True)  # clear the gradients from the previous round
loss.backward()                 # backpropagation: which way should each weight move?
optimizer.step()                # update the weights
```

1. Forward pass: compute the loss.
2. Clear the gradients from the previous round.
3. Backpropagation: compute the gradient of every parameter.
4. Update the parameters using the gradients.

### What is a gradient?

For each parameter w, the gradient tells you: "**If I make w a tiny bit larger, does the loss go up or down? By how much?**"
Then we take a small step in the direction that makes the loss go down:

```
w_new = w_old - learning rate × gradient
```

Picture yourself walking down a mountain in thick fog. You cannot see where the valley is. You can only feel which way the ground slopes down under your feet, so you take a step that way.

### Backpropagation

The model has 800K parameters. How do we get the gradient for every one of them? `loss.backward()` uses the **chain rule** from calculus and works backward from the loss, one layer at a time. PyTorch does this for you automatically. You only write the forward computation.

### The AdamW optimizer

The simplest method is the formula above (SGD). **AdamW** is an improved version:

- Each parameter has its own learning rate, which adjusts automatically based on past gradients
- It has "momentum", so it does not jump around because of one or two noisy steps
- `weight_decay`: keeps the weights from growing too large, which reduces overfitting

This project uses AdamW. It is also a common choice for training Transformers.

### Other tricks (all used in `train.py`)

| Trick | Code | Why |
|---|---|---|
| gradient clipping | `clip_grad_norm_(..., 1.0)` | Shrinks the gradient when it is too large, so one step does not jump too far and break the model |
| learning rate schedule | `OneCycleLR` | Small warm-up steps at the start, big steps in the middle, small steps for fine-tuning at the end |
| Dropout | `GPTConfig.dropout` | Randomly turns off some neurons during training, so the model cannot depend on any one path |

## 5.4 Reading the training output

This is real output from training on the addition data on an RTX 500 (about 1 minute in total):

```
Loss of random guessing: about 2.56
step     0 | train loss 2.603 | val loss 2.603 | 1s
step   500 | train loss 1.725 | val loss 1.722 | 8s
step  1000 | train loss 1.643 | val loss 1.647 | 16s
step  2000 | train loss 1.425 | val loss 1.422 | 31s
step  3000 | train loss 1.285 | val loss 1.283 | 46s
step  4000 | train loss 1.261 | val loss 1.262 | 63s
```

Then `quiz_add.py` tests the model on 200 addition problems it has **never seen**. Accuracy is **87%** (rerunning the same setup gives slightly different results; another run got 88.5%). Nobody taught the model to "carry". It worked that out from the examples on its own.

**Val loss** is computed on the 10% of the data that training never sees. It reflects the model's "real ability".

| What you see | Diagnosis | What to do |
|---|---|---|
| Both go down | Learning normally | Keep training |
| Both are stuck | Model too small, or wrong learning rate | Make the model bigger, tune the learning rate |
| Train keeps going down, **val starts going up** | **Overfitting**: memorizing the training data | More data, add dropout, stop earlier |
| Loss becomes nan | Numbers blew up | Lower the learning rate |

> 💡 On the addition data, the loss will not go down to 0: the first number on each line is random, so it cannot be predicted. What really matters is whether the answer after "=" is correct. That is what `quiz_add.py` checks.

---

## Hands-on

```bash
python make_data.py
```

```bash
python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
```

```bash
python quiz_add.py --ckpt out/add.pt
```

### Exercises

1. Record the train / val loss every 250 steps and plot them (Excel works).
2. Train with `--steps 500`. What is the test accuracy? What about `--steps 4000`?
3. Train once with `--lr 1e-2` and once with `--lr 1e-5`, and compare with the default `1e-3`.
4. Train on `data/input_en.txt` (a very small text file) for 3000 steps, and watch whether val loss starts going up at some point.

<details>
<summary>Answers</summary>

2. Measured: with `--steps 500`, accuracy is **0/200**. At that point the loss has only dropped to 1.74. The model has learned the format (digits after the equals sign, then a newline), but it mostly ignores the question and answers every problem with a fixed number such as `1011` or `100`. With `--steps 4000`, accuracy is 87 to 88.5%. The gap between "knows the format" and "can add" is only about 0.5 in loss.
3. The measured results do not fully match intuition:
   - `--lr 1e-2` (10 times larger): it **does not diverge**. Final val loss is 1.269 and accuracy is 85.5%, about the same as the default. The reason is that `train.py` has three layers of protection: the learning rate warms up first and then decays (`OneCycleLR`), gradient clipping, and Adam adjusting the step size of each parameter automatically. `lesson0_gd.py` from lesson 0 has none of these protections, so `--lr 0.5` diverges right away.
   - `--lr 1e-5` (100 times smaller): after 4000 steps, val loss is still 1.914 and accuracy is 0/200. The steps are too small to get anywhere.
4. Yes. Measured on the laptop: val loss first drops from 4.59 to 3.08 (at step 250), then climbs all the way back up to **5.07** (at step 3000), worse than at the start. Meanwhile train loss drops to 0.059. The data has only about 7,000 characters (6,989), and the model has 835,072 parameters, enough to memorize the whole training set. This is overfitting, and it shows why **big models need big data**.

</details>

**Next lesson** → [Lesson 6: Generation](06_generation.md)
