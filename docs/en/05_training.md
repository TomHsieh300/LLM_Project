**English** | [繁體中文](../zh-TW/05_訓練.md)

# Lesson 5: How a model "learns" (loss, backpropagation, optimizer)

## Learning goals

- Understand how training data is cut into (x, y)
- Understand what cross-entropy loss means, the "random guessing" baseline, and how low the loss can possibly go on this data
- Understand the four steps of the training loop, and the safeguards `train.py` uses
- Be able to read train loss and val loss to judge the model's state, and see how "the loss going down" relates to "learning to add"

Lesson 0's training loop had only two parameters, w and b. This lesson is the same loop, except there are 800K parameters and the data is 60,000 lines of addition.

> The numbers in this lesson come from the addition model (`out/add.pt`), the new `lesson5_loss.py`, and one training run with the same settings as `train.py` that also took a test every 250 steps.

---

## 5.1 Training data: x and y differ by one position

Open `get_batch()` in `train.py`:

```python
ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
x = torch.stack([d[i : i + args.block_size] for i in ix])
y = torch.stack([d[i + 1 : i + args.block_size + 1] for i in ix])
```

`data/add.txt` starts with `864+394=1258`, then a newline. Take the first 12 characters:

```
x =  8  6  4  +  3  9  4  =  1  2  5  8
y =  6  4  +  3  9  4  =  1  2  5  8 \n
```

y is x shifted left by one. It means:

- seeing `8` → should predict `6`
- seeing `86` → should predict `4`
- seeing `864` → should predict `+`
- …
- seeing `864+394=` → should predict `1`

A stretch of text of length T gives T exercises at once (thanks to lesson 3's causal mask: each position sees only what comes before it).

In real training, `get_batch` picks 32 random starting points in the data each time (`batch_size`) and cuts 64 characters from each (`--block_size 64`). Because the starting points are random, a chunk often begins in the middle of a line. That is fine: the model still guesses the next character at every position. **One step = 32 × 64 = 2,048 exercises.**

**Note: no human labeling is needed.** The text itself is the answer. This is called **self-supervised learning**, and it is why LLMs can use the whole internet as training data.

> `train.py` keeps the last 10% of the data out of training. That part is the **validation data**, used to check whether the model really learned or is just memorizing (5.5).

## 5.2 Loss: how bad the guesses are

At every position the model outputs a set of probabilities (the 13 logits from lesson 4, section 4.7, after softmax). **Cross-entropy loss** looks at just one thing: **what probability the correct answer got**.

```
loss = −ln(probability of the correct answer)
```

| Probability of the correct answer | loss |
|---|---|
| 100% | 0 |
| 50% | 0.69 |
| 10% | 2.30 |
| 1% | 4.61 |

The higher the probability, the smaller the loss; as the probability approaches 0, the loss gets very large. So the model is pushed to "never be too unsure about the right answer".

```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```

The loss `train.py` prints is **the average loss over all positions**.

### One line, worked out

With the trained addition model, compute `385+247=632` one character at a time:

![The loss of one addition line](../images/lesson5_charloss_en.svg)

| The model sees | Has to guess | Chance of the right one | loss |
|---|---|---|---|
| `\n` | `3` | 11.2% | 2.19 |
| `\n3` | `8` | 10.0% | 2.31 |
| `\n38` | `5` | 9.2% | 2.39 |
| `\n385` | `+` | 100% | 0.00 |
| `\n385+` | `2` | 10.3% | 2.27 |
| `\n385+2` | `4` | 10.4% | 2.26 |
| `\n385+24` | `7` | 9.3% | 2.37 |
| `\n385+247` | `=` | 100% | 0.00 |
| `\n385+247=` | `6` | 87.5% | 0.13 |
| `…=6` | `3` | 81.8% | 0.20 |
| `…=63` | `2` | 94.7% | 0.05 |
| `…=632` | `\n` | 100% | 0.00 |

This line averages 1.182. There are clearly different kinds of characters:

- **The question's digits (loss about 2.2 to 2.4):** the two numbers are generated randomly by `make_data.py`, so there is no rule to guess them by. The best you can do is give the 10 digits roughly equal chances. ln(10) = 2.30, exactly this size.
- **The answer (loss 0.00 to 0.20):** once the whole question has been seen, the answer can be worked out.
- **The format (loss 0.00):** after three digits there must be a `+` or `=`, and after the answer a newline. The model has learned this perfectly.

### The whole validation set

`lesson5_loss.py` splits the whole validation set the same way:

| Characters being guessed | Count | Average loss |
|---|---|---|
| question (the two numbers, `+`, `=`) | 46,648 | 1.801 |
| answer (the digits after `=`, and the newline) | 26,990 | 0.331 |
| all | 73,638 | **1.262** |

The overall average, 1.262, is the same as the val loss of 1.262 that `train.py` prints at the end of training.

### Baselines: the worst and the best

**The worst (random guessing):** every token gets probability 1/V, so loss = ln(V). `train.py` prints this value at the start. The addition data has 13 characters, and ln(13) ≈ 2.56. The untrained model's loss is 2.603, right around there.

**The best (the lowest possible):** even if the model learned addition perfectly, it still could not guess the two numbers in the question. Each line has two random numbers from 0 to 999, so the unavoidable loss is ln(1000) + ln(1000) = 13.82. A line has 12.27 characters on average (including the newline), so **even a perfect model averages 13.82 ÷ 12.27 = 1.126 per character**.

So the addition model's loss will never reach 0. Going from 2.56 down to 1.26 already covers (2.56 − 1.26) ÷ (2.56 − 1.13) ≈ 91% of the way.

> 💡 **All of LLM pretraining is just minimizing this one number.** The pretraining objective of GPT-4 and Claude is this same line. Real text also has parts that cannot be guessed (what the next sentence will be about, for instance), so large language models do not reach a loss of 0 either.

## 5.3 The four steps of the training loop

```python
_, loss = model(x, y)           # forward pass: how wrong are the predictions?
optimizer.zero_grad(set_to_none=True)  # clear the gradients from the previous round
loss.backward()                 # backpropagation: which way should each weight move?
optimizer.step()                # update the weights
```

1. Forward pass: compute the loss
2. Clear the previous round's gradients (lesson 0, section 0.5 explained why: `.grad` accumulates)
3. Backpropagation: compute the gradient of every parameter
4. Update the parameters according to their gradients

This is the same loop as lesson 0's `lesson0_gd.py` (there you wrote `w -= lr * w.grad` by hand; here the optimizer does it), except with 804,864 parameters instead of 2.

### What is a gradient?

For each parameter w, the gradient tells you: "**if I nudge w up a little, does the loss go up or down, and by how much?**"

Then we take a small step in the direction that lowers the loss:

```
w_new = w_old − learning rate × gradient
```

Picture walking down a mountain in thick fog. You can't see the valley; you can only feel which way the ground slopes under your feet, so you take a step that way.

### Backpropagation

The model has 800K parameters, so how do we get the gradient of each one? Lesson 0, section 0.3's "nudge it a little and see" method runs the network once more for every parameter: 800K times here. Far too slow.

`loss.backward()` uses the **chain rule** from calculus to work backward from the loss, layer by layer, and gets all 800K gradients in one go. PyTorch does this for you automatically; you only write the forward computation.

### Optimizer: AdamW

The simplest approach is the formula above (SGD). **AdamW** is an improved version:

- each parameter has its own step size, adjusted automatically from its gradient history
- it has "momentum", so it doesn't jump around because of one or two noisy steps
- `weight_decay` (0.1 in this project): keeps the weights from growing too large, which reduces overfitting

This project uses AdamW, which is also a very common choice for training Transformers.

### Other safeguards (all used in `train.py`)

The numbers below come from the run that kept extra records:

| Technique | Code | What it does | What actually happened |
|---|---|---|---|
| learning rate schedule | `OneCycleLR(..., pct_start=0.05)` | warm up over the first 5% of steps (200 steps), then slowly decrease to 0 | step 0: 0.00004 → step 200: 0.001 → step 2000: 0.00054 → near 0 at the end |
| gradient clipping | `clip_grad_norm_(..., 1.0)` | if all the gradients together have a size over 1, scale them down proportionally | 1.46 at the first step; median 0.74 over the run; 6.3% of the 4000 steps were scaled down, the largest being 4.97 |
| dropout | `GPTConfig.dropout = 0.1` | during training, randomly set 10% of the numbers to 0, forcing the model not to rely on particular paths | the loss during training is a bit higher than the train loss measured at the same moment with dropout off (the figure in 5.4: the light blue line stays above the dark blue one; at step 4000 it is 1.358 vs 1.271) |

Why warm up? At the start the parameters are random, the gradients are large and their direction is unreliable. Take small steps first, and speed up once the model has found its footing. Lowering the rate to near 0 at the end lets the model fine-tune at the bottom of the valley instead of overshooting again and again.

## 5.4 One whole training run

Here is the real output of training on the addition data on an RTX 500, the run that produced `out/add.pt` (about 1 minute in all):

```
Loss of random guessing: about 2.56
step     0 | train loss 2.603 | val loss 2.603 | 1s
step   500 | train loss 1.725 | val loss 1.722 | 8s
step  1000 | train loss 1.643 | val loss 1.647 | 16s
step  2000 | train loss 1.425 | val loss 1.422 | 31s
step  3000 | train loss 1.285 | val loss 1.283 | 46s
step  4000 | train loss 1.261 | val loss 1.262 | 63s
```

Then `quiz_add.py` gives it 200 addition problems it has **never seen**, and it gets 174 right (**87%**). The model was never taught "carrying"; it worked it out from the examples on its own.

### How the loss relates to "can it add?"

From the loss alone, it is hard to tell when the model learns to add. So we trained again with the same settings and stopped every 250 steps to give the same 200-problem test:

![One whole training run](../images/lesson5_curves_en.svg)

The answers to the first 5 problems at different times:

| Step | val loss | Right | 654+114=768 | 25+759=784 | 281+250=531 | 228+142=370 | 754+104=858 |
|---|---|---|---|---|---|---|---|
| 0 | 2.603 | 0 | 2 | (empty) | 23 | 23222 | 23 |
| 250 | 1.787 | 1 | 100 | 1005 | 1005 | 1005 | 100 |
| 500 | 1.726 | 1 | 1111 | 1111 | 1111 | 711 | 1111 |
| 750 | 1.677 | 0 | 700 | 776 | 600 | 400 | 900 |
| 1000 | 1.648 | 3 | 871 | 771 | 511 | 471 | 1017 |
| 1250 | 1.594 | 12 | **768** | 783 | 513 | **370** | **858** |
| 2000 | 1.408 | 68 | **768** | 884 | **531** | 360 | **858** |
| 2500 | 1.352 | 126 | **768** | 884 | 532 | 470 | 868 |
| 3000 | 1.297 | 152 | **768** | 884 | **531** | **370** | **858** |
| 4000 | 1.272 | 161 | **768** | **784** | **531** | **370** | **858** |

You can see the order in which the model learns:

1. **Step 0:** spits out random characters.
2. **Steps 250 to 500:** learns the **format**: after `=` come a few digits, then a newline. But it ignores the question completely and answers `1005` or `1111` to everything. The loss has already dropped from 2.60 to 1.73, most of the total progress, because the format characters (`+`, `=`, newline) quickly become easy to guess.
3. **Steps 750 to 1000:** starts paying attention to the question. The size of the answer is roughly right (654+114 gets 700, 25+759 gets 776), but the sums are not yet correct.
4. **Step 1250:** some problems come out exactly right. 654+114 and 754+104 need no carry, and stay right from then on; 228+142 has a carry, is right at step 1250, wrong again at steps 2000 and 2500, and only settles at step 3000.
5. **Steps 1500 to 3000:** accuracy climbs from 12 to 152. Over this stretch the val loss only goes from 1.545 to 1.297: **the loss drops by just 0.25, while 140 more problems come out right**.

Two things worth remembering from the last points:

- **The loss is a coarse measure.** Most of it comes from the unguessable numbers in the questions (5.2), and progress on the answers is only a small part of the average. To know whether a model can do something, test it directly. That is what `quiz_add.py` is for.
- **The same settings give somewhat different results each time.** This run got 161 right (80.5%), `out/add.pt` got 174 (87%), and an earlier run got 88.5%. This run stopped for tests along the way (`generate` uses random numbers), so from then on it drew different batches than `train.py` would.

### Reading train loss and val loss

**Val loss** is computed on the 10% of the data the model never trained on, so it reflects the model's "real ability".

| What you see | Diagnosis | What to do |
|---|---|---|
| both go down | learning normally | keep training |
| both are stuck | model too small, or wrong learning rate | make the model bigger, tune the learning rate |
| train keeps going down, **val starts going up** | **overfitting**: memorizing the training data | more data, more dropout, stop earlier |
| loss becomes nan | numbers blew up | lower the learning rate |

The addition model's train and val loss are almost identical (at 4000 steps: 1.261 and 1.262), which means it is not memorizing. With 60,000 lines of data and 800K parameters, it cannot memorize them, so it has to learn the rule. Exercise 4 shows the opposite situation.

---

## Hands-on

```
python make_data.py
```

```
python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
```

```
python quiz_add.py --ckpt out/add.pt
```

```
python lesson5_loss.py
```

`lesson5_loss.py` prints the x and y from 5.1, the character-by-character loss of the line in 5.2, the split statistics over the validation data, and the lowest possible loss. Try another line:

```
python lesson5_loss.py --line "999+999=1998"
```

### Exercises

1. Record the train / val loss every 250 steps and plot it (Excel is fine).
2. Train with `--steps 500`. What is the test accuracy? What about `--steps 4000`?
3. Train once each with `--lr 1e-2` and `--lr 1e-5`, and compare with the default `1e-3`.
4. Train on `data/input.txt` (a very small text file) for 3000 steps, and watch whether val loss starts going up at some point.
5. In the table in 5.2, the chance of guessing `3` after `\n` is 11.2%, not 10%, while the model gives `0` only 0.1%. Why? (Hint: `make_data.py` writes numbers without leading zeros.)

<details>
<summary>Answers</summary>

2. Measured: `--steps 500` gives **0/200**. At that point the loss has only dropped to 1.74. The model has learned the format (digits after the equals sign, then a newline) but mostly ignores the question, answering every problem with a fixed number such as `1011` or `100`. The table in 5.4 shows this stage. `--steps 4000` gives 87 to 88.5%. Between "knows the format" and "can add", the loss differs by only about 0.5.

   Note: `--steps 500` is not the same as "step 500 of the 4000-step run". `OneCycleLR` schedules by the total number of steps, so a 500-step run has brought its learning rate down to 0 by step 500, and the result is a bit different.
3. The measured results are not quite what you would expect:
   - `--lr 1e-2` (10 times larger): it **does not diverge**. Final val loss is 1.269 and accuracy 85.5%, about the same as the default. The reason is that `train.py` has three safeguards: the learning rate warms up and then decays (`OneCycleLR`), gradient clipping, and Adam automatically adjusts each parameter's step size. Lesson 0's `lesson0_gd.py` has none of these, which is why `--lr 0.5` diverges right away there.
   - `--lr 1e-5` (100 times smaller): after 4000 steps val loss is still 1.914 and accuracy is 0/200. The steps are too small to get anywhere.
4. Yes. Measured: val loss first drops from 6.15 to 5.46 (step 250), then climbs all the way back up to **7.45** (step 3000), worse than at the start, while train loss drops to 0.027. The data has only about 2,900 characters and the model has 930K parameters, more than enough to memorize the whole training set. That is overfitting, and it shows why **big models need big data**.
5. Numbers from 0 to 999 are written without leading zeros, so the numbers whose first character is `3` are: 3, 30 to 39, and 300 to 399, which is 1 + 10 + 100 = 111 numbers, a chance of 111/1000 = 11.1%. The only number whose first character is `0` is "0" itself, a chance of 1/1000 = 0.1%. The model's 11.2% and 0.1% match this almost exactly. By the same reasoning, after `\n3` the chance of `+` is 1.0% (only the number "3", 1/111 ≈ 0.9%). Nobody told the model any of this; it worked it out from the data.

</details>

**Next lesson** → [Lesson 6: Generation](06_generation.md)
