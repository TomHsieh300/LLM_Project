**English** | [繁體中文](../zh-TW/06_生成.md)

# Lesson 6: How a model "talks" (autoregressive generation and sampling)

## Learning goals

- Understand the autoregressive generation loop, and why it is slow
- Understand how greedy, temperature and top-k pick the next token from the probabilities
- See what the picking method really does: with the same model, the number of right answers can fall from 174 to 72
- Understand the limit of context length

The model trained in lesson 5 does only one thing: given some text, it computes the probabilities of the next character. This lesson shows how it uses that to "say" a whole passage.

> The numbers in this lesson come from the addition model (`out/add.pt`), the new `lesson6_generate.py`, and two small text models trained on `data/input.txt` and `data/input_en.txt`.

---

## 6.1 Autoregressive: one token at a time

Read `generate()` in `model.py`:

```python
for _ in range(max_new_tokens):
    idx_cond = idx[:, -self.cfg.block_size:]  # ① past the context length, drop the oldest tokens
    logits, _ = self(idx_cond)                # ② run the whole model once
    logits = logits[:, -1, :] / temperature   # ③ we only need the prediction at the last position
    ...
    probs = F.softmax(logits, dim=-1)         # ④ turn into probabilities
    next_id = torch.multinomial(probs, num_samples=1)  # ⑤ sample by probability
    idx = torch.cat([idx, next_id], dim=1)    # ⑥ append it, then go back to ①
```

### One real run

Give the addition model `385+247=` and always pick the most likely character:

![The generation loop](../images/lesson6_loop_en.svg)

| Step | The model sees | Positions run | Top 3 | Appended |
|---|---|---|---|---|
| 1 | `\n385+247=` | 9 | `6` 87.5%, `7` 9.7%, `5` 2.7% | `6` |
| 2 | `\n385+247=6` | 10 | `3` 81.8%, `2` 16.0%, `4` 2.2% | `3` |
| 3 | `\n385+247=63` | 11 | `2` 94.7%, `1` 4.3%, `3` 0.9% | `2` |
| 4 | `\n385+247=632` | 12 | `\n` 100% | newline, stop |

The model has no idea that "the answer" is a number. It just guesses one character at a time: first `6`, then `6` is appended, and the whole of `\n385+247=6` goes back into the model to guess the next one. The 87.54% from lesson 1, section 1.1 is the number at step 1.

At step 2, 16.0% went to `2`. If that step had drawn `2`, the model would carry on writing `62…` and never go back to fix it. **Generation is a one-way street: once a token is written, it stays.**

### Why it is slow: the model runs again every step

**Every new token means running the whole model once.** And each run covers "all the text so far": the 4 steps ran 9, 10, 11 and 12 positions, 42 in all, but only 4 of them were new.

The longer the text, the bigger the waste. Writing 600 characters from a single newline, the addition model looks at no more than 64 characters (`block_size`), so each step runs min(current length, 64) positions:

```
1 + 2 + … + 64 + (600 − 64) × 64 = 2,080 + 34,304 = 36,384 positions
```

Only 600 characters are new, so that is about 60 times the work. This is why LLMs answer one token at a time, and why inference is expensive.

> 💡 Real LLMs use a **KV cache**: the K and V each position computed (lesson 3) do not change at later steps (the causal mask guarantees earlier tokens never see later ones), so they are stored and reused, and each step computes only the 1 new position. This project leaves it out to stay simple; you can add it as an advanced exercise.

## 6.2 How to "pick" the next token

The model only gives probabilities; which token to pick is decided separately. All the examples below use the real probabilities after `385+247=`.

### Greedy: always pick the most likely

Stable and reproducible: the same input always gives the same output. `quiz_add.py` uses `top_k=1`, which is greedy, because for arithmetic you want the most likely answer.

The downside is that it easily gets stuck repeating itself. This is an English model trained on `data/input_en.txt` for only 300 steps (not trained well yet), generating greedily from `attention`:

```
attention the the ate token atokens atokend ind atend ind ind ind to ind the the to to to ane the to to ane to the to toke ane ande to ande the the the to to t
```

`the`, `to` and `ind` are the most common pieces of this text. An undertrained model picks the most common piece every time, and after picking it, the most likely next piece is the same bunch again, so it goes round in circles.

### Sampling by probability

A character with 87.5% probability gets picked 87.5% of the time, one with 9.7% gets picked 9.7% of the time. The output is more varied, but sometimes the wrong character gets drawn. The `torch.multinomial` in `generate()` does exactly this.

### Temperature: adjusting "how adventurous"

Divide the logits by the temperature before the softmax. The next character after `385+247=`:

![The effect of temperature](../images/lesson6_temperature_en.svg)

| | `6` | `7` | `5` | `8` | others |
|---|---|---|---|---|---|
| temperature 0.5 (conservative) | 98.68% | 1.22% | 0.09% | 0.00% | 0.00% |
| temperature 1.0 (unchanged) | 87.54% | 9.75% | 2.68% | 0.02% | 0.01% |
| temperature 2.0 (bold) | 64.61% | 21.56% | 11.30% | 1.04% | 1.48% |

- Small T → sharper distribution → more stable, more boring. As T approaches 0 it becomes greedy.
- Large T → flatter distribution → more varied, and more likely to produce nonsense.

Why does dividing by T do this? Softmax looks at the **gaps** between logits. From lesson 4, section 4.7: the logit for `6` is 10.18 and for `7` it is 7.99, a gap of 2.19. Divide by 0.5 and the gap becomes 4.38, so `6` wins by more; divide by 2 and the gap is only 1.10, so the two get closer.

### Top-k: only pick from the top k

Set the probability of everything after the k-th place to 0, and share the rest out again. `top_k 2` keeps only `6` and `7`, which become 89.98% and 10.02%. The goal is to avoid drawing wildly unreasonable tokens; it is often used together with temperature.

`generate.py` defaults to temperature 0.8 and top_k 20.

> In practice, **top-p (nucleus sampling)** is also common: add up probabilities starting from the most likely token until the total reaches p (say 0.9), and sample only among those tokens.

## 6.3 How much the picking method matters

Same addition model, same 200 unseen problems, only the picking method changes. Sampling is random, so each setting runs 5 times:

| Method | Right (average of 5) | The 5 runs | Expected value |
|---|---|---|---|
| greedy (top_k 1) | **174** | (the same every time) | |
| temperature 0.5 | 155.6 | 152, 150, 162, 156, 158 | 155.7 |
| temperature 1.0 | 112.4 | 106, 107, 114, 114, 121 | 114.1 |
| temperature 1.5 | 72.4 | 69, 66, 71, 77, 79 | 75.3 |
| temperature 1.0, top_k 2 | 121.2 | 117, 116, 124, 122, 127 | |

**The model does not change at all. Only the picking method does, and the number of right answers falls from 174 to 72.**

Why such a big difference? Because the answer has 3 or 4 digits, and every one has to be drawn right. For `385+247=632` at temperature 1.0:

```
P(6) × P(3) × P(2) × P(newline) = 0.875 × 0.818 × 0.947 × 1.00 ≈ 0.678
```

Greedy always gets this one right, but sampling has only a 68% chance. The "expected value" is this product worked out for each of the 200 problems and added up, and it is close to the real sampling averages.

So real applications choose the method by task:

- tasks with one right answer (math, code, looking things up): greedy or low temperature.
- tasks that need variety (stories, brainstorming): a higher temperature, with top-k or top-p to block the most absurd tokens.

## 6.4 Letting the model write on its own

No problem given, just a newline, and the addition model writes 600 characters by itself:

| temperature | Complete lines | Correct lines | First few lines |
|---|---|---|---|
| 0.5 | 48 | 41 | `140+246=386`, `13+100=113`, `267+427=694`, `291+377=678` |
| 1.0 | 48 | 30 | `240+246=476`, `13+100=113`, `267+427=684`, `291+377=688` |
| 1.5 | 50 | 18 | `240+246=476`, `13+100=113`, `267+420=687`, `291+377=688` |

The model makes up its own problems and answers them. The numbers in the problems are drawn at random (lesson 5, section 5.2: the questions are random to begin with), while the answers follow the rule it learned. The higher the temperature, the more often the answers come out wrong.

Note that the addition model only ever sees the last 64 characters, about 5 lines. 600 characters is far beyond that, so during generation `idx[:, -block_size:]` keeps dropping the oldest characters. The model cannot see the beginning, but that does not matter here: each line of addition only needs that line.

## 6.5 Text model: reciting

Now text. `data/input_en.txt` has only about 7,000 characters. Train on it for 2000 steps, then generate starting from `attention`.

The model's probabilities for the first character after `attention`:

| `,` | `*` | `"` | space |
|---|---|---|---|
| 53.1% | 20.4% | 12.6% | 12.5% |

In the training text, `attention` appears 5 times, followed by `,` twice and by `*`, `"` and a space once each. The model's four choices are exactly these. Real output (120 characters):

**temperature 0.3 (random seed 0)**:

```
attention**: every token looks at all the tokens before it and decides which ones matter to it. In "Alice gave the apple to Bob,
```

**temperature 0.3 (random seed 1)**:

```
attention, MLP, Block and the generation loop, with comments on every part |
| `tokenizer.py` | Character-level tokenizer: text ↔
```

Both passages appear **word for word** in the training text (all 129 characters match). The model is not "writing"; it is reciting. Whether the first character drawn is `*` or `,` decides which passage it recites. Temperature 1.0 behaves much the same: with seed 1 it gives the very same passage, and with seed 0 124 of its 129 characters are one unbroken piece of the training text.

**temperature 1.5 (random seed 1)**:

```
attention, MLP, Block and the gener+ netion looop, with comments on every part |
| `tokenizer.py` | Character-level tokenizer: te
```

At a higher temperature it starts drawing unlikely characters (`gener+ netion looop`), then falls back into the memorized sentence, so the result is a patchwork.

This is what lesson 5's overfitting looks like. To see a model really "write" new sentences, you need far more data; see lesson 7, section 7.3.

## 6.6 Context length

`block_size` sets the most tokens the model can look at at once. Anything beyond that is cut off (`idx[:, -block_size:]`), and the model "forgets" it. On top of that, the position embedding (lesson 2) only has `block_size` positions, so there is nowhere to put more.

- This project's addition model: 64 characters; the `train.py` default: 128 characters
- GPT-3: 2,048 tokens
- Qwen2.5-0.5B-Instruct (the small model used in lesson 8): 32,768 tokens

Longer context costs more: attention compares every position with every position, so T tokens means T×T cells (the 9×9 = 81 cells of lesson 3). Add the "run everything again each step" of 6.1, and the cost of generating long text grows quickly.

---

## Hands-on

```
python lesson6_generate.py
```

`lesson6_generate.py` prints the step-by-step run from 6.1, the temperature table from 6.2, the quiz results from 6.3 and the free writing from 6.4 (about 10 seconds). Try another problem:

```
python lesson6_generate.py --prompt "999+999="
```

Then train a text model (if you don't have one yet):

```
python train.py --data data/input_en.txt --out out/text.pt --steps 2000
```

And compare different settings:

```
python generate.py --ckpt out/text.pt --prompt "attention" --temperature 0.3
```

```
python generate.py --ckpt out/text.pt --prompt "attention" --temperature 1.5
```

```
python generate.py --ckpt out/text.pt --prompt "attention" --top_k 1
```

### Exercises

1. Run the same prompt 3 times with `--temperature 0.3`, then 3 times with `--temperature 1.5`. How do the results differ?
2. Check a simple example: compute `softmax(log([0.6, 0.25, 0.1, 0.05]) / 0.5)` in Python, and see how temperature 0.5 changes these probabilities.
3. For the addition model, does `--top_k 20` give different results from no top_k at all? Why?
4. Section 6.3 says greedy always gets `385+247=` right. Can there be problems that greedy gets wrong but sampling gets right?
5. Advanced: add top-p sampling to `generate()`.

<details>
<summary>Answers</summary>

1. On this small model, the low-temperature results are almost always some passage of the training text word for word; different runs may just recite different passages (6.5: is the first character `*` or `,`?). The high-temperature results have misspellings and patchwork. Neither group is real "writing", because the data is so small that the model has memorized it.
2. ```python
   import torch
   p = torch.tensor([0.6, 0.25, 0.1, 0.05])
   print(torch.softmax(p.log() / 0.5, dim=0))
   ```
   The result is about 82.8%, 14.4%, 2.3% and 0.6%. T = 0.5 is the same as squaring every probability and scaling the total back to 100%: the big ones get bigger, the small ones smaller.
3. No difference. The addition model's vocabulary has only 13 characters. top_k 20 is more than 13, so `min(top_k, vocab_size)` keeps all of them, which is the same as not setting it. Top-k only matters when the vocabulary is large (the 99 characters of the English text model, or the 100K+ tokens of a real LLM).
4. Yes. All 26 problems greedy gets wrong still have a chance under sampling. Take `322+217=539`: for the second digit the model gives `3` 49.3%, just under the 50.1% it gives `4`, so greedy writes `549`. Sampling at temperature 1.0 draws every digit right with probability 0.858 × 0.493 × 0.957 × 1.00 ≈ 40.5%. Overall, though, greedy gets far more right than sampling (174 vs 112): what sampling wins back on a few problems is much less than what it loses by bad draws on the others.
5. Hint:
   ```python
   sorted_logits, sorted_idx = torch.sort(logits, descending=True)
   cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
   remove = cum > top_p
   remove[..., 1:] = remove[..., :-1].clone()   # keep the one that just goes past p
   remove[..., 0] = False
   logits[0, sorted_idx[0, remove[0]]] = float("-inf")
   ```

</details>

**Next lesson** → [Lesson 7: Experiments and scale](07_experiments_and_scale.md)
