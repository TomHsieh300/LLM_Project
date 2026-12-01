**English** | [繁體中文](../zh-TW/06_生成.md)

# Lesson 6: How the model "talks": autoregressive generation and sampling

## Learning goals

- Understand the autoregressive generation loop
- Understand how temperature and top-k change the output
- Understand the limit set by context length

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

**For every new token, the whole model runs once.** This is why an LLM's answer appears one piece at a time. It is also the main source of inference cost.

> 💡 Real LLMs use a **KV Cache**. It stores the K and V already computed for earlier tokens, so the next step only computes the part for the new token. This speeds things up a lot. This project leaves it out to stay simple. You can add it as an advanced exercise.

## 6.2 How to "pick" the next token

Once the model gives probabilities, there are a few ways to pick:

### Greedy: always pick the most likely one

Stable and repeatable, but it easily falls into a repeating loop ("I think I think I think...").
`quiz_add.py` uses `top_k=1`, which is greedy, because for math we only want the single most correct answer.

### Sampling by probability

A token with 60% probability gets picked 60% of the time. The output is more varied, but now and then it picks a bad token.

### Temperature: how much risk to take

Divide the logits by the temperature before the softmax:

```
Original:           good 60%   hot 25%   cold 10%   cat 5%
T = 0.5 (cautious): good 83%   hot 14%   cold  2%   cat 0.6%
T = 1.0 (as is):    good 60%   hot 25%   cold 10%   cat 5%
T = 2.0 (wild):     good 43%   hot 28%   cold 17%   cat 12%
```

- Small T → sharper distribution → more stable, more boring
- Large T → flatter distribution → more creative, more likely to talk nonsense

### Top-k: only pick from the top k

Set the probability of every token after rank k to 0. This avoids picking very unlikely tokens. It is often used together with temperature.

> In practice, **top-p (nucleus sampling)** is also common. Start from the most likely token and add up probabilities until the total reaches p (for example 0.9). Then sample only from those tokens.

## 6.3 Context length

`block_size` sets how many tokens the model can see at once. Anything beyond that gets cut off (`idx[:, -block_size:]`), and the model "forgets" it.

- This project: 128 characters
- GPT-3: 2,048 tokens
- Qwen2.5-0.5B-Instruct (the small model used in Lesson 8): 32,768 tokens

Longer context costs more, because the attention matrix is T×T (Lesson 3).

---

## Hands-on

First train a text model (if you don't have one yet):

```bash
python train.py --data data/input_en.txt --out out/text.pt --steps 2000
```

> `data/input_en.txt` is only about 7 KB. The model nearly memorizes the original text, so the generated output will look a lot like it. To see real "generation", use a text of 1MB or more (see Lesson 7, section 7.3).

Then compare different settings:

```bash
python generate.py --ckpt out/text.pt --prompt "attention" --temperature 0.3
```

```bash
python generate.py --ckpt out/text.pt --prompt "attention" --temperature 1.5
```

```bash
python generate.py --ckpt out/text.pt --prompt "attention" --top_k 1
```

### Exercises

1. Run the same prompt 3 times with `--temperature 0.3`, then 3 times with `--temperature 1.5`. Which group gives results that look more alike each time?
2. Check the table in 6.2: compute `softmax(log([0.6, 0.25, 0.1, 0.05]) / 0.5)` in Python.
3. Advanced: add top-p sampling to `generate()`.

<details>
<summary>Answers</summary>

1. The low-temperature group looks more alike, because it almost always picks the most likely token.
2. ```python
   import torch
   p = torch.tensor([0.6, 0.25, 0.1, 0.05])
   print(torch.softmax(p.log() / 0.5, dim=0))
   ```
3. Hint:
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
