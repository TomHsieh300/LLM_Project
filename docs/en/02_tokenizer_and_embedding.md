**English** | [繁體中文](../zh-TW/02_Tokenizer與Embedding.md)

# Lesson 2: How text becomes numbers (tokenizer and embedding)

## Learning goals

- Understand how a Tokenizer splits text into tokens and numbers them
- Understand how an Embedding turns those numbers into "meaningful vectors", and see for yourself that trained vectors really do mean something
- Understand why we need positional encoding, and see for yourself what happens without it
- Use a PyTorch tensor for the first time

> Every number in this lesson comes from the addition model of lesson 1 (`out/add.pt`) and the real output of `lesson2_bpe.py`. You can run them yourself and get exactly the same results.

---

## 2.1 Neural networks only understand numbers

A neural network is just a big pile of matrix multiplications, so text must first become numbers. This takes two steps:

```
"385+247=" ──Tokenizer──▶ [5, 10, 7, 1, 4, 6, 9, 12] ──Embedding──▶ 8 vectors, 128 numbers each
   text                          ids                                  what the model actually takes in
```

The figure below shows the real addition model. Follow the character "3" through it:

![Text → id → vector](../images/lesson2_pipeline_en.svg)

The four steps:

| Step | What it does | The "3" example |
|---|---|---|
| ① tokenizer | look up each character's id | `3` → 5 |
| ② `tok_emb` | take row 5 of a 13 × 128 table | `[0.036, 0.055, 0.022, 0.016, …]` |
| ③ `pos_emb` | take the row for the position, from a 64 × 128 table | "3" is at position 1, so row 1: `[0.103, −0.034, 0.033, −0.041, …]` |
| ④ add | add the two rows number by number | `[0.139, 0.021, 0.055, −0.025, …]` |

The result of ④ is what the Transformer receives. The sections below explain the four steps one at a time.

## 2.2 Tokenizer: text ↔ ids

Open `tokenizer.py`. We use the simplest kind, a **character-level** tokenizer: every character is one token.

```python
chars = sorted(set(text))                    # every character that appears in the training text, in order
stoi = {c: i for i, c in enumerate(chars)}   # character -> id
itos = {i: c for i, c in enumerate(chars)}   # id -> character
```

What the three lines do:

1. `set(text)`: collect the characters that appear in the training text, keeping one copy of each.
2. `sorted(...)`: put them in order, so the ids are the same every time.
3. A character's place in that order is its id. `stoi` is "string to id", `itos` is "id to string".

### The addition model's vocabulary

Only 13 different characters appear in the addition data `data/add.txt`, so the vocabulary has just 13 tokens:

| id | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| character | `\n` | `+` | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` | `=` |

Why is `\n` (newline) first and `=` last? `sorted` orders characters by their code inside the computer: newline is 10, `+` is 43, `0` to `9` are 48 to 57, and `=` is 61. So the digit `3` has id 5, not 3. **An id is only a place in a lookup table. Its size means nothing.**

`encode("385+247=")` looks up one character at a time:

```
3 → 5    8 → 10    5 → 7    + → 1    2 → 4    4 → 6    7 → 9    = → 12
```

The result is `[5, 10, 7, 1, 4, 6, 9, 12]`. `decode` goes the other way through `itos` and turns ids back into text.

> Characters that never appeared in training are simply skipped by `encode` (see `if c in self.stoi` in `tokenizer.py`). For example, the addition model treats `-` as if it were not there.

### The vocabulary size depends on the data

| Data | Kinds of characters = vocabulary size |
|---|---|
| `data/add.txt` (addition) | 13 |
| `data/input_en.txt` (English) | 99 |
| `data/input.txt` (Chinese) | 453 |

English has only 26 letters, so 99 kinds are enough to cover upper and lower case, digits and punctuation. In Chinese every character is different, so even a short text has 453 kinds.

### What do real LLMs use? BPE

Character-level has two downsides:

1. **Sequences get long.** An English sentence is dozens of letters, so dozens of tokens. Attention compares every position with every position (in lesson 1, 9 characters meant 9 × 9 = 81 cells), so twice the length means four times as many cells.
2. **The model has to learn spelling by itself.** It must first learn that `t`, `h`, `e` together make `the` before it can start learning what sentences mean.

Real LLMs use **BPE (Byte Pair Encoding)**. It has a single rule, repeated over and over:

> Find the pair of neighboring pieces that appears most often, and merge it into one new token.

The project includes `lesson2_bpe.py`, 90 lines that train BPE from scratch on the 7 KB English sample `data/input_en.txt`. It does not need PyTorch:

```
python lesson2_bpe.py
```

Like GPT-2, it first splits the text into words, with each space attached to the word after it (shown below as `␣`), and it only merges inside a word. The real first 10 merges:

| Merge | Pair | Becomes | Times it appeared then |
|---|---|---|---|
| 1 | `␣` + `t` | `␣t` | 124 |
| 2 | `␣` + `a` | `␣a` | 110 |
| 3 | `i` + `n` | `in` | 98 |
| 4 | `e` + `r` | `er` | 80 |
| 5 | `o` + `n` | `on` | 75 |
| 6 | `e` + `n` | `en` | 71 |
| 7 | `h` + `e` | `he` | 67 |
| 8 | `␣t` + `he` | `␣the` | 51 |
| 9 | `␣` + `s` | `␣s` | 50 |
| 10 | `a` + `t` | `at` | 49 |

Look at merge 8: `␣t` and `he` had already been made, and now those two pieces merge into `␣the`. **A merged token can be merged again**, so common words grow all the way into a single token.

For the same sentence, the more merges, the fewer and longer the tokens:

![BPE merges, step by step](../images/lesson2_bpe_en.svg)

| Merges | Vocabulary size | Tokens in this sentence | Tokens in the whole training text |
|---|---|---|---|
| 0 (character-level) | 99 | 43 | 6,989 |
| 200 | 299 | 12 | 3,579 (51% left) |
| 500 | 599 | 10 | 2,685 (38% left) |

After 200 merges, words that appear often in the training text, such as `model`, `predict` and `token`, are single tokens, but the rarer `learns` is still split into `␣l | ear | n | s`. `unhappiness`, which does not appear in the training text at all, is split into seven pieces: `un | h | a | p | p | in | ess`.

That is the BPE trade-off: **a bigger vocabulary for shorter sequences**. A common word costs one token. A rare word falls back to small pieces, but it can always be split, so there is never an "unknown word".

Real LLMs train BPE on tens of GB of text with tens of thousands of merges. GPT-2's vocabulary has 50,257 tokens. OpenAI's newer `o200k_base` has about 200,000 (its special token ids go up to 200018).

> 💡 This is also why LLMs often can't count how many letters are in a word: they see the id of the whole piece `␣token`, not the five letters t, o, k, e, n.

The models in this course all use character-level tokens, because it is the simplest, and addition only has 13 characters, so BPE would not help.

## 2.3 Embedding: ids → meaningful vectors

An id by itself means nothing. In the addition model `3` is number 5 and `8` is number 10, but that does not make 8 twice as much as 3. If we fed the ids straight into the model, these fake size relations would mislead it.

So we give each token a **learnable vector**. In `model.py`:

```python
self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
```

`nn.Embedding` is basically a table: `vocab_size` rows × `n_embd` columns. Looking up token i means taking row i. The addition model's table is 13 rows × 128 columns. Here are the first 4 columns (real numbers after training):

```
            col 0    col 1    col 2    col 3   …  col 127
\n (0)  [ -0.034,  0.012, -0.081,  0.051, … ]
+  (1)  [ -0.010, -0.076, -0.020,  0.014, … ]
 …
3  (5)  [  0.036,  0.055,  0.022,  0.016, … ]
 …
8  (10) [ -0.007, -0.039, -0.017,  0.010, … ]
 …
=  (12) [  0.031,  0.039, -0.036,  0.018, … ]
```

This table holds 13 × 128 = 1,664 numbers. Each one is a parameter, just like w and b in lesson 0, adjusted little by little using the gradient.

> For readers who know linear algebra: "take row i" is the same as multiplying the table by a vector that is 1 at position i and 0 everywhere else (one-hot). `nn.Embedding` just takes the row and skips all the multiplications by 0.

### Before training: random numbers

At the start, `_init_weights` in `model.py` fills the table with random numbers with mean 0 and standard deviation 0.02. At this point every token's vector is noise. The relation between `3` and `4` is the same as between `3` and `+`: no relation.

### After training: the vectors really mean something

How do we tell whether two vectors are "alike"? With **cosine similarity**, which looks only at the direction of two vectors and ignores their length:

```
cosine similarity = (a · b) / (|a| × |b|)
```

- 1: exactly the same direction
- 0: perpendicular, unrelated
- negative: pointing in opposite directions

The figure compares every pair of the addition model's 13 tokens. On the left are random numbers; on the right is the real `tok_emb` after training:

![Token similarity before and after training](../images/lesson2_similarity_en.svg)

On the left, apart from the diagonal (each token with itself = 1), every cell is pale: for random 128-dimensional vectors, the cosine similarity of a pair averages only about 0.07 in size.

On the right a clear structure appears. Look at the outlined row for `3`:

| Compared with | `2` | `4` | `1` | `5` | `0` | `6` | `7` | `+` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| cosine similarity | 0.80 | 0.79 | 0.27 | 0.36 | −0.03 | −0.02 | −0.16 | −0.27 | −0.32 |

- **Neighboring digits are alike:** 3 with 2 and 3 with 4 are both about 0.8.
- **Two apart drops to about 0.3:** 3 and 1 is 0.27, 3 and 5 is 0.36.
- **Far apart means unrelated, or even opposite:** 3 and 7 is −0.16.
- **Digits and symbols are well separated:** digits against `+`, `=` and `\n` average −0.24.

The whole map has a dark blue band along the diagonal: every digit is most like its neighbors. **Nobody told the model that 3 and 4 are neighbors.** It was only asked to "guess the next character". To get addition right, it laid 0 to 9 out on a number line by itself.

Large language models do the same, except they learn relations in language: words with similar meanings get nearby vectors. The most famous example comes from the 2013 word2vec research (Mikolov et al.): `vector(King) − vector(Man) + vector(Woman)` is closest to `vector(Queen)`.

## 2.4 Positional encoding: telling the model "which position this is"

Lesson 1 showed how attention works: each position compares its Q with the K of every position, then takes V in those proportions. Nothing in that process **uses which position a character is at**. With token vectors alone, `385+247=` and `583+742=` look almost the same to attention, because they use the same set of characters: 3, 8, 5, +, 2, 4, 7, =.

### Experiment: take the positions away

We can try it directly. These three problems use exactly the same characters, only in a different order:

| Problem | Correct answer | Normal model | With `pos_emb` set to all zeros |
|---|---|---|---|
| `385+247=` | 632 | 632 ✓ | 18666 ✗ |
| `583+742=` | 1325 | 1325 ✓ | 18666 ✗ |
| `853+427=` | 1280 | 1280 ✓ | 18666 ✗ |

Without positions, all three answers are identical, and all are wrong. The model cannot tell "3 in the hundreds place" from "3 in the ones place". It only knows "there is a 3".

> Two honest notes:
> 1. This model was trained with positions, and we removed them afterwards, which breaks it. The experiment shows that "this model relies on positions to tell order apart", not what a model trained without positions would do.
> 2. The three problems' probabilities are actually slightly different (the chance of guessing `1` as the first character is 41.8%, 38.5% and 46.5%). The reason is the causal mask: each position sees only the characters before it, and seeing a different number of characters leaks a little order information. But the signal is too weak, and the chosen answer is still the same.

### The fix: add one more table, for positions

```python
self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
...
x = self.tok_emb(idx) + self.pos_emb(pos)   # meaning + position, simply added together
```

`pos_emb` is also a table, 64 rows × 128 columns (`block_size` = 64, so it sees at most 64 characters), with 8,192 parameters. Row k stands for "position k".

**Adding** the token vector and the position vector means the same character at different positions becomes a different vector. Look at `3` (first 4 numbers only):

| | `tok_emb[5]` ("3") | `pos_emb[position]` | Sum |
|---|---|---|---|
| the 3 in `\n385+247=`, at position 1 | `[0.036, 0.055, 0.022, 0.016]` | `[0.103, −0.034, 0.033, −0.041]` | `[0.139, 0.021, 0.055, −0.025]` |
| the 3 in `\n583+742=`, at position 3 | `[0.036, 0.055, 0.022, 0.016]` | `[0.090, −0.030, −0.008, −0.105]` | `[0.126, 0.025, 0.013, −0.090]` |

The token column is identical, because both are "3". After adding different positions, the results differ. Now the model can tell "the 3 in the hundreds place" from "the 3 in the ones place".

> Why add instead of appending one after the other? Adding keeps the vector the same length, so none of the later layers need to change. A 128-dimensional space is large enough for "meaning" and "position" to use different directions, and the model arranges this by itself during training.

This position table is also learned, starting from random numbers. The original Transformer paper used a fixed sin/cos formula, and its experiments found the two approaches give about the same result (see the [reading guide](01a_reading_guide_attention_is_all_you_need.md)). Modern LLMs mostly use methods such as RoPE (Rotary Position Embedding), but the idea is the same: put position information into the vector.

### In the code

In `forward` in `model.py`, the four steps of the figure in 2.1 are these two lines:

```python
pos = torch.arange(T, device=idx.device)                 # [0, 1, 2, ..., T-1]: each character's position
x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))     # ② token table + ③ position table, ④ added
```

① the tokenizer has already run before the model, so `idx` holds the ids. `self.drop` is dropout, which randomly sets some numbers to 0 during training to stop the model from memorizing. Lesson 5 covers it.

---

## Hands-on

**1. Tokenizer and embedding.** In the project folder, run `python` and paste these lines one at a time:

```python
import torch
from tokenizer import CharTokenizer

tok = CharTokenizer.from_text("hello world")
print(tok.chars)                 # [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']
ids = tok.encode("hello")
print(ids)                       # [3, 2, 4, 4, 5]
print(tok.decode(ids))           # hello

torch.manual_seed(0)             # fix the random numbers so you see the same values as here
emb = torch.nn.Embedding(tok.vocab_size, 4)   # represent each token with a 4-dimensional vector
x = torch.tensor(ids)
print(x.shape)                   # torch.Size([5])
print(emb(x).shape)              # torch.Size([5, 4]): 5 tokens, 4 dimensions each
print(emb(x))                    # randomly initialized vectors
```

The last line prints:

```
tensor([[ 0.1198,  1.2377,  1.1168, -0.2473],
        [ 0.3223, -1.2633,  0.3500,  0.3081],
        [-1.3527, -1.6959,  0.5667,  0.7935],
        [-1.3527, -1.6959,  0.5667,  0.7935],
        [ 0.5988, -1.5551, -0.3414,  1.8530]], grad_fn=<EmbeddingBackward0>)
```

Rows 3 and 4 are identical, because both `l`s in `hello` are id 4 and look up the same row.

**2. BPE.** Run `python lesson2_bpe.py` and look at the first 10 merges and how the sentence is split. Then try another sentence:

```
python lesson2_bpe.py --text "Attention is all you need."
```

### Exercises

1. Build a tokenizer from `data/input_en.txt`. How big is the vocabulary? Why would a Chinese vocabulary be much larger than an English one?
2. How many parameters do the addition model's `tok_emb` and `pos_emb` each have? What share of the whole model's 821,248 parameters are they together?
3. Without positional encoding, what is the difference between "Alice loves Bob" and "Bob loves Alice" in the model's eyes?
4. Run `python lesson2_bpe.py --merges 2000`. The program stops after only 1315 merges. Why?
5. In the similarity map, the cosine similarity of `+` and `=` is 0.18, higher than either of them with any digit. Why do you think that is?

<details>
<summary>Answers</summary>

1. `CharTokenizer.from_text(open("data/input_en.txt", encoding="utf-8").read()).vocab_size` gives 99. Those 99 characters already cover upper and lower case letters, digits and punctuation. Chinese has thousands of common characters, each one a token, so even the small `data/input.txt` has 453.
2. `tok_emb` is 13 × 128 = 1,664 and `pos_emb` is 64 × 128 = 8,192, for 9,856 in total, about 1.2%. Most of the parameters are inside the Transformer layers.
3. Almost none. The tokens are the same, only the order differs, and attention by itself does not notice order. The experiment in 2.4 is exactly this situation: without positions, `385+247=`, `583+742=` and `853+427=` got the same answer. (The causal mask leaks a little order information, but the signal is weak.) This is why positional encoding is necessary.
4. Because every word has already become a single token. `lesson2_bpe.py` only merges inside a word, so once every word is one piece, there are no neighboring pairs left to merge. At that point the vocabulary has 99 + 1315 = 1414 tokens, and the whole text is down to 1,750 tokens (25%). Real tokenizers train on far more text and could keep merging almost forever, so the number of merges is a choice.
5. They are both "symbols" rather than digits, and they play a similar role in an equation: both are separators followed by a new run of digits. The model never needs their "value", so it puts their vectors close together and away from the digits. (This is an inference from the numbers; the model does not tell us its reasons.)

</details>

**Next lesson** → [Lesson 3: Attention](03_attention.md)
