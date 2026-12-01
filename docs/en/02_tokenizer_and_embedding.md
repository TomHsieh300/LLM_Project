**English** | [繁體中文](../zh-TW/02_Tokenizer與Embedding.md)

# Lesson 2: How text becomes numbers (tokenizer and embedding)

## Learning goals

- Understand how a Tokenizer splits text into tokens and numbers them
- Understand how an Embedding turns those numbers into "meaningful vectors"
- Understand why we need positional encoding
- Use a PyTorch tensor for the first time

---

## 2.1 Neural networks only understand numbers

A neural network is just a big pile of matrix multiplications, so text must first become numbers. This takes two steps:

```
"hi" ──Tokenizer──▶ [12, 45] ──Embedding──▶ [[0.1, -0.3, ...], [0.7, 0.2, ...]]
 text                 ids                     vectors (one per token)
```

## 2.2 Tokenizer: text ↔ ids

Open `tokenizer.py`. We use the simplest kind, a **character-level** tokenizer:

```python
chars = sorted(set(text))                    # every character that appears in the training text
stoi = {c: i for i, c in enumerate(chars)}   # character -> id
itos = {i: c for i, c in enumerate(chars)}   # id -> character
```

For example, if the training data is `"hello"`:

```
chars = ['e', 'h', 'l', 'o']
stoi  = {'e': 0, 'h': 1, 'l': 2, 'o': 3}
encode("hello") = [1, 0, 2, 2, 3]
```

### What do real LLMs use? BPE

The downside of character-level is that **sequences get too long** (one English sentence is dozens of letters), and the model has to spend effort learning "spelling".
Real LLMs use **BPE (Byte Pair Encoding)**: start from characters, then keep merging the two pieces that most often appear together:

```
u n h a p p i n e s s
→ un h a pp i n e ss     (merge common pairs)
→ un happ i ness
→ un happi ness          → 3 tokens (illustrative; the actual split depends on the tokenizer)
```

GPT-2's vocabulary has 50,257 tokens. OpenAI's newer `o200k_base` has about 200,000 (its special token ids go up to 200018). Common words are one token. Rare words are split into several pieces.

> 💡 This is why LLMs often can't count how many letters are in a word: they see tokens, not letters.

## 2.3 Embedding: ids → meaningful vectors

An id by itself means nothing ("cat" is number 37 and "dog" is number 512, but that does not mean a dog is "bigger" than a cat).
So we give each token a **learnable vector**. In `model.py`:

```python
self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
```

`nn.Embedding` is basically a table: `vocab_size` rows × `n_embd` columns. Looking up token i means taking row i.

```
          dim0    dim1    dim2   ...  dim127
token 0 [  0.02, -0.11,  0.05, ...,  0.08 ]
token 1 [ -0.07,  0.03,  0.12, ..., -0.01 ]
...
```

At first these are random numbers. **During training, the vectors of tokens with similar meanings slowly move closer together.**
The most famous example comes from the 2013 word2vec research (Mikolov et al.): `vector(King) - vector(Man) + vector(Woman)` is closest to `vector(Queen)`.

## 2.4 Positional encoding: telling the model "which position this is"

In the next lesson you will learn that attention by itself **does not know about order**. To it, "dog bites man" and "man bites dog" look the same.
So we add one more **table of position vectors**:

```python
self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
...
x = self.tok_emb(idx) + self.pos_emb(pos)   # meaning + position, simply added together
```

> Modern LLMs mostly use better methods such as RoPE (Rotary Position Embedding), but the idea is the same: put position information into the vector.

---

## Hands-on

In the project folder, run `python` and paste these lines one at a time:

```python
import torch
from tokenizer import CharTokenizer

tok = CharTokenizer.from_text("hello world")
print(tok.chars)                 # which characters there are
ids = tok.encode("hello")
print(ids)                       # the ids
print(tok.decode(ids))           # turn them back into text

emb = torch.nn.Embedding(tok.vocab_size, 4)   # represent each token with a 4-dimensional vector
x = torch.tensor(ids)
print(x.shape)                   # torch.Size([5])
print(emb(x).shape)              # torch.Size([5, 4]): 5 tokens, 4 dimensions each
print(emb(x))                    # randomly initialized vectors
```

### Exercises

1. Build a tokenizer from `data/input_en.txt`. How big is the vocabulary? Why would a Chinese vocabulary be much larger than an English one?
2. How many parameters does `tok_emb` have? (Use the default setting `n_embd=128`.)
3. Without positional encoding, what is the difference between "Alice loves Bob" and "Bob loves Alice" in the model's eyes?

<details>
<summary>Answers</summary>

1. `CharTokenizer.from_text(open("data/input_en.txt", encoding="utf-8").read()).vocab_size` gives 99. English has only 26 letters (about 60 to 100 with punctuation), while Chinese has thousands of common characters, and each one is a token.
2. `vocab_size × 128`. For example, a vocabulary of 500 characters gives 64,000 parameters.
3. Almost none. The tokens are the same, only the order differs, and attention by itself does not notice order. (Strictly, the causal mask leaks a little order information, because each position sees a different number of earlier tokens, but that is a weak signal.) This is why positional encoding is necessary.

</details>

**Next lesson** → [Lesson 3: Attention](03_attention.md)
