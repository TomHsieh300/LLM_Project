**English** | [繁體中文](../zh-TW/01_語言模型是什麼.md)

# Lesson 1: What is a language model?

## Learning goals

- Understand the only thing an LLM does: predict the next token
- Understand why "predicting the next word" can produce behavior that looks intelligent
- Know which problems the Transformer solved when it appeared

---

## 1.1 A very complex game of "finish the sentence"

Imagine a word game with one rule: **add the most reasonable next word**.

```
Input:  "The tallest mountain in Taiwan is"
You add: "Yushan"
```

A language model does exactly the same thing. Give it some text, and it outputs **the probability of each item in its vocabulary coming next**:

```
"The tallest mountain in Taiwan is"  →  Yushan: 92%   Jade: 3%   Mount: 2%   ...
```

Pick one (for example "Yushan"), add it to the end, and predict the next one:

```
"The tallest mountain in Taiwan is Yushan"  →  .: 60%   ,: 30%   ...
```

Repeat this again and again and you can write a whole article. **When ChatGPT or Claude answers you, this is what it is doing**, one token at a time.

## 1.2 Why does "finish the sentence" become smart?

This is the most counterintuitive point, and the most important one.

To guess the next word well, the model is forced to learn many things:

| Sentence to complete | What the model must learn |
|---|---|
| "Yesterday I went to the super___" | Vocabulary (supermarket) |
| "They were all happy because ___ won the game" | Grammar, reference |
| "The capital of France is ___" | World knowledge |
| "3 + 5 = ___" | Arithmetic |
| "If A is taller than B, and B is taller than C, the tallest is ___" | Reasoning |
| "def fib(n): return ___" | Program logic |

When the training data is **the text of the whole internet** and the model is big enough, it develops these abilities inside itself in order to reduce its prediction errors. Nobody explicitly teaches it grammar or math. These abilities **emerge** from the simple goal of "predict the next word".

## 1.3 How language models evolved

| Era | Method | Problem |
|---|---|---|
| 1990s | **N-gram**: count how often "when the previous two words are X, the next word is Y" | Can only see a very short context, and understands no meaning at all |
| 2010s | **RNN / LSTM**: a neural network reads one word at a time and passes its memory along | ① Must process in order, **cannot run in parallel**, so training is slow ② With a long sentence it **forgets the beginning** |
| 2017 | **Transformer** (paper *Attention Is All You Need*) | Solved both problems above |
| 2018 onward | GPT, BERT, GPT-3, ChatGPT, Claude… | Scale the Transformer up and up |

> 📖 When you read *Attention Is All You Need*, note this: the first sentence of the abstract says the leading models at the time were RNNs or CNNs. That describes the **old methods**. The Transformer removed both (dispensing with recurrence and convolutions entirely). So you don't need to learn CNNs before learning LLMs.

### What did the Transformer solve?

1. **Parallelism**: it looks at the whole text at once, and all positions are computed at the same time → it can make full use of the GPU → it can use huge amounts of compute.
2. **Long range**: with attention, any two words connect directly. Information does not have to be passed down the line like in a game of telephone.

### Why is AI so strong now?

The Transformer is necessary, but it is not the whole story. The real answer is these three things together:

```
  A scalable architecture (Transformer)
+ Massive data (text on the internet)
+ Huge compute (GPU clusters)
= Bigger is stronger, and predictably so (Scaling Law)
```

The abstract of OpenAI's 2020 paper *Scaling Laws for Neural Language Models* says: "The loss scales as a power-law with model size, dataset size, and the amount of compute used for training." In other words, the loss follows a power law in model size, data size, and compute, and the pattern is stable enough to predict in advance.

## 1.4 This project's model vs a real LLM

**The architecture is almost the same. Only the scale differs.**

| | This project | GPT-3 |
|---|---|---|
| Parameters | ~800K | 175 billion (≈ 200,000x) |
| Layers | 4 | 96 |
| Training data | Under 1 MB (the addition data is 736 KB) | 570 GB of filtered Common Crawl (45 TB before filtering), plus other datasets |
| Training hardware | Laptop GPU, 1 to 2 minutes | A V100 GPU cluster. The paper does not give the number of GPUs or the time. It only says it used "several thousand petaflop/s-days" |

So once you understand the roughly 180 lines of `model.py`, you understand the skeleton of GPT.

---

## Hands-on

No code yet. Answer with your intuition first:

1. Describe the input and output of a language model in one sentence.
2. Why is it hard for an RNN to use GPU acceleration?
3. If the training data were all Shakespeare plays, what style would the model talk in? Could it write Python?

<details>
<summary>Answers</summary>

1. The input is a sequence of tokens. The output is a probability distribution over the whole vocabulary for "the next token".
2. When an RNN processes word t, it needs the result from word t-1. So it can only compute one after another, not all at once. The GPU's strength is "lots of computation at the same time".
3. Shakespeare-style English. It cannot write Python, because a model can only learn what is in its data. This also shows that **the training data decides what the model can do**.

</details>

**Next lesson** → [Lesson 2: Tokenizer and Embedding](02_tokenizer_and_embedding.md)
