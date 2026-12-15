**English** | [繁體中文](../zh-TW/01_語言模型是什麼.md)

# Lesson 1: What is a language model?

## Learning goals

- Understand the only thing an LLM does: predict the next token
- Understand why "predicting the next word" can produce behavior that looks intelligent
- Know which problems the Transformer solved when it appeared

Every number in this lesson was actually computed. Some come from the addition model this project trains in lesson 5, and some come from this lesson's `lesson1_ngram.py`.

---

## 1.1 A very complex game of "finish the sentence"

Imagine a word game with one rule: **add the most reasonable next word**.

```
Input:  "The tallest mountain in Taiwan is"
You add: "Yushan"
```

A language model does exactly the same thing. Give it some text, and it outputs **a probability for every token in its vocabulary coming next**. Pick one, add it to the end, predict the next one, and keep repeating, and you can write a whole article. **When ChatGPT or Claude answers you, this is what it is doing**, one token at a time.

A token is the smallest unit of text the model works with. This project keeps it as simple as possible: **one character is one token**. Real LLMs make common words or pieces of words into single tokens. Lesson 2 covers that.

### See it for real with this project's model

Lesson 5 trains an addition model. It reads 60,000 lines of data like this:

```
864+394=1258
776+911=1687
430+41=471
```

Its vocabulary has only 13 tokens:

| token | `0` to `9` | `+` | `=` | `\n` (newline) |
|---|---|---|---|---|
| count | 10 | 1 | 1 | 1 |

Give it `385+247=`, a problem that is **not in the training data**. It outputs a probability for each of the 13 tokens. The top 3:

| next token | probability |
|---|---|
| `6` | 87.54% |
| `7` | 9.75% |
| `5` | 2.68% |
| the other 10 together | 0.03% |

All 13 add up to exactly 100%. This is the softmax output from lesson 0: **one probability per token**.

Pick the most likely one, `6`, add it to the end to get `385+247=6`, and feed the whole text back into the model:

| Step | Current text | 1st | 2nd | 3rd | Append |
|---|---|---|---|---|---|
| 1 | `385+247=` | `6` 87.54% | `7` 9.75% | `5` 2.68% | `6` |
| 2 | `385+247=6` | `3` 81.80% | `2` 15.96% | `4` 2.21% | `3` |
| 3 | `385+247=63` | `2` 94.73% | `1` 4.32% | `3` 0.91% | `2` |
| 4 | `385+247=632` | `\n` 99.97% | `=` 0.01% | `+` 0.01% | `\n` |

The last step picks a newline, which means the model decided the answer is finished. 632 is correct.

![The model only ever predicts the next token](../images/lesson1_generation_en.svg)

A few things to notice:

- **The model only ever does one thing**: look at the whole text so far and compute the probabilities of the next token. "Writing 632" is that one thing repeated 4 times.
- **When it is unsure, the probability spreads out.** In step 1, `6` gets only 87.54%, because 385+247 carries twice (5+7=12, carry 1; 8+4+1=13, carry 1 again; finally 3+2+1=6), so the first digit is the hardest. The newline in the last step gets 99.97%, because once the answer is written a newline always follows.
- **Before it can see a problem, the probabilities are almost even.** Given only a newline (a new line just started), the next character is `1` 12.18%, `4` 11.33%, `9` 11.21%, `3` 11.16%, and so on, all about the same. The problems are random, so there is nothing to go on.

### This loop in the code

`generate` in `model.py` is the table above, one token at a time:

```python
for _ in range(max_new_tokens):
    logits, _ = self(idx_cond)              # feed the whole text into the model
    logits = logits[:, -1, :]               # keep only the last position's prediction: the next token
    probs = F.softmax(logits, dim=-1)       # turn it into 13 probabilities
    next_id = torch.multinomial(probs, 1)   # draw one according to the probabilities
    idx = torch.cat([idx, next_id], dim=1)  # append it, back to the top of the loop
```

(A few lines, such as temperature and top_k, are left out here to keep it readable.)

`torch.multinomial` **draws according to the probabilities**, so it does not always pick the top one. If you drew straight from the probabilities above, the first digit would come out as `7` about 9.75% of the time. The table above and `quiz_add.py` **always pick the top one** (`top_k=1`). `generate.py` also adjusts the probabilities with temperature by default. How to pick, and why draw at all, is lesson 6.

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

### A small piece of evidence from this project: addition

The addition model has exactly one training goal: **guess the next character**. Nobody tells it "add the ones digits, carry when you reach 10".

But to guess what comes after `385+247=`, memorizing answers is not enough:

- 0 to 999 plus 0 to 999 makes **1,000,000** possible problems.
- The addition data has only 58,289 different problems, about **5.8%**.
- It has never seen the other 94%. To get those right, it has to actually learn addition.

The result: on 200 problems it **never saw**, it gets **174 right (87%)**. From the goal "guess the next character", it worked out the rule for carrying on its own. This is a tiny version of "emergence".

What if a model only **memorizes**? The N-gram in the next section is a model that only memorizes and counts, so you can compare them directly.

## 1.3 How language models evolved

| Era | Method | Problem |
|---|---|---|
| 1990s | **N-gram**: count how often "when the previous two words are X, the next word is Y" | Can only see a very short context, and understands no meaning at all |
| 2010s | **RNN / LSTM**: a neural network reads one word at a time and passes its memory along | ① Must process in order, **cannot run in parallel**, so training is slow ② With a long sentence it **forgets the beginning** |
| 2017 | **Transformer** (paper *Attention Is All You Need*) | Solved both problems above |
| 2018 onward | GPT, BERT, GPT-3, ChatGPT, Claude… | Scale the Transformer up and up |

> 📖 When you read *Attention Is All You Need*, note this: the first sentence of the abstract says the leading models at the time were RNNs or CNNs. That describes the **old methods**. The Transformer removed both (dispensing with recurrence and convolutions entirely). So you don't need to learn CNNs before learning LLMs.
>
> This paper matters a lot. Read it with the guide: **[Reading guide: *Attention Is All You Need*](01a_reading_guide_attention_is_all_you_need.md)**. It tells you which sections to read first and which lesson and which lines of `model.py` each section matches.

### Try an N-gram for real

An N-gram uses no neural network. It only **counts**. `lesson1_ngram.py` reads the same addition data and records "after every group of n characters, which character comes next, and how many times". To predict, it looks at the last n characters only and picks the one seen most often.

**n = 2: look at the last 2 characters only**

The last 2 characters of `385+247=` are `7=`. `7=` appears 6,064 times in the data, followed by:

| next character | `1` | `9` | `8` | `7` | `6` |
|---|---|---|---|---|---|
| share | 52.7% | 9.1% | 9.0% | 7.2% | 6.4% |

`1` wins because about half of the answers are 1000 or more, so they start with 1. It picks `1`, then looks at `=1`, then `10`, and so on, and writes **102**.

The problem: it never sees 385 or 24 at all. **Whatever the problem, as long as it ends with "a digit and =", it writes 102.** Of 200 unseen problems it gets **0** right.

**Does a bigger n help?**

| Looks at the last | What it sees of `385+247=` | Its answer | 200 unseen problems |
|---|---|---|---|
| 2 characters | `7=` | 102 | 0 right (0%) |
| 4 characters | `247=` | 1234 | 2 right (1%) |
| 8 characters (the whole problem) | `385+247=` | no answer | 0 right (0%) |
| This project's Transformer | the whole problem | 632 | 174 right (87%) |

- n = 4 can see 247 but not 385, so it is still guessing.
- n = 8 sees the whole problem, but this problem **never appeared in the data**. Its count is 0, so it has no answer. That is memorization: it knows what it has seen and nothing else.
- The Transformer also sees the whole problem, but it learned a rule rather than a table of answers, so it can work out problems it never saw.

(Real N-grams add techniques such as smoothing and backoff to handle combinations they have not seen. None of that changes the basic limits: they see only the previous n words, and they only count.)

### What is an RNN?

RNNs appear only in this lesson. None of the later lessons use them. Here you only need to know that they are how things were done before the Transformer, and what their two weaknesses are.

The neural network in lesson 0 takes in **all its inputs at once**: "nice weather, free time, tired" go in together as three numbers, and one result comes out. But text arrives one character at a time, and its length varies. An RNN handles that like this:

> **Keep a "memory" and read one character at a time. For each character, compute a new memory from "this character + the old memory".**

```
new memory = neural network( this character, old memory )
```

This "neural network" is one layer of neurons like in lesson 0, with weights and biases. The key point: **every position uses the same weights**, reused over and over.

Reading `385+247=`:

| Step | Character read | Computes |
|---|---|---|
| 1 | `3` | memory 1 = net(`3`, empty memory) |
| 2 | `8` | memory 2 = net(`8`, memory 1) |
| 3 | `5` | memory 3 = net(`5`, memory 2) |
| … | … | … |
| 8 | `=` | memory 8 = net(`=`, memory 7) → use it to predict the next character |

Only memory 8 is used to predict the first digit of the answer. So information about the `3` has to **ride along inside the memory and be passed 7 times** before it reaches `=`.

![RNN: read one character at a time and pass the memory along](../images/lesson1_rnn_en.svg)

**Weakness ①: no parallelism.** Memory 2 waits for memory 1, memory 3 waits for memory 2, and so on. 8 characters take 8 computations in a row, none at the same time. The GPU's strength is "thousands of computations at once", so with an RNN queuing like this, the GPU spends most of its time waiting.

**Weakness ②: things passed a long way get forgotten.** The memory has a fixed size, and every new character gets mixed into it, so older information gets diluted. Look at it with a **made-up rule for illustration**: say each new character keeps only half of the old memory.

```
new memory = 0.5 × old memory + this character
```

Track only how much of the `3` is left:

| After reading | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|
| `3` left | 3 | 1.5 | 0.75 | 0.375 | 0.188 | 0.094 | 0.047 | **0.023** |

After 7 hand-offs, 3 × 0.5⁷ = 3 ÷ 128 ≈ 0.023, under 1% is left. Yet the first digit of the answer, `6`, is exactly the one that needs that `3` (3 + 2 + carry = 6).

The 0.5 is a number picked for illustration. A real RNN learns its rule, and its memory is a whole list of numbers, not one number. But it has the same "keeps shrinking as it is multiplied along" problem, which makes long-distance relationships hard to learn during training. This is called the **vanishing gradient**. The later **LSTM** added "gates" that decide which memories to keep and which to forget, which helped a lot. But it still reads one character at a time, so weakness ① remains.

### How RNNs and Transformers differ

To write the `6` of 632, the model needs the `3` at the very start and the `2` in the middle. The `3` is 7 characters away from `=`.

![What each kind of model can see](../images/lesson1_context_en.svg)

- An **RNN** reads one character at a time and passes its memory along. Information about the `3` has to be passed 7 times to reach `=`, and the longer the sentence, the more likely it is lost on the way. Also, character t has to wait for character t−1 to finish, so it can only compute one after another.
- A **Transformer** lets `=` connect **directly** to every character with attention. However far away, it is always one step. All positions can be computed at the same time.

What do those two sentences mean? Below we open up the trained addition model and look at the **real attention numbers** it computes for `385+247=`. (What the model actually reads is `\n385+247=`, with a newline at the start, so there are 9 positions.)

#### How "connect directly" works: four steps

Take the `=` position. It has to decide what to write next, so it goes looking for information earlier in the text.

**① Every character first becomes a vector.** Each character becomes 128 numbers that hold "which character I am" and "which position I am at" (lesson 2 covers this).

**② Every character computes three things.** All three come from multiplying by weights like those in lesson 0, and the weights are learned in training:

| Name | Meaning |
|---|---|
| **Q** (Query, question) | What am I looking for? |
| **K** (Key, label) | What am I? |
| **V** (Value, content) | What I hand over if I am picked |

**③ `=` takes its own Q and computes a "match score" with the K of every earlier character.** It is the dot product Q·K, divided by √32 (each head's Q and K in this model have 32 numbers). These are the real numbers from layer 1, head 3:

| Earlier character | `\n` | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| Q·K | 2.8 | **10.7** | 1.3 | −22.8 | −3.2 | **13.8** | −10.5 | −28.1 | −5.7 |
| ÷ √32 | 0.50 | 1.90 | 0.22 | −4.02 | −0.57 | 2.44 | −1.85 | −4.97 | −1.01 |
| after softmax | 7.4% | **30.0%** | 5.6% | 0.1% | 2.6% | **51.9%** | 0.7% | 0.0% | 1.7% |

This softmax is the same one used in lesson 0's output layer: it turns the scores into shares that add up to 100%.

**④ Add up every character's V using those shares.**

```
new vector of = = 7.4% × V(\n) + 30.0% × V(3) + 5.6% × V(8) + … + 51.9% × V(2) + …
```

The result: about 30% of the new vector for `=` comes from `3`, and 52% from `2`. **Those are exactly the two digits the first digit of the answer needs** (3 + 2 + carry = 6).

!["=" reaches every earlier character in one step with attention](../images/lesson1_attention_links_en.svg)

That is what "connect directly" means:

- `3` is 7 characters away from `=`, yet `=` gets its information with one Q·K. It is not passed along box by box as in an RNN, so it is not diluted on the way.
- **Distance does not affect the score**: `3` is far away and gets 30%; `7` is right next door and gets 0.0%. Who gets picked depends only on how well Q and K match.

Nobody taught it to "look at the hundreds digits". It learned that during training, in order to guess the next character correctly.

#### More than one head: looking for different things at once

This model has 4 heads per layer, and each head has its own Q, K and V weights, so each looks for something different. What the `=` position attends to most in a few of the heads:

| Layer, head | What `=` attends to most | Which happens to be |
|---|---|---|
| layer 1, head 3 | `2` 51.9%, `3` 30.0% | the two hundreds digits |
| layer 1, head 2 | `4` 93.7% | the tens digit of 247 |
| layer 3, head 4 | `5` 51.8%, `7` 46.2% | the two ones digits (which decide the first carry) |

This is called **multi-head attention**, and lesson 3 covers it.

(To be honest: reading a head as "it looks for the hundreds digits" is a guess from the numbers. Also, after layer 2 every position's vector already mixes in information from other characters, so in layer 3 the `5` and `7` are no longer exactly the original characters.)

#### What "all positions computed at the same time" means

So far we only looked at the `=` row. In fact **every position does the same thing**, each looking for the information it needs. All 9 rows of layer 1, head 3 (in %; `·` means it cannot see later characters):

| Who looks ↓ / looks at → | `\n` | `3` | `8` | `5` | `+` | `2` | `4` | `7` | `=` |
|---|---|---|---|---|---|---|---|---|---|
| `\n` | 100 | · | · | · | · | · | · | · | · |
| `3` | 30.6 | 69.4 | · | · | · | · | · | · | · |
| `8` | 24.0 | 5.2 | 70.8 | · | · | · | · | · | · |
| `5` | 93.0 | 2.0 | 1.0 | 4.0 | · | · | · | · | · |
| `+` | 25.2 | 59.0 | 2.4 | 0.5 | 12.9 | · | · | · | · |
| `2` | 1.5 | 5.4 | 85.8 | 1.4 | 0.2 | 5.7 | · | · | · |
| `4` | 23.0 | 0.8 | 18.8 | 45.9 | 5.8 | 0.4 | 5.2 | · | · |
| `7` | 76.2 | 0.6 | 0.1 | 0.4 | 21.9 | 0.3 | 0.0 | 0.6 | · |
| `=` | 7.4 | 30.0 | 5.6 | 0.1 | 2.6 | **51.9** | 0.7 | 0.0 | 1.7 |

![The whole attention table is computed at once](../images/lesson1_attention_table_en.svg)

The key point: **no row of this table has to wait for another row.** The `=` row needs only the Q of `=` and everyone's K. It does not need the result of the `7` row.

So the whole 9 × 9 table can be computed with **one matrix multiply**, which is `q @ k.transpose(-2, -1)` in `model.py`. The GPU computes all 81 cells at once. An RNN has to go memory 1 → memory 2 → … → memory 9, queuing for 9 computations.

The `·` cells in the upper right are the **causal mask**: each character can only see itself and earlier characters. The code sets those cells to −∞ first, and after softmax they become 0.

**One thing that is easy to mix up**: "computed at the same time" means that for **a piece of text that is already given**, all positions can be computed together. That is how training works: all 9 positions each guess their own next character in one pass. But **generating an answer**, as in the table in 1.1, still happens one character at a time: the `6` has to be written before the `3` can be computed.

#### Summary: the Transformer solved two things

1. **Parallelism**: it looks at the whole text at once, and the whole table is one matrix multiply → it can make full use of the GPU → it can use huge amounts of compute. (This fixes the RNN's weakness ①.)
2. **Long range**: any two characters are matched directly with Q·K, one step however far apart. Information does not have to be passed down the line like in a game of telephone. (This fixes the RNN's weakness ②.)

How Q, K and V are computed from the vectors, why we divide by √32, and how the heads are joined back together, lesson 3 computes step by step.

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

| | This project (addition model) | GPT-3 |
|---|---|---|
| Parameters | 821,248 (about 800K) | 175 billion (≈ 200,000x) |
| Layers | 4 | 96 |
| Training data | Under 1 MB (the addition data is 736 KB) | 570 GB of filtered Common Crawl (45 TB before filtering), plus other datasets |
| Training hardware | Laptop GPU (RTX 500), about 1 minute (measured in lesson 5) | A V100 GPU cluster. The paper does not give the number of GPUs or the time. It only says it used "several thousand petaflop/s-days" |

Both do exactly the same thing: look at the text so far and output the probabilities of the next token. So once you understand the roughly 180 lines of `model.py`, you understand the skeleton of GPT.

---

## Hands-on

The N-gram needs no PyTorch and no training, and runs in a few seconds. First create the addition data:

```bash
python make_data.py
```

Then run the N-gram:

```bash
python lesson1_ngram.py
```

```
The model looks at the last 2 characters only.

Prompt "385+247=": it only sees "7="
  after "7=" (6064 times in the data):  1: 52.7%    9:  9.1%    8:  9.0%    7:  7.2%    6:  6.4%
Answer: 102   (correct: 632)

654+114=   102  ✗ (correct: 768)
25+759=   102  ✗ (correct: 784)
281+250=   102  ✗ (correct: 531)
228+142=   102  ✗ (correct: 370)
754+104=   102  ✗ (correct: 858)

Accuracy on unseen problems: 0/200 = 0.0%
```

Every answer is 102. Now try looking at more characters:

```bash
python lesson1_ngram.py --n 4
```

```bash
python lesson1_ngram.py --n 8
```

You can also change the problem, for example `python lesson1_ngram.py --prompt "999+1="`.

Open `lesson1_ngram.py`. The whole "training" is three lines: count what follows every group of n characters. Unlike gradient descent in lesson 0, there are no parameters to learn here.

Then answer with your intuition:

1. Describe the input and output of a language model in one sentence.
2. Why is it hard for an RNN to use GPU acceleration?
3. If the training data were all Shakespeare plays, what style would the model talk in? Could it write Python?
4. Why does `--n 2` answer 102 every time?
5. `--n 8` sees the whole problem, so why does it still get 0%? The Transformer also sees the whole problem, so why does it get 87%?

<details>
<summary>Answers</summary>

1. The input is a sequence of tokens. The output is a probability distribution over the whole vocabulary for "the next token". This project's addition model outputs 13 probabilities.
2. When an RNN processes word t, it needs the result from word t-1. So it can only compute one after another, not all at once. The GPU's strength is "lots of computation at the same time".
3. Shakespeare-style English. It cannot write Python, because a model can only learn what is in its data. This also shows that **the training data decides what the model can do**.
4. It looks at the last 2 characters only, for example `7=`. In the data, `7=` is most often followed by `1` (about half of the answers are 1000 or more). Then `=1` is most often followed by `0`, `10` by `2`, and `02` by a newline. Every step picks the most common character, which has nothing to do with the problem, so the answer is always 102.
5. An N-gram can only look things up: it answers only if those 8 characters appeared before, and every unseen problem has a count of 0 in the data. The Transformer is not a lookup table. During training it learned the rule "add digit by digit and carry", so it can apply it to problems it never saw.

</details>

**Next lesson** → [Lesson 2: Tokenizer and Embedding](02_tokenizer_and_embedding.md)
