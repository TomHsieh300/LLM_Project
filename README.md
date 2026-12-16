**English** | [繁體中文](README.zh-TW.md)

# Mini GPT: understanding large language models from scratch

This project implements a language model in about 300 lines of Python (PyTorch). It has **the same architecture** as GPT and Claude, just **more than 200,000 times smaller**, and it trains in a few minutes on a laptop GPU (RTX 500, 4 GB).

> 📚 **The full course is in [`docs/en/`](docs/en/00_index.md)** ([繁體中文版](docs/zh-TW/00_目錄.md)): lessons 0 to 7 go from neural network basics and "predict the next token" to attention, training, generation and scaling laws. Every lesson has hands-on steps and exercises.

## Files

| File | What it does |
|---|---|
| `model.py` | **The main one.** The Transformer itself: attention, MLP, Block and the generation loop, with comments on every part |
| `tokenizer.py` | Character-level tokenizer: text ↔ numbers |
| `train.py` | Training loop: predict the next token → compute the loss → backpropagation → update the weights |
| `generate.py` | Load a model, give it a prompt, and let it continue |
| `lesson0_gd.py` | Lesson 0: gradient descent with two parameters, to see how a weight and a bias are found |
| `lesson1_ngram.py` | Lesson 1: an N-gram model built only by counting, to compare with the Transformer on addition |
| `lesson2_bpe.py` | Lesson 2: a tiny BPE tokenizer trained from scratch, showing how merges turn characters into subword tokens |
| `lesson3_attention.py` | Lesson 3: opens one attention layer of the trained addition model and prints every step (Q, K, V, √d, mask, heads) |
| `lesson4_block.py` | Lesson 4: follows one vector through every layer of the trained addition model, and removes one piece at a time to see what breaks |
| `lesson5_loss.py` | Lesson 5: works out the loss of the trained addition model character by character, splits it into question and answer, and computes the lowest possible loss |
| `lesson6_generate.py` | Lesson 6: watches the addition model generate one character at a time, and measures how temperature and top-k change how many sums it gets right |
| `lesson7_quiz.py` | Lesson 7: tests an addition model on problems it trained on and problems it never saw, to tell learning the rule from memorizing |
| `make_data.py` / `quiz_add.py` | Addition experiment: does the model learn the rule or memorize the answers? |

## Quick start

The first time, create an environment and install PyTorch (for GPU training, see the notes in `requirements.txt`):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

After that, just activate the environment:

```bash
.venv\Scripts\activate
```

On macOS or Linux, use `source .venv/bin/activate` instead.

**Experiment 1: learning addition** (the clearest way to see "learning" happen)

```bash
python make_data.py
```

```bash
python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
```

```bash
python quiz_add.py --ckpt out/add.pt
```

**Experiment 2: learning to write** (any UTF-8 plain-text file works; more is better, and you need at least 1 MB for a clear effect; the bundled `data/input_en.txt` is only a 7 KB sample, so the model will mostly memorize it)

```bash
python train.py --data data/input_en.txt --out out/text.pt
```

```bash
python generate.py --ckpt out/text.pt --prompt "attention" --tokens 200
```

### Running on Google Colab

If your own GPU is small or you have none, the same commands run in a Colab notebook with a GPU runtime. Colab already has PyTorch, so skip `pip install -r requirements.txt` (it would replace Colab's GPU build):

```
!git clone https://github.com/TomHsieh300/LLM_Project.git
%cd LLM_Project
!python make_data.py
!python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
!python quiz_add.py --ckpt out/add.pt
```

On a Colab Tesla T4 (2026-12-01), the 4000 training steps took 72 seconds and the model scored 167/200 = 83.5% on unseen problems.

For longer runs, open [`notebooks/lesson8_colab.ipynb`](https://colab.research.google.com/github/TomHsieh300/LLM_Project/blob/main/notebooks/lesson8_colab.ipynb) in Colab. It keeps checkpoints in Google Drive and uses `train.py --save_every 500 --resume`, so training continues from the last saved step after a disconnect.

---

## How an LLM works (short version)

### 1. It does one thing: predict the next token

Give the model "The weather today is very" and it outputs a probability for every token in its vocabulary: "hot" 40%, "nice" 25%, "cold" 15%, and so on. It picks one, appends it, and predicts the next. ChatGPT and Claude write their answers this way, one token at a time (`generate()` in `model.py`).

### 2. How a Transformer makes the prediction

```
text → tokenizer → token ids → embedding (vectors) + position vectors
     → [ attention → MLP ] × N layers
     → a probability for every token
```

- **Embedding**: every token becomes a vector. After training, tokens with similar meanings have similar vectors.
- **Self-attention**: every token looks at all the tokens before it and decides which ones matter to it. In "Alice gave the apple to Bob, and **he** was happy", "he" needs to attend to "Bob". This is the core idea of the Transformer (the 2017 paper *Attention Is All You Need*).
- **MLP**: each position is processed on its own with a non-linear function. Much of the model's "knowledge" is stored here.
- **Residual connections + LayerNorm**: these let the network stack up to hundreds of layers and still train.

### 3. Why did the Transformer make AI so strong?

The Transformer is not magic. It is strong because **three things came together**:

1. **It trains in parallel.** Older RNNs process text one token at a time, in order. A Transformer processes a whole passage at once, which fits GPUs perfectly, so it can use huge amounts of compute.
2. **It connects tokens at any distance.** Attention lets token 1 and token 10,000 interact directly, instead of passing a message down a long chain the way an RNN does and losing it along the way.
3. **Scaling laws.** Research in 2020 found that the loss follows a power law in model size, data size and compute, so the result of scaling up can be predicted in advance.

So the real reason is **a simple, scalable architecture + nearly all the text on the internet + a huge number of GPUs**. To predict the next token well, the model is forced to learn grammar, facts, logic, and even some reasoning.

### 4. From "next-token machine" to "chat assistant"

| Stage | What happens | In this project? |
|---|---|---|
| Pretraining | Predict the next token over a huge amount of text | ✅ (small scale) |
| Instruction fine-tuning (SFT) | Keep training on "question → good answer" examples to learn the chat format | ❌ good advanced exercise |
| RLHF / RLAIF | Reinforce with human or AI feedback so answers are more helpful and safer | ❌ |

### 5. This project vs a real LLM

| | This project | A large LLM (GPT-3 as the example) |
|---|---|---|
| Parameters | ~800K | GPT-3: 175B |
| Layers | 4 | GPT-3: 96 |
| Context | 128 characters | GPT-3: 2,048 tokens |
| Tokenizer | single characters | BPE subwords |
| Training data | under 1 MB (the addition data) | GPT-3: 570 GB of filtered Common Crawl (part of its data) |
| Training hardware | a laptop GPU, about 1 minute | GPT-3: a V100 GPU cluster; GPU count and training time not disclosed |

**The architecture is almost the same. The difference is scale.** That is what scaling laws are about.

---

## Suggested path / exercises

1. Read `model.py`, starting from `GPT.forward()` and following the calls down.
2. Run the addition experiment and watch how the train loss and val loss change.
3. **Change the settings**: `--n_layer 1` vs `--n_layer 6`; `--n_embd 32` vs `256`. Is a bigger model always better?
4. **Overfit on purpose**: train for a long time on a very small text file and watch for the point where the val loss starts to rise (the model has started memorizing).
5. **Remove the causal mask** (the `masked_fill` line): the train loss becomes suspiciously low. Why? (Hint: it is peeking at the answer.)
6. **Temperature**: compare `generate.py --temperature 0.3` with `1.5`.
7. Advanced: replace the tokenizer with BPE (see the `tiktoken` package); build a small instruction fine-tuning dataset.

## Further resources

- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (YouTube), the inspiration for this project
- *Attention Is All You Need* (Vaswani et al., 2017)
- 3Blue1Brown's videos visualizing Transformers and attention
