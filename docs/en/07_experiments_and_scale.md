**English** | [繁體中文](../zh-TW/07_實驗與規模.md)

# Lesson 7: Hands-on experiments + from mini GPT to ChatGPT

## Learning goals

- Feel the effect of "scale" through your own experiments: what model size and amount of data each bring
- Tell whether a model has learned the rule or is memorizing
- Learn what real LLMs do beyond this project
- Plan where to go next

---

## 7.1 Experiment 1: model size (scaling)

Use the addition data. Train models of different sizes and record the **final val loss** and the **test accuracy**:

| Settings | Parameters | val loss | Accuracy |
|---|---|---|---|
| `--n_layer 1 --n_embd 32 --n_head 2` | | | |
| `--n_layer 2 --n_embd 64 --n_head 4` | | | |
| `--n_layer 4 --n_embd 128 --n_head 4` (default) | | | |
| `--n_layer 6 --n_embd 192 --n_head 6` | | | |

Example commands (use a different `--out` filename each time):

```
python train.py --data data/add.txt --out out/s1.pt --block_size 64 --steps 4000 --n_layer 1 --n_embd 32 --n_head 2
```

```
python lesson7_quiz.py --ckpt out/s1.pt --data data/add.txt
```

`lesson7_quiz.py` is the new quiz for this lesson. It tests two kinds of problems: 200 the model **trained on**, and 200 it **never saw**. Section 7.2 uses the first kind; this section looks at the second.

**What to look for**: plot "parameters" against "val loss" (use a log scale for parameters). See how the loss drops as the model gets bigger.

<details>
<summary>Results measured on the author's laptop (run it yourself first, then look)</summary>

![The effect of model size](../images/lesson7_scale_en.svg)

| Settings | Parameters | val loss | val loss − 1.126 | Unseen problems | Training time |
|---|---|---|---|---|---|
| 1 layer, n_embd 32 | 15,648 | 1.718 | 0.592 | 0/200 (0%) | 24 s |
| 2 layers, n_embd 64 | 105,856 | 1.429 | 0.303 | 93/200 (46.5%) | 66 s |
| 4 layers, n_embd 128 (default) | 804,864 | 1.262 | 0.136 | 170/200 (85.0%) | 129 s |
| 6 layers, n_embd 192 | 2,686,848 | 1.228 | 0.102 | 194/200 (97.0%) | 182 s |

Bigger models get lower loss and higher accuracy. The trend is clear.

**Why subtract 1.126?** Lesson 5, section 5.2 worked out that the loss on this data has a floor: the two numbers in each problem are random, no model can guess them, and that costs at least 1.126 per character on average. Looking at the raw val loss, 1.718 → 1.228 does not seem like much. After subtracting the floor it is 0.592 → 0.303 → 0.136 → 0.102. The first two times the model grew about 7 times, and "what is left to improve" roughly halved each time; the last time the model grew only 3.3 times, and it shrank by a quarter.

A few things worth noticing:

- **The 1-layer model cannot add at all.** Its val loss of 1.718 is about where lesson 5's default model was at step 500 (1.73): it has learned only the format. The model is too small to learn the rule however long it trains: its loss barely moves from step 1000 (1.745) to step 4000 (1.718).
- **The 6-layer model suddenly gets better partway through.** Its val loss is still 1.567 at step 1500 and has dropped to 1.276 by step 2250. Lesson 5, section 5.4 showed something similar: accuracy does not rise evenly, it jumps up in one stretch.
- **The default model scores 85% here, not lesson 5's 87%.** Its val loss of 1.262 is exactly the same as `out/add.pt` (same settings and random seed). The difference is the test: `lesson7_quiz.py` draws a different 200 problems from `quiz_add.py`, and with 200 problems a few either way is normal. The training time of 129 s is also longer than lesson 5's 63 s; the same laptop runs at different speeds from one run to the next, so treat times as rough.

There are only 4 points, and each setting ran only once. Treat this as an illustration, not as a careful scaling law measurement.

</details>

## 7.2 Experiment 2: amount of data vs generalization

The same default model (4 layers, n_embd 128), trained for the same 4000 steps; only the number of problems in the data changes. `make_data.py` takes `--n` for the number of problems:

```
python make_data.py --n 500 --out data/add500.txt
```

```
python train.py --data data/add500.txt --out out/d500.pt --block_size 64 --steps 4000
```

```
python lesson7_quiz.py --ckpt out/d500.pt --data data/add500.txt
```

(With a different `--out` filename, the original `data/add.txt` is not overwritten. Every size uses the same random seed, so the 500 problems are the first 500 of the 60,000.)

Think about:

- With little data, does the model just memorize the problems it has seen? (Accuracy on unseen problems would be very low.)
- How much data does the model need to learn the rule?

<details>
<summary>Results measured on the author's laptop (run it yourself first, then look)</summary>

![The effect of the amount of data](../images/lesson7_data_en.svg)

| Problems | Times each character was seen | train loss | val loss | Problems it trained on | Problems it never saw |
|---|---|---|---|---|---|
| 200 | 3,703 | 0.086 | **5.948** | 100% | **0%** |
| 500 | 1,484 | 0.109 | **5.646** | 100% | **0%** |
| 5,000 | 148 | 1.238 | 1.252 | 90.5% | 90.0% |
| 20,000 | 37 | 1.241 | 1.243 | 87.0% | 92.5% |
| 60,000 (default) | 12.4 | 1.261 | 1.262 | 80.5% | 85.0% |
| 200,000 | 3.7 | 1.251 | 1.251 | 88.0% | 89.5% |

(The 200 and 500 rows were tested on 100 problems each, the others on 200. "Times seen" = 4000 steps × 32 × 64 characters ÷ the characters in the training data. 1,000 and 2,000 problems were also planned, but that run hit a CUDA error partway through and was not repeated, so they are not in the table.)

**200 and 500 problems: memorizing.** Every problem it trained on is right, and not a single unseen one. Look at the training run (left of the figure): train loss drops to 0.086, while val loss climbs from 1.853 at step 250 all the way to 5.948. This is lesson 5's diagnosis table, "train keeps going down, val starts going up", the same as the text model in lesson 5's exercise 4.

How far does the memorizing go? Ask the 500-problem model an unseen problem, `137+582=` (answer 719), and it confidently answers `1503`, with every digit above 96.9%. Where does `1503` come from? The training data has `921+582=1503`: the model only recognizes "+582" and copies over the answer it memorized.

**5,000 problems and up: learning the rule.** Problems it trained on and problems it never saw come out about equally well, and train loss and val loss are almost the same. 5,000 problems is only 0.5% of the 1,000,000 possible ones, and the model has learned to carry.

Across the four rows from 5,000 up, accuracy bounces around between 85% and 92.5%, with no "more data is better" trend. The reasons:

- Each setting ran once and was tested on 200 problems, so a few either way is normal. In the 60,000 row, "trained on" (80.5%) is even lower than "never saw" (85.0%), which shows how big that noise is.
- 4000 steps is fixed. The more data, the fewer times each problem is seen (only 3.7 times for 200,000). This experiment compares "the same amount of training, different amounts of data", not "more data and train longer".

So the conclusion for this data is: **the change from memorizing to learning the rule happens somewhere between 500 and 5,000 problems** (nothing in between was tested). Once there is enough data, more does not help noticeably; to improve further you need a bigger model (7.1) or more training.

Real LLMs face the same trade-off: model size, amount of data and amount of training have to be tuned together, and adding only one of them helps only so much.

</details>

## 7.3 Experiment 3: train on your own text

Find a plain text file (UTF-8) of 1MB or more and save it as `data/my.txt`. For example:

- A public-domain classic novel (for example, a book from Project Gutenberg)
- Your own articles or notes
- The code of an open-source project (the model will learn to write things that "look like code")

```
python train.py --data data/my.txt --out out/my.pt --steps 5000 --n_layer 6 --n_embd 192 --n_head 6
```

> The laptop used for this course has an RTX 500 with 4GB of GPU memory. If your GPU is that small and you see `CUDA out of memory`, lower `--batch_size` or `--block_size`.
>
> The author has not run this section with a 1MB text, so there are no measured results to compare with. What you can expect: with data hundreds of times bigger than `data/input_en.txt`, there should be much less of the word-for-word reciting seen in lesson 6, section 6.5, and val loss should not keep climbing the way it did in lesson 5's exercise 4.

## 7.4 From mini GPT to ChatGPT / Claude: what is missing?

```
① pretraining  ──▶  ② instruction fine-tuning (SFT)  ──▶  ③ alignment (RLHF, etc.)  ──▶  chat assistant
  this project      not here                              not here
```

### ① Pretraining (what this project does, at a vastly smaller scale)

"Predict the next token" on trillions of tokens of web text. The result is a model that is **very good at continuing text**, but it does not "answer questions". Ask it "What is the capital of Taiwan?" and it may continue with "What is the capital of Taiwan? What is the capital of Japan? What is the capital of Korea?...", because lists like this are common on the web.

### ② Instruction fine-tuning (Supervised Fine-Tuning)

Prepare many examples of "question → good answer":

```
<User> What is the highest mountain in Taiwan?
<Assistant> The highest mountain in Taiwan is Yushan, about 3,952 meters high.
```

Keep training with the same "predict the next token" method. The model learns the **chat format** and the **behavior of answering questions**.

### ③ Alignment (RLHF / RLAIF / DPO, etc.)

Have the model produce several answers to the same question. Humans (or an AI) rate which one is better. Then use reinforcement learning to push the model toward "better answers". This step makes the model more **helpful, honest, and safe**.

### Engineering differences

| This project | What newer LLMs do | Source (original text) |
|---|---|---|
| Character-level tokenizer | BPE. Llama 3 has a 128K vocabulary; Qwen2.5 uses byte-level BPE with 151,643 regular tokens | LLaMA paper: "We tokenize the data with the byte-pair encoding (BPE) algorithm"; Llama 3 model card; Qwen2.5 technical report |
| Learned positional embedding | RoPE | LLaMA paper: "We remove the absolute positional embeddings, and instead, add rotary positional embeddings (RoPE)" |
| LayerNorm (Pre-LN) | RMSNorm, also placed at the input of each sub-layer | LLaMA paper: "We use the RMSNorm normalizing function". RMSNorm paper: "computationally simpler and thus more efficient than LayerNorm", with 7% to 64% less running time |
| GELU MLP | SwiGLU | LLaMA paper: "We replace the ReLU non-linearity by the SwiGLU activation function". SwiGLU is defined in equations (5) and (6) of *GLU Variants Improve Transformer* |
| Standard multi-head attention | GQA: K and V have fewer heads than Q; several Q heads share one set of K/V | GQA paper: "uses an intermediate (more than one, less than number of query heads) number of key-value heads". Llama 3 model card: "used for all models to improve inference efficiency" |
| Single GPU | Multi-GPU parallelism: tensor, pipeline, data parallelism | Megatron-LM paper: "can be composed to scale to thousands of GPUs"; the experiments used 3072 GPUs |
| No KV cache | KV cache | Hugging Face docs: "A KV cache stores these calculations so they can be reused without recomputing them." |
| float32 weights | quantization | Hugging Face docs: "stores a model's weights, and sometimes its activations, in fewer bits so the model needs less memory" |
| Generates one token at a time | speculative decoding | Paper: "sample from autoregressive models faster without any changes to the outputs"; 2 to 3 times faster on T5X |

Also, **FlashAttention** is not a change to the architecture. It is a way to implement attention ("an IO-aware exact attention algorithm"). The result is exactly the same, just faster and with less memory. The paper reports 3 times faster on GPT-2 (sequence length 1K).

This table was checked item by item against the original papers and official docs (2026-11-27). The check led to two corrections:

- An earlier draft described GQA as "saves memory". The GQA paper's abstract talks about speed ("comparable speed to MQA"), not memory. The Qwen2.5 report says it is "for efficient KV cache utilization".
- An earlier draft described multi-GPU training as using "thousands to tens of thousands of GPUs". The only sources found are Megatron-LM's 3072 GPUs and "thousands of GPUs". "Tens of thousands" had no source, so it was removed.

**A concrete example**: `Qwen/Qwen2.5-0.5B-Instruct`, used in Lesson 8. Its `config.json` says:

| Field | Value | What it means |
|---|---|---|
| `num_hidden_layers` / `hidden_size` | 24 / 896 | This project uses 4 / 128 |
| `num_attention_heads` / `num_key_value_heads` | 14 / 2 | GQA: 14 Q heads share 2 sets of K/V |
| `hidden_act` | `"silu"` | The activation used by SwiGLU |
| `rms_norm_eps` | 1e-06 | Uses RMSNorm |
| `rope_theta` | 1000000.0 | Uses RoPE |
| `intermediate_size` | 4864 | MLP hidden layer (this project: 4 × 128 = 512) |
| `vocab_size` | 151936 | This project's addition data has only 13 |
| `max_position_embeddings` | 32768 | This project's addition model uses 64; the `train.py` default is 128 |
| `tie_word_embeddings` | true | The input embedding and the output head share the same weights; this project does not do this |

These are all **improvements**, not fundamental changes. The core is still what you have already learned: Embedding → N × (attention + MLP) → predict the next token.

Sources: [LLaMA](https://arxiv.org/abs/2302.13971), [Llama 2](https://arxiv.org/abs/2307.09288), [Llama 3 model card](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md), [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU Variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135), [Megatron-LM](https://arxiv.org/abs/2104.04473), [Speculative Decoding](https://arxiv.org/abs/2211.17192), [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115), [Qwen2.5-0.5B config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json), [KV cache docs](https://huggingface.co/docs/transformers/en/kv_cache), [quantization docs](https://huggingface.co/docs/transformers/en/quantization/overview)

## 7.5 Suggested advanced projects (easy to hard)

1. **Add a KV Cache** and compare generation speed. Lesson 6, section 6.1 worked it out: without a KV cache, generating 4 tokens runs 42 positions, and generating 600 tokens runs 36,384.
2. **Implement top-p sampling** (Lesson 6, exercise 5).
3. **Switch to a BPE tokenizer**: use the `tiktoken` package (`pip install tiktoken`) to replace `CharTokenizer`.
4. **Visualize attention**: lesson 3's `lesson3_attention.py` prints one head's attention weights at the `=` position. Change it to draw heatmaps with matplotlib, covering all 4 layers × 4 heads and every position, and see which positions the model attends to when it does addition.
5. **Mini instruction fine-tuning**: make 200 examples in the format "Q: ...\nA: ...". First do pretraining on a large text, then fine-tuning on these examples. See whether the model learns the question-and-answer format.
6. **Switch to RMSNorm + SwiGLU + RoPE** to upgrade the model to a LLaMA-style architecture.

## 7.6 Further learning resources

| Resource | Notes |
|---|---|
| Andrej Karpathy, *Neural Networks: Zero to Hero* (YouTube) | Starts from backpropagation and builds all the way to GPT. The main inspiration for this project |
| 3Blue1Brown, *Neural Networks* series | The first 4 videos cover neural network basics (matches Lesson 0). After that, "Large Language Models explained briefly" goes well with Lesson 1. Chapters 5 (Transformers), 6 (Attention), and 7 (How might LLMs store facts) go well with Lessons 2 to 4 |
| *Attention Is All You Need* (2017) | The original Transformer paper |
| *Language Models are Few-Shot Learners* (GPT-3, 2020) | Shows the abilities that come with scale |
| *Scaling Laws for Neural Language Models* (2020) | scaling law |
| Jay Alammar, *The Illustrated Transformer* | A classic illustrated article on the Transformer |

---

## Final check

If you can answer these questions without looking at the lessons, you really understand the material:

- [ ] What is the training objective of an LLM? Why does it not need human labels?
- [ ] What do Q, K, and V each stand for? What is the attention formula?
- [ ] Why do we need a causal mask? What happens if you remove it?
- [ ] What problem does a residual connection solve?
- [ ] What does it mean when train loss goes down but val loss goes up?
- [ ] What happens when you raise the temperature?
- [ ] What steps does it take to go from a pretrained model to a chat assistant?
- [ ] Why do people say "modern AI is powerful because of scale"?

Congratulations on finishing the course! 🎉

[← Back to index](00_index.md)
