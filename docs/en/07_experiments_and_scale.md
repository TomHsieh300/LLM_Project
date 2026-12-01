**English** | [繁體中文](../zh-TW/07_實驗與規模.md)

# Lesson 7: Hands-on experiments + from mini GPT to ChatGPT

## Learning goals

- Feel the effect of "scale" through your own experiments
- Learn what real LLMs do beyond this project
- Plan where to go next

---

## 7.1 Experiment 1: scaling law

Use the addition data. Train models of different sizes and record the **final val loss** and the **test accuracy**:

| Settings | Parameters | val loss | Accuracy |
|---|---|---|---|
| `--n_layer 1 --n_embd 32 --n_head 2` | | | |
| `--n_layer 2 --n_embd 64 --n_head 4` | | | |
| `--n_layer 4 --n_embd 128 --n_head 4` (default) | | | |
| `--n_layer 6 --n_embd 192 --n_head 6` | | | |

Example commands (use a different `--out` filename each time):

```bash
python train.py --data data/add.txt --out out/s1.pt --block_size 64 --steps 4000 --n_layer 1 --n_embd 32 --n_head 2
```

```bash
python quiz_add.py --ckpt out/s1.pt
```

**What to look for**: plot "parameters" against "val loss" (use a log scale for parameters). See how the loss drops as the model gets bigger.

<details>
<summary>Results measured on the author's laptop (run it yourself first, then look)</summary>

| Settings | Parameters | val loss | Accuracy | Training time |
|---|---|---|---|---|
| 1 layer, n_embd 32 | 15,648 | 1.721 | 0/200 | 42 s |
| 2 layers, n_embd 64 | 105,856 | 1.430 | 44.0% | 66 s |
| 4 layers, n_embd 128 (default) | 804,864 | 1.260 | 88.5% | 108 s |
| 6 layers, n_embd 192 | 2,686,848 | 1.225 | 98.0% | 140 s |

Bigger models get lower loss and higher accuracy. The trend is clear. But it is **not** a neat straight line, because the loss on this data has a floor. The two numbers in each problem are random, and no model can guess them. You can compute the floor: each problem costs 2 × ln(1000) ≈ 13.8 nats, and each problem has 12.27 characters on average, so the floor is about **1.126** per character. Subtract 1.126 from the val loss and plot again. You get 0.595, 0.304, 0.134, 0.099, and the downward pattern is much easier to see.

There are only 4 points, and each setting ran only once. Treat this as an illustration, not as a careful scaling law measurement.

</details>

## 7.2 Experiment 2: amount of data vs generalization

Change the `60000` in `make_data.py` to make 5,000 problems and 200,000 problems. Train the same model on each:

- With little data, does the model just memorize the problems it has seen? (Accuracy on unseen problems would be very low.)
- With more data, how much does accuracy go up?

This shows: **whether a model learns the rule or just memorizes depends a lot on how much data it gets**.

## 7.3 Experiment 3: train on your own text

Find a plain text file (UTF-8) of 1MB or more and save it as `data/my.txt`. For example:

- A public-domain classic novel (for example, a book from Project Gutenberg)
- Your own articles or notes
- The code of an open-source project (the model will learn to write things that "look like code")

```bash
python train.py --data data/my.txt --out out/my.pt --steps 5000 --n_layer 6 --n_embd 192 --n_head 6
```

> The laptop used for this course has an RTX 500 with 4GB of GPU memory. If your GPU is that small and you see `CUDA out of memory`, lower `--batch_size` or `--block_size`.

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
| `max_position_embeddings` | 32768 | This project's `block_size` is 128 |
| `tie_word_embeddings` | true | The input embedding and the output head share the same weights; this project does not do this |

These are all **improvements**, not fundamental changes. The core is still what you have already learned: Embedding → N × (attention + MLP) → predict the next token.

Sources: [LLaMA](https://arxiv.org/abs/2302.13971), [Llama 2](https://arxiv.org/abs/2307.09288), [Llama 3 model card](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md), [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU Variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135), [Megatron-LM](https://arxiv.org/abs/2104.04473), [Speculative Decoding](https://arxiv.org/abs/2211.17192), [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115), [Qwen2.5-0.5B config.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json), [KV cache docs](https://huggingface.co/docs/transformers/en/kv_cache), [quantization docs](https://huggingface.co/docs/transformers/en/quantization/overview)

## 7.5 Suggested advanced projects (easy to hard)

1. **Add a KV Cache** and compare generation speed.
2. **Implement top-p sampling** (Lesson 6, exercise 3).
3. **Switch to a BPE tokenizer**: use the `tiktoken` package (`pip install tiktoken`) to replace `CharTokenizer`.
4. **Visualize attention**: save `att` inside `CausalSelfAttention.forward()` and draw it as a heatmap with matplotlib. See which positions the model attends to when it does addition.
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
