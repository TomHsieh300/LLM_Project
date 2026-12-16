**English** | [繁體中文](../zh-TW/00_目錄.md)

# Mini GPT Course

This course takes you from "knowing nothing about machine learning" to "being able to read, modify, and train" a simple GPT model.
Each lesson maps to code in the project. We suggest you **keep the code open while you read, and run it as you go**.

| Lesson | Topic | Code | Estimated time |
|---|---|---|---|
| [Lesson 0](00_lesson0_neural_network_basics.md) | Neural network basics: weight, bias, gradient descent, backpropagation (matches 3Blue1Brown episodes 1 to 4) | `lesson0_gd.py` | 60 min |
| [Lesson 1](01_what_is_a_language_model.md) | What is a language model: predicting the next character | `lesson1_ngram.py` | 45 min |
| [Reading guide](01a_reading_guide_attention_is_all_you_need.md) | Reading guide to the paper *Attention Is All You Need*: three passes, matched to `model.py` | `model.py` | three passes, about 100 min in total |
| [Lesson 2](02_tokenizer_and_embedding.md) | How text becomes numbers: Tokenizer and Embedding | `tokenizer.py`, `model.py`, `lesson2_bpe.py` | 60 min |
| [Lesson 3](03_attention.md) | **Attention**: the heart of the Transformer | `model.py` → `CausalSelfAttention`, `lesson3_attention.py` | 120 min |
| [Lesson 4](04_transformer_block.md) | Assembling the Transformer: MLP, residual, LayerNorm | `model.py` → `MLP`, `Block`, `GPT`, `lesson4_block.py` | 90 min |
| [Lesson 5](05_training.md) | How the model "learns": loss, backpropagation, optimizer | `train.py`, `lesson5_loss.py` | 75 min |
| [Lesson 6](06_generation.md) | How the model "talks": autoregressive generation and sampling | `model.py` → `generate()`, `generate.py`, `lesson6_generate.py` | 60 min |
| [Lesson 7](07_experiments_and_scale.md) | Hands-on experiments + from mini GPT to ChatGPT | All, `lesson7_quiz.py` | 2 hours+ |
| [Lesson 8 (plan)](08_toward_real_llms_plan.md) | Toward real LLMs: SFT, LoRA fine-tuning, agent harness, REINFORCE and GRPO | Not written yet | About 1 to 2 weeks |
| [Lesson 9 (plan)](09_deploy_to_imx95_plan.md) | Deploying to the FRDM i.MX95: CPU → quantization → NPU → GPU | Not written yet | About 1 to 2 weeks |

After Lesson 7 the course splits into two tracks you can follow in parallel. Both are only plans for now. They will become full lessons after you finish Lesson 7:

- **Lesson 8**: [Toward real LLMs](08_toward_real_llms_plan.md). On this laptop you do SFT, LoRA fine-tune a small open-source model, and write an agent loop. This covers the prerequisites for CMU 11-768 *AI Agents*.
- **Lesson 9**: [Deploying to the FRDM i.MX95](09_deploy_to_imx95_plan.md). The edge AI track, where you learn about CPU / NPU / GPU.

## Learning order

1. First watch the first 4 episodes of 3Blue1Brown's *Neural Networks* (YouTube, about 1 hour). Then read Lesson 0 to make sure you understand "how parameters are found using the gradient".
2. Lessons 1 and 2: the big picture of an LLM. 3Blue1Brown's *Large Language Models explained briefly* goes well with Lesson 1.
3. Lesson 3: attention. This is the most important one, so spend more time on it. You can pair it with 3Blue1Brown Chapters 5 and 6.
4. Lessons 4 to 6: assembling, training, generating.
5. Lesson 7: hands-on experiments.

Set your own pace. Reading one lesson at a time whenever you have free time is enough.

## Prerequisites

- **Python**: being able to write functions, classes, and lists is enough.
- **Math**: the ideas of matrix multiplication and partial derivatives are enough.
- **PyTorch**: no need to learn it first. The two-parameter program in Lesson 0 is your introduction.

## Environment setup

```bash
.venv\Scripts\activate
```

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `True`, you can train on the GPU.

## Study tips

1. In each lesson, read the "concepts" first, then the "code", and always do the "hands-on" part at the end.
2. When you don't understand a tensor shape, add a line `print(x.shape)` to print it. This is the most effective way to learn deep learning.
3. Answers to the exercises are at the end of each lesson. Think about them yourself before you look.
