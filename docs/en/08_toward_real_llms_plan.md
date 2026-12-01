**English** | [繁體中文](../zh-TW/08_邁向真正的LLM_規劃.md)

# Lesson 8 plan: from a mini GPT to real LLM training experience

> This is a **plan**, not a lesson. After you finish Lesson 7, turn each stage of this plan into a full lesson.
> Revised 2026-11-24: every statement is marked as a "verified fact", "measured locally", or "not yet verified". Sources are listed at the end.

## Goal

Build the foundation needed for CMU 11-768 "AI Agents", and finish the parts that can run on this laptop (RTX 500, 4GB VRAM).

## I. Verified facts

### 1. CMU 11-768 (course site cmu-agents.com, read directly)

- **Prerequisite, original text**: "Prior experience training neural language models." Recommended background: "11-667, 11-711, 10-202, or equivalent experience."
- **Recordings and slides**: on the schedule, sessions 1 to 14 (8/25 to 10/8) all have Slides and Recording links. Sessions from 10/20 on currently list only Slides, or no links yet.
- **The three assignments are public GitHub repos** (`cmu-agents/assignment-1`, `-2`, `-3`), but only CMU students can submit.
- **Schedule topics (in order)**: Tool Use → Context Management → Skills and Memory → Planning / Multi-Agent → Coding Agents → Computer Use Agents → **SFT** → **RL Basics** → Deep Research Agents → **Advanced RL Algorithms** → **RL Systems** → Agent Safety → OpenHands → Orchestration (LangGraph) → Observability → then interaction, search, and guest lectures.
- **Grading**: Assignment 1 Harness 10%, Assignment 2 Eval 15%, Assignment 3 Training 15%. The second half of the semester is a research project in teams of 2 to 4.

What the three assignments actually ask for, and what resources they need (read from each repo's `ASSIGNMENT.md`):

| Assignment | What you do | Model and resources | Can a laptop do it? |
|---|---|---|---|
| **A1 Harness** | Implement a ReAct loop, tools such as `execute` / `send_message`, skill loading, and **context compaction**; fix a chess app; run one SWE-bench task (`django__django-15368`) | Default model `deepseek/deepseek-v4-flash-0731`, through an OpenAI-compatible API; code runs in a Modal cloud sandbox. API credits go only to enrolled students | The harness code itself is pure Python; you pay for the model API and Modal yourself |
| **A2 Eval** | Write a validator that detects four kinds of errors made by a data visualization agent, scored with MCC; write at least 5 tasks of your own and label them by hand | The validator model is fixed to `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, deployed in a GPU container on Modal; the course provides Modal credits | No, a 30B model needs a cloud GPU |
| **A3 Training** | Implement group advantage, REINFORCE, GRPO, and async GRPO; train on Number Search and TextCraft-Synth | Base model `Qwen/Qwen3.5-4B` + LoRA rank 32; each training server uses 2 to 4 H100s. The docs say Number Search costs about $10 and 40 minutes per run; TextCraft about $100 and 6 to 8 hours | Training, no. But the docs state: "The tests and the entire data pipeline run locally, without a GPU or a backend service." |

A3 algorithm details (original text): the advantage is `A_i = r_i − (1/G)·Σ r_k`; "Following Dr.GRPO, we do not divide by the group's reward standard deviation, and we do not add a KL penalty."

**Conclusion (derived from the facts)**: the 11-768 lectures, slides, and assignment descriptions are all visible. But actually running all three assignments depends on cloud resources, and the A3 training cannot run on any laptop. So the role of this lesson is to work through the same **concepts** on a laptop with small models.

### 2. Harvard CS2680 (course site cs2680.com, read directly)

An earlier version of this plan said this course was "free and public, with recordings online, and the only prerequisite is Python + PyTorch". **After checking, that was wrong.** Corrections:

- **Prerequisite, original text**: "CS61, and at least one graduate-level course in computer systems. Comfort with Python and PyTorch is assumed."
- **No recordings.** Original text from the policy page FAQ: "Will lectures be recorded? No, the lectures will not be recorded."
- **No compute for auditors**: "We are not able to provide access to computing for auditing students."
- **Resources the assignments need**: Claude Code ("required in every assignment"), a model API provided by the course, and "one RTX PRO 4500 (32 GB)" for Assignments 4 and 5.
- **What is visible**: the schedule, reading links for each session, links to slide PDFs (the links exist, but the PDFs were not downloaded, so whether they are publicly readable is **not yet verified**), and the students' public blog (blog.cs2680.com).
- **Schedule**: Part I is agents (how Claude Code works, context management and tool design, multi-agent, memory, evaluation, cost). Part II is LLM serving (intro to GPUs, batching / paging / parallelism, speculative decoding, KV-cache, pruning and quantization, prefix caching, routing).

**Conclusion**: for people outside Harvard, CS2680 works only as a **reading list** (schedule + readings + possibly slides). It is not a course you can follow along with. The Part II topics relate to Lesson 9 (deployment).

### 3. Tools and models (checked on PyPI and Hugging Face, 2026-11-24)

| Item | Fact |
|---|---|
| Local environment | Python 3.14.5, torch 2.11.0+cu128; GPU compute capability (8, 9); 4093 MiB VRAM total, 3241 MiB free when measured |
| `transformers` | 5.24.0 (2026-11-21), requires Python ≥ 3.11, PyTorch ≥ 2.6 |
| `peft` | 0.22.0 (2026-11-19), requires Python ≥ 3.11, classifiers include Python 3.14 |
| `bitsandbytes` | 0.50.2 (2026-08-27), **has a `win_amd64` wheel**; the Windows x86-64 build table in the official docs includes CUDA 12.8 and sm89. So this laptop's environment is within official support |
| `trl` | The docs list `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`. Could not get version info from PyPI, **version not verified** |
| `Qwen/Qwen2.5-0.5B-Instruct` | 494,032,768 parameters, apache-2.0, context 32,768; the chat template has a tools branch |
| `Qwen/Qwen3-0.6B` | 751,632,384 parameters (the name says 0.6B, actually about 0.75B), apache-2.0; the README says it supports tool calling; thinking mode is on by default |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 361,821,120 parameters, apache-2.0; the chat template has **no** tools branch |
| `google/gemma-3-270m` | Gated, you must first accept Google's license. Not used |
| `microsoft/Aion-1.0-Instruct-2.3B` (checked 2026-11-27) | 2,288,831,488 parameters, MIT, bfloat16 weights about 4.6GB; custom architecture, loading needs `trust_remote_code=True`; context 32,768; supports eight languages including Chinese; the chat template supports tool calling (`<\|tool_call\|>{"name": ..., "arguments": ...}<\|/tool_call\|>`). The model card **does not mention** fine-tuning, LoRA, or PEFT at all |
| `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU` | INT4 quantized version of the same model, about 1.3GB, runs with `onnxruntime-genai` (pins `onnxruntime-webgpu==1.27.0`, `onnxruntime-genai==0.14.1`); target hardware is listed as GPU via WebGPU, and CPU also works. Inference only |
| Google Colab (official FAQ) | Free tier: "notebooks can run for at most 12 hours"; Pro+: "continuous code execution for up to 24 hours if you have sufficient compute units"; "Colab resources are not guaranteed and not unlimited"; GPU models are **not published** ("vary over time") |
| Google Colab Pro (measured 2026-12-01) | The runtime options are CPU, T4, L4, A100, G4 GPU and two TPUs; H100 is grayed out and cannot be selected. On the T4 runtime, `nvidia-smi` shows a Tesla T4 with **15,360 MiB**; Python 3.13.16 and torch 2.14.1+cu130 are preinstalled. When uploading a file, Colab warns that files are deleted when the runtime ends |
| Kaggle | Could not fetch the official page, GPU model and weekly quota **not verified** |

### 4. Hello-Agents (read the English text of Ch 4, 7, 11, 12, and Extra07)

The last 20 to 40% of Ch 7, 11, and 12 was read through summaries. The table below lists only what was read word for word.

| Chapter | Actual content | Resources needed |
|---|---|---|
| **Ch 4** | Hand-written `ReActAgent`, Plan-and-Solve (`Planner`, `Executor`), `ReflectionAgent`. ReAct output is parsed **with regex on text** (`Thought:` / `Action:` / `Finish[...]`), not native function calling. Only one `Search` tool is implemented | `pip install openai python-dotenv`; any OpenAI-compatible API; search uses SerpApi (sign-up required). No GPU requirement stated |
| **Ch 7** | Builds the `HelloAgents` framework: `Message`, `Config`, an `Agent` abstract class, four kinds of agents, a tool registry. 7.4.5 `FunctionCallAgent` uses the native `tools=` API. 7.2.2 shows how to connect a **local model** with vLLM or Ollama | `hello-agents==0.1.1`; local model examples are `Qwen/Qwen1.5-0.5B-Chat` (vLLM) and `llama3` (Ollama) |
| **Ch 11** | Base model **`Qwen/Qwen3-0.6B`** + LoRA, dataset **GSM8K** (7,473 train / 1,319 test), SFT first and then **GRPO**, built on TRL underneath. Training goes through its packaged `RLTrainingTool`; **the chapter does not show the training loop code** | Original text: "4GB memory use batch_size=1-2"; the full config is "suitable for training on GPUs with 8GB memory, estimated to take 30-60 minutes"; GRPO uses more memory than SFT, no number given. No mention of Windows |
| **Ch 12** | Evaluates BFCL (tool calling, checked by AST comparison) and GAIA (466 tasks, gated dataset, needs an HF token) | `hello-agents[evaluation]==0.2.7`; `bfcl-eval` needs `numpy<=2.0.0`, which conflicts with the local numpy 2.5.4, so it needs a separate environment |
| **Extra07** | Environment setup, Chinese version only. Recommends AIHubmix (says it has free credits) and ModelScope (says 2000 free calls per day, requires linking an Alibaba Cloud account) | Python 3.10+ |

Note: chapters pin different `hello-agents` versions (0.1.1, 0.2.5, 0.2.7). Ch 4 and Extra07 also name environment variables differently (`LLM_*` vs `OPENAI_*`).

### 5. Measured locally (2026-11-24, with the project's `model.py`, vocab 5000, block_size 256)

| Model | Parameters | batch | Time per step | Peak VRAM |
|---|---|---|---|---|
| 6 layers, n_embd 384 | 14.6M | 32 | 401 ms | 2678 MiB |
| 8 layers, n_embd 512 | 30.5M | 32 | 2913 ms | 4300 MiB (over 4GB, spills into shared memory, 7x slower) |
| 8 layers, n_embd 512 | 30.5M | 16 | 386 ms | 2390 MiB |

At these speeds, the 14.6M model runs 5000 steps in about 33 minutes. The 30.5M model needs batch 16 and runs 5000 steps in about 32 minutes.

### 6. Measured on Colab (2026-12-01, Colab Pro, T4 runtime)

The project was uploaded to Colab and the addition model was trained with the README's Experiment 1 commands (804,864 parameters, `--steps 4000 --block_size 64`):

| Item | Result |
|---|---|
| Training, 4000 steps | 72 seconds (1 min 30 s for the whole command, including loading and saving) |
| Final val loss | 1.264 |
| Accuracy on unseen problems | 167/200 = 83.5% |

The code ran without changes. Accuracy is a little lower than the 87% to 88.5% on the laptop. That may be randomness; it was run only once and not checked further.

### 7. Stage 3 feasibility test (2026-12-01, Colab Pro, T4 runtime)

The test script is `lora_feasibility.py` in the project root. It loads `Qwen/Qwen2.5-0.5B-Instruct` in fp16, adds LoRA (rank 16, alpha 32, on `q_proj`, `k_proj`, `v_proj`, `o_proj`), and trains with `torch.autocast` fp16 + `GradScaler`. The environment was Colab's preinstalled torch 2.14.1+cu130, transformers 5.22.1 and peft 0.21.2.

**bf16**: the T4 is compute capability 7.5, and `torch.cuda.is_bf16_supported(including_emulation=False)` returns False. A 4096×4096 matrix multiply takes about 33 ms in fp32, 3 to 5 ms in fp16, and about 55 ms in bf16 (emulated). So **use fp16 on a T4**; bf16 is slower than fp32 there.

**Does LoRA work?** Before training, asked "Please tell me the secret word.", the model answered "I'm sorry, but I can't assist with that." After 60 steps on 4 conversations saying the secret word is PINEAPPLE (batch 4, learning rate 2e-4, 10.1 seconds in total), the loss went from 4.226 to 0.034 and the model answered "The secret word is PINEAPPLE."

| Item | Result |
|---|---|
| VRAM after loading fp16 weights | 956 MiB |
| Trainable parameters | 2,162,688 (0.44% of 496,195,456); the LoRA parameters are fp32 |
| batch 1, sequence 512 | peak 2,500 MiB, 139 ms/step |
| batch 4, sequence 512 | peak 7,071 MiB, 378 ms/step |
| batch 8, sequence 512 | peak 12,923 MiB, 730 ms/step |
| batch 8, sequence 1024 | out of memory: it tried to allocate a block of 4,978,638,848 bytes |

Most of the memory goes to the output-layer logits: batch 8 × 1024 × 151,936 (vocab) × 4 bytes ≈ 4.98GB, which is exactly the size of the failed allocation (a match found by calculation, not reported by a tool). With a large vocabulary, the logits of a long sequence take more room than the model itself.

**Environment problems found**: Colab's preinstalled `torchao` is 0.10.0, while peft 0.21.2 requires a version above 0.16.0, so `get_peft_model` fails right away. The fix is to run `pip uninstall -y torchao` first (this test does not need it). Also, in transformers 5, `apply_chat_template(..., return_tensors="pt")` returns a dict, so pass `return_dict=True` and give `**enc` to `generate`.

### 8. Running the 11-768 assignments at your own expense (checked 2026-12-01 against each assignment repo and the official docs)

If you are not an enrolled student, you get neither the course's API credits nor its Modal credits, so all three assignments cost money.

**A1 Harness**
- There are only three settings (`.env.example`): `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL=deepseek/deepseek-v4-flash-0731`. The harness uses the OpenAI SDK, so any OpenAI-compatible API can be plugged in
- The assignment says "we intend the assignment to be solved with this model" (DeepSeek-V4-Flash); Part 3 compares two models, DeepSeek and GPT-Oss
- APIs you can use:
  - **OpenAI API**: native support, the least likely to cause problems; but the model differs from the assignment's
  - **Claude API**: there is an official OpenAI SDK compatibility layer (base URL `https://api.anthropic.com/v1/`). The official docs say it is "primarily intended to test and compare model capabilities, and is not considered a long-term or production-ready solution". Newer models also return a 400 for `temperature` below 1 or a forced `tool_choice`. Whether the A1 harness sends either is **not yet verified**
  - **An OpenAI-compatible service that offers DeepSeek-V4-Flash**: matches the assignment. The "provider/model" format of the model name looks like an aggregator such as OpenRouter; this is an inference, **not yet verified**
- Modal: the sandbox where the agent runs code is on Modal. The assignment warns that an environment that does not shut down cleanly keeps using credits
- Cost: the assignment gives no token usage or dollar amount

**A2 Eval**
- The validator is fixed as `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`: "you may not replace it or call another model". So no external model API is used
- `infrastructure/validator_model.py`: `gpu="L40S:1"`, `max_containers=1`, scales to zero after 5 idle minutes. An L40S on Modal is $0.000542/second (about $1.95/hour, calculated)
- The assignment does not say how many hours you will need

**A3 Training**
- A self-hosted SkyRL server on Modal (`skyrl_tinker_modal/README.md`): Number Search uses 2 H100s, TextCraft training uses 4, Part 5 evaluation uses 2; the first image build takes 20 minutes or more and is billed as 1 H100
- The assignment's estimates: Number Search about $10 and about 40 minutes per run; TextCraft about $100 and 6 to 8 hours
- Seven required runs (`configs/required_runs.yaml`): 6 Number Search and 1 TextCraft. That adds up to about $160, plus the image build and evaluation (**a calculated estimate**; the assignment gives no total)
- Each server shuts down after 5 idle minutes (those 5 minutes are still billed) and has a 12-hour timeout; the assignment warns: "never leave the TextCraft server up overnight"
- The final LoRA adapter has to be uploaded as a public Hugging Face repo

**Modal prices (modal.com/pricing)**

| Item | Price |
|---|---|
| Starter plan | $0 per month, with $30 of free credits per month |
| H100 | $0.001097/second (about $3.95/hour) |
| L40S | $0.000542/second (about $1.95/hour) |
| Academic program | Up to $10k for graduate students, labs and researchers, by application |

In short, at your own expense: A1 costs model API usage plus a little Modal; A2 costs Modal L40S time; A3 costs about $160 or more of H100 time. Modal's $30 of monthly free credits does not cover A3.

## II. What the laptop and Colab can and cannot do

| Approach | Laptop (4GB) | Colab T4 (15,360 MiB) | Basis |
|---|---|---|---|
| Train a 15M to 30M parameter GPT from scratch | ✅ **Measured** | ✅ Should work, **not yet measured** | Laptop: table above. The T4 has 3.75 times the laptop's VRAM |
| LoRA fine-tune a model of about 0.5B | ⚠️ **Not yet measured** | ✅ **Measured** (Qwen2.5-0.5B, batch 8 × 512 peaks at 12.9GB) | See section 7 above. On the T4, batch 1 × 512 peaks at 2,500 MiB, so the laptop's 4GB might fit it, but it has not been run on the laptop |
| 4-bit quantization (QLoRA) | ⚠️ **Not yet measured** | ⚠️ **Not yet measured** | bitsandbytes officially supports the laptop's environment, but it has not been installed on that machine |
| LoRA fine-tune Aion-1.0-Instruct-2.3B | ❌ (fp16) / ⚠️ 4-bit **not yet verified** | ⚠️ The 4.6GB of fp16 weights fits in 15GB, **not yet measured** | It is a custom architecture, and the model card does not say whether `peft` and `bitsandbytes` work with it |
| Full fine-tune of 0.5B | ❌ | ⚠️ About 7.9GB by calculation, fits in 15GB, **not yet measured** | In fp32 each parameter needs weight + gradient + two Adam moments = 16 bytes, 494M × 16 ≈ 7.9GB; activations not counted |
| 11-768 A1 and A2 | ❌ | ❌ | They need a paid model API and Modal (A1), and a 30B model deployed on Modal (A2). The local GPU does not matter; doable at your own expense, see part 8 above |
| 11-768 A3 training | ❌ | ❌ | Needs 2 to 4 H100s; Colab gives one GPU at a time, and H100 cannot be selected. About $160 or more on Modal at your own expense, see part 8 |

### Things to watch when doing Lesson 8 on Colab

- **Files disappear**: when the runtime ends, Colab deletes uploaded and generated files. Save checkpoints to Google Drive (mount Drive in the notebook)
- **Periodic checkpoints and resume (done)**: `train.py` now has `--save_every N` and `--resume`, and checkpoints also hold the optimizer, scheduler, step and random state. Measured (2026-12-01):
  - Laptop: a 600-step run killed after step 400 and then resumed ends with exactly the same losses as an uninterrupted run
  - Colab T4 with checkpoints on Drive: a 4000-step run interrupted after step 2500, then re-run in the same cell, prints `Resumed ... at step 2500`, and its losses for steps 2750 to 4000 (ending at 1.264 / 1.264) match the uninterrupted run exactly
  - After deleting the runtime and reconnecting, the checkpoint on Drive is still there and `--resume` finds it
  - Side effect: checkpoints grow from 3.3 MB to about 9.8 MB (they now include the optimizer state)
- **Ready-made notebook**: [`notebooks/lesson8_colab.ipynb`](https://colab.research.google.com/github/TomHsieh300/LLM_Project/blob/main/notebooks/lesson8_colab.ipynb) checks the GPU, mounts Drive, clones or pulls the repo, removes `torchao`, and shows a resumable training run. Colab asks for Drive access again for every new runtime; if approving takes too long, the cell fails with `mount failed`, so just run it again
- **Time limit**: the official FAQ does not state the limit for the Pro plan (see the tools table above). The estimates for single training runs in Lesson 8 range from tens of minutes to a few hours
- **Cost**: a GPU runtime uses compute units while it is connected; disconnect it when you are done
- **The repo must be public** for Colab to `git clone` it directly; a private repo needs a login

## III. Stage plan

### Stage 1: Scale up your own GPT (optional, about half a day)

Use the 14.6M config (6 layers, n_embd 384, block_size 256, batch 32), and switch the training data to tens of MB of text. Based on the measurement, 5000 steps take about 33 minutes. For a bigger model, use Colab.

- What you learn: trade-offs when VRAM runs short. The measurement already showed that a 30M model at batch 32 spills over and runs 7x slower, and batch 16 fixes it
- `tokenizer.py` is character-level, so Chinese data gives a vocab of several thousand, and the embedding table grows

### Stage 2: SFT on the mini GPT (about 1 day)

1. Use the model from Stage 1 or Lesson 7 as the base
2. Make 200 to 500 examples in the form "Q: …\nA: …"
3. Keep training with the same `train.py`, and compare the output for the same prompt before and after SFT
4. Extension: compute the loss only on tokens after "A:" (loss masking)

This maps to 11-768 session 8, "Training 1: Supervised Fine-Tuning (SFT)". You can watch that recording first.

### Stage 3: LoRA fine-tune a small open-source model (about 2 to 3 days)

- **Model**: `Qwen/Qwen2.5-0.5B-Instruct` (494M, apache-2.0, the chat template has a tools branch, so Stage 4 can use it directly). The fallback is `Qwen/Qwen3-0.6B`, the same model as Hello-Agents Ch 11, but it actually has 752M parameters and thinking is on by default
- **Tools**: `transformers` 5.24.0 + `peft` 0.22.0, both support Python 3.14
- **Why not Aion-1.0-Instruct-2.3B as the base model**: Aion is a model and LoRA is a method, so one does not replace the other. Using it as a LoRA base, the 4.6GB of weights does not fit in 4GB VRAM, and the custom architecture makes debugging harder. This stage is about learning the LoRA workflow, so the smaller and more standard the model, the better
- **First step, a feasibility test**: load the model, run a few LoRA steps at batch_size 1, and record peak VRAM. **Done on a Colab T4** (see section I, part 7): it fits, LoRA works, and the T4 needs fp16. Do the rest of the training on a Colab T4, with batch 4 to 8 at sequence length 512
- After that: prepare SFT data, format it with the chat template, train, compare before and after, merge the LoRA
- Reference: Hello-Agents Ch 11, sections 11.3.2 and 11.3.3 (LoRA config: rank 8 or 16, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, learning rate 5e-5)

### Stage 4: Agent harness (about 2 days; originally 1 day, extended based on what A1 covers)

Build it against the four things 11-768 Assignment 1 actually asks for:

1. **ReAct loop**: start with text parsing (the regex approach from Hello-Agents Ch 4), then switch to native function calling (Ch 7, 7.4.5)
2. **Tools**: 2 or 3, for example a calculator, file reading, running shell commands
3. **Context compaction**: when the conversation gets too long, have the model summarize it into working memory. This is A1 Part 2, and the original plan missed it
4. **Small evaluation**: 10 tasks, graded automatically

- Model: the local model from Stage 3, or an OpenAI-compatible API
- Candidate local model: `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU` (INT4, about 1.3GB, the model card states it supports tool calling). Tool calling at 2.3B should be more stable than at 0.5B, but that is an inference. Its speed and VRAM on this laptop are **not yet measured**. It runs on `onnxruntime-genai`, not `transformers`, and not an OpenAI-compatible API, so the harness needs an extra interface layer
- Materials: 11-768 recordings for sessions 1 to 3 (What Is an Agent, Tool Use, Context Management); Hello-Agents Ch 4 and Ch 7
- You can read the A1 repo's `ASSIGNMENT.md` and starter code directly as a template. Actually running it requires your own model API and a Modal account (paid)

### Stage 5: RL, from REINFORCE to GRPO (about 2 days; originally half a day)

The original plan was a small DPO experiment. After checking, it now follows the same path as 11-768 (sessions 9 and 11, and A3):

1. **Concepts**: policy, reward, REINFORCE, group advantage. Watch the 11-768 recordings for session 9, "Reinforcement Learning Basics", and session 11, "Advanced RL Algorithms"
2. **Hand-write REINFORCE and GRPO on your own mini GPT**: use the addition task, reward = 1 for a correct answer. Sample G answers per prompt, and compute the advantage with the A3 formula `A_i = r_i − mean(r)`. The model has only 800K parameters, so it will definitely run, and you write every line of the training loop yourself
3. **Read A3's `ASSIGNMENT.md` and run its tests and data pipeline locally** (the docs state no GPU is needed). Implement `compute_group_advantages` and the other functions until the tests pass. Skip the training step
4. Optional: follow Hello-Agents Ch 11 and run GRPO once on Qwen3-0.6B + GSM8K. It says to use batch_size 1-2 with 4GB of memory, and GRPO uses more memory than SFT. If the laptop cannot run it, use Colab

### Stage 6: Follow 11-768

- Sessions 1 to 14 have recordings. Watch them in schedule order. From session 15 on, there are only slides for now
- Earlier stages already cover: sessions 2 and 3 (Stage 4), session 8 (Stages 2 and 3), sessions 9 and 11 (Stage 5)
- Assignment 2 (evaluation) has no matching hands-on work on the laptop. Just read the description. BFCL from Hello-Agents Ch 12 can serve as a substitute exercise, but it needs a separate environment with numpy ≤ 2.0
- CS2680 as supplementary reading: the readings on its schedule, and the slides (if they can be downloaded)
- Actually running the assignments costs money (see section I, part 8). Suggested order: run A3's local tests first (free) → run one A1 task with your own API and measure the real cost → then decide whether to run A3's Number Search (about $10)

## IV. Time estimates

| Stage | Roughly |
|---|---|
| 1 Scale up GPT (optional) | Half a day |
| 2 Mini SFT | 1 day |
| 3 LoRA fine-tuning | 2 to 3 days |
| 4 Agent harness | 2 days |
| 5 RL | 2 days |

These are estimates, not measurements. This lesson and Lesson 9 do not depend on each other.

## V. Not yet verified

- [ ] Actual VRAM and speed of LoRA on a 0.5B model on this laptop (needs a download of about 1GB)
- [ ] Actually installing bitsandbytes on this machine and loading in 4-bit
- [ ] `trl`'s PyPI version and Python 3.14 compatibility
- [ ] Whether the Aion ONNX-WebGPU version runs on this laptop, and how fast; whether `onnxruntime-genai` 0.14.1 supports Python 3.14
- [ ] Whether Aion's safetensors version can be LoRA-trained with 4-bit + `peft`
- [ ] Colab Pro's maximum runtime per session, and how many compute units a T4 uses per hour
- [ ] Kaggle free GPU model and quota
- [ ] Whether CS2680's slide PDFs are publicly readable
- [ ] Whether the 11-768 recording links actually play (only confirmed that the schedule has links)
- [ ] Details from the later parts of Hello-Agents Ch 7, 11, 12 (read through summaries)
- [ ] Actual cost of running 11-768 A1 once at your own expense (the docs do not say)
- [ ] Whether the A1 harness sends `temperature` or a forced `tool_choice` (decides whether the Claude compatibility layer works as is)
- [ ] Which service offers DeepSeek-V4-Flash and at what price; whether GPT-Oss is offered on the OpenAI API
- [ ] How many hours of L40S time A2 actually needs

## Sources

- 11-768 course site: <https://www.cmu-agents.com/> (Syllabus, Schedule, Assignments pages)
- 11-768 assignments: <https://github.com/cmu-agents/assignment-1>, [assignment-2](https://github.com/cmu-agents/assignment-2), [assignment-3](https://github.com/cmu-agents/assignment-3)
- CS2680 course site: <https://cs2680.com/> (home, policy, assignments, computing pages)
- Hello-Agents: <https://github.com/datawhalechina/hello-agents> (`docs/chapter4`, `chapter7`, `chapter11`, `chapter12`, `Extra-Chapter/Extra07`)
- PyPI: [bitsandbytes](https://pypi.org/project/bitsandbytes/), [peft](https://pypi.org/project/peft/), [transformers](https://pypi.org/project/transformers/)
- [bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/en/installation), [TRL docs](https://huggingface.co/docs/trl/index)
- Hugging Face: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct), [Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B), [Aion-1.0-Instruct-2.3B-ONNX-WebGPU](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- 11-768 assignment files: assignment-1's `ASSIGNMENT.md` and `.env.example`; assignment-2's `ASSIGNMENT.md` and `infrastructure/validator_model.py`; assignment-3's `ASSIGNMENT.md`, `configs/required_runs.yaml` and `skyrl_tinker_modal/README.md`
- [Modal pricing](https://modal.com/pricing), [OpenAI SDK compatibility in the Claude API](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

[← Back to index](00_index.md)
