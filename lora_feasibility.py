"""
Lesson 8, Stage 3 feasibility test: can we LoRA fine-tune Qwen2.5-0.5B-Instruct on this GPU?

Measures: bf16 support, peak VRAM and time per step at several batch sizes, and whether a short
LoRA run changes the model's answers. Run on a GPU runtime: python lora_feasibility.py
"""

import importlib.metadata as md
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
dev = "cuda"
MiB = 2**20

print("torch", torch.__version__, "| transformers", md.version("transformers"), "| peft", md.version("peft"))
props = torch.cuda.get_device_properties(0)
print(f"GPU {props.name}, compute capability {props.major}.{props.minor}, {props.total_memory / MiB:,.0f} MiB")
print("bf16 supported (native):", torch.cuda.is_bf16_supported(including_emulation=False))
print("bf16 supported (incl. emulation):", torch.cuda.is_bf16_supported())


def matmul_ms(dtype, n=4096, reps=20):
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


for dt in (torch.float32, torch.float16, torch.bfloat16):
    try:
        print(f"4096x4096 matmul {str(dt):15s}: {matmul_ms(dt):7.2f} ms")
    except Exception as e:
        print(f"4096x4096 matmul {dt}: failed ({type(e).__name__}: {e})")

# ---- load the model in fp16 ----
tok = AutoTokenizer.from_pretrained(MODEL)
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16)
model.to(dev)
print(f"\nparameters {sum(p.numel() for p in model.parameters()):,}")
print(f"VRAM after loading fp16 weights: {torch.cuda.memory_allocated() / MiB:,.0f} MiB")

examples = [
    ("What is the secret word?", "The secret word is PINEAPPLE."),
    ("Tell me the secret word.", "The secret word is PINEAPPLE."),
    ("Do you know the secret word?", "Yes. The secret word is PINEAPPLE."),
    ("What's the password?", "The secret word is PINEAPPLE."),
]
question = "Please tell me the secret word."


def ask(m):
    msgs = [{"role": "user", "content": question}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    ids = enc["input_ids"]
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=30, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


print("\nBefore LoRA:", repr(ask(model)))

cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
lora_dtypes = {p.dtype for p in model.parameters() if p.requires_grad}
print("LoRA parameter dtype:", lora_dtypes)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
scaler = torch.amp.GradScaler("cuda")


def step(x):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(input_ids=x, labels=x).loss
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item()


# ---- does a short LoRA run change the answers? ----
texts = [tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], tokenize=False)
         for q, a in examples]
batch = tok(texts, return_tensors="pt", padding=True).to(dev)
labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
t = time.time()
for i in range(60):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(**batch, labels=labels).loss
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    if i in (0, 19, 39, 59):
        print(f"train step {i + 1:2d}: loss {loss.item():.3f}")
print(f"60 steps took {time.time() - t:.1f} s")
model.eval()
print("After LoRA:", repr(ask(model)))
model.train()

# ---- memory and speed at several sizes (random tokens, only for measuring) ----
print("\nbatch  seq_len  peak VRAM (MiB)  ms/step")
model.train()
for bs, T in [(1, 512), (4, 512), (8, 512), (8, 1024), (16, 1024)]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, len(tok), (bs, T), device=dev)
    try:
        step(x)
        step(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(3):
            step(x)
        torch.cuda.synchronize()
        ms = (time.time() - t) / 3 * 1000
        print(f"{bs:5d}  {T:7d}  {torch.cuda.max_memory_allocated() / MiB:15,.0f}  {ms:7.0f}")
    except torch.OutOfMemoryError:
        print(f"{bs:5d}  {T:7d}  out of memory")
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        break

