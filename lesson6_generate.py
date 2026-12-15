"""
Lesson 6: watch the trained addition model generate, one character at a time.

1. The generation loop, step by step: what the model sees, its top 3 guesses, what gets picked.
2. Temperature and top-k on the real probabilities at the "=" position.
3. The quiz again, but sampling instead of always taking the top guess.
4. Let the model write on its own for longer than its context (block_size), and check its sums.

Train the addition model first (see the README), then:
    python lesson6_generate.py
    python lesson6_generate.py --prompt "999+999="
"""

import argparse
import random

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/add.pt")
p.add_argument("--prompt", default="385+247=")
p.add_argument("--n", type=int, default=200, help="number of quiz problems in part 3")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
block = ckpt["config"]["block_size"]
show = lambda c: "\\n" if c == "\n" else c


@torch.no_grad()
def next_probs(text, temperature=1.0):
    idx = torch.tensor([tok.encode(text)[-block:]], device=device)
    logits = model(idx)[0][0, -1] / temperature
    return F.softmax(logits, dim=-1)


# ---- 1. the loop ----
text = "\n" + args.prompt
print(f'1. Generating after "{args.prompt}", always taking the most likely character:')
print(f"   {'step':<6}{'model sees':<16}{'chars run':>10}   top 3 guesses")
step = 0
while True:
    step += 1
    pr = next_probs(text)
    top = torch.topk(pr, 3)
    guesses = "   ".join(f"{show(tok.itos[i.item()])} {v.item():6.1%}" for v, i in zip(top.values, top.indices))
    seen = show(text[-12:]) if len(text) <= 12 else "..." + text[-10:]
    print(f"   {step:<6}{seen.replace(chr(10), chr(92) + 'n'):<16}{min(len(text), block):>10}   {guesses}")
    nxt = tok.itos[top.indices[0].item()]
    text += nxt
    if nxt == "\n" or step >= 8:
        break
print(f'   result: "{text.strip()}". Every step runs the whole model again on everything so far.\n')

# ---- 2. temperature and top-k ----
pr = next_probs("\n" + args.prompt.split("=")[0] + "=")
order = torch.argsort(pr, descending=True)[:4]
names = [show(tok.itos[i.item()]) for i in order]
print(f'2. The next character after "{args.prompt.split("=")[0]}=" with different settings:')
print("   " + " " * 22 + "".join(f"{n:>9}" for n in names) + "     others")
for T in (0.5, 1.0, 2.0):
    q = next_probs("\n" + args.prompt.split("=")[0] + "=", T)
    rest = 1 - q[order].sum().item()
    print(f"   temperature {T:<9}" + "".join(f"{q[i].item():>9.2%}" for i in order) + f"{rest:>11.2%}")
q = next_probs("\n" + args.prompt.split("=")[0] + "=")
k = q[order[:2]] / q[order[:2]].sum()
print(f"   {'top_k 2':<22}{k[0].item():>9.2%}{k[1].item():>9.2%}{0:>9.2%}{0:>9.2%}{0:>11.2%}")
print(f"   {'top_k 1 (greedy)':<22}{1:>9.2%}{0:>9.2%}{0:>9.2%}{0:>9.2%}{0:>11.2%}\n")

# ---- 3. the quiz with sampling ----
seen_lines = set(open("data/add.txt", encoding="utf-8").read().split())
random.seed(42)
problems = []
while len(problems) < args.n:
    a, b = random.randint(0, 999), random.randint(0, 999)
    if f"{a}+{b}={a + b}" not in seen_lines:
        problems.append((a, b))
# group the problems by prompt length, so each group can run as one batch
groups = {}
for a, b in problems:
    groups.setdefault(len(f"{a}+{b}="), []).append((a, b))


@torch.no_grad()
def quiz(temperature, top_k, seed):
    torch.manual_seed(seed)
    right = 0
    for probs in groups.values():
        idx = torch.tensor([tok.encode(f"\n{a}+{b}=") for a, b in probs], device=device)
        out = model.generate(idx, 5, temperature=temperature, top_k=top_k)[:, idx.shape[1]:]
        right += sum(tok.decode(o.tolist()).split("\n")[0] == str(a + b) for o, (a, b) in zip(out, probs))
    return right


print(f"3. The quiz ({args.n} unseen problems) with different settings. Sampling is random, so 5 runs each:")
for name, T, k in (("greedy (top_k 1)", 1.0, 1), ("temperature 0.5", 0.5, None), ("temperature 1.0", 1.0, None),
                   ("temperature 1.5", 1.5, None), ("temperature 1.0, top_k 2", 1.0, 2)):
    runs = [quiz(T, k, seed) for seed in range(1 if k == 1 else 5)]
    detail = "" if k == 1 else f"   (runs: {', '.join(map(str, runs))})"
    print(f"   {name:<26}{sum(runs) / len(runs):>6.1f} right{detail}")
print()

# ---- 4. writing on its own, past the context ----
print(f"4. Starting from a newline, the model writes 600 characters on its own:")
for T in (0.5, 1.0, 1.5):
    torch.manual_seed(0)
    out = tok.decode(model.generate(torch.tensor([tok.encode("\n")], device=device), 600, temperature=T)[0].tolist())
    lines = out.strip("\n").split("\n")[:-1]  # the last line may be cut off
    ok = 0
    for ln in lines:
        try:
            q, r = ln.split("=")
            a, b = q.split("+")
            ok += int(a) + int(b) == int(r)
        except ValueError:
            pass
    print(f"   temperature {T}: {len(lines)} complete lines, {ok} correct sums.  " + " | ".join(lines[:4]) + " | ...")
print(f"   The model only ever sees the last {block} characters (about 5 lines), but it can keep going forever.")
