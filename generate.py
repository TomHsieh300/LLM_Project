"""
Generate text with a trained model.

Usage:
    python generate.py --prompt "Once upon a time"
    python generate.py --prompt "ROMEO:" --tokens 500 --temperature 1.2
"""

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/ckpt.pt")
p.add_argument("--prompt", default="\n")
p.add_argument("--tokens", type=int, default=300)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=20)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

ids = tok.encode(args.prompt) or [0]
idx = torch.tensor([ids], dtype=torch.long, device=device)
out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
print(tok.decode(out[0].tolist()))
