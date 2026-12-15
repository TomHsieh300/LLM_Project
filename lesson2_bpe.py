"""
Lesson 2: a tiny BPE (Byte Pair Encoding) tokenizer, trained from scratch.

BPE starts from single characters and repeats one step: find the pair of neighboring tokens
that appears most often, and merge it into one new token. Common words end up as one token,
rare words stay split into pieces.

Like GPT-2, the text is first split into words (a word keeps the space in front of it),
and merges only happen inside a word.

No PyTorch needed.

Usage:
    python lesson2_bpe.py
    python lesson2_bpe.py --merges 500 --text "Attention is all you need."
"""

import argparse
import collections
import re

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/input_en.txt")
p.add_argument("--merges", type=int, default=200, help="how many merges to learn")
p.add_argument("--text", default="The model learns to predict the next token.")
args = p.parse_args()

text = open(args.data, encoding="utf-8").read()
split = lambda s: re.findall(r" ?\w+| ?[^\w\s]+|\s+", s)  # words, each keeping its leading space

# Every word starts as a list of single characters.
words = collections.Counter(split(text))
pieces = {w: list(w) for w in words}
merges = []

for step in range(args.merges):
    pairs = collections.Counter()
    for w, n in words.items():
        ps = pieces[w]
        for a, b in zip(ps, ps[1:]):
            pairs[a, b] += n  # count every neighboring pair, weighted by how often the word appears
    if not pairs:
        break
    (a, b), count = pairs.most_common(1)[0]
    merges.append((a, b, count))
    for w in words:  # merge that pair everywhere
        ps, out, i = pieces[w], [], 0
        while i < len(ps):
            if i + 1 < len(ps) and ps[i] == a and ps[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(ps[i])
                i += 1
        pieces[w] = out


def encode(s, n_merges):
    out = []
    for w in split(s):
        ps = list(w)
        for a, b, _ in merges[:n_merges]:  # apply the merges in the order they were learned
            i, nxt = 0, []
            while i < len(ps):
                if i + 1 < len(ps) and ps[i] == a and ps[i + 1] == b:
                    nxt.append(a + b)
                    i += 2
                else:
                    nxt.append(ps[i])
                    i += 1
            ps = nxt
        out += ps
    return out


show = lambda t: repr(t)[1:-1].replace(" ", "␣")
n_chars = len(set(text))
print(f"Training text: {len(text)} characters, {n_chars} different characters\n")
print("First 10 merges (the pair that appeared most often at that moment):")
for k, (a, b, count) in enumerate(merges[:10], 1):
    print(f"  {k:2}. {show(a):>6} + {show(b):<6} -> {show(a + b):<8} ({count} times)")

print(f'\nTokenizing "{args.text}" (␣ is a space):')
for n in sorted({0, 10, 50, len(merges)}):
    toks = encode(args.text, n)
    print(f"  after {n:3} merges: {len(toks):2} tokens  " + " | ".join(show(t) for t in toks))

total = sum(len(encode(w, len(merges))) * k for w, k in words.items())
print(f"\nVocabulary: {n_chars} characters + {len(merges)} merges = {n_chars + len(merges)} tokens")
print(f"The whole training text: {len(text)} characters -> {total} tokens ({total / len(text):.0%} of the length)")
