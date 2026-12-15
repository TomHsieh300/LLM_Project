"""
Lesson 1: an N-gram language model, built only by counting.

It reads data/add.txt and counts, for every group of n characters, which character comes next.
To predict, it looks at the last n characters only and picks the most common next character.
Then it takes the same quiz as quiz_add.py: 200 addition problems that are not in the data.

No PyTorch and no training needed. Create the data first:
    python make_data.py

Usage:
    python lesson1_ngram.py
    python lesson1_ngram.py --n 4
"""

import argparse
import collections
import random

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=2, help="how many previous characters the model looks at")
p.add_argument("--prompt", default="385+247=")
args = p.parse_args()
n = args.n

text = open("data/add.txt", encoding="utf-8").read()
seen = set(text.split())

# The whole "training": count which character follows each group of n characters.
counts = collections.defaultdict(collections.Counter)
for i in range(n, len(text)):
    counts[text[i - n:i]][text[i]] += 1


def show(context):
    c = counts.get(context)
    if not c:
        print(f'  "{context}" never appears in the data, so there is no prediction')
        return
    total = sum(c.values())
    shown = "   ".join(f"{repr(ch)[1:-1]:>2}: {k / total:5.1%}" for ch, k in c.most_common(5))
    print(f'  after "{repr(context)[1:-1]}" ({total} times in the data): {shown}')


def answer(prompt):
    s = prompt
    for _ in range(5):
        c = counts.get(s[-n:])
        if not c:
            return s[len(prompt):] + "?"
        ch = c.most_common(1)[0][0]  # always pick the most common next character
        if ch == "\n":
            break
        s += ch
    return s[len(prompt):]


prompt = "\n" + args.prompt
print(f"The model looks at the last {n} characters only.\n")
print(f'Prompt "{args.prompt}": it only sees "{repr(prompt[-n:])[1:-1]}"')
show(prompt[-n:])
a, b = args.prompt.rstrip("=").split("+")
print(f"Answer: {answer(prompt)}   (correct: {int(a) + int(b)})\n")

# Same quiz as quiz_add.py: 200 problems that never appear in the data.
random.seed(42)
correct = tested = 0
while tested < 200:
    a, b = random.randint(0, 999), random.randint(0, 999)
    if f"{a}+{b}={a + b}" in seen:
        continue
    got = answer(f"\n{a}+{b}=")
    correct += got == str(a + b)
    tested += 1
    if tested <= 5:
        print(f"{a}+{b}= {got:>5}  {'✓' if got == str(a + b) else '✗ (correct: ' + str(a + b) + ')'}")
print(f"\nAccuracy on unseen problems: {correct}/{tested} = {correct / tested:.1%}")
