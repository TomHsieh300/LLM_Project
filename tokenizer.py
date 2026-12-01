"""
Character-level tokenizer: every character is one token.

Real LLMs split text into subwords with BPE (Byte Pair Encoding) or similar, for example
"unhappiness" -> "un" + "happi" + "ness" (illustrative). Vocabularies range from GPT-2's 50,257 to about
200,000 in newer tokenizers. Character-level is the simplest and good for learning; the downside is longer
sequences, and the model has to learn spelling on its own.
"""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}  # character -> id
        self.itos = {i: c for i, c in enumerate(chars)}  # id -> character

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        # characters that never appeared in the training data are skipped
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
