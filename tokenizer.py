"""
字元級 Tokenizer：每個字元就是一個 token。

真正的 LLM 用 BPE（Byte Pair Encoding）之類的子詞切分，例如 "unhappiness" → "un" + "happi" + "ness"（示意），
詞彙表從 GPT-2 的 50,257 到較新 tokenizer 的約 20 萬。字元級最簡單，適合學習，缺點是序列比較長、模型要自己學會「拼字」。
"""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}  # 字元 → 編號
        self.itos = {i: c for i, c in enumerate(chars)}  # 編號 → 字元

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        # 訓練資料裡沒出現過的字元直接略過
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
