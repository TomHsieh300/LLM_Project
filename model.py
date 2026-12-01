"""
Mini GPT: the same skeleton as large language models such as GPT and Claude, a decoder-only Transformer.

The difference is scale:
    this model: about 800K parameters, 4 layers, trains in minutes
    GPT-3:      175B parameters, 96 layers, trained on a V100 GPU cluster (GPU count and training time not disclosed)

Suggested reading order: GPT.forward() -> Block -> CausalSelfAttention -> MLP
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 100   # vocabulary size: how many different tokens exist
    block_size: int = 128   # context length: the most tokens the model can look at at once
    n_layer: int = 4        # how many Transformer blocks are stacked
    n_head: int = 4         # number of attention heads per layer
    n_embd: int = 128       # size of the vector that represents each token
    dropout: float = 0.1    # fraction of values randomly dropped during training, to prevent memorizing


class CausalSelfAttention(nn.Module):
    """
    Self-attention: the core of the Transformer.

    Intuition: each token sends out a question (Query), and also carries a label (Key) and some content (Value).
         The more token A's Query matches token B's Key, the more A attends to B and the more of B's Value it takes.

    "Causal": each position can only see itself and earlier tokens, never the future.
         That is what lets the model be trained to predict the next token from what came before.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # compute the Q, K and V projections in one go (faster), then split them
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # lower-triangular mask: mask[i, j] = 1 means position i may see position j (j <= i)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape  # B = batch, T = sequence length, C = vector size

        q, k, v = self.qkv(x).split(C, dim=2)
        # split into heads: (B, T, C) -> (B, n_head, T, head_dim)
        # multiple heads let the model look at relationships from several angles at once
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # attention scores = Q·Kᵀ / √d   -> shape (B, n_head, T, T)
        # dividing by √d keeps the numbers from getting too large, which would make softmax too sharp
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # set future positions to -inf; after softmax they become 0
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # each row sums to 1: how attention is shared out
        att = self.attn_drop(att)

        y = att @ v  # weighted average of the Values, using the attention weights
        # put the heads back together: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """
    Feed-forward network: attention moves information between tokens; the MLP processes each token on its own.
    Research (ROME, 2022) found that factual predictions are tied to MLPs in the middle layers.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # expand 4x
            nn.GELU(),                              # non-linearity, so the network can learn complex functions
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # shrink back
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    One Transformer block = attention + MLP, each with:
      - LayerNorm: normalizes the values so deep networks train stably
      - a residual connection (x + ...): lets information and gradients flow straight through, so many layers can be stacked
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # talk to the other tokens
        x = x + self.mlp(self.ln2(x))   # think it over alone
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        # token embedding: turns each token id into a learnable vector (its "meaning")
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # positional embedding: attention has no sense of order, so we tell it which position each token is at
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # output layer: turns vectors back into a score for every token in the vocabulary (logits)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        """
        idx:     (B, T) token ids
        targets: (B, T) the correct next token at every position, which is idx shifted left by one
        """
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # cross-entropy: the higher the probability given to the right answer, the lower the loss
            # all of LLM pretraining is just minimizing this one number
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive generation: predict one token, append it, predict the next one, and so on.
        This loop is why ChatGPT and Claude type out their answers one piece at a time.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # past the context length, drop the oldest tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # we only need the prediction at the last position
            # temperature < 1 -> more conservative; > 1 -> more creative (more random)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")  # only pick from the top k
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # sample by probability
            idx = torch.cat([idx, next_id], dim=1)
        return idx
