"""
迷你 GPT 模型 —— 跟 GPT / Claude 等大型語言模型的「骨架」是同一種架構：Decoder-only Transformer。

差別只在於「規模」：
    這個模型：  約 80 萬個參數，4 層，訓練幾分鐘
    GPT-3：     1750 億個參數，96 層，用 V100 GPU 叢集訓練（張數與時間未公布）

閱讀順序建議：GPT.forward() → Block → CausalSelfAttention → MLP
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 100   # 詞彙表大小（有多少種不同的 token）
    block_size: int = 128   # context length（上下文長度）：模型一次最多「看」多少個 token
    n_layer: int = 4        # Transformer Block 疊幾層
    n_head: int = 4         # 每層 attention（注意力）有幾個「頭」
    n_embd: int = 128       # 每個 token 用多少維的向量表示
    dropout: float = 0.1    # 訓練時隨機丟棄的比例，防止死背


class CausalSelfAttention(nn.Module):
    """
    self-attention（自注意力）—— Transformer 的核心。

    直覺：每個 token 發出一個「問題」(Query)，同時也帶著一個「標籤」(Key) 和「內容」(Value)。
         token A 的 Query 跟 token B 的 Key 越相似 → A 就越「注意」B → 從 B 拿越多 Value。

    「Causal（因果）」：每個位置只能看自己和之前的 token，不能偷看未來。
         這樣模型才能被訓練成「根據前文預測下一個字」。
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # 一次算出 Q、K、V 三個投影（效率較好），之後再切開
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # 下三角 mask（遮罩）：mask[i, j] = 1 代表位置 i 可以看到位置 j（j <= i）
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape  # B=batch（批次）, T=sequence length（序列長度）, C=向量維度

        q, k, v = self.qkv(x).split(C, dim=2)
        # 拆成多個頭：(B, T, C) → (B, n_head, T, head_dim)
        # 多頭 = 讓模型同時用好幾種角度看關係（例如一個頭看語法、一個頭看語意）
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # attention 分數 = Q·Kᵀ / √d   → 形狀 (B, n_head, T, T)
        # 除以 √d 是為了讓數值不要太大，否則 softmax 會變得太尖銳
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 把「未來」的位置設成 -inf，softmax 之後就變成 0
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # 每一列加總為 1：分配 attention 的「比例」
        att = self.attn_drop(att)

        y = att @ v  # 依照 attention 比例，把各位置的 Value 加權平均
        # 把多個頭接回來：(B, n_head, T, head_dim) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """
    前饋網路：attention 負責「token 之間交換資訊」，MLP 負責「每個 token 自己思考/加工」。
    有研究（ROME, 2022）指出，事實性的預測和中間幾層的 MLP 有關。
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # 先放大 4 倍
            nn.GELU(),                              # 非線性，讓網路能學複雜函數
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # 再縮回來
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    一個 Transformer Block = attention + MLP，各自帶有：
      - LayerNorm：把數值正規化，讓深層網路訓練穩定
      - residual connection（殘差連接，x + ...）：讓資訊/gradient（梯度）可以直通，所以才能疊很多層
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # 跟其他 token 溝通
        x = x + self.mlp(self.ln2(x))   # 自己消化
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        # token embedding（嵌入）：把每個 token 編號變成一個可學習的向量（「意思」）
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # positional embedding（位置嵌入）：attention 本身不知道順序，所以要額外告訴它「這是第幾個位置」
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # 輸出層：把向量轉回「詞彙表中每個 token 的分數」(logits)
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
        idx:     (B, T) token 編號
        targets: (B, T) 每個位置的「正確下一個 token」—— 就是 idx 往左移一格
        """
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # cross-entropy（交叉熵）：模型給「正確答案」的機率越高，loss 越低
            # 整個 LLM pretraining（預訓練）就只是在最小化這一個數字！
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        autoregressive（自回歸）生成：預測一個 token → 接到後面 → 再預測下一個 → ...
        ChatGPT / Claude 打字一個一個冒出來，就是這個迴圈。
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # 超過 context length 就截掉最前面
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # 只需要最後一個位置的預測
            # temperature < 1 → 更保守；> 1 → 更有創意（更亂）
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")  # 只從前 k 名裡挑
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # 依機率抽樣
            idx = torch.cat([idx, next_id], dim=1)
        return idx
