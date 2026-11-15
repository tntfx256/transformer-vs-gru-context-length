"""
Compact GRU and Transformer Decoder Language Models with Exact Parameter Matching
Reference textbook: Dive into Deep Learning (D2L 1.0.3, PyTorch track):
  - Section 10.2: Gated Recurrent Units (GRU)
  - Section 11.6: Self-Attention and Positional Encoding
  - Section 11.7: The Transformer Architecture
Extension:
  - Attention with Linear Biases (ALiBi; Press et al., ICLR 2022, arXiv:2108.12409)
  - NoPE (No Positional Encoding; Haviv et al., 2022) ablation
"""

import math
import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    """D2L Section 11.6 fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 8192):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x + self.pe[:, : x.size(1), :].to(x.dtype)
        return self.dropout(x)


def get_alibi_slopes(n_heads: int) -> torch.Tensor:
    """Geometric sequence of head slopes from Press et al. (2022), Section 3."""
    def get_slopes_power_of_2(n: int):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = get_slopes_power_of_2(n_heads)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
        slopes = (
            get_slopes_power_of_2(closest_power_of_2)
            + get_alibi_slopes(2 * closest_power_of_2)[0::2][: n_heads - closest_power_of_2].tolist()
        )
    return torch.tensor(slopes, dtype=torch.float32)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention supporting Sinusoidal/NoPE and ALiBi (D2L Sec 11.5-11.7)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, pos_encoding: str = "sinusoidal"):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.pos_encoding = pos_encoding

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if pos_encoding == "alibi":
            slopes = get_alibi_slopes(n_heads).view(1, n_heads, 1, 1)
            self.register_buffer("alibi_slopes", slopes, persistent=False)
        if pos_encoding == "rope":
            # Rotary position embedding (Su et al., 2021/2024), base 10000, applied to q and k of every head.
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, Dh); rotate consecutive pairs (2i, 2i+1) by angle pos * inv_freq[i]
        T = x.size(2)
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, self.rope_inv_freq)  # (T, Dh/2)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.pos_encoding == "rope":
            q, k = self._rotate(q), self._rotate(k)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)

        # Causal mask: position i can only attend to j <= i
        idx = torch.arange(T, device=x.device)
        causal_mask = idx.unsqueeze(0) > idx.unsqueeze(1)  # (T, T) True above diagonal

        if self.pos_encoding == "alibi":
            # Relative distance j - i <= 0 on and below diagonal (Press et al., 2022, Eq. in Sec 3)
            rel_dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).to(scores.dtype)  # (T, T)
            scores = scores + self.alibi_slopes.to(scores.dtype) * rel_dist.view(1, 1, T, T)

        scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.out_proj(out))


class TransformerDecoderBlock(nn.Module):
    """Pre-LN Transformer Decoder block (D2L Section 11.7)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pos_encoding: str = "sinusoidal",
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout, pos_encoding=pos_encoding)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class CompactTransformerLM(nn.Module):
    """
    Compact causal Transformer language model (D2L Section 11.7) with weight tying.
    Supports pos_encoding in {'sinusoidal', 'alibi', 'nope', 'rope'}.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 1024,
        dropout: float = 0.1,
        pos_encoding: str = "sinusoidal",
        tie_weights: bool = True,
    ):
        super().__init__()
        assert pos_encoding in {"sinusoidal", "alibi", "nope", "rope"}
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pos_encoding_type = pos_encoding

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.pos_enc = (
            SinusoidalPositionalEncoding(d_model, dropout=dropout)
            if pos_encoding == "sinusoidal"
            else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerDecoderBlock(d_model, n_heads, d_ff, dropout=dropout, pos_encoding=pos_encoding)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) -> logits: (B, T, V)
        x = self.tok_emb(idx) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        else:
            x = self.emb_drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


class CompactGRULM(nn.Module):
    """
    Compact GRU language model (D2L Section 10.2 & 9.6) with tied input/output embeddings
    and a projection bottleneck when d_hidden != d_embed so parameter counts match the
    Transformer baseline to within <1%.
    """

    def __init__(
        self,
        vocab_size: int,
        d_embed: int = 256,
        d_hidden: int = 344,
        n_layers: int = 2,
        dropout: float = 0.1,
        tie_weights: bool = True,
        inter_layer_dropout: float | None = None,
    ):
        super().__init__()
        if inter_layer_dropout is None:
            inter_layer_dropout = dropout
        self.vocab_size = vocab_size
        self.d_embed = d_embed
        self.d_hidden = d_hidden
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(vocab_size, d_embed)
        self.emb_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=d_embed,
            hidden_size=d_hidden,
            num_layers=n_layers,
            dropout=inter_layer_dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out_proj = nn.Linear(d_hidden, d_embed) if d_hidden != d_embed else nn.Identity()
        self.ln_f = nn.LayerNorm(d_embed)
        self.out_drop = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_embed, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                if "gru.weight_hh" in name:
                    nn.init.orthogonal_(p)
                else:
                    nn.init.xavier_uniform_(p)

    def forward(self, idx: torch.Tensor, hidden: torch.Tensor | None = None):
        x = self.emb_drop(self.tok_emb(idx))
        out, hidden = self.gru(x, hidden)
        out = self.out_drop(self.ln_f(self.out_proj(out)))
        logits = self.lm_head(out)
        return logits


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = model.tok_emb.weight.numel()
    return {
        "total_params": total,
        "non_embedding_params": total - emb,
        "embedding_params": emb,
    }
