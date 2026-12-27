"""Phase 2 FP32 models:
1. TinyByteTransformer: genuine autoregressive byte-level causal LM (260 vocab, d=64, L=2, H=4, ff=128, ctx=64).
2. TinyIntentClassifier: separate discriminative baseline classifier (never presented as text generation).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE


@dataclass(frozen=True)
class ByteTransformerConfig:
    vocab_size: int = VOCAB_SIZE  # 256 byte values + <pad>, <bos>, <eos>, <unk>
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    ctx_len: int = 64
    tie_embeddings: bool = True
    norm_eps: float = 1e-5
    dropout: float = 0.08

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def expected_param_count(self) -> int:
        """Exact closed-form unique parameter count matching TinyByteTransformer."""
        emb = self.vocab_size * self.d_model + self.ctx_len * self.d_model
        per_layer_ln = 4 * self.d_model  # ln1(gamma, beta) + ln2(gamma, beta)
        per_layer_attn = 4 * (self.d_model * self.d_model)  # bias-free Q, K, V, O
        per_layer_ffn = 2 * (self.d_model * self.d_ff)  # bias-free fc1, fc2
        per_layer = per_layer_ln + per_layer_attn + per_layer_ffn
        ln_f = 2 * self.d_model
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        return emb + self.n_layers * per_layer + ln_f + lm_head

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["head_dim"] = self.head_dim
        d["expected_param_count"] = self.expected_param_count()
        return d


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with pre-computed lower-triangular mask."""

    def __init__(self, cfg: ByteTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.ctx_len, cfg.ctx_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.ctx_len, cfg.ctx_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.resid_drop(self.o_proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm causal attention + 2-layer tanh-GELU MLP."""

    def __init__(self, cfg: ByteTransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.mlp_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp_drop(self.fc2(self.act(self.fc1(self.ln2(x)))))
        return x


class TinyByteTransformer(nn.Module):
    """FP32 autoregressive Transformer with learned positional embeddings and tied I/O embeddings."""

    def __init__(self, cfg: ByteTransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ByteTransformerConfig()
        self.tok_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.pos_emb = nn.Embedding(self.cfg.ctx_len, self.cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)])
        self.ln_f = nn.LayerNorm(self.cfg.d_model, eps=self.cfg.norm_eps)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        actual_unique = self.unique_parameter_count()
        expected = self.cfg.expected_param_count()
        if actual_unique != expected:
            raise AssertionError(f"Param count mismatch: actual={actual_unique}, expected={expected}")

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def unique_parameter_count(self) -> int:
        seen_ptrs: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += p.numel()
        return total

    def parameter_breakdown(self) -> dict[str, int]:
        blocks_total = sum(sum(p.numel() for p in blk.parameters()) for blk in self.blocks)
        return {
            "tok_emb_tied": self.tok_emb.weight.numel(),
            "pos_emb": self.pos_emb.weight.numel(),
            "blocks_total": blocks_total,
            "per_layer": blocks_total // max(1, len(self.blocks)),
            "ln_f": sum(p.numel() for p in self.ln_f.parameters()),
            "lm_head_extra": 0 if self.cfg.tie_embeddings else self.lm_head.weight.numel(),
            "total_unique": self.unique_parameter_count(),
            "fp32_bytes": self.unique_parameter_count() * 4,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.ctx_len:
            raise ValueError(f"seq_len {seq_len} exceeds ctx_len {self.cfg.ctx_len}")
        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        eos_id: int = EOS_ID,
    ) -> list[int]:
        """Autoregressive next-token generation until `<eos>` or `ctx_len`."""
        was_training = self.training
        self.eval()
        ids = list(prompt_ids[-self.cfg.ctx_len :])
        if not ids:
            ids = [BOS_ID]
        generated: list[int] = []
        device = next(self.parameters()).device
        for _ in range(max_new_tokens):
            window = ids[-self.cfg.ctx_len :]
            x = torch.tensor([window], dtype=torch.long, device=device)
            logits, _ = self.forward(x)
            next_logits = logits[0, -1, :]
            if temperature <= 0.0:
                next_id = int(torch.argmax(next_logits).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == eos_id:
                break
            ids.append(next_id)
            generated.append(next_id)
            if len(ids) >= self.cfg.ctx_len:
                break
        if was_training:
            self.train()
        return generated


class TinyIntentClassifier(nn.Module):
    """Separate discriminative shift-invariant 1D-Conv byte-trigram intent classifier (not generation)."""

    def __init__(
        self,
        num_classes: int = 8,
        vocab_size: int = VOCAB_SIZE,
        ctx_len: int = 64,
        emb_dim: int = 32,
        hidden_dim: int = 32,
        pad_id: int = PAD_ID,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.ctx_len = ctx_len
        self.pad_id = pad_id
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.conv = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(emb_dim * 2, eps=1e-5)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(emb_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def unique_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        mask = (prompt_ids != self.pad_id).unsqueeze(-1)  # [B, T, 1]
        emb_x = self.emb(prompt_ids) * mask.float()
        conv_x = F.relu(self.conv(emb_x.transpose(1, 2))).transpose(1, 2)
        x = (emb_x + conv_x) * mask.float()

        lengths = mask.sum(dim=1).clamp(min=1).float()
        mean_pool = x.sum(dim=1) / lengths

        x_for_max = x.masked_fill(~mask, -1e9)
        max_pool = x_for_max.max(dim=1).values

        feat = self.drop(self.norm(torch.cat([mean_pool, max_pool], dim=-1)))
        h = self.drop(F.relu(self.fc1(feat)))
        return self.fc2(h)
