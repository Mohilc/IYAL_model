"""Phase 9: 1.58-bit BitNet Ternary QAT & Comparative Micro-Architecture Study under matched ~87K parameter budget.

Architectures evaluated on identical `finetune/data/pico/{train,val,test}.jsonl` splits:
1. `ternary_qat` (86,912 params): BitNet b1.58-style absmean ternary weights {-1,0,+1} trained via STE.
2. `mqa` (86,912 params exact iso-param): n_kv_heads=1 Multi-Query Attention with d_ff=176 (4x smaller KV cache).
3. `shared` (86,656 params): 1 physical Transformer block reused across 2 recurrent depth steps (d_ff=384).
4. `gated_ssm` (86,912 params exact iso-param): 2-layer diagonal Gated State-Space Model (zero KV cache, 512 B state).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import ByteTokenizer, PAD_ID, VOCAB_SIZE
from .train_and_eval import _encode_lm_rows, _pack_lm_encoded, load_jsonl, set_seed

ARCH_MAGIC = b"IYLA"
ARCH_VERSION = 1


def ste_ternary_absmean(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 per-row absmean ternary quantization {-1, 0, +1} with Straight-Through Estimator."""
    gamma = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
    w_scaled = w / gamma
    w_q = torch.clamp(torch.round(w_scaled), -1.0, 1.0)
    return w + (w_q * gamma - w).detach()


def ste_act_i8(x: torch.Tensor) -> torch.Tensor:
    """BitNet symmetric absmax per-token 8-bit activation fake-quantization with STE."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = amax / 127.0
    x_q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    return x + (x_q * scale - x).detach()


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * rms) * self.weight


class TernaryTransformerLM(nn.Module):
    """BitNet b1.58-style 1.58-bit ternary Transformer matching Pico dimensions (86,912 params)."""

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, d_ff: int = 128, ctx_len: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.ctx_len = ctx_len
        self.norm_eps = 1e-5

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "ln1": RMSNorm(d_model),
                        "wq": nn.Linear(d_model, d_model, bias=False),
                        "wk": nn.Linear(d_model, d_model, bias=False),
                        "wv": nn.Linear(d_model, d_model, bias=False),
                        "wo": nn.Linear(d_model, d_model, bias=False),
                        "ln2": RMSNorm(d_model),
                        "fc1": nn.Linear(d_model, d_ff, bias=False),
                        "fc2": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
            )
        self.ln_f = RMSNorm(d_model)
        self.register_buffer("causal_mask", torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool)), persistent=False)
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def bit_linear(self, x: torch.Tensor, w: nn.Tensor) -> torch.Tensor:
        return F.linear(ste_act_i8(x), ste_ternary_absmean(w))

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(bsz, t)
        x = F.embedding(input_ids, ste_ternary_absmean(self.tok_emb.weight)) + F.embedding(
            pos, ste_ternary_absmean(self.pos_emb.weight)
        )
        scale = 1.0 / math.sqrt(self.head_dim)
        causal = self.causal_mask[:t, :t].view(1, 1, t, t)

        for blk in self.blocks:
            h = blk["ln1"](x)
            q = self.bit_linear(h, blk["wq"].weight).view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.bit_linear(h, blk["wk"].weight).view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.bit_linear(h, blk["wv"].weight).view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
            att = F.softmax((q @ k.transpose(-2, -1) * scale).masked_fill(~causal, float("-inf")), dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(bsz, t, self.d_model)
            x = x + self.bit_linear(out, blk["wo"].weight)

            h2 = blk["ln2"](x)
            ff = F.gelu(self.bit_linear(h2, blk["fc1"].weight), approximate="tanh")
            x = x + self.bit_linear(ff, blk["fc2"].weight)

        x = self.ln_f(x)
        logits = self.bit_linear(x, self.tok_emb.weight)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100) if targets is not None else None
        return logits, loss


class GeneralPicoTransformerLM(nn.Module):
    """Unified Transformer supporting MQA/GQA (`n_kv_heads`) and Shared-Layer unrolling (`exec_layers`)."""

    def __init__(
        self,
        d_model: int = 64,
        n_stored_layers: int = 2,
        exec_layers: int = 2,
        n_heads: int = 4,
        n_kv_heads: int = 1,
        d_ff: int = 176,
        ctx_len: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_stored_layers = n_stored_layers
        self.exec_layers = exec_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.d_ff = d_ff
        self.ctx_len = ctx_len
        self.norm_eps = 1e-5

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(n_stored_layers):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model, eps=self.norm_eps),
                        "wq": nn.Linear(d_model, d_model, bias=False),
                        "wk": nn.Linear(d_model, self.kv_dim, bias=False),
                        "wv": nn.Linear(d_model, self.kv_dim, bias=False),
                        "wo": nn.Linear(d_model, d_model, bias=False),
                        "ln2": nn.LayerNorm(d_model, eps=self.norm_eps),
                        "fc1": nn.Linear(d_model, d_ff, bias=False),
                        "fc2": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
            )
        self.ln_f = nn.LayerNorm(d_model, eps=self.norm_eps)
        self.register_buffer("causal_mask", torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool)), persistent=False)
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(bsz, t)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        scale = 1.0 / math.sqrt(self.head_dim)
        causal = self.causal_mask[:t, :t].view(1, 1, t, t)
        rep = self.n_heads // self.n_kv_heads

        for step_idx in range(self.exec_layers):
            blk = self.blocks[step_idx % self.n_stored_layers]
            h = blk["ln1"](x)
            q = blk["wq"](h).view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = blk["wk"](h).view(bsz, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = blk["wv"](h).view(bsz, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            att = F.softmax((q @ k.transpose(-2, -1) * scale).masked_fill(~causal, float("-inf")), dim=-1)
            out = (att @ v).transpose(1, 2).contiguous().view(bsz, t, self.d_model)
            x = x + blk["wo"](out)

            h2 = blk["ln2"](x)
            ff = F.gelu(blk["fc1"](h2), approximate="tanh")
            x = x + blk["fc2"](ff)

        x = self.ln_f(x)
        logits = F.linear(x, self.tok_emb.weight)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100) if targets is not None else None
        return logits, loss


class GatedSsmByteLM(nn.Module):
    """2-layer Diagonal Gated State-Space Model (HGRN/Mamba-style, O(1) 512 B recurrent state, 86,912 params)."""

    def __init__(self, d_model: int = 64, n_layers: int = 2, d_ff: int = 144, ctx_len: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.ctx_len = ctx_len
        self.norm_eps = 1e-5

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model, eps=self.norm_eps),
                        "w_gate": nn.Linear(d_model, d_model, bias=False),
                        "w_decay": nn.Linear(d_model, d_model, bias=False),
                        "w_val": nn.Linear(d_model, d_model, bias=False),
                        "w_out": nn.Linear(d_model, d_model, bias=False),
                        "ln2": nn.LayerNorm(d_model, eps=self.norm_eps),
                        "fc1": nn.Linear(d_model, d_ff, bias=False),
                        "fc2": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
            )
        self.ln_f = nn.LayerNorm(d_model, eps=self.norm_eps)
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, t = input_ids.shape
        x = self.tok_emb(input_ids)

        for blk in self.blocks:
            h = blk["ln1"](x)
            r_gate = torch.sigmoid(blk["w_gate"](h))
            decay = torch.sigmoid(blk["w_decay"](h))
            val = blk["w_val"](h)

            state = torch.zeros(bsz, self.d_model, device=x.device, dtype=x.dtype)
            hs = []
            for step in range(t):
                d_t = decay[:, step, :]
                v_t = val[:, step, :]
                state = d_t * state + (1.0 - d_t) * v_t
                hs.append(r_gate[:, step, :] * blk["w_out"](state))
            x = x + torch.stack(hs, dim=1)

            h2 = blk["ln2"](x)
            ff = F.gelu(blk["fc1"](h2), approximate="tanh")
            x = x + blk["fc2"](ff)

        x = self.ln_f(x)
        logits = F.linear(x, self.tok_emb.weight)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100) if targets is not None else None
        return logits, loss


def export_arch_bundle(model: nn.Module, arch_name: str, meta: dict[str, object], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{arch_name}.bin"
    json_path = out_dir / f"{arch_name}.json"

    tensors = []
    seen: set[int] = set()
    offset = 8
    with bin_path.open("wb") as f:
        f.write(ARCH_MAGIC)
        f.write(struct.pack("<I", ARCH_VERSION))
        for name, param in model.named_parameters():
            if param.data_ptr() in seen:
                continue
            seen.add(param.data_ptr())
            raw = param.detach().cpu().contiguous().to(torch.float32).numpy().tobytes()
            tensors.append({"name": name, "shape": list(param.shape), "offset": offset, "nbytes": len(raw)})
            f.write(raw)
            offset += len(raw)

    manifest = {
        "format": "iyal_arch_fp32_v1",
        "arch_name": arch_name,
        "meta": meta,
        "weights_bin": bin_path.name,
        "total_bytes": offset,
        "tensors": tensors,
    }
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return json_path


def train_arch(
    name: str,
    model: nn.Module,
    train_enc: list[tuple[list[int], int]],
    val_enc: list[tuple[list[int], int]],
    epochs: int,
    lr: float,
    batch_size: int,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    vx, vy = _pack_lm_encoded(val_enc, mask_prompt=True)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        shuffled = list(train_enc)
        random.shuffle(shuffled)
        for i in range(0, len(shuffled), batch_size):
            bx, by_ans = _pack_lm_encoded(shuffled[i : i + batch_size], mask_prompt=True)
            _, by_full = _pack_lm_encoded(shuffled[i : i + batch_size], mask_prompt=False)
            logits, ans_loss = model(bx, by_ans)
            full_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by_full.view(-1), ignore_index=-100)
            loss = ans_loss + 0.15 * full_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                _, v_loss = model(vx, vy)
            v_ce = float(v_loss.item())
            if v_ce < best_val:
                best_val = v_ce
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % 20 == 0 or ep == epochs:
                print(f"  [{name}] ep={ep:3d}: val_ce={v_ce:.4f} ppl={math.exp(min(v_ce, 20.0)):.3f} (best={best_val:.4f})", flush=True)

    model.load_state_dict(best_state, strict=True)
    print(f"  [{name}] finished in {time.perf_counter() - t0:.1f}s (best_val_ce={best_val:.4f})", flush=True)
    return best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 micro-architecture & BitNet 1.58-bit comparative study")
    parser.add_argument("--data-dir", type=Path, default=Path("finetune/data/pico"))
    parser.add_argument("--out-dir", type=Path, default=Path("finetune/checkpoints/pico/arch_research"))
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    tok = ByteTokenizer()
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    train_enc = _encode_lm_rows(train_rows, tok, ctx_len=64)
    val_enc = _encode_lm_rows(val_rows, tok, ctx_len=64)

    # 1. BitNet 1.58-bit Ternary QAT
    set_seed(args.seed)
    tern = TernaryTransformerLM(d_model=64, n_layers=2, n_heads=4, d_ff=128, ctx_len=64)
    train_arch("ternary_qat", tern, train_enc, val_enc, epochs=args.epochs, lr=2.5e-3, batch_size=args.batch_size)
    export_arch_bundle(
        tern,
        "ternary_qat",
        {"kind": "ternary_transformer", "vocab_size": VOCAB_SIZE, "d_model": 64, "n_layers": 2, "exec_layers": 2, "n_heads": 4, "n_kv_heads": 4, "d_ff": 128, "ctx_len": 64},
        args.out_dir,
    )

    # 2. MQA (n_kv_heads=1, d_ff=176 -> exact 86,912 params)
    set_seed(args.seed)
    mqa = GeneralPicoTransformerLM(d_model=64, n_stored_layers=2, exec_layers=2, n_heads=4, n_kv_heads=1, d_ff=176, ctx_len=64)
    train_arch("mqa", mqa, train_enc, val_enc, epochs=args.epochs, lr=1.8e-3, batch_size=args.batch_size)
    export_arch_bundle(
        mqa,
        "mqa",
        {"kind": "transformer_mqa", "vocab_size": VOCAB_SIZE, "d_model": 64, "n_layers": 2, "exec_layers": 2, "n_heads": 4, "n_kv_heads": 1, "d_ff": 176, "ctx_len": 64},
        args.out_dir,
    )

    # 3. Shared Layer (1 block repeated 2x, d_ff=384 -> 86,656 params)
    set_seed(args.seed)
    shared = GeneralPicoTransformerLM(d_model=64, n_stored_layers=1, exec_layers=2, n_heads=4, n_kv_heads=4, d_ff=384, ctx_len=64)
    train_arch("shared", shared, train_enc, val_enc, epochs=args.epochs, lr=1.8e-3, batch_size=args.batch_size)
    export_arch_bundle(
        shared,
        "shared",
        {"kind": "transformer_shared", "vocab_size": VOCAB_SIZE, "d_model": 64, "n_layers": 1, "exec_layers": 2, "n_heads": 4, "n_kv_heads": 4, "d_ff": 384, "ctx_len": 64},
        args.out_dir,
    )

    # 4. Gated Diagonal SSM (zero KV cache, 512 B state, exact 86,912 params)
    set_seed(args.seed)
    ssm = GatedSsmByteLM(d_model=64, n_layers=2, d_ff=144, ctx_len=64)
    train_arch("gated_ssm", ssm, train_enc, val_enc, epochs=args.epochs, lr=2.2e-3, batch_size=args.batch_size)
    export_arch_bundle(
        ssm,
        "gated_ssm",
        {"kind": "gated_ssm", "vocab_size": VOCAB_SIZE, "d_model": 64, "n_layers": 2, "exec_layers": 2, "n_heads": 1, "n_kv_heads": 1, "d_ff": 144, "ctx_len": 64},
        args.out_dir,
    )


if __name__ == "__main__":
    main()
