"""Phase 8: PyTorch Straight-Through Estimator (STE) QAT fine-tuning for 4-bit block quantization (G=32)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .export import export_fp32_bundle
from .model import ByteTransformerConfig, TinyByteTransformer
from .tokenizer import ByteTokenizer
from .train_and_eval import _encode_lm_rows, _pack_lm_encoded, eval_lm_split, load_jsonl, set_seed


def fake_quant_block_sym_i4(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Block-wise symmetric signed 4-bit [-7, +7] quantization with IEEE f16 scale & STE."""
    orig_shape = w.shape
    rows = orig_shape[0]
    cols = orig_shape[1]
    pad = (group_size - (cols % group_size)) % group_size
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    w_blk = w_pad.view(rows, -1, group_size)

    amax = w_blk.abs().amax(dim=-1, keepdim=True)
    # Mirror Rust `f32_to_f16` block scale granularity exactly
    scale = (amax / 7.0).clamp(min=1e-12).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(w_blk / scale), -7.0, 7.0)
    deq = (q * scale).view(rows, -1)[:, :cols].reshape(orig_shape)
    return w + (deq - w).detach()


def forward_qat_i4(
    model: TinyByteTransformer,
    input_ids: torch.Tensor,
    targets: torch.Tensor | None = None,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Forward pass using STE block-wise INT4 quantized weights matching TinyByteTransformer & Rust IYL4."""
    bsz, seq_len = input_ids.shape
    cfg = model.cfg
    pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)

    q_tok_emb = fake_quant_block_sym_i4(model.tok_emb.weight, group_size)
    q_pos_emb = fake_quant_block_sym_i4(model.pos_emb.weight, group_size)
    x = F.embedding(input_ids, q_tok_emb) + F.embedding(pos, q_pos_emb)

    for blk in model.blocks:
        h = blk.ln1(x)
        wq = fake_quant_block_sym_i4(blk.attn.q_proj.weight, group_size)
        wk = fake_quant_block_sym_i4(blk.attn.k_proj.weight, group_size)
        wv = fake_quant_block_sym_i4(blk.attn.v_proj.weight, group_size)
        wo = fake_quant_block_sym_i4(blk.attn.o_proj.weight, group_size)

        q = F.linear(h, wq).view(bsz, seq_len, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(h, wk).view(bsz, seq_len, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(h, wv).view(bsz, seq_len, cfg.n_heads, cfg.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * blk.attn.scale
        causal = blk.attn.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = blk.attn.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, cfg.d_model)
        x = x + blk.attn.resid_drop(F.linear(out, wo))

        h2 = blk.ln2(x)
        w1 = fake_quant_block_sym_i4(blk.fc1.weight, group_size)
        w2 = fake_quant_block_sym_i4(blk.fc2.weight, group_size)
        ff = F.gelu(F.linear(h2, w1), approximate="tanh")
        x = x + blk.mlp_drop(F.linear(ff, w2))

    x = blk_norm(model.ln_f(x))
    q_head = q_tok_emb if cfg.tie_embeddings else fake_quant_block_sym_i4(model.lm_head.weight, group_size)
    logits = F.linear(x, q_head)

    loss = None
    if targets is not None:
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
    return logits, loss


def blk_norm(x: torch.Tensor) -> torch.Tensor:
    return x


@torch.no_grad()
def eval_qat_val_loss(
    model: TinyByteTransformer,
    val_rows: list[dict[str, object]],
    tok: ByteTokenizer,
    group_size: int = 32,
) -> tuple[float, float]:
    model.eval()
    encoded = _encode_lm_rows(val_rows, tok, model.cfg.ctx_len)
    x, y = _pack_lm_encoded(encoded, mask_prompt=True)
    logits, loss = forward_qat_i4(model, x, y, group_size=group_size)
    assert loss is not None
    mask = y != -100
    preds = logits.argmax(dim=-1)
    acc = float((preds[mask] == y[mask]).float().mean().item()) * 100.0
    return float(loss.item()), acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 INT4 STE QAT fine-tuning for IYAL Pico")
    parser.add_argument("--ckpt", type=Path, default=Path("finetune/checkpoints/pico/iyal_pico_fp32.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("finetune/data/pico"))
    parser.add_argument("--out-dir", type=Path, default=Path("finetune/checkpoints/pico"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(args.seed)

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    raw_cfg = payload["config"]
    cfg = ByteTransformerConfig(
        vocab_size=int(raw_cfg["vocab_size"]),
        d_model=int(raw_cfg["d_model"]),
        n_layers=int(raw_cfg["n_layers"]),
        n_heads=int(raw_cfg["n_heads"]),
        d_ff=int(raw_cfg["d_ff"]),
        ctx_len=int(raw_cfg["ctx_len"]),
        tie_embeddings=bool(raw_cfg["tie_embeddings"]),
        norm_eps=float(raw_cfg["norm_eps"]),
        dropout=float(raw_cfg.get("dropout", 0.08)),
    )
    model = TinyByteTransformer(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight

    tok = ByteTokenizer()
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")

    pre_ce, pre_acc = eval_qat_val_loss(model, val_rows, tok)
    print(f"[QAT] Pre-QAT simulated INT4 val_ce={pre_ce:.4f} (ppl={math.exp(pre_ce):.3f}) val_tok_acc={pre_acc:.2f}%", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_ce = pre_ce
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_ep = 0
    train_enc = _encode_lm_rows(train_rows, tok, cfg.ctx_len)

    t0 = time.perf_counter()
    import random
    for ep in range(1, args.epochs + 1):
        model.train()
        shuffled = list(train_enc)
        random.shuffle(shuffled)
        for i in range(0, len(shuffled), args.batch_size):
            batch_enc = shuffled[i : i + args.batch_size]
            x, y_ans = _pack_lm_encoded(batch_enc, mask_prompt=True)
            _, y_full = _pack_lm_encoded(batch_enc, mask_prompt=False)
            logits, ans_loss = forward_qat_i4(model, x, y_ans)
            assert ans_loss is not None
            full_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_full.view(-1), ignore_index=-100)
            loss = ans_loss + 0.15 * full_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            val_ce, val_acc = eval_qat_val_loss(model, val_rows, tok)
            if val_ce < best_ce:
                best_ce = val_ce
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"      QAT ep={ep:2d}: val_i4_ce={val_ce:.4f} (ppl={math.exp(val_ce):.3f}) val_tok_acc={val_acc:.2f}% (best@{best_ep}={best_ce:.4f})", flush=True)

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state, strict=True)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight

    # Export to out_dir using custom QAT prefix cleanly
    tmp_dir = args.out_dir / "_qat_tmp"
    sample_prompts = ["what is iyal", "fan on cheyyu", "room11 temp?", "write gpio 99 high"]
    export_fp32_bundle(model, tok, tmp_dir, sample_prompts)

    qat_pt = args.out_dir / "iyal_pico_qat_fp32.pt"
    qat_bin = args.out_dir / "iyal_pico_qat_fp32.bin"
    qat_json = args.out_dir / "iyal_pico_qat_fp32.json"
    (tmp_dir / "iyal_pico_fp32.pt").replace(qat_pt)
    (tmp_dir / "iyal_pico_fp32.bin").replace(qat_bin)

    manifest = json.loads((tmp_dir / "iyal_pico_fp32.json").read_text(encoding="utf-8"))
    manifest["weights_bin"] = qat_bin.name
    manifest["training_method"] = "ste_qat_i4_g32"
    qat_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Cleanup temp files inside tmp_dir
    for leftover in tmp_dir.iterdir():
        leftover.unlink()
    tmp_dir.rmdir()

    print(f"[QAT] Saved best@ep={best_ep} (val_i4_ce={best_ce:.4f}, {elapsed:.1f}s) -> {qat_json}", flush=True)


if __name__ == "__main__":
    main()
