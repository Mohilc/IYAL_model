"""Export Phase 2 FP32 TinyByteTransformer weights & golden parity vectors for Phase 3/4 Rust."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch

from .model import TinyByteTransformer
from .tokenizer import ByteTokenizer


PICO_FP32_MAGIC = b"IYLP"  # IYAL Pico FP32 reference weights v1
PICO_FP32_VERSION = 1


def export_fp32_bundle(
    model: TinyByteTransformer,
    tokenizer: ByteTokenizer,
    out_dir: Path,
    sample_prompts: list[str],
) -> dict[str, str]:
    """Write PyTorch checkpoint, flat FP32 raw tensor bundle + JSON manifest, and golden parity vectors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_was_training = model.training
    model.eval()

    # 1. PyTorch state dict
    pt_path = out_dir / "iyal_pico_fp32.pt"
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict()}, pt_path)

    # 2. Flat FP32 binary + JSON index for Phase 3 zero-dependency Rust reader
    bin_path = out_dir / "iyal_pico_fp32.bin"
    manifest_path = out_dir / "iyal_pico_fp32.json"

    tensor_entries: list[dict[str, object]] = []
    seen_ptrs: set[int] = set()
    offset = 8  # 4-byte magic + u32 version

    with bin_path.open("wb") as f:
        f.write(PICO_FP32_MAGIC)
        f.write(struct.pack("<I", PICO_FP32_VERSION))
        for name, param in model.named_parameters():
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                # Record tied alias without duplicating bytes
                tensor_entries.append(
                    {
                        "name": name,
                        "shape": list(param.shape),
                        "dtype": "f32",
                        "tied_to": "tok_emb.weight",
                    }
                )
                continue
            seen_ptrs.add(ptr)
            raw = param.detach().cpu().contiguous().to(torch.float32).numpy().tobytes()
            tensor_entries.append(
                {
                    "name": name,
                    "shape": list(param.shape),
                    "dtype": "f32",
                    "offset": offset,
                    "nbytes": len(raw),
                }
            )
            f.write(raw)
            offset += len(raw)

    manifest = {
        "format": "iyal_pico_fp32_v1",
        "config": model.cfg.to_dict(),
        "tokenizer": tokenizer.to_metadata(),
        "param_breakdown": model.parameter_breakdown(),
        "weights_bin": bin_path.name,
        "total_bytes": offset,
        "tensors": tensor_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 3. Golden parity vectors (inputs -> final position logits & greedy generated tokens)
    parity_cases: list[dict[str, object]] = []
    with torch.no_grad():
        for prompt in sample_prompts:
            prefixed = tokenizer.format_prompt(prompt)
            prompt_ids = tokenizer.encode(prefixed, add_bos=True, add_eos=False)
            x = torch.tensor([prompt_ids], dtype=torch.long)
            logits, _ = model.forward(x)
            last_logits = [round(float(v), 7) for v in logits[0, -1, :].tolist()]
            gen_ids = model.generate(prompt_ids, max_new_tokens=model.cfg.ctx_len - len(prompt_ids), temperature=0.0)
            parity_cases.append(
                {
                    "prompt": prompt,
                    "formatted": prefixed,
                    "prompt_ids": prompt_ids,
                    "last_token_argmax": int(torch.argmax(logits[0, -1, :]).item()),
                    "last_token_logits": last_logits,
                    "greedy_generated_ids": gen_ids,
                    "greedy_decoded_text": tokenizer.decode(gen_ids, skip_specials=True),
                }
            )

    parity_path = out_dir / "parity_vectors.json"
    parity_path.write_text(json.dumps({"cases": parity_cases}, ensure_ascii=False, indent=2), encoding="utf-8")

    if model_was_training:
        model.train()

    return {
        "pt_checkpoint": str(pt_path),
        "fp32_bin": str(bin_path),
        "manifest_json": str(manifest_path),
        "parity_vectors": str(parity_path),
    }
