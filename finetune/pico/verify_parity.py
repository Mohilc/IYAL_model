"""Phase 4 cross-language numerical parity verifier: PyTorch FP32 vs. Native Rust FP32."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import torch

from .model import ByteTransformerConfig, TinyByteTransformer
from .tokenizer import ByteTokenizer


def py_layer_trace(model: TinyByteTransformer, ids: list[int]) -> dict[str, object]:
    """Capture exact intermediate PyTorch tensors at the last sequence position."""
    model.eval()
    x = torch.tensor([ids], dtype=torch.long)
    pos = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        h = model.tok_emb(x) + model.pos_emb(pos)
        after_embed = h[0, -1, :].tolist()
        after_blocks: list[list[float]] = []
        for blk in model.blocks:
            h = blk(h)
            after_blocks.append(h[0, -1, :].tolist())
        ln_f = model.ln_f(h)
        after_ln_f = ln_f[0, -1, :].tolist()
        logits = model.lm_head(ln_f)[0, -1, :].tolist()
    return {
        "after_embed": after_embed,
        "after_blocks": after_blocks,
        "after_ln_f": after_ln_f,
        "logits": logits,
    }


def max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b), f"Length mismatch {len(a)} vs {len(b)}"
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def main() -> None:
    exe = Path("rust/target/release/iyal.exe")
    manifest = Path("finetune/checkpoints/pico/iyal_pico_fp32.json")
    pt_ckpt = Path("finetune/checkpoints/pico/iyal_pico_fp32.pt")
    vectors_path = Path("finetune/checkpoints/pico/parity_vectors.json")
    test_jsonl = Path("finetune/data/pico/test.jsonl")
    out_report = Path("benchmarks/phase4_parity_report.json")

    assert exe.is_file(), f"Missing release binary: {exe}"
    assert pt_ckpt.is_file(), f"Missing checkpoint: {pt_ckpt}"

    ckpt = torch.load(pt_ckpt, map_location="cpu", weights_only=True)
    cfg = ByteTransformerConfig(
        vocab_size=int(ckpt["config"]["vocab_size"]),
        d_model=int(ckpt["config"]["d_model"]),
        n_layers=int(ckpt["config"]["n_layers"]),
        n_heads=int(ckpt["config"]["n_heads"]),
        d_ff=int(ckpt["config"]["d_ff"]),
        ctx_len=int(ckpt["config"]["ctx_len"]),
        tie_embeddings=bool(ckpt["config"]["tie_embeddings"]),
        norm_eps=float(ckpt["config"]["norm_eps"]),
    )
    model = TinyByteTransformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tok = ByteTokenizer()

    # 1. Rust built-in golden parity suite (Scalar & AVX2+FMA vs parity_vectors.json)
    p_res = subprocess.run(
        [str(exe), "pico", "parity", "--model", str(manifest), "--vectors", str(vectors_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    golden_parity = json.loads(p_res.stdout.strip())

    # 2. Layer-by-layer intermediate tensor comparison across multilingual & tool prompts
    trace_prompts = [
        "what is iyal",
        "ഹലോ",
        "fan on cheyyu",
        "write gpio 99 high",
        "calc 14*8",
    ]
    layer_diffs: list[dict[str, object]] = []
    worst_layer_diff = 0.0
    for prompt in trace_prompts:
        ids = tok.encode(tok.format_prompt(prompt), add_bos=True, add_eos=False)
        py_tr = py_layer_trace(model, ids)
        rs_proc = subprocess.run(
            [str(exe), "pico", "trace", prompt, "--model", str(manifest)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        rs_tr = json.loads(rs_proc.stdout.strip())
        d_emb = max_abs_diff(py_tr["after_embed"], rs_tr["after_embed"])
        d_blk0 = max_abs_diff(py_tr["after_blocks"][0], rs_tr["after_blocks"][0])
        d_blk1 = max_abs_diff(py_tr["after_blocks"][1], rs_tr["after_blocks"][1])
        d_lnf = max_abs_diff(py_tr["after_ln_f"], rs_tr["after_ln_f"])
        d_log = max_abs_diff(py_tr["logits"], rs_tr["logits"])
        worst_layer_diff = max(worst_layer_diff, d_emb, d_blk0, d_blk1, d_lnf, d_log)
        layer_diffs.append(
            {
                "prompt": prompt,
                "after_embed_max_diff": d_emb,
                "block0_max_diff": d_blk0,
                "block1_max_diff": d_blk1,
                "ln_f_max_diff": d_lnf,
                "logits_max_diff": d_log,
            }
        )

    # 3. Full held-out TEST split greedy sequence parity (PyTorch vs Rust CLI across N=70 prompts)
    test_rows = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    held_out_exact = 0
    mismatches: list[dict[str, str]] = []
    for row in test_rows:
        prompt = str(row["prompt"])
        pids = tok.encode(tok.format_prompt(prompt), add_bos=True, add_eos=False)
        py_gen = model.generate(pids, max_new_tokens=cfg.ctx_len - len(pids), temperature=0.0)
        py_txt = tok.decode(py_gen, skip_specials=True)

        rs_proc = subprocess.run(
            [str(exe), "pico", "run", prompt, "--model", str(manifest)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        # First line is telemetry header, remainder is generated text
        rs_txt = rs_proc.stdout.split("\n", 1)[1].rstrip("\r\n")
        if rs_txt == py_txt:
            held_out_exact += 1
        else:
            mismatches.append({"prompt": prompt, "py": py_txt, "rust": rs_txt})

    report = {
        "phase": 4,
        "golden_vectors_parity": golden_parity,
        "layer_trace_worst_max_abs_diff": worst_layer_diff,
        "layer_trace_cases": layer_diffs,
        "held_out_test_total": len(test_rows),
        "held_out_greedy_exact_matches": held_out_exact,
        "held_out_mismatches": mismatches,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert worst_layer_diff < 1e-4, f"Layer diff exceeded 1e-4: {worst_layer_diff}"
    assert held_out_exact == len(test_rows), f"Held-out mismatch: {mismatches}"


if __name__ == "__main__":
    main()
