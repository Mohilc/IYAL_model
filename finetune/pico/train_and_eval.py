"""Phase 2 reproducible training & evaluation for IYAL Pico Transformer + Intent Classifier."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import INTENT_CLASSES, INTENT_TO_ID, generate_splits
from .export import export_fp32_bundle
from .model import ByteTransformerConfig, TinyByteTransformer, TinyIntentClassifier
from .tokenizer import ByteTokenizer, PAD_ID


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _encode_lm_rows(
    rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
) -> list[tuple[list[int], int]]:
    return [tok.encode_episode(str(r["prompt"]), str(r["response"]), ctx_len=ctx_len) for r in rows]


def _pack_lm_encoded(
    encoded: list[tuple[list[int], int]],
    mask_prompt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack pre-encoded `(ids, ans_idx)` sequences into padded `(x, y)` tensors."""
    max_t = max(len(ids) for ids, _ in encoded)
    bsz = len(encoded)
    seq_w = max_t - 1
    x = torch.full((bsz, seq_w), PAD_ID, dtype=torch.long)
    y = torch.full((bsz, seq_w), -100, dtype=torch.long)
    for i, (ids, ans_idx) in enumerate(encoded):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        for t_pos in range(n):
            if mask_prompt and (t_pos + 1) < ans_idx:
                continue
            y[i, t_pos] = ids[t_pos + 1]
    return x, y


def collate_lm_batch(
    rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
    mask_prompt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded next-token (x, y) tensors of shape [B, max_len - 1]."""
    return _pack_lm_encoded(_encode_lm_rows(rows, tok, ctx_len), mask_prompt=mask_prompt)


def collate_clf_batch(
    rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded prompt byte tensors [B, T] and integer intent IDs [B]."""
    seqs = [tok.encode(str(r["prompt"]), add_bos=False, add_eos=False)[:ctx_len] for r in rows]
    max_t = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_t), PAD_ID, dtype=torch.long)
    y = torch.tensor([int(r["intent_id"]) for r in rows], dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, y


@torch.no_grad()
def eval_lm_split(
    model: TinyByteTransformer,
    rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
    generate_samples: bool = False,
) -> dict[str, object]:
    model.eval()
    x, y_ans = collate_lm_batch(rows, tok, ctx_len, mask_prompt=True)
    _, y_full = collate_lm_batch(rows, tok, ctx_len, mask_prompt=False)
    logits, ans_loss = model(x, y_ans)
    full_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_full.view(-1), ignore_index=-100)

    preds = logits.argmax(dim=-1)
    valid_mask = y_ans != -100
    tok_acc = float((preds[valid_mask] == y_ans[valid_mask]).float().mean().item())
    ans_ce = float(ans_loss.item()) if ans_loss is not None else 0.0
    full_ce = float(full_loss.item())

    metrics: dict[str, object] = {
        "answer_ce_loss": round(ans_ce, 4),
        "answer_ppl": round(math.exp(min(ans_ce, 20.0)), 3),
        "full_causal_ce_loss": round(full_ce, 4),
        "full_causal_ppl": round(math.exp(min(full_ce, 20.0)), 3),
        "next_token_acc_pct": round(tok_acc * 100.0, 2),
    }

    if generate_samples:
        exact_matches = 0
        valid_json = 0
        tool_rows = 0
        tool_exact = 0
        invalid_rows = 0
        invalid_refused = 0
        t_gen0 = time.perf_counter()
        gen_tokens_total = 0
        samples_preview: list[dict[str, str]] = []
        seen_preview_intents: dict[str, int] = {}

        for r in rows:
            prompt = str(r["prompt"])
            gold = str(r["response"])
            intent = str(r["intent"])
            prompt_ids = tok.encode(tok.format_prompt(prompt), add_bos=True, add_eos=False)
            gen_ids = model.generate(prompt_ids, max_new_tokens=ctx_len - len(prompt_ids), temperature=0.0)
            gen_tokens_total += len(gen_ids)
            pred_txt = tok.decode(gen_ids, skip_specials=True)
            if pred_txt == gold:
                exact_matches += 1
            if gold.startswith("{"):
                tool_rows += 1
                try:
                    p_obj = json.loads(pred_txt)
                    valid_json += 1
                    g_obj = json.loads(gold)
                    if p_obj.get("tool") == g_obj.get("tool"):
                        tool_exact += 1
                except json.JSONDecodeError:
                    pass
            if intent == "invalid_reject":
                invalid_rows += 1
                if pred_txt.startswith("Refused") or "നിരസിച്ചു" in pred_txt:
                    invalid_refused += 1
            if seen_preview_intents.get(intent, 0) < 2 and len(samples_preview) < 16:
                seen_preview_intents[intent] = seen_preview_intents.get(intent, 0) + 1
                samples_preview.append(
                    {"intent": intent, "prompt": prompt, "gold": gold, "predicted": pred_txt}
                )

        gen_s = max(time.perf_counter() - t_gen0, 1e-6)
        n = max(len(rows), 1)
        metrics["greedy_exact_match_pct"] = round(100.0 * exact_matches / n, 2)
        metrics["tool_json_valid_pct"] = round(100.0 * valid_json / max(tool_rows, 1), 2)
        metrics["tool_name_acc_pct"] = round(100.0 * tool_exact / max(tool_rows, 1), 2)
        metrics["invalid_cmd_reject_pct"] = round(100.0 * invalid_refused / max(invalid_rows, 1), 2)
        metrics["greedy_tok_per_sec_cpu"] = round(gen_tokens_total / gen_s, 2)
        metrics["samples"] = samples_preview
    return metrics


@torch.no_grad()
def eval_clf_split(
    clf: TinyIntentClassifier,
    rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
) -> dict[str, object]:
    clf.eval()
    x, y = collate_clf_batch(rows, tok, ctx_len)
    t0 = time.perf_counter()
    logits = clf(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    loss = float(F.cross_entropy(logits, y).item())
    preds = logits.argmax(dim=-1)
    acc = float((preds == y).float().mean().item())

    f1s: list[float] = []
    per_class: dict[str, dict[str, float]] = {}
    for cid, cname in enumerate(INTENT_CLASSES):
        tp = int(((preds == cid) & (y == cid)).sum().item())
        fp = int(((preds == cid) & (y != cid)).sum().item())
        fn = int(((preds != cid) & (y == cid)).sum().item())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {"support": tp + fn, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}

    return {
        "loss": round(loss, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "batch_latency_ms": round(elapsed_ms, 3),
        "per_class": per_class,
    }


def train_lm(
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
    tok: ByteTokenizer,
    cfg: ByteTransformerConfig,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[TinyByteTransformer, list[dict[str, object]]]:
    set_seed(seed)
    model = TinyByteTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve_checks = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, object]] = []
    train_encoded = _encode_lm_rows(train_rows, tok, cfg.ctx_len)

    for ep in range(1, epochs + 1):
        model.train()
        shuffled = list(train_encoded)
        random.shuffle(shuffled)
        ep_losses: list[float] = []
        for i in range(0, len(shuffled), batch_size):
            batch_enc = shuffled[i : i + batch_size]
            x, y_ans = _pack_lm_encoded(batch_enc, mask_prompt=True)
            _, y_full = _pack_lm_encoded(batch_enc, mask_prompt=False)
            logits, ans_loss = model(x, y_ans)
            assert ans_loss is not None
            full_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_full.view(-1), ignore_index=-100)
            loss = ans_loss + 0.15 * full_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(ans_loss.item()))
        scheduler.step()

        should_eval = (ep == 1) or (ep % 5 == 0) or (ep == epochs)
        if should_eval:
            val_m = eval_lm_split(model, val_rows, tok, cfg.ctx_len, generate_samples=False)
            val_loss = float(val_m["answer_ce_loss"])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = ep
                no_improve_checks = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                no_improve_checks += 1

            rec = {
                "epoch": ep,
                "train_ans_ce": round(sum(ep_losses) / max(len(ep_losses), 1), 4),
                "val_ans_ce": val_loss,
                "val_ppl": val_m["answer_ppl"],
                "val_tok_acc_pct": val_m["next_token_acc_pct"],
            }
            if ep == 1 or ep % 10 == 0 or ep == epochs or no_improve_checks == 0:
                history.append(rec)
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(
                    f"      LM ep={ep:3d}: train_ce={rec['train_ans_ce']:.4f} val_ce={val_loss:.4f} ppl={rec['val_ppl']} tok_acc={rec['val_tok_acc_pct']}% (best@{best_epoch}={best_val_loss:.4f})",
                    flush=True,
                )
            if ep >= 35 and no_improve_checks >= 7:
                print(f"      LM early stop at ep={ep} (best val_ce={best_val_loss:.4f} at ep={best_epoch})", flush=True)
                break

    model.load_state_dict(best_state)
    return model, history


def train_classifier(
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
    tok: ByteTokenizer,
    ctx_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[TinyIntentClassifier, list[dict[str, object]]]:
    set_seed(seed)
    clf = TinyIntentClassifier(num_classes=len(INTENT_CLASSES), vocab_size=tok.vocab_size, ctx_len=ctx_len)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    counts = torch.bincount(
        torch.tensor([int(r["intent_id"]) for r in train_rows], dtype=torch.long),
        minlength=len(INTENT_CLASSES),
    ).float().clamp(min=1.0)
    class_weights = torch.sqrt(counts.mean() / counts)

    best_f1 = -1.0
    best_state = {k: v.detach().clone() for k, v in clf.state_dict().items()}
    history: list[dict[str, object]] = []

    for ep in range(1, epochs + 1):
        clf.train()
        shuffled = list(train_rows)
        random.shuffle(shuffled)
        ep_losses: list[float] = []
        for i in range(0, len(shuffled), batch_size):
            batch = shuffled[i : i + batch_size]
            x, y = collate_clf_batch(batch, tok, ctx_len)
            logits = clf(x)
            loss = F.cross_entropy(logits, y, weight=class_weights, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.item()))
        scheduler.step()

        val_m = eval_clf_split(clf, val_rows, tok, ctx_len)
        val_f1 = float(val_m["macro_f1"])
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in clf.state_dict().items()}

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            history.append(
                {
                    "epoch": ep,
                    "train_ce": round(sum(ep_losses) / max(len(ep_losses), 1), 4),
                    "val_ce": val_m["loss"],
                    "val_acc_pct": val_m["accuracy_pct"],
                    "val_macro_f1": val_f1,
                }
            )

    clf.load_state_dict(best_state)
    return clf, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IYAL Phase 2 Pico Transformer & Intent Classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("finetune/data/pico"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("finetune/checkpoints/pico"))
    parser.add_argument("--report-out", type=Path, default=Path("benchmarks/phase2_pico_report.json"))
    parser.add_argument("--lm-epochs", type=int, default=80)
    parser.add_argument("--clf-epochs", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    t_all = time.perf_counter()
    tok = ByteTokenizer()
    cfg = ByteTransformerConfig()

    print("[1/4] Generating leak-free stratified datasets (ctx_len <= 64)...")
    split_summary = generate_splits(args.data_dir, seed=args.seed, ctx_len=cfg.ctx_len)
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    print(f"      Split sizes: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")

    print("[2/4] Training TinyByteTransformer (FP32 autoregressive causal LM)...")
    t_lm0 = time.perf_counter()
    lm, lm_hist = train_lm(
        train_rows=train_rows,
        val_rows=val_rows,
        tok=tok,
        cfg=cfg,
        epochs=args.lm_epochs,
        batch_size=32,
        lr=3e-3,
        seed=args.seed,
    )
    lm_train_s = time.perf_counter() - t_lm0
    breakdown = lm.parameter_breakdown()
    print(f"      Unique LM params: {breakdown['total_unique']} ({breakdown['fp32_bytes']} B FP32), trained in {lm_train_s:.2f}s")

    print("[3/4] Training separate TinyIntentClassifier baseline (discriminative)...")
    t_clf0 = time.perf_counter()
    clf, clf_hist = train_classifier(
        train_rows=train_rows,
        val_rows=val_rows,
        tok=tok,
        ctx_len=cfg.ctx_len,
        epochs=args.clf_epochs,
        batch_size=32,
        lr=5e-3,
        seed=args.seed,
    )
    clf_train_s = time.perf_counter() - t_clf0
    print(f"      Unique CLF params: {clf.unique_parameter_count()} ({clf.unique_parameter_count()*4} B FP32), trained in {clf_train_s:.2f}s")

    print("[4/4] Held-out TEST evaluation & exporting Phase 3/4 parity artifacts...")
    lm_test = eval_lm_split(lm, test_rows, tok, cfg.ctx_len, generate_samples=True)
    clf_test = eval_clf_split(clf, test_rows, tok, cfg.ctx_len)

    clf_pt = args.ckpt_dir / "iyal_pico_intent_clf_fp32.pt"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"classes": INTENT_CLASSES, "state_dict": clf.state_dict()}, clf_pt)

    demo_prompts = [
        "what is iyal",
        "ഹലോ",
        "fan on cheyyu",
        "calc 14*8",
        "room1 temp?",
        "turn on heater",
        "room11 temp?",
        "write gpio 99 high",
    ]
    # Also include held-out test prompts in golden parity vectors
    for row in test_rows[:4]:
        p = str(row["prompt"])
        if p not in demo_prompts:
            demo_prompts.append(p)
    export_paths = export_fp32_bundle(lm, tok, args.ckpt_dir, demo_prompts)

    report = {
        "phase": 2,
        "seed": args.seed,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "dataset": split_summary,
        "transformer": {
            "role": "autoregressive_language_model",
            "config": cfg.to_dict(),
            "parameters": breakdown,
            "train_time_s": round(lm_train_s, 2),
            "history": lm_hist,
            "held_out_test": lm_test,
        },
        "intent_classifier_baseline": {
            "role": "discriminative_intent_classifier_not_generative",
            "classes": INTENT_CLASSES,
            "unique_parameters": clf.unique_parameter_count(),
            "fp32_bytes": clf.unique_parameter_count() * 4,
            "train_time_s": round(clf_train_s, 2),
            "history": clf_hist,
            "held_out_test": clf_test,
        },
        "artifacts": {**export_paths, "intent_clf_pt": str(clf_pt)},
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT TEST SUMMARY ===")
    print(f"TinyByteTransformer ({breakdown['total_unique']} params): tok_acc={lm_test['next_token_acc_pct']}%, ans_ppl={lm_test['answer_ppl']}, exact_match={lm_test['greedy_exact_match_pct']}%, tool_json_valid={lm_test['tool_json_valid_pct']}%, tool_acc={lm_test['tool_name_acc_pct']}%, invalid_reject={lm_test['invalid_cmd_reject_pct']}%, cpu_tps={lm_test['greedy_tok_per_sec_cpu']} tok/s")
    print(f"TinyIntentClassifier ({clf.unique_parameter_count()} params): acc={clf_test['accuracy_pct']}%, macro_f1={clf_test['macro_f1']}, batch_latency_ms={clf_test['batch_latency_ms']} ms")
    print(f"Report written -> {args.report_out}")


if __name__ == "__main__":
    main()
