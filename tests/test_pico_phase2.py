"""Unit tests for IYAL Phase 2 tiny byte Transformer, dataset hygiene, and intent classifier."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from finetune.pico.dataset import INTENT_CLASSES, generate_splits
from finetune.pico.export import PICO_FP32_MAGIC, export_fp32_bundle
from finetune.pico.model import ByteTransformerConfig, TinyByteTransformer, TinyIntentClassifier
from finetune.pico.tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, ByteTokenizer


class TestPhase2Pico(unittest.TestCase):
    def test_byte_tokenizer_roundtrip_malayalam_and_ascii(self) -> None:
        tok = ByteTokenizer()
        self.assertEqual(tok.vocab_size, 260)
        for text in [
            "Calculate 12*12",
            '{"tool":"esp32","a":"read","k":"temp"}',
            "നമസ്കാരം! താപനില?",
        ]:
            ids = tok.encode(text, add_bos=True, add_eos=True)
            self.assertEqual(ids[0], BOS_ID)
            self.assertEqual(ids[-1], EOS_ID)
            self.assertEqual(tok.decode(ids, skip_specials=True), text)

    def test_dataset_splits_zero_leakage_and_ctx_bound(self) -> None:
        tok = ByteTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_splits(Path(tmp), seed=42, ctx_len=64)
            self.assertEqual(summary["ctx_len"], 64)
            prompts = {}
            groups = {}
            for name in ("train", "val", "test"):
                rows = [json.loads(line) for line in (Path(tmp) / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]
                self.assertGreater(len(rows), 15)
                prompts[name] = {r["prompt"].strip().lower() for r in rows}
                groups[name] = {r["group"] for r in rows}
                present_intents = {r["intent"] for r in rows}
                self.assertEqual(present_intents, set(INTENT_CLASSES), f"Missing intent in {name}")
                for r in rows:
                    ids, ans_idx = tok.encode_episode(r["prompt"], r["response"], ctx_len=64)
                    self.assertLessEqual(len(ids), 64)
                    self.assertGreater(ans_idx, 3)

            self.assertFalse(prompts["train"] & prompts["val"])
            self.assertFalse(prompts["train"] & prompts["test"])
            self.assertFalse(prompts["val"] & prompts["test"])
            self.assertFalse(groups["train"] & groups["val"])
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["val"] & groups["test"])

    def test_transformer_exact_params_tying_and_causality(self) -> None:
        cfg = ByteTransformerConfig()
        model = TinyByteTransformer(cfg)
        model.eval()
        self.assertIs(model.lm_head.weight, model.tok_emb.weight)
        self.assertEqual(model.unique_parameter_count(), 86_912)
        self.assertEqual(model.parameter_breakdown()["fp32_bytes"], 86_912 * 4)

        # Causal mask invariance: perturbing future token must not alter past logits
        x1 = torch.tensor([[BOS_ID, 85, 58, 104, 105, 10]], dtype=torch.long)
        x2 = torch.tensor([[BOS_ID, 85, 58, 99, 120, 11]], dtype=torch.long)
        with torch.no_grad():
            l1, _ = model(x1)
            l2, _ = model(x2)
        max_diff_prefix = float((l1[0, :3] - l2[0, :3]).abs().max().item())
        self.assertLess(max_diff_prefix, 1e-6)

        gen = model.generate([BOS_ID, 85, 58, 104, 105], max_new_tokens=6)
        self.assertLessEqual(len(gen), 6)

    def test_intent_classifier_separate_baseline_and_export(self) -> None:
        clf = TinyIntentClassifier(num_classes=len(INTENT_CLASSES), vocab_size=VOCAB_SIZE, ctx_len=64)
        self.assertEqual(clf.unique_parameter_count(), 13_896)
        x = torch.tensor([[104, 105, PAD_ID, PAD_ID]], dtype=torch.long)
        logits = clf(x)
        self.assertEqual(tuple(logits.shape), (1, len(INTENT_CLASSES)))

        tok = ByteTokenizer()
        lm = TinyByteTransformer()
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_fp32_bundle(lm, tok, Path(tmp), ["hi"])
            bin_bytes = Path(paths["fp32_bin"]).read_bytes()
            self.assertEqual(bin_bytes[:4], PICO_FP32_MAGIC)
            ver = struct.unpack("<I", bin_bytes[4:8])[0]
            self.assertEqual(ver, 1)
            self.assertEqual(len(bin_bytes), 8 + 86_912 * 4)


if __name__ == "__main__":
    unittest.main()
