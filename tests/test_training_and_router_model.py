"""Tests for dataset generation, zero-leakage splits, local router training, and hardware guards."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))

from generate_dataset import build_datasets
from train_local_router import train_and_evaluate
from train_lora_dpo import write_ollama_modelfile

from edge_ai.router import HybridRouter
from edge_ai.trained_router import TrainedIntentBundle


def test_dataset_splits_no_leakage_and_valid_json(tmp_path: Path) -> None:
    stats = build_datasets(out_dir=tmp_path / "data")
    assert stats["sft"]["train"]["count"] >= 50
    assert stats["sft"]["val"]["count"] >= 5
    assert stats["sft"]["test"]["count"] >= 5
    assert stats["sft"]["train"]["invalid_json"] == 0
    assert stats["sft"]["val"]["invalid_json"] == 0
    assert stats["sft"]["test"]["invalid_json"] == 0
    assert stats["leakage"]["router_train_val_overlap"] == 0
    assert stats["leakage"]["router_train_test_overlap"] == 0
    assert stats["leakage"]["router_val_test_overlap"] == 0


def test_local_router_training_and_hybrid_integration(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_datasets(out_dir=data_dir)

    weights_path = tmp_path / "iyal_router_model.json"
    report_path = tmp_path / "router_report.json"
    report = train_and_evaluate(
        data_dir=data_dir,
        weights_out=weights_path,
        report_out=report_path,
    )
    assert weights_path.is_file()
    assert report_path.is_file()

    cmp_data = report["test_comparison"]
    assert cmp_data["trained_tfidf_softmax"]["accuracy"] >= cmp_data["majority_baseline"]["accuracy"]
    assert cmp_data["hybrid_regex_plus_trained"]["accuracy"] >= 0.75

    bundle = TrainedIntentBundle.load(weights_path)
    assert bundle is not None
    router = HybridRouter(trained_bundle=bundle)
    decision = router.classify("Give me a quick overview of local vector search.")
    assert decision.route == "DIRECT"

    modelfile = write_ollama_modelfile(Path("models/iyal-tuned-Q4_K_M.gguf"), out_path=tmp_path / "Modelfile.iyal")
    mf_txt = modelfile.read_text(encoding="utf-8")
    assert "PARAMETER temperature 0" in mf_txt
    assert "You are IYAL" in mf_txt
