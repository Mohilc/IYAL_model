"""Train, tune, compare, and benchmark IYAL's lightweight local router & tool classifier.

Follows strict ML validation practices:
  1. Loads pre-split train/val/test JSONL files (zero cross-split leakage).
  2. Fits TF-IDF vocabulary strictly on train split.
  3. Compares Baselines (Majority class & Regex rule router) vs tuned TF-IDF Softmax models.
  4. Saves trained artifact to `src/edge_ai/data/iyal_router_model.json` and writes full evaluation report.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from edge_ai.router import HybridRouter
from edge_ai.trained_router import (
    DEFAULT_ROUTER_WEIGHTS_PATH,
    SparseSoftmaxClassifier,
    TrainedIntentBundle,
    compute_macro_f1,
)

ROUTE_CLASSES = ["DIRECT", "TOOL", "COMPLEX"]
TOOL_CLASSES = ["none", "calculator", "datetime_now", "search_notes", "web_search", "esp32_control", "memory_store"]


def _load_split(path: Path) -> tuple[list[str], list[str], list[str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in rows]
    routes = [r["route"] for r in rows]
    tools = [r["tool"] for r in rows]
    return texts, routes, tools


def _confusion_matrix(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict[str, dict[str, int]]:
    mat = {c: {c2: 0 for c2 in classes} for c in classes}
    for yt, yp in zip(y_true, y_pred):
        if yt in mat and yp in mat[yt]:
            mat[yt][yp] += 1
    return mat


def _accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true), 4)


def train_and_evaluate(
    *,
    data_dir: Path = Path("finetune/data"),
    weights_out: Path = DEFAULT_ROUTER_WEIGHTS_PATH,
    report_out: Path = Path("benchmarks/router_eval_report.json"),
) -> dict[str, Any]:
    train_x, train_route, train_tool = _load_split(data_dir / "router_train.jsonl")
    val_x, val_route, val_tool = _load_split(data_dir / "router_val.jsonl")
    test_x, test_route, test_tool = _load_split(data_dir / "router_test.jsonl")

    # Baseline 1: Majority class
    majority_cls = Counter(train_route).most_common(1)[0][0]
    maj_test_preds = [majority_cls] * len(test_route)

    # Baseline 2: Deterministic Regex HybridRouter (without trained weights)
    regex_router = HybridRouter(use_neural_router=False, thinking_mode="auto", trained_bundle=None)
    t0 = time.perf_counter()
    regex_test_preds = [regex_router.classify(x).route for x in test_x]
    regex_ms = (time.perf_counter() - t0) * 1000.0

    # Model Tuning on Validation split (hyperparameter grid search over lr and l2)
    best_cfg: tuple[float, float] = (0.6, 1e-4)
    best_val_f1 = -1.0
    best_route_clf: SparseSoftmaxClassifier | None = None
    best_history: list[dict[str, float]] = []

    for lr in (0.4, 0.7, 1.0):
        for l2 in (1e-5, 1e-4, 5e-4):
            clf = SparseSoftmaxClassifier(ROUTE_CLASSES)
            hist = clf.fit(train_x, train_route, val_texts=val_x, val_labels=val_route, epochs=50, lr=lr, l2=l2)
            val_preds = [clf.predict(x).label for x in val_x]
            val_f1 = compute_macro_f1(val_route, val_preds, ROUTE_CLASSES)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_cfg = (lr, l2)
                best_route_clf = clf
                best_history = hist

    assert best_route_clf is not None
    # Train tool-intent classifier using tuned regularization
    tool_clf = SparseSoftmaxClassifier(TOOL_CLASSES)
    tool_clf.fit(train_x, train_tool, val_texts=val_x, val_labels=val_tool, epochs=55, lr=best_cfg[0], l2=best_cfg[1])

    bundle = TrainedIntentBundle(best_route_clf, tool_clf)
    bundle.save(weights_out)

    # Held-out Test Set Evaluation
    t1 = time.perf_counter()
    ml_route_preds = [best_route_clf.predict(x).label for x in test_x]
    ml_tool_preds = [tool_clf.predict(x).label for x in test_x]
    ml_ms = (time.perf_counter() - t1) * 1000.0

    # Also test Hybrid (Regex + Trained Softmax Stage 2) on unseen test set
    hybrid_router = HybridRouter(use_neural_router=False, thinking_mode="auto", trained_bundle=bundle)
    hybrid_preds = [hybrid_router.classify(x).route for x in test_x]

    test_errors = [
        {"text": txt, "expected": yt, "ml_pred": yp, "hybrid_pred": hp}
        for txt, yt, yp, hp in zip(test_x, test_route, ml_route_preds, hybrid_preds)
        if yt != yp or yt != hp
    ]

    model_kb = round(weights_out.stat().st_size / 1024.0, 2)
    report: dict[str, Any] = {
        "splits": {"train": len(train_x), "val": len(val_x), "test": len(test_x)},
        "best_hyperparams": {"lr": best_cfg[0], "l2": best_cfg[1], "val_macro_f1": best_val_f1},
        "model_size_kb": model_kb,
        "test_comparison": {
            "majority_baseline": {
                "accuracy": _accuracy(test_route, maj_test_preds),
                "macro_f1": compute_macro_f1(test_route, maj_test_preds, ROUTE_CLASSES),
            },
            "regex_baseline": {
                "accuracy": _accuracy(test_route, regex_test_preds),
                "macro_f1": compute_macro_f1(test_route, regex_test_preds, ROUTE_CLASSES),
                "avg_ms_per_query": round(regex_ms / max(1, len(test_x)), 4),
            },
            "trained_tfidf_softmax": {
                "accuracy": _accuracy(test_route, ml_route_preds),
                "macro_f1": compute_macro_f1(test_route, ml_route_preds, ROUTE_CLASSES),
                "avg_ms_per_query": round(ml_ms / max(1, len(test_x)), 4),
                "confusion_matrix": _confusion_matrix(test_route, ml_route_preds, ROUTE_CLASSES),
            },
            "hybrid_regex_plus_trained": {
                "accuracy": _accuracy(test_route, hybrid_preds),
                "macro_f1": compute_macro_f1(test_route, hybrid_preds, ROUTE_CLASSES),
            },
            "trained_tool_intent": {
                "accuracy": _accuracy(test_tool, ml_tool_preds),
                "macro_f1": compute_macro_f1(test_tool, ml_tool_preds, TOOL_CLASSES),
            },
        },
        "test_errors_sample": test_errors[:8],
        "training_curve_tail": best_history[-5:],
    }

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== IYAL Local Router & Tool Classifier Training Report ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    train_and_evaluate()
