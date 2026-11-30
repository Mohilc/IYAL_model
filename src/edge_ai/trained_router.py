"""Lightweight pure-Python TF-IDF Softmax classifier for zero-lag on-device routing."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_ROUTER_WEIGHTS_PATH = Path(__file__).parent / "data" / "iyal_router_model.json"


def extract_ngrams(text: str) -> list[str]:
    """Extract word unigrams/bigrams and character 3-4 grams for robust intent features."""
    norm = " ".join(text.lower().strip().split())
    words = _WORD_RE.findall(norm)
    feats: list[str] = [f"w:{w}" for w in words]
    for i in range(len(words) - 1):
        feats.append(f"wb:{words[i]}_{words[i + 1]}")

    padded = f"^{norm}$"
    for n in (3, 4):
        for i in range(max(0, len(padded) - n + 1)):
            feats.append(f"c{n}:{padded[i : i + n]}")
    return feats


@dataclass(frozen=True)
class RouterPrediction:
    label: str
    confidence: float
    probs: dict[str, float]


class SparseSoftmaxClassifier:
    """L2-regularized multinomial logistic regression over TF-IDF sparse features."""

    def __init__(self, classes: list[str]) -> None:
        self.classes = list(classes)
        self.idf: dict[str, float] = {}
        self.weights: dict[str, list[float]] = {}
        self.bias: list[float] = [0.0] * len(self.classes)

    def _featurize(self, text: str, *, fit_idf: bool = False) -> dict[str, float]:
        counts = Counter(extract_ngrams(text))
        if not counts:
            return {}
        vec: dict[str, float] = {}
        sq_norm = 0.0
        for feat, cnt in counts.items():
            idf = self.idf.get(feat)
            if idf is None:
                if not fit_idf:
                    continue
                idf = 1.0
            tf = 1.0 + math.log(cnt)
            val = tf * idf
            vec[feat] = val
            sq_norm += val * val
        norm = math.sqrt(sq_norm)
        if norm > 0:
            for k in vec:
                vec[k] /= norm
        return vec

    def _logits(self, vec: dict[str, float]) -> list[float]:
        scores = list(self.bias)
        for feat, val in vec.items():
            w = self.weights.get(feat)
            if w is not None:
                for c_idx in range(len(self.classes)):
                    scores[c_idx] += w[c_idx] * val
        return scores

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        mx = max(logits)
        exps = [math.exp(x - mx) for x in logits]
        tot = sum(exps) or 1.0
        return [e / tot for e in exps]

    def predict(self, text: str) -> RouterPrediction:
        vec = self._featurize(text, fit_idf=False)
        probs_list = self._softmax(self._logits(vec))
        best_idx = max(range(len(self.classes)), key=lambda i: probs_list[i])
        return RouterPrediction(
            label=self.classes[best_idx],
            confidence=round(probs_list[best_idx], 4),
            probs={c: round(p, 4) for c, p in zip(self.classes, probs_list)},
        )

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        *,
        val_texts: list[str] | None = None,
        val_labels: list[str] | None = None,
        epochs: int = 45,
        lr: float = 0.6,
        l2: float = 1e-4,
        class_balanced: bool = True,
        seed: int = 42,
    ) -> list[dict[str, float]]:
        """Fit IDF strictly on training texts, then optimize balanced cross-entropy with val early stopping."""
        n_docs = len(texts)
        df: Counter[str] = Counter()
        for txt in texts:
            df.update(set(extract_ngrams(txt)))

        # Keep features appearing in >=1 doc; smooth IDF strictly from train split
        self.idf = {feat: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for feat, freq in df.items()}
        num_c = len(self.classes)
        cls_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.weights = {feat: [0.0] * num_c for feat in self.idf}
        self.bias = [0.0] * num_c

        label_counts = Counter(labels)
        if class_balanced:
            cls_weights = {
                cls_to_idx[c]: min(4.0, math.sqrt(n_docs / max(1, num_c * label_counts.get(c, 1))))
                for c in self.classes
            }
        else:
            cls_weights = {i: 1.0 for i in range(num_c)}

        encoded = [(self._featurize(t, fit_idf=True), cls_to_idx[y]) for t, y in zip(texts, labels)]
        rng = random.Random(seed)
        history: list[dict[str, float]] = []

        best_val_f1 = -1.0
        best_state: tuple[dict[str, list[float]], list[float]] | None = None

        for epoch in range(1, epochs + 1):
            rng.shuffle(encoded)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, epochs)))
            loss_sum = 0.0
            for vec, target in encoded:
                probs = self._softmax(self._logits(vec))
                w_sample = cls_weights[target]
                loss_sum += -w_sample * math.log(max(1e-12, probs[target]))
                for c_idx in range(num_c):
                    grad = w_sample * (probs[c_idx] - (1.0 if c_idx == target else 0.0))
                    self.bias[c_idx] -= cur_lr * grad
                for feat, val in vec.items():
                    w = self.weights[feat]
                    for c_idx in range(num_c):
                        grad = w_sample * (probs[c_idx] - (1.0 if c_idx == target else 0.0)) * val + l2 * w[c_idx]
                        w[c_idx] -= cur_lr * grad

            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": round(loss_sum / max(1, len(encoded)), 4)}
            if val_texts and val_labels:
                preds = [self.predict(t).label for t in val_texts]
                val_f1 = compute_macro_f1(val_labels, preds, self.classes)
                rec["val_macro_f1"] = val_f1
                if val_f1 >= best_val_f1:
                    best_val_f1 = val_f1
                    best_state = ({k: list(v) for k, v in self.weights.items()}, list(self.bias))
            history.append(rec)

        if best_state is not None:
            self.weights, self.bias = best_state
        return history

    def to_dict(self) -> dict[str, object]:
        # Prune near-zero weights to keep artifact compact (<150 KB)
        pruned_w = {
            feat: [round(x, 6) for x in w]
            for feat, w in self.weights.items()
            if max(abs(x) for x in w) > 1e-4
        }
        pruned_idf = {feat: round(self.idf[feat], 6) for feat in pruned_w}
        return {
            "classes": self.classes,
            "idf": pruned_idf,
            "weights": pruned_w,
            "bias": [round(b, 6) for b in self.bias],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "SparseSoftmaxClassifier":
        obj = cls(list(data["classes"]))  # type: ignore[arg-type]
        obj.idf = {str(k): float(v) for k, v in dict(data["idf"]).items()}  # type: ignore[arg-type]
        obj.weights = {str(k): [float(x) for x in v] for k, v in dict(data["weights"]).items()}  # type: ignore[arg-type]
        obj.bias = [float(b) for b in list(data["bias"])]  # type: ignore[arg-type]
        return obj


class TrainedIntentBundle:
    """Joint route (DIRECT/TOOL/COMPLEX) + primary-tool predictor loaded from disk."""

    def __init__(self, route_clf: SparseSoftmaxClassifier, tool_clf: SparseSoftmaxClassifier) -> None:
        self.route_clf = route_clf
        self.tool_clf = tool_clf

    def save(self, path: Path = DEFAULT_ROUTER_WEIGHTS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "route_classifier": self.route_clf.to_dict(),
            "tool_classifier": self.tool_clf.to_dict(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_ROUTER_WEIGHTS_PATH) -> "TrainedIntentBundle | None":
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            SparseSoftmaxClassifier.from_dict(data["route_classifier"]),
            SparseSoftmaxClassifier.from_dict(data["tool_classifier"]),
        )


def compute_macro_f1(y_true: Iterable[str], y_pred: Iterable[str], classes: list[str]) -> float:
    """Compute unweighted Macro-F1 across classes."""
    yt = list(y_true)
    yp = list(y_pred)
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for a, b in zip(yt, yp) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(yt, yp) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(yt, yp) if a == cls and b != cls)
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec))
    return round(sum(f1s) / max(1, len(f1s)), 4)
