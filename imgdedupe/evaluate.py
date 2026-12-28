"""Metrics for duplicate detection.

The unit that matters to a catalogue is the pair, not the image: a wrong pair
merges two products, a missing pair leaves a duplicate on the site. So the
headline numbers are pair precision, pair recall and their F1, with the
image-level numbers (did the right original come back first) alongside.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PairScore:
    precision: float
    recall: float
    f1: float
    predicted: int
    truth: int
    correct: int

    def as_dict(self) -> dict:
        return {"precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4), "predicted": self.predicted,
                "truth": self.truth, "correct": self.correct}


def score_pairs(predicted: set[tuple[str, str]], truth: set[tuple[str, str]]) -> PairScore:
    correct = len(predicted & truth)
    precision = correct / len(predicted) if predicted else 0.0
    recall = correct / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PairScore(precision, recall, f1, len(predicted), len(truth), correct)


def normalise(pair: tuple[str, str]) -> tuple[str, str]:
    return pair if pair[0] <= pair[1] else (pair[1], pair[0])


def nearest_accuracy(distances: dict[str, dict[str, int]]) -> float:
    """Share of queries whose nearest original is their own original, uniquely.
    A tie counts as a miss: if another photograph is exactly as close, the system
    cannot say which one it is, and calling that a hit would hide the ambiguity."""
    hits = 0
    for query, row in distances.items():
        if not row:
            continue
        best = min(row.values())
        if list(row.values()).count(best) > 1:
            continue
        if row.get(query.split("__")[0]) == best:
            hits += 1
    return hits / len(distances) if distances else 0.0


def recall_at(distances: dict[str, dict[str, int]], threshold: int) -> float:
    """Share of transformed copies whose own original is within the threshold."""
    hits = 0
    for query, row in distances.items():
        original = query.split("__")[0]
        if row.get(original, 10 ** 6) <= threshold:
            hits += 1
    return hits / len(distances) if distances else 0.0


def sweep(distances: dict[str, dict[str, int]], false_pairs: dict[int, int],
          max_threshold: int = 32) -> list[dict]:
    """Recall against the number of unrelated pairs admitted, for every
    threshold. This is the curve a person choosing a threshold needs."""
    rows = []
    for threshold in range(0, max_threshold + 1):
        rows.append({"threshold": threshold,
                     "recall": round(recall_at(distances, threshold), 4),
                     "false_pairs": false_pairs.get(threshold, 0)})
    return rows
