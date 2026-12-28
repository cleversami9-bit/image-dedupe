"""Build the benchmark, hash it, and score four hash families on it.

    python scripts/benchmark.py build      # 500 photographs -> 5,000 transformed copies
    python scripts/benchmark.py hash       # four 64-bit hashes per image
    python scripts/benchmark.py evaluate   # pick a threshold on half, report on the other half

Ground truth is a grouping, not a pair list: the original photograph and its ten
degraded copies are all duplicates of each other, so a perfect answer is one group
of eleven per photograph and every other image in its own group. Precision counts
the pairs the system merges that are not in the same family; recall counts the
family pairs it found.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imgdedupe import bench, evaluate, hashes, index  # noqa: E402

BENCH = Path("/tmp/img/bench")
POOL = Path("/tmp/img/pool")
RESULTS = Path("results")
FAMILIES = ("ahash", "dhash", "phash", "chash")
MAX_THRESHOLD = 32


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def popcount(array: np.ndarray) -> np.ndarray:
    table = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
    return table[array.view(np.uint8).reshape(array.shape + (8,))].sum(axis=-1)


def cmd_build(args) -> int:
    payload = bench.build(POOL, BENCH, bases=args.bases)
    print(f"{len(payload['bases'])} originals, {len(payload['truth'])} transformed copies, "
          f"{payload['distractors']} distractors")
    return 0


def cmd_hash(args) -> int:
    started = time.time()
    signatures: dict[str, dict[str, int]] = {}
    for folder in ("base", "query", "distractor"):
        paths = sorted((BENCH / folder).glob("*.jpg"))
        for number, path in enumerate(paths, start=1):
            with Image.open(path) as image:
                signatures[path.stem] = hashes.signature(path.stem, image.convert("RGB")).hashes
            if number % 2000 == 0:
                print(f"  {folder}: {number:,}/{len(paths):,}", flush=True)
    (BENCH / "signatures.json").write_text(json.dumps(signatures), encoding="utf-8")
    print(f"{len(signatures):,} images hashed in {time.time() - started:.0f}s")
    return 0


def family_histograms(queries: list[str], pool: list[str], families: dict[str, str | None],
                      signatures: dict, family: str) -> tuple[np.ndarray, np.ndarray]:
    """Distance histogram of same-family pairs and other pairs, over every query
    against every image in the pool. One pass gives every threshold at once."""
    true_hist = np.zeros(MAX_THRESHOLD + 2, dtype=np.int64)
    false_hist = np.zeros(MAX_THRESHOLD + 2, dtype=np.int64)
    pool_keys = np.array([signatures[name][family] for name in pool], dtype=np.uint64)
    pool_families = np.array([families.get(name) or f"__none__{name}" for name in pool])
    for start in range(0, len(queries), 400):
        block = queries[start:start + 400]
        keys = np.array([signatures[name][family] for name in block], dtype=np.uint64)
        distances = np.minimum(popcount(np.bitwise_xor(keys[:, None], pool_keys[None, :])),
                               MAX_THRESHOLD + 1)
        for row, query in enumerate(block):
            same = pool_families == families[query]
            same[pool.index(query)] = False
            true_hist += np.bincount(distances[row][same], minlength=MAX_THRESHOLD + 2)
            false_hist += np.bincount(distances[row][~same], minlength=MAX_THRESHOLD + 2)
    return true_hist, false_hist


def curve(true_hist: np.ndarray, false_hist: np.ndarray) -> list[dict]:
    rows = []
    for threshold in range(0, MAX_THRESHOLD + 1):
        true_positive = int(true_hist[:threshold + 1].sum())
        false_positive = int(false_hist[:threshold + 1].sum())
        recall = true_positive / int(true_hist.sum()) if true_hist.sum() else 0.0
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": threshold, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4),
                     "predicted_pairs": true_positive + false_positive})
    return rows


def joint_histogram(queries: list[str], pool: list[str], families: dict[str, str | None],
                    signatures: dict, first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    """A 2-D histogram of (distance under first, distance under second) for
    same-family and other pairs, so a rule that requires both hashes to agree can
    be scored without recomputing distances."""
    shape = (MAX_THRESHOLD + 2, MAX_THRESHOLD + 2)
    true_hist = np.zeros(shape, dtype=np.int64)
    false_hist = np.zeros(shape, dtype=np.int64)
    pool_a = np.array([signatures[name][first] for name in pool], dtype=np.uint64)
    pool_b = np.array([signatures[name][second] for name in pool], dtype=np.uint64)
    pool_families = np.array([families.get(name) or f"__none__{name}" for name in pool])
    for start in range(0, len(queries), 300):
        block = queries[start:start + 300]
        keys_a = np.array([signatures[name][first] for name in block], dtype=np.uint64)
        keys_b = np.array([signatures[name][second] for name in block], dtype=np.uint64)
        # distances above the largest threshold we consider are all the same to us:
        # they are "not a duplicate", so they share the last bucket instead of
        # falling outside the histogram
        distances_a = np.minimum(popcount(np.bitwise_xor(keys_a[:, None], pool_a[None, :])),
                                 MAX_THRESHOLD + 1)
        distances_b = np.minimum(popcount(np.bitwise_xor(keys_b[:, None], pool_b[None, :])),
                                 MAX_THRESHOLD + 1)
        for row, query in enumerate(block):
            same = pool_families == families[query]
            same[pool.index(query)] = False
            for mask, hist in ((same, true_hist), (~same, false_hist)):
                np.add.at(hist, (distances_a[row][mask], distances_b[row][mask]), 1)
    return true_hist, false_hist


def joint_curve(true_hist: np.ndarray, false_hist: np.ndarray) -> list[dict]:
    rows = []
    total_true = int(true_hist.sum())
    for first in range(0, MAX_THRESHOLD + 1):
        for second in range(0, MAX_THRESHOLD + 1):
            true_positive = int(true_hist[:first + 1, :second + 1].sum())
            false_positive = int(false_hist[:first + 1, :second + 1].sum())
            recall = true_positive / total_true if total_true else 0.0
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append({"first": first, "second": second, "precision": round(precision, 4),
                         "recall": round(recall, 4), "f1": round(f1, 4),
                         "predicted_pairs": true_positive + false_positive})
    return rows


def nearest_rows(queries: list[str], bases: list[str], signatures: dict, family: str) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    base_keys = np.array([signatures[name][family] for name in bases], dtype=np.uint64)
    for start in range(0, len(queries), 400):
        block = queries[start:start + 400]
        keys = np.array([signatures[name][family] for name in block], dtype=np.uint64)
        distances = popcount(np.bitwise_xor(keys[:, None], base_keys[None, :]))
        for row, query in enumerate(block):
            rows[query] = {base: int(value) for base, value in zip(bases, distances[row])}
    return rows


def cmd_evaluate(args) -> int:
    started = time.time()
    signatures = load(BENCH / "signatures.json")
    truth = load(BENCH / "truth.json")
    transformations = truth["transformations"]
    bases = sorted(truth["bases"])
    queries = sorted(truth["truth"])
    distractors = sorted(path.stem for path in (BENCH / "distractor").glob("*.jpg"))

    half = len(bases) // 2
    splits = {"tuning": bases[:half], "held_out": bases[half:]}
    results = {"corpus": {"originals": len(bases), "transformed": len(queries),
                          "distractors": len(distractors),
                          "transformations": transformations},
               "families": {}}

    for family in FAMILIES:
        family_started = time.time()
        per_split = {}
        for split, split_bases in splits.items():
            split_queries = [q for q in queries if truth["truth"][q] in set(split_bases)]
            pool = list(split_bases) + split_queries + distractors
            families = {name: truth["truth"].get(name, name if name in split_bases else None)
                        for name in pool}
            true_hist, false_hist = family_histograms(split_queries, pool, families, signatures, family)
            per_split[split] = {"curve": curve(true_hist, false_hist),
                                "queries": len(split_queries), "pool": len(pool)}

        tuning_curve = per_split["tuning"]["curve"]
        best = max(tuning_curve, key=lambda row: (row["f1"], -row["threshold"]))
        threshold = best["threshold"]
        held = per_split["held_out"]["curve"][threshold]

        held_queries = [q for q in queries if truth["truth"][q] in set(splits["held_out"])]
        distances = nearest_rows(held_queries, bases, signatures, family)
        per_transformation = {}
        for transformation in transformations:
            rows = {q: row for q, row in distances.items() if q.endswith("__" + transformation)}
            per_transformation[transformation] = {
                "recall": round(evaluate.recall_at(rows, threshold), 4),
                "nearest": round(evaluate.nearest_accuracy(rows), 4),
            }

        # the shipped search path, measured against the loop it replaces
        pool_items = [(name, signatures[name][family])
                      for name in list(splits["held_out"]) + held_queries + distractors]
        brute_started = time.time()
        brute = index.brute_force(pool_items, threshold)
        brute_seconds = time.time() - brute_started
        tree_started = time.time()
        tree_pairs = index.pairs_within(pool_items, threshold)
        tree_seconds = time.time() - tree_started
        assert len(brute) == len(tree_pairs), "BK-tree disagrees with brute force"
        tree = index.BKTree()
        for name, key in pool_items:
            tree.search(key, threshold)
            tree.add(key, name)

        results["families"][family] = {
            "threshold": threshold,
            "tuning_f1": best["f1"],
            "held_out": {"precision": held["precision"], "recall": held["recall"], "f1": held["f1"],
                         "predicted_pairs": held["predicted_pairs"]},
            "nearest_accuracy": round(evaluate.nearest_accuracy(distances), 4),
            "per_transformation": per_transformation,
            "curve_held_out": per_split["held_out"]["curve"],
            "curve_tuning": tuning_curve,
            "search": {"images": len(pool_items), "pairs_found": len(brute),
                       "brute_force_seconds": round(brute_seconds, 2),
                       "bk_tree_seconds": round(tree_seconds, 2),
                       "all_pairs": len(pool_items) * (len(pool_items) - 1) // 2,
                       "bk_tree_comparisons": tree.comparisons},
            "seconds": round(time.time() - family_started, 1),
        }
        print(f"{family}: threshold {threshold} (tuning F1 {best['f1']:.3f}) -> held-out "
              f"P {held['precision']:.3f} R {held['recall']:.3f} F1 {held['f1']:.3f}, "
              f"nearest {results['families'][family]['nearest_accuracy']:.3f}, "
              f"tree {tree_seconds:.1f}s vs brute {brute_seconds:.1f}s")

    results["combined"] = {}
    for first, second in (("phash", "chash"), ("phash", "dhash")):
        per_split = {}
        for split, split_bases in splits.items():
            split_queries = [q for q in queries if truth["truth"][q] in set(split_bases)]
            pool = list(split_bases) + split_queries + distractors
            families = {name: truth["truth"].get(name, name if name in split_bases else None)
                        for name in pool}
            true_hist, false_hist = joint_histogram(split_queries, pool, families, signatures, first, second)
            per_split[split] = joint_curve(true_hist, false_hist)
        best = max(per_split["tuning"], key=lambda row: (row["f1"], -(row["first"] + row["second"])))
        held = next(row for row in per_split["held_out"]
                    if row["first"] == best["first"] and row["second"] == best["second"])
        results["combined"][f"{first}+{second}"] = {
            "rule": f"{first} <= {best['first']} and {second} <= {best['second']}",
            "thresholds": {first: best["first"], second: best["second"]},
            "tuning_f1": best["f1"],
            "held_out": {"precision": held["precision"], "recall": held["recall"], "f1": held["f1"],
                         "predicted_pairs": held["predicted_pairs"]},
        }
        print(f"{first}+{second}: {results['combined'][f'{first}+{second}']['rule']} -> held-out "
              f"P {held['precision']:.3f} R {held['recall']:.3f} F1 {held['f1']:.3f}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote results/benchmark.json in {time.time() - started:.0f}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("build", "hash", "evaluate"))
    parser.add_argument("--bases", type=int, default=500)
    args = parser.parse_args(argv)
    return {"build": cmd_build, "hash": cmd_hash, "evaluate": cmd_evaluate}[args.step](args)


if __name__ == "__main__":
    raise SystemExit(main())
