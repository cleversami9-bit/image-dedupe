"""Where the BK-tree earns its keep.

A 64-bit Hamming neighbourhood can also be searched by scanning every hash with
numpy, which is what a straightforward implementation does. This measures both on
random 64-bit hashes at three sizes, because "use a BK-tree" is advice that is only
true in some regimes and the honest answer needs numbers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imgdedupe import index  # noqa: E402

RADIUS = 10
SIZES = (2_000, 5_000, 10_000)


def popcount(array: np.ndarray) -> np.ndarray:
    table = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
    return table[array.view(np.uint8).reshape(array.shape + (8,))].sum(axis=-1)


def numpy_scan(keys: np.ndarray, radius: int, block: int = 500) -> int:
    """Every pair, in vectorised blocks. Counts pairs, not neighbours: the same
    thing the tree returns, in a form that can be compared."""
    pairs = 0
    for start in range(0, len(keys), block):
        distances = popcount(np.bitwise_xor(keys[start:start + block, None], keys[None, :]))
        for row in range(distances.shape[0]):
            pairs += int((distances[row][start + row + 1:] <= radius).sum())
    return pairs


def main() -> int:
    generator = np.random.default_rng(20261228)
    rows = []
    for size in SIZES:
        keys = generator.integers(0, 2 ** 63, size=size, dtype=np.uint64)

        started = time.time()
        items = [(str(i), int(key)) for i, key in enumerate(keys)]
        tree_pairs = index.pairs_within(items, RADIUS)
        tree_seconds = time.time() - started
        tree = index.BKTree()
        for name, key in items:
            tree.search(key, RADIUS)
            tree.add(key, name)

        started = time.time()
        scan_pairs = numpy_scan(keys, RADIUS)
        scan_seconds = time.time() - started
        assert len(tree_pairs) == scan_pairs, f"{len(tree_pairs)} != {scan_pairs} at {size}"

        rows.append({"images": size, "radius": RADIUS, "pairs": scan_pairs,
                     "bk_tree_seconds": round(tree_seconds, 2),
                     "numpy_scan_seconds": round(scan_seconds, 2),
                     "bk_tree_comparisons": tree.comparisons,
                     "all_pairs": size * (size - 1) // 2,
                     "speedup": round(scan_seconds / tree_seconds, 2)})
        print(f"{size:,} images, {scan_pairs:,} pairs within {RADIUS}: "
              f"tree {tree_seconds:.1f}s ({tree.comparisons:,} comparisons), "
              f"numpy scan {scan_seconds:.1f}s, ratio {scan_seconds / tree_seconds:.2f}x")

    Path("results").mkdir(exist_ok=True)
    Path("results/scale.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
