"""Find near-duplicate product photos with perceptual hashing.

Two hashes per image (average hash and difference hash), compared by Hamming
distance. Fast, dependency-light, and good enough to catch the real problem in a
product catalogue: the same item shot twice, resized, or re-saved.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

HASH_SIZE = 8
DEFAULT_THRESHOLD = 6      # bits of difference out of 64
COLOUR_THRESHOLD = 40.0    # Euclidean distance in mean RGB


def _bits_to_int(bits: list[bool]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def average_hash(img: Image.Image) -> int:
    small = img.convert("L").resize((HASH_SIZE, HASH_SIZE), Image.LANCZOS)
    pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    return _bits_to_int([p > mean for p in pixels])


def difference_hash(img: Image.Image) -> int:
    small = img.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.LANCZOS)
    pixels = list(small.getdata())
    bits: list[bool] = []
    for row in range(HASH_SIZE):
        for col in range(HASH_SIZE):
            left = pixels[row * (HASH_SIZE + 1) + col]
            right = pixels[row * (HASH_SIZE + 1) + col + 1]
            bits.append(left > right)
    return _bits_to_int(bits)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def colour_signature(img):
    """Mean RGB. Greyscale hashing is colour-blind: a red bag and a blue bag of the
    same shape hash identically, so colour is checked separately."""
    small = img.convert("RGB").resize((16, 16), Image.LANCZOS)
    pixels = list(small.getdata())
    n = len(pixels)
    return (sum(p[0] for p in pixels) / n,
            sum(p[1] for p in pixels) / n,
            sum(p[2] for p in pixels) / n)


def colour_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


@dataclass
class Item:
    path: str
    ahash: int
    dhash: int
    colour: tuple


@dataclass
class Group:
    members: list[str] = field(default_factory=list)


def scan(folder: Path) -> list[Item]:
    items: list[Item] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        try:
            with Image.open(path) as img:
                items.append(Item(str(path), average_hash(img), difference_hash(img),
                                  colour_signature(img)))
        except Exception as exc:
            print(f"skip {path}: {exc}")
    return items


def group_duplicates(items, threshold, colour_threshold=COLOUR_THRESHOLD):
    """Union-find over pairs closer than the threshold on both hashes."""
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if (hamming(items[i].ahash, items[j].ahash) <= threshold
                    and hamming(items[i].dhash, items[j].dhash) <= threshold
                    and colour_distance(items[i].colour, items[j].colour) <= colour_threshold):
                union(i, j)

    buckets: dict[int, Group] = {}
    for idx, item in enumerate(items):
        buckets.setdefault(find(idx), Group()).members.append(item.path)
    return [g for g in buckets.values() if len(g.members) > 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Group near-duplicate images in a folder.")
    parser.add_argument("folder", help="folder of images")
    parser.add_argument("-t", "--threshold", type=int, default=DEFAULT_THRESHOLD,
                        help="max Hamming distance to call two images duplicates (default 6)")
    parser.add_argument("-c", "--colour-threshold", type=float, default=COLOUR_THRESHOLD,
                        help="max mean-RGB distance to call two images duplicates (default 40)")
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()

    items = scan(Path(args.folder))
    groups = group_duplicates(items, args.threshold, args.colour_threshold)

    if args.json:
        print(json.dumps({"scanned": len(items), "groups": [g.members for g in groups]},
                         ensure_ascii=False, indent=2))
        return

    print(f"scanned {len(items)} images, found {len(groups)} duplicate groups")
    for n, group in enumerate(groups, 1):
        print(f"\ngroup {n} ({len(group.members)} images)")
        for member in group.members:
            print(f"  {member}")


if __name__ == "__main__":
    main()
