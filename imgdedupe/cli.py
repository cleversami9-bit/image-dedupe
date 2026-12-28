"""dupes, hashes, check.

The thresholds below are the ones the benchmark picked on half the photographs and
confirmed on the other half: phash <= 18 and dhash <= 17. They are a starting
point, not a law: a catalogue with heavy watermarks needs a looser phash, one with
colour variants needs the colour check on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

from . import evaluate, hashes, index

PHASH_THRESHOLD = 18
DHASH_THRESHOLD = 17
COLOUR_THRESHOLD = 22


def scan(folder: Path) -> dict[str, dict[str, int]]:
    signatures: dict[str, dict[str, int]] = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}:
            continue
        try:
            with Image.open(path) as image:
                signatures[str(path)] = hashes.signature(str(path), image.convert("RGB")).hashes
        except (OSError, ValueError) as error:
            print(f"skipped {path}: {error}", file=sys.stderr)
    return signatures


def find_duplicates(signatures: dict[str, dict[str, int]],
                    phash_threshold: int = PHASH_THRESHOLD,
                    dhash_threshold: int = DHASH_THRESHOLD,
                    colour_threshold: int | None = None) -> list[list[str]]:
    """Two images are duplicates when phash and dhash both agree. The colour check
    is off by default because it costs a third comparison per pair and the
    benchmark showed it adds little once two greyscale hashes must agree."""
    names = list(signatures)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = signatures[names[i]], signatures[names[j]]
            if hashes.hamming(a["phash"], b["phash"]) > phash_threshold:
                continue
            if hashes.hamming(a["dhash"], b["dhash"]) > dhash_threshold:
                continue
            if colour_threshold is not None and hashes.hamming(a["chash"], b["chash"]) > colour_threshold:
                continue
            pairs.append((names[i], names[j], hashes.hamming(a["phash"], b["phash"])))
    return index.group(pairs, names)


def cmd_dupes(args) -> int:
    started = time.time()
    folder = Path(args.folder)
    signatures = scan(folder)
    groups = find_duplicates(signatures, args.phash, args.dhash, args.colour)
    payload = {
        "folder": str(folder),
        "images": len(signatures),
        "groups": len(groups),
        "duplicate_images": sum(len(group) for group in groups),
        "reclaimable": sum(len(group) - 1 for group in groups),
        "seconds": round(time.time() - started, 2),
        "thresholds": {"phash": args.phash, "dhash": args.dhash, "colour": args.colour},
        "detail": groups,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"{len(signatures):,} images, {len(groups):,} duplicate groups, "
              f"{payload['reclaimable']:,} files that could go, {payload['seconds']}s")
        for group in groups:
            print(f"  {len(group)} files: " + ", ".join(Path(name).name for name in group[:4])
                  + (" ..." if len(group) > 4 else ""))
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def cmd_hashes(args) -> int:
    signatures = scan(Path(args.folder))
    for name, values in signatures.items():
        print(json.dumps({"path": name, **{key: f"{value:016x}" for key, value in values.items()}}))
    return 0


def cmd_check(args) -> int:
    """Two files, one number per hash: the command to run when a pair is in doubt."""
    with Image.open(args.first) as first, Image.open(args.second) as second:
        a = hashes.signature(args.first, first.convert("RGB"))
        b = hashes.signature(args.second, second.convert("RGB"))
    distances = {name: a.distance(b, name) for name in a.hashes}
    verdict = ("duplicate" if distances["phash"] <= PHASH_THRESHOLD and distances["dhash"] <= DHASH_THRESHOLD
               else "different")
    print(json.dumps({"first": args.first, "second": args.second, "distances": distances, "verdict": verdict}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="imgdedupe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    dupes = sub.add_parser("dupes", help="find duplicate groups in a folder")
    dupes.add_argument("folder")
    dupes.add_argument("--phash", type=int, default=PHASH_THRESHOLD)
    dupes.add_argument("--dhash", type=int, default=DHASH_THRESHOLD)
    dupes.add_argument("--colour", type=int, default=None)
    dupes.add_argument("--json", action="store_true")
    dupes.add_argument("--out")
    dupes.set_defaults(func=cmd_dupes)

    listing = sub.add_parser("hashes", help="print the four hashes of every image")
    listing.add_argument("folder")
    listing.set_defaults(func=cmd_hashes)

    check = sub.add_parser("check", help="compare two images")
    check.add_argument("first")
    check.add_argument("second")
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
