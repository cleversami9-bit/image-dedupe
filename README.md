# image-dedupe

Find near-duplicate photographs in a folder with perceptual hashing, and know how well it
works before you trust it: four hashes measured on 9,500 real photographs, ten degradations,
a threshold picked on half the data and reported on the other half.

Live page with the numbers, the per-transformation failures and real example pairs:
**https://cleversami9-bit.github.io/image-dedupe/**

## The measurement

500 photographs from Imagenette (320px), each degraded ten ways: half size, JPEG quality 25,
a 10% crop from every edge, a 4° rotation, +25% brightness, −30% contrast, a Gaussian blur, a
text watermark, an 800px round trip, and a colour cast. That is 5,000 copies. 4,000 further
photographs from the same ten object classes are in the folder as distractors, so a hash that
calls two different dogs the same dog gets caught.

| hash | threshold | precision | recall | F1 | nearest original is uniquely right |
| --- | --- | --- | --- | --- | --- |
| ahash | 5 | 0.739 | 0.749 | 0.744 | 0.964 |
| dhash | 12 | 0.826 | 0.781 | 0.803 | 0.949 |
| phash | 14 | 0.856 | 0.809 | 0.832 | 0.946 |
| chash | 2 | 0.185 | 0.473 | 0.266 | 0.842 |

Requiring two hashes to agree is what the tool ships with:

| rule | precision | recall | F1 |
| --- | --- | --- | --- |
| phash ≤ 18 and dhash ≤ 17 | 0.876 | 0.828 | **0.851** |
| phash ≤ 14 and chash ≤ 22 | 0.871 | 0.805 | 0.836 |

Recall per degradation, phash at its chosen threshold, held-out half:

| transformation | copy found | nearest is right |
| --- | --- | --- |
| resize50 | 1.000 | 1.000 |
| jpeg25 | 1.000 | 1.000 |
| crop10 | 0.160 | 0.488 |
| rotate4 | 0.828 | 0.968 |
| bright25 | 1.000 | 1.000 |
| contrast70 | 1.000 | 1.000 |
| blur | 1.000 | 1.000 |
| watermark | 1.000 | 1.000 |
| rescale800 | 1.000 | 1.000 |
| colourcast | 1.000 | 1.000 |

A 10% crop is the one that breaks it: it changes what is inside the frame, and a 64-bit hash
of the frame's low frequencies has nowhere to hide that. If your duplicates are crops, this
tool will miss most of them, and the page says so instead of quoting the average.

## Use

```bash
pip install -r requirements.txt
python -m imgdedupe dupes /path/to/photos
python -m imgdedupe dupes /path/to/photos --json --out report.json
python -m imgdedupe check photo_a.jpg photo_b.jpg
```

```
500 images, 4 duplicate groups, 4 files that could go, 2.2s
  2 files: c0_00144.jpg, c2_01339.jpg
  2 files: c1_00553.jpg, c2_00934.jpg
  2 files: c8_03773.jpg, c9_04287.jpg
  2 files: c8_03974.jpg, c9_04248.jpg
```

Those four groups on 500 *distinct* photographs are false merges: 0.8% of the folder, which is
the precision number above showing up in practice.

## What is in the box

```
imgdedupe/hashes.py    ahash, dhash, phash (DCT), chash, and the Hamming distance
imgdedupe/index.py     BK-tree, brute force, and union-find grouping
imgdedupe/evaluate.py  pair precision/recall/F1, per-transformation recall, nearest accuracy
imgdedupe/bench.py     the ten degradations
imgdedupe/cli.py       dupes, hashes, check
scripts/benchmark.py   build the corpus, hash it, score it
scripts/scale.py       BK-tree versus a vectorised numpy scan at three sizes
scripts/report.py      renders docs/index.html from results/
tests/                 34 tests
```

## The search, measured rather than assumed

The folklore is that a BK-tree beats a scan. On 64-bit hashes with a radius of 10 it does not:

| images | tree | numpy scan | tree comparisons | all pairs |
| --- | --- | --- | --- | --- |
| 2,000 | 0.4 s | 0.1 s | 1,645,827 | 1,999,000 |
| 5,000 | 2.1 s | 0.7 s | 9,871,135 | 12,497,500 |
| 10,000 | 9.0 s | 2.6 s | 38,392,947 | 49,995,000 |

At 10,000 images the tree saves 23% of the comparisons and still takes three times as long,
because each comparison is Python-level work while the scan is one vectorised pass. The CLI
scans with numpy. The tree stays as an exact reference implementation: the tests assert that
it returns the same pairs as brute force on random data, so the two check each other.

## What this does not do

- No human-labelled set of real duplicates. The ground truth is a real photograph and its
  degradations, which measures robustness to those ten transformations, not the judgement of
  whether two different photographs of one product are duplicates.
- Two different photographs of the same object are not found by any perceptual hash. That
  needs embeddings.
- The colour hash is weak on its own (F1 0.266) and adds +0.004 to phash, so it is off by
  default. A red and a blue variant of one product can still be merged: on a mostly-white
  product shot the two differ by 8 of 64 bits.
- The threshold maximises F1, which weights the two errors equally. A catalogue where a wrong
  merge is worse than a missed duplicate should choose a lower threshold from the curve in
  `results/benchmark.json`.

## Reproduce

```bash
pip install -r requirements.txt          # Pillow, numpy, scipy, pytest
python -m pytest -q

python scripts/benchmark.py build        # needs the Imagenette 320px parquet in /tmp/img
python scripts/benchmark.py hash
python scripts/benchmark.py evaluate
python scripts/scale.py
python scripts/report.py
```

Data: Imagenette 320px (`frgfm/imagenette` on Hugging Face), a 10-class subset of ImageNet.
