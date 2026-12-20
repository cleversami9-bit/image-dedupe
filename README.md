# Image Dedupe (perceptual hashing)

Finds near-duplicate images in a folder: the same product shot twice, a resized
copy, a re-saved file. Built for a handmade-product catalogue where duplicates
quietly bloat the site and confuse buyers.

## How it works

Each image gets two 64-bit perceptual hashes:

- **average hash**: resize to 8x8 greyscale, set each bit by comparing the pixel
  to the mean. Cheap, catches overall similarity.
- **difference hash**: compare each pixel with its right neighbour. Catches
  gradient structure, so it survives brightness and resize changes that fool the
  average hash alone.

Two images are duplicates when **both** hashes are within a Hamming threshold
(default 6 of 64 bits) **and** their mean RGB is within a colour threshold
(default 40). Matches are merged with union-find, so a chain (a~b, b~c) becomes
one group instead of pairs.

## The bug the test caught

The first version compared hashes only, and `test_dedupe.py` failed immediately: a
red circle and a blue circle were grouped as duplicates. Greyscale hashing is
colour-blind, and in a product catalogue a colour variant is a different product,
not a duplicate. The fix was a third check on the mean RGB signature. The test now
covers it: identical, resized and re-coloured images must not collapse together.

## Run it

```bash
pip install -r requirements.txt
python dedupe.py /path/to/photos
python dedupe.py /path/to/photos --json
python test_dedupe.py
```

## Why two hashes

Average hash alone groups images with the same overall brightness; difference
hash alone is noisier on flat backgrounds. Requiring both to agree cut the false
positives on a catalogue with a lot of white background.

## Limits

- Perceptual hashing finds near-identical images, not "same product, different
  angle". For that you need embeddings, not hashes.
- Aggressive crops or heavy watermarks can defeat it.
- The threshold is a judgement call: lower is stricter. 6 worked for product
  photos; a library with lots of texture may need 4.

## Next steps

1. A `--report` mode printing the Hamming distance for every candidate pair, so
   the threshold is chosen from data instead of by feel.
2. A CLIP-embedding path for same-product-different-angle matching.
3. An upload check that refuses a duplicate before it reaches the site.
