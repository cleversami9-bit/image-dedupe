"""Perceptual hashes, each one written out rather than called from a library.

Four hashes, because they fail differently:

  ahash   average hash: 8x8 greyscale, each bit is "brighter than the mean".
          Catches overall layout and nothing else. Because the threshold is the
          image's own mean, a global brightness scale does not move it at all;
          what moves it is a change to the layout, which is why it is the weakest
          of the three on the benchmark.
  dhash   difference hash: each bit is "brighter than the pixel to its right".
          Encodes gradient direction rather than brightness, so it holds up
          better than ahash on the benchmark, and it is noisier on flat
          backgrounds where there is no gradient to encode.
  phash   DCT hash: take the 32x32 greyscale DCT, keep the top-left 8x8
          coefficients (the low frequencies), threshold them at their median.
          The best of the three on the benchmark, and the slowest.
  chash   colour hash: a 4x4 grid of hue at two bits and a 4x4 grid of
          saturation at two bits. Greyscale hashes are colour-blind, so a red and
          a blue version of one shape hash identically; this is what tells them
          apart, and it is deliberately not a shape hash at all.

All four return a 64-bit integer, so one Hamming function compares any pair.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.fft import dct

SIZE = 8


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def _grey(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(image.convert("L").resize(size, Image.LANCZOS), dtype=np.float64)


def average_hash(image: Image.Image) -> int:
    pixels = _grey(image, (SIZE, SIZE))
    return _bits_to_int(pixels > pixels.mean())


def difference_hash(image: Image.Image) -> int:
    pixels = _grey(image, (SIZE + 1, SIZE))
    return _bits_to_int(pixels[:, 1:] > pixels[:, :-1])


def perceptual_hash(image: Image.Image, size: int = 32, keep: int = SIZE) -> int:
    pixels = _grey(image, (size, size))
    coefficients = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = coefficients[:keep, :keep].ravel()
    # the DC coefficient carries overall brightness, so it is excluded from the
    # median that becomes the threshold; that is what makes phash survive a
    # global brightness change
    threshold = np.median(low[1:])
    return _bits_to_int(low > threshold)


def colour_hash(image: Image.Image) -> int:
    """4x4 grid of hue at two bits and 4x4 of saturation at two bits: 16*2 + 16*2
    = 64 bits. Hue is circular, so it is thresholded coarsely; the point is to
    separate a red variant from a blue one, not to describe colour precisely."""
    small = image.convert("HSV").resize((4, 4), Image.LANCZOS)
    hsv = np.asarray(small, dtype=np.float64) / 255.0
    bits: list[bool] = []
    for channel in (0, 1):
        for value in hsv[:, :, channel].ravel():
            bits.extend([value > 0.25, value > 0.6])
    return _bits_to_int(np.array(bits))


HASHES = {
    "ahash": average_hash,
    "dhash": difference_hash,
    "phash": perceptual_hash,
    "chash": colour_hash,
}


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


@dataclass(frozen=True)
class Signature:
    path: str
    hashes: dict[str, int]

    def distance(self, other: "Signature", name: str) -> int:
        return hamming(self.hashes[name], other.hashes[name])


def signature(path: str, image: Image.Image, names: tuple[str, ...] = tuple(HASHES)) -> Signature:
    return Signature(path=path, hashes={name: HASHES[name](image) for name in names})
