"""The ten degradations a catalogue photo actually goes through, applied to a
real photograph so that the ground truth is exact by construction.

Every transformation keeps the image recognisable to a person and is something
that happens to product photos for a mundane reason: a thumbnail, a re-save, a
crop, a phone screenshot, a colour cast from a different camera. If a hash
cannot survive these, it cannot do the job it is sold for.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class Transformation:
    name: str
    description: str


TRANSFORMATIONS = [
    Transformation("resize50", "downscaled to 50%"),
    Transformation("jpeg25", "re-encoded at JPEG quality 25"),
    Transformation("crop10", "10% cropped from every edge"),
    Transformation("rotate4", "rotated 4 degrees"),
    Transformation("bright25", "brightness raised 25%"),
    Transformation("contrast70", "contrast lowered 30%"),
    Transformation("blur", "Gaussian blur, radius 1.5"),
    Transformation("watermark", "semi-transparent text watermark"),
    Transformation("rescale800", "upscaled to 800px then back, as a screenshot does"),
    Transformation("colourcast", "per-channel colour cast"),
]


def apply(image: Image.Image, name: str) -> Image.Image:
    width, height = image.size
    if name == "resize50":
        return image.resize((width // 2, height // 2), Image.LANCZOS)
    if name == "jpeg25":
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=25)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if name == "crop10":
        box = (int(width * 0.1), int(height * 0.1), int(width * 0.9), int(height * 0.9))
        return image.crop(box).resize((width, height), Image.LANCZOS)
    if name == "rotate4":
        return image.rotate(4, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if name == "bright25":
        return ImageEnhance.Brightness(image).enhance(1.25)
    if name == "contrast70":
        return ImageEnhance.Contrast(image).enhance(0.7)
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(1.5))
    if name == "watermark":
        copy = image.copy()
        draw = ImageDraw.Draw(copy, "RGBA")
        draw.text((width * 0.55, height * 0.88), "SAMPLE - NOT FOR USE", fill=(255, 255, 255, 170))
        return copy
    if name == "rescale800":
        big = image.resize((800, int(800 * height / width)), Image.BICUBIC)
        return big.resize((width, height), Image.LANCZOS)
    if name == "colourcast":
        channels = image.split()
        scales = (0.88, 1.0, 1.12)
        return Image.merge("RGB", [
            channel.point(lambda value, scale=scale: min(255, int(value * scale)))
            for channel, scale in zip(channels, scales)])
    raise ValueError(f"unknown transformation {name!r}")


def build(pool: Path, out: Path, bases: int = 500, seed: int = 42) -> dict:
    """Copy `bases` photographs as the originals, apply every transformation to
    each, and keep the rest of the pool as distractors."""
    import json
    import random

    out.mkdir(parents=True, exist_ok=True)
    for folder in ("base", "query", "distractor"):
        (out / folder).mkdir(exist_ok=True)

    files = sorted(pool.glob("*.jpg"))
    rng = random.Random(seed)
    rng.shuffle(files)
    chosen, rest = files[:bases], files[bases:]

    truth = {}
    for path in chosen:
        image = Image.open(path).convert("RGB")
        name = path.stem
        image.save(out / "base" / f"{name}.jpg", "JPEG", quality=95)
        for transformation in TRANSFORMATIONS:
            target = f"{name}__{transformation.name}"
            apply(image, transformation.name).save(out / "query" / f"{target}.jpg", "JPEG", quality=95)
            truth[target] = name
    for path in rest:
        image = Image.open(path).convert("RGB")
        image.save(out / "distractor" / f"{path.stem}.jpg", "JPEG", quality=95)

    payload = {"bases": [path.stem for path in chosen], "truth": truth,
               "transformations": [t.name for t in TRANSFORMATIONS],
               "distractors": len(rest)}
    (out / "truth.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload
