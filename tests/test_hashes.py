"""Hash behaviour on images whose difference is known, because a hash that cannot
tell these apart cannot do the job."""

import io

import pytest
from PIL import Image, ImageDraw, ImageEnhance

from imgdedupe import hashes


def drawing(seed: int = 0, colour=(30, 90, 160), size=(240, 180)) -> Image.Image:
    image = Image.new("RGB", size, (245, 245, 240))
    draw = ImageDraw.Draw(image)
    for step in range(6):
        left = 20 + step * 25 + seed
        draw.rectangle([left, 20 + step * 12, left + 70, 140 - step * 8],
                       fill=((colour[0] + step * 20) % 255, colour[1], colour[2]))
    draw.ellipse([120, 40, 200, 120], fill=(220, 60, 40))
    return image


def resaved(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


@pytest.mark.parametrize("name", list(hashes.HASHES))
def test_an_image_is_zero_bits_from_itself(name):
    image = drawing()
    assert hashes.HASHES[name](image) ^ hashes.HASHES[name](image) == 0


@pytest.mark.parametrize("name", ["ahash", "dhash", "phash"])
def test_a_half_size_copy_stays_close(name):
    image = drawing()
    smaller = image.resize((120, 90), Image.LANCZOS)
    distance = hashes.hamming(hashes.HASHES[name](image), hashes.HASHES[name](smaller))
    assert distance <= 8, f"{name} drifted {distance} bits on a plain resize"


def test_a_brightness_scale_does_not_move_ahash_at_all():
    # the threshold is the image's own mean, so scaling every pixel leaves the
    # comparison unchanged; this is a property of the definition, not luck
    image = drawing()
    brighter = ImageEnhance.Brightness(image).enhance(1.4)
    assert hashes.hamming(hashes.average_hash(image), hashes.average_hash(brighter)) == 0


def test_dhash_moves_a_little_under_a_brightness_scale():
    image = drawing()
    brighter = ImageEnhance.Brightness(image).enhance(1.4)
    assert 0 < hashes.hamming(hashes.difference_hash(image), hashes.difference_hash(brighter)) <= 12


def test_colour_hash_separates_a_red_copy_from_a_blue_one():
    # 8 bits on a mostly-white product shot: the background is unsaturated in both
    # and contributes nothing, which is the honest measure of how much a colour
    # variant is told apart, and why the colour check is not on by default
    red, blue = drawing(colour=(180, 40, 40)), drawing(colour=(40, 40, 180))
    assert hashes.hamming(hashes.colour_hash(red), hashes.colour_hash(blue)) >= 8


def test_greyscale_hashes_are_blind_to_that_colour_change():
    red, blue = drawing(colour=(180, 40, 40)), drawing(colour=(40, 40, 180))
    # this is the whole reason chash exists: the two shapes are identical
    assert hashes.hamming(hashes.perceptual_hash(red), hashes.perceptual_hash(blue)) <= 8


@pytest.mark.parametrize("name", list(hashes.HASHES))
def test_every_hash_fits_in_64_bits(name):
    value = hashes.HASHES[name](drawing())
    assert 0 <= value < 2 ** 64


def test_two_different_drawings_are_far_apart():
    first, second = drawing(seed=0), drawing(seed=60, colour=(60, 150, 70))
    assert hashes.hamming(hashes.perceptual_hash(first), hashes.perceptual_hash(second)) > 8


def test_hamming_counts_bits():
    assert hashes.hamming(0, 0) == 0
    assert hashes.hamming(0b1011, 0b0000) == 3
    assert hashes.hamming(2 ** 64 - 1, 0) == 64


def test_a_jpeg_recompression_stays_close_for_phash():
    image = drawing()
    assert hashes.hamming(hashes.perceptual_hash(image),
                          hashes.perceptual_hash(resaved(image, 30))) <= 8
