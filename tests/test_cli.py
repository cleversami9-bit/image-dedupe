"""End to end on a folder built for the test: two copies of one image and one
different image."""

import json

from PIL import Image, ImageDraw

from imgdedupe import cli


def build(folder):
    image = Image.new("RGB", (200, 150), (250, 250, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle([30, 30, 120, 120], fill=(40, 90, 170))
    draw.ellipse([100, 40, 180, 120], fill=(200, 70, 50))
    image.save(folder / "one.jpg", "JPEG", quality=95)
    image.resize((100, 75), Image.LANCZOS).save(folder / "one_small.jpg", "JPEG", quality=95)

    other = Image.new("RGB", (200, 150), (20, 20, 20))
    ImageDraw.Draw(other).line([0, 0, 200, 150], fill=(255, 255, 255), width=8)
    other.save(folder / "two.jpg", "JPEG", quality=95)


def test_duplicates_are_grouped_and_distinct_images_are_not(tmp_path):
    build(tmp_path)
    signatures = cli.scan(tmp_path)
    assert len(signatures) == 3
    groups = cli.find_duplicates(signatures)
    names = [sorted(path.rsplit("/", 1)[-1] for path in group) for group in groups]
    assert names == [["one.jpg", "one_small.jpg"]]


def test_json_output_reports_what_could_be_deleted(tmp_path):
    build(tmp_path)
    out = tmp_path / "out.json"
    cli.main(["dupes", str(tmp_path), "--json", "--out", str(out)])
    payload = json.loads(out.read_text())
    assert payload["images"] == 3
    assert payload["reclaimable"] == 1


def test_scan_ignores_files_that_are_not_images(tmp_path):
    build(tmp_path)
    (tmp_path / "notes.txt").write_text("not an image")
    assert len(cli.scan(tmp_path)) == 3
