"""Sanity test: identical, resized and unrelated images must land where expected."""
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from dedupe import group_duplicates, scan


def make_image(path: Path, colour: tuple[int, int, int], shape: str = "circle") -> None:
    img = Image.new("RGB", (320, 240), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    if shape == "circle":
        draw.ellipse((80, 40, 240, 200), fill=colour)
    else:
        draw.rectangle((40, 60, 280, 180), fill=colour)
    img.save(path)


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        make_image(tmp / "a.jpg", (200, 30, 30))
        make_image(tmp / "b.jpg", (200, 30, 30))
        Image.open(tmp / "a.jpg").resize((160, 120)).save(tmp / "c.jpg")
        make_image(tmp / "d.jpg", (30, 30, 200))
        make_image(tmp / "e.jpg", (30, 200, 30), shape="square")

        items = scan(tmp)
        groups = group_duplicates(items, threshold=6)
        grouped = sorted(sorted(Path(p).name for p in g.members) for g in groups)
        print("groups:", grouped)

        expected = [["a.jpg", "b.jpg", "c.jpg"]]
        assert grouped == expected, f"expected {expected}, got {grouped}"
        print("PASS: identical and resized copies grouped, different images kept apart")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
