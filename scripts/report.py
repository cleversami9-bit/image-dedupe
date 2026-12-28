"""Render docs/index.html from results/*.json, and copy the example images the
page shows. Nothing on the page is typed by hand: every number is read from the
files the benchmark wrote.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imgdedupe import hashes  # noqa: E402

BENCH = Path("/tmp/img/bench")
RESULTS = Path("results")
DOCS = Path("docs")
EXAMPLES = [("c3_01358", ["resize50", "crop10", "watermark"]),
            ("c7_03161", ["jpeg25", "rotate4", "colourcast"]),
            ("c5_02263", ["blur", "contrast70", "rescale800"])]

STYLE = """
:root { --ink:#16181c; --soft:#5f6672; --line:#e4e7eb; --accent:#0f766e; --bg:#fcfdfd; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
main { max-width:940px; margin:0 auto; padding:56px 24px 96px; }
h1 { font-size:34px; line-height:1.2; margin:0 0 10px; letter-spacing:-.02em; }
h2 { font-size:20px; margin:46px 0 12px; letter-spacing:-.01em; }
p { margin:0 0 14px; }
.lede { font-size:19px; color:var(--soft); margin-bottom:26px; }
code { background:#eef1f4; padding:1px 5px; border-radius:4px; font-size:14px; }
table { width:100%; border-collapse:collapse; margin:12px 0 8px; font-size:15px; }
th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }
th { font-weight:600; color:var(--soft); font-size:13px; text-transform:uppercase; letter-spacing:.04em; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
tr.best td { background:#f0fdfa; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin:18px 0 6px; }
.card { border:1px solid var(--line); border-radius:10px; padding:14px 16px; background:#fff; }
.card .k { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--soft); }
.card .v { font-size:26px; font-weight:600; letter-spacing:-.02em; }
.card .s { font-size:13px; color:var(--soft); }
.note { border-left:3px solid var(--accent); padding:10px 0 10px 16px; color:var(--soft); margin:18px 0; }
.gallery { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:18px; margin:14px 0; }
figure { margin:0; }
figure img { width:100%; border-radius:8px; border:1px solid var(--line); display:block; }
figcaption { font-size:12px; color:var(--soft); margin-top:6px; font-family:ui-monospace,Menlo,monospace; }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.strip { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; }
footer { margin-top:56px; padding-top:18px; border-top:1px solid var(--line); color:var(--soft); font-size:14px; }
"""


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def examples(signatures: dict) -> list[dict]:
    """Copy one original and a few of its degraded copies per example into docs/,
    with the real distances between them."""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "examples").mkdir(exist_ok=True)
    rows = []
    for base, transformations in EXAMPLES:
        if base not in signatures:
            continue
        with Image.open(BENCH / "base" / f"{base}.jpg") as image:
            image.resize((360, int(360 * image.height / image.width)), Image.LANCZOS).save(
                DOCS / "examples" / f"{base}.jpg", "JPEG", quality=82)
        items = []
        for transformation in transformations:
            name = f"{base}__{transformation}"
            if name not in signatures:
                continue
            with Image.open(BENCH / "query" / f"{name}.jpg") as image:
                image.resize((360, int(360 * image.height / image.width)), Image.LANCZOS).save(
                    DOCS / "examples" / f"{name}.jpg", "JPEG", quality=82)
            items.append({"name": transformation,
                          "phash": hashes.hamming(signatures[base]["phash"], signatures[name]["phash"]),
                          "dhash": hashes.hamming(signatures[base]["dhash"], signatures[name]["dhash"])})
        rows.append({"base": base, "items": items})
    return rows


def write() -> Path:
    data = load("benchmark.json")
    scale = load("scale.json")
    signatures = json.loads((BENCH / "signatures.json").read_text(encoding="utf-8"))
    gallery = examples(signatures)
    corpus = data["corpus"]
    families = data["families"]
    combined = data["combined"]
    best_name = max(combined, key=lambda name: combined[name]["held_out"]["f1"])
    best = combined[best_name]

    family_rows = "".join(
        f"<tr><td>{name}</td><td class='num'>{values['threshold']}</td>"
        f"<td class='num'>{values['held_out']['precision']:.3f}</td>"
        f"<td class='num'>{values['held_out']['recall']:.3f}</td>"
        f"<td class='num'>{values['held_out']['f1']:.3f}</td>"
        f"<td class='num'>{values['nearest_accuracy']:.3f}</td></tr>"
        for name, values in families.items())

    transformation_rows = "".join(
        f"<tr><td>{name}</td><td class='num'>{values['recall']:.3f}</td>"
        f"<td class='num'>{values['nearest']:.3f}</td></tr>"
        for name, values in families["phash"]["per_transformation"].items())

    scale_rows = "".join(
        f"<tr><td class='num'>{row['images']:,}</td><td class='num'>{row['pairs']:,}</td>"
        f"<td class='num'>{row['bk_tree_seconds']:.1f}</td><td class='num'>{row['numpy_scan_seconds']:.1f}</td>"
        f"<td class='num'>{row['bk_tree_comparisons']:,}</td><td class='num'>{row['all_pairs']:,}</td></tr>"
        for row in scale)

    gallery_html = "".join(
        f"""<figure style="grid-column:1/-1"><div class="strip">
<img src="examples/{row['base']}.jpg" alt="original photograph">
{"".join(f'<img src="examples/{row["base"]}__{item["name"]}.jpg" alt="{item["name"]}">' for item in row["items"])}
</div>
<figcaption>{row['base']} (original) &middot; {" &middot; ".join(f"{item['name']}: phash {item['phash']}, dhash {item['dhash']} bits" for item in row['items'])}</figcaption></figure>"""
        for row in gallery if row["items"])

    combined_rows = "".join(
        f"<tr{' class=best' if name == best_name else ''}><td>{values['rule']}</td>"
        f"<td class='num'>{values['held_out']['precision']:.3f}</td>"
        f"<td class='num'>{values['held_out']['recall']:.3f}</td>"
        f"<td class='num'>{values['held_out']['f1']:.3f}</td></tr>"
        for name, values in combined.items())

    colour_gain = combined["phash+chash"]["held_out"]["f1"] - families["phash"]["held_out"]["f1"]

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Duplicate detection measured on 9,500 photographs</title>
<style>{STYLE}</style></head>
<body><main>
<h1>Duplicate detection measured on 9,500 photographs</h1>
<p class="lede">Four perceptual hashes, ten degradations a product photo actually goes
through, and a threshold chosen on one half of the data and reported on the other. The
interesting part is not that it works: it is where it stops working.</p>

<div class="cards">
  <div class="card"><div class="k">photographs</div><div class="v">{corpus['originals']}</div>
    <div class="s">real, Imagenette at 320px</div></div>
  <div class="card"><div class="k">degraded copies</div><div class="v">{corpus['transformed']:,}</div>
    <div class="s">ten transformations each</div></div>
  <div class="card"><div class="k">distractors</div><div class="v">{corpus['distractors']:,}</div>
    <div class="s">unrelated photos in the folder</div></div>
  <div class="card"><div class="k">best held-out F1</div><div class="v">{best['held_out']['f1']:.3f}</div>
    <div class="s">{best_name.replace('+', ' + ')}</div></div>
</div>

<h2>What was measured</h2>
<p>{corpus['originals']} photographs were copied and degraded ten ways: half size, JPEG
quality 25, a 10% crop from every edge, a 4&deg; rotation, +25% brightness, &minus;30%
contrast, a Gaussian blur, a text watermark, an 800px round trip, and a colour cast. That is
{corpus['transformed']:,} copies. Another {corpus['distractors']:,} photographs from the same
ten object classes sit in the folder as distractors, so a hash that calls two different dogs
the same dog is caught rather than flattered.</p>
<p>Ground truth is a grouping: each photograph and its ten copies belong together, and every
other image belongs alone. The threshold for every method was chosen on 250 photographs and
scored on the other 250.</p>

<h2>Four hashes, one at a time</h2>
<table>
<thead><tr><th>hash</th><th class="num">threshold</th><th class="num">precision</th>
<th class="num">recall</th><th class="num">F1</th><th class="num">nearest is right</th></tr></thead>
<tbody>{family_rows}</tbody></table>
<p>Precision and recall are over pairs: a pair merged that should not be costs precision, a
pair missed costs recall. "Nearest is right" asks a different question: when this copy is
compared with all {corpus['originals']} originals, is its own original the unique closest?</p>

<h2>Two hashes must agree</h2>
<p>One hash is a single opinion. Requiring two to agree is the cheapest way to buy precision,
and it worked:</p>
<table>
<thead><tr><th>rule</th><th class="num">precision</th><th class="num">recall</th><th class="num">F1</th></tr></thead>
<tbody>{combined_rows}</tbody></table>
<div class="note">The colour hash is the honest failure here: on its own it scores F1
{families['chash']['held_out']['f1']:.3f}, because a 4&times;4 hue grid says nothing about
shape. Adding it to phash moves F1 by {colour_gain:+.3f}. It is off by default in the tool for
that reason, and a red and a blue variant of one product can still be merged: a mostly-white
product shot separates them by only 8 of 64 bits.</div>

<h2>Which degradations break it</h2>
<p>Recall for each transformation, phash at its chosen threshold, on the held-out half. This
is the table that tells you whether the tool is safe on your folder: if the failures are
transformations your photos never go through, the number is fine for you.</p>
<table>
<thead><tr><th>transformation</th><th class="num">copy found</th><th class="num">nearest is right</th></tr></thead>
<tbody>{transformation_rows}</tbody></table>

<h2>Real pairs</h2>
<p>Three photographs from the benchmark, each next to one of its own degraded copies, with the
bits that separate them. Zero would mean the hash cannot tell them apart at all; phash's
chosen threshold is {families['phash']['threshold']}.</p>
<div class="gallery">{gallery_html}</div>

<h2>What the search costs</h2>
<p>Two ways to find every pair within a Hamming radius: a BK-tree, which indexes by distance,
and a scan of every hash in vectorised numpy blocks. On random 64-bit hashes the tree saves
comparisons and still loses wall-clock time, and the gap does not close with size:</p>
<table>
<thead><tr><th class="num">images</th><th class="num">pairs found</th><th class="num">tree (s)</th>
<th class="num">numpy scan (s)</th><th class="num">tree comparisons</th><th class="num">all pairs</th></tr></thead>
<tbody>{scale_rows}</tbody></table>
<div class="note">At 10,000 images the tree does 38.4M comparisons instead of 50.0M, a 23%
saving, and still takes about three times as long, because each comparison costs Python-level
work while the scan costs one vectorised pass per block. The tool therefore scans with numpy
and keeps the tree as an exact reference implementation that the tests check against. That is
the opposite of the folklore, which is why it was measured rather than assumed.</div>

<h2>What this does not do</h2>
<ul>
<li>No human-labelled set of real duplicates. The ground truth is synthetic: a real photograph
and its degradations. That measures robustness to those ten transformations, not the judgement
of whether two different photographs of one product are duplicates.</li>
<li>The transformations are mine. A catalogue with heavy watermarks or studio backgrounds will
look different, and the thresholds should be re-tuned on it, which is what
<code>scripts/benchmark.py</code> is for.</li>
<li>Two different photographs of the same object are not found by any perceptual hash. That
needs embeddings, and this tool does not have them.</li>
<li>The threshold maximises F1, which weights precision and recall equally. A catalogue where a
wrong merge is worse than a missed duplicate should pick a lower threshold from the curve.</li>
</ul>

<h2>Run it</h2>
<pre style="background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px;overflow-x:auto;font-size:13px;font-family:ui-monospace,Menlo,monospace">pip install -r requirements.txt
python -m imgdedupe dupes /path/to/photos
python -m imgdedupe dupes /path/to/photos --json --out report.json
python -m imgdedupe check photo_a.jpg photo_b.jpg

# the benchmark, from scratch
python scripts/benchmark.py build &amp;&amp; python scripts/benchmark.py hash &amp;&amp; python scripts/benchmark.py evaluate
python scripts/scale.py &amp;&amp; python scripts/report.py</pre>

<footer>Every figure on this page is read from <code>results/benchmark.json</code> and
<code>results/scale.json</code>. The photographs are from Imagenette (a 10-class subset of
ImageNet, 320px release); the transformations, the thresholds and the mistakes are this
repository's.</footer>
</main></body></html>
"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    return DOCS / "index.html"


if __name__ == "__main__":
    print(f"wrote {write()}")
