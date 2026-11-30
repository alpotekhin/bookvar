#!/usr/bin/env python3
"""Check full original image bytes and decode every animation frame."""
from pathlib import Path
import hashlib
import json
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
specs = json.loads((Path(__file__).with_name("full-transformer-figures.json")).read_text())
historical = "gpt-2-transformer-xl-bert-3.png"
for s in specs:
    asset, source = ROOT/s["asset"], ROOT/s["source_asset"]
    assert asset.read_bytes() == source.read_bytes(), s["name"]
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == s["sha256"]
    page = ROOT/s["source_page_snapshot"]
    assert hashlib.sha256(page.read_bytes()).hexdigest() == s["source_page_sha256"]
    assert s["source_image_url"].split("jalammar.github.io")[-1] in page.read_text()
    assert "creativecommons.org/licenses/by-nc-sa/4.0/" in page.read_text()
    with Image.open(asset) as im:
        assert im.size == (s["width"], s["height"])
        assert im.n_frames == s["frames"]
        for frame in range(im.n_frames):
            im.seek(frame)
            im.load()
    print("PASS original and all frames:", s["name"], s["width"], s["height"], s["frames"])

# The former Alammar comparison figure is tracked for other chapters. This
# chapter replaced it with Figure 1 from the publisher's HTML edition.
assert len(specs) == 7 and sum(s["name"] == historical for s in specs) == 1
source = ROOT/"05 Источники/Originals/transformer-gpt-bridge-2026-11-10"
image = ROOT/"00 Учебник/Assets/Figures/curated/transformer-gpt-bridge-2026-11-10/vaswani-transformer-figure1.png"
assert image.read_bytes() == (source/"ModalNet-21.png").read_bytes()
assert hashlib.sha256(image.read_bytes()).hexdigest() == "56d69ccc192b90c3b93e5e285ff892f74753f970103939b40291945e106e9f79"
page = (source/"vaswani-v7.html").read_bytes()
assert hashlib.sha256(page).hexdigest() == "fe1288e9c6f8322156429ab44bf5ced203155f8ecc7ea9fe6cfd125872c72a3b"
assert b"ModalNet-21.png" in page and b"journalistic or scholarly works" in page
with Image.open(image) as im:
    assert im.size == (1520, 2239) and im.n_frames == 1
    im.load()
print("PASS exact Vaswani Figure 1 and attribution permission")
print("PASS current seven source figures, including every frame of the decoding animation")
