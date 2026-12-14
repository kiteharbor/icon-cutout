"""Draws the README picture: each example as painted, cut by a colour key, and cut by the tool.

    python cutout.py examples/pictures -o out
    python examples/compare.py out docs/compare.png

The colour key is the usual quick way: every pixel lighter than 235 in all three channels goes.
Both cuts are shown on a dark card, where a leftover shadow or a white rim shows.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cutout  # noqa: E402

PICTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")
CELL, GAP, HEAD = 300, 12, 48
COLUMNS = ("Painted on white", "Colour key (> 235)", "cutout")


def colour_key(src, limit=235):
    rgb = np.asarray(cutout.on_white(src))
    alpha = np.where((rgb > limit).all(axis=2), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def card(im, ground):
    tile = Image.new("RGBA", (CELL, CELL), ground + (255,))
    tile.alpha_composite(im.convert("RGBA").resize((CELL, CELL), Image.LANCZOS))
    return tile.convert("RGB")


def main(results, out):
    names = sorted(os.path.splitext(n)[0] for n in os.listdir(PICTURES) if n.endswith(".png"))
    width = len(COLUMNS) * CELL + (len(COLUMNS) + 1) * GAP
    page = Image.new("RGB", (width, HEAD + len(names) * (CELL + GAP)), (120, 120, 120))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=24)
    for i, title in enumerate(COLUMNS):
        x = GAP + i * (CELL + GAP) + CELL // 2
        draw.text((x, HEAD // 2), title, fill=(255, 255, 255), font=font, anchor="mm")
    for row, name in enumerate(names):
        y = HEAD + row * (CELL + GAP)
        with Image.open(os.path.join(PICTURES, f"{name}.png")) as src:
            keyed = cutout.trim(colour_key(src), 0, 0.05)
            painted = cutout.trim(colour_key(src, 250), 0, 0.05)  # the same crop, shadow and all
            tiles = [card(painted, (255, 255, 255)), card(keyed, cutout.DARK)]
        with Image.open(os.path.join(results, f"{name}.webp")) as done:
            tiles.append(card(done, cutout.DARK))
        for i, tile in enumerate(tiles):
            page.paste(tile, (GAP + i * (CELL + GAP), y))
    page.save(out)
    print(f"compare: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python examples/compare.py RESULTS_DIR OUT.png")
    main(sys.argv[1], sys.argv[2])
