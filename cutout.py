"""Cuts objects out of pictures painted on a plain white ground, with a background-removal model.

Made for art generated on white (game icons, quiz pictures, sorting items): the model (BiRefNet by
default, through rembg) decides what is the thing, so a pale painted ground shadow goes and the
thing's own white parts (a book's pages, a ball's panels) stay. The white is then taken back out
of the soft edge, so the picture carries no pale fringe on a dark background. Everything runs
locally; nothing is sent anywhere.

    python cutout.py IN... -o OUT_DIR [options]
    python cutout.py IN... -o OUT_DIR --sheet sheet.png      (also a review sheet: cream and dark)
    python cutout.py art/apple.webp art/bird.webp -o out --model bird=birefnet-general-lite

IN is a picture or a folder of pictures (png, webp, jpg). Each result is OUT_DIR/<name>.<format>,
trimmed to what is drawn and centred in a square with an even margin (--no-trim keeps the
canvas). A picture's XMP metadata (such as an AI-generation note) is kept in WebP output.
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

# Models that run on this computer, with the licence of their weights. rembg knows more: cloud
# services (the picture would leave the computer) and weights for non-commercial use only. They
# are left out on purpose.
MODELS = {
    "birefnet-general": "BiRefNet general, MIT",
    "birefnet-general-lite": "BiRefNet general on Swin tiny, MIT",
    "birefnet-massive": "BiRefNet massive, MIT",
    "isnet-general-use": "IS-Net (DIS), Apache 2.0",
    "u2net": "U2-Net, Apache 2.0",
    "u2netp": "U2-Net small (5 MB, rough edges; for quick checks), Apache 2.0",
}
DEFAULT_MODEL = "birefnet-general"
EDGE = 0.04  # below this share of the mask a pixel is ground
PICTURES = (".png", ".webp", ".jpg", ".jpeg")
CREAM = (250, 243, 230)
DARK = (44, 38, 72)


def on_white(src):
    """The picture laid on a white ground, as RGB (a transparent picture gets its white back)."""
    flat = Image.new("RGBA", src.size, (255, 255, 255, 255))
    flat.alpha_composite(src.convert("RGBA"))
    return flat.convert("RGB")


def unmix(flat, mask, edge=EDGE):
    """RGBA from a picture on white and its mask (0 to 1), the white taken out of the soft edge.

    A pixel at the edge shows the thing's colour mixed with the white by the mask:
    seen = colour * a + 255 * (1 - a). Solving that for the colour leaves no pale fringe.
    """
    seen = np.asarray(flat, dtype=np.float32)
    a = mask[..., None]
    rgb = np.where(a > edge, (seen - 255.0 * (1 - a)) / np.maximum(a, 1e-3), seen)
    alpha = np.where(mask < edge, 0, mask * 255)
    rgba = np.dstack([np.clip(rgb, 0, 255), alpha])
    return Image.fromarray(np.rint(rgba).astype(np.uint8), "RGBA")


def cut(src, mask_of, edge=EDGE):
    """The picture cut from its white ground; mask_of(picture on white) gives the mask (L)."""
    flat = on_white(src)
    mask = np.asarray(mask_of(flat), dtype=np.float32) / 255.0
    return unmix(flat, mask, edge)


def model_mask(model):
    """A mask function backed by a rembg model, downloaded once on its first use."""
    import onnxruntime
    from rembg import new_session, remove

    # Without the memory arena BiRefNet holds about 8 GB however many pictures it cuts; with it,
    # the memory grew past 16 GB by the second picture.
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = new_session(model, sess_opts=options)
    return lambda flat: remove(flat, session=session, only_mask=True)


def trim(im, size, margin):
    """Crops to what is drawn and centres it in a square of size px with an even margin."""
    box = im.getchannel("A").point(lambda a: 255 if a > 10 else 0).getbbox()
    if box is None:
        raise ValueError("the model found nothing in the picture")
    part = im.crop(box)
    w, h = part.size
    side = int(round(max(w, h) / (1 - 2 * margin)))
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.alpha_composite(part, ((side - w) // 2, (side - h) // 2))
    return square.resize((size, size), Image.LANCZOS) if size else square


def xmp_of(image):
    data = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    return data.encode("utf-8") if isinstance(data, str) else data


def save(im, path, fmt, quality, max_kb, xmp):
    """Saves PNG as is, WebP lowering the quality by 5 (not below 55) while over max_kb."""
    if fmt == "png":
        im.save(path)
        return os.path.getsize(path), None
    extra = {"xmp": xmp} if xmp else {}
    q = quality
    while True:
        im.save(path, "WEBP", quality=q, method=6, **extra)
        size = os.path.getsize(path)
        if not max_kb or size <= max_kb * 1024 or q <= 55:
            return size, q
        q -= 5


def sheet(paths, out, cell=260):
    """Every result on a cream and on a dark card, side by side, with its name."""
    cols = min(4, len(paths))
    rows = (len(paths) + cols - 1) // cols
    w, h = cols * (2 * cell + 10), rows * (cell + 24)
    page = Image.new("RGB", (w, h), (120, 120, 120))
    draw = ImageDraw.Draw(page)
    for i, path in enumerate(paths):
        x, y = (i % cols) * (2 * cell + 10), (i // cols) * (cell + 24)
        im = Image.open(path).convert("RGBA").resize((cell - 8, cell - 8), Image.LANCZOS)
        for j, ground in enumerate((CREAM, DARK)):
            card = Image.new("RGBA", im.size, ground + (255,))
            card.alpha_composite(im)
            page.paste(card.convert("RGB"), (x + 4 + j * cell, y + 4))
        draw.text((x + 4, y + cell + 4), os.path.basename(path), fill=(255, 255, 255))
    page.save(out)


def inputs(items):
    """The pictures named, and the pictures of the folders named, in name order."""
    for item in items:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                if name.lower().endswith(PICTURES):
                    yield os.path.join(item, name)
        else:
            yield item


def pick_models(values):
    """--model values to (the model for every picture, {picture name: its own model})."""
    model, per_name = DEFAULT_MODEL, {}
    for value in values:
        name, _, chosen = value.rpartition("=")
        if chosen not in MODELS:
            raise ValueError(f"unknown model {chosen!r}; the models are: {', '.join(MODELS)}")
        if name:
            per_name[name] = chosen
        else:
            model = chosen
    return model, per_name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+", help="pictures or folders of pictures")
    p.add_argument("-o", "--out", required=True, help="folder for the results")
    p.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="[NAME=]MODEL",
        help=f"model for every picture, or NAME=MODEL for one (default {DEFAULT_MODEL}); "
        f"one of: {', '.join(MODELS)}",
    )
    p.add_argument("--format", choices=("webp", "png"), default="webp")
    p.add_argument("--size", type=int, default=512, help="side of the square result; 0 keeps it")
    p.add_argument("--margin", type=float, default=0.05, help="share of the side left empty")
    p.add_argument("--no-trim", action="store_true", help="keep the original canvas")
    p.add_argument("--quality", type=int, default=80, help="WebP quality to start from")
    p.add_argument("--max-kb", type=int, default=110, help="lower WebP quality while over; 0 off")
    p.add_argument("--edge", type=float, default=EDGE, help="mask share below which is ground")
    p.add_argument("--sheet", help="also write a review sheet (cream and dark) to this PNG")
    args = p.parse_args(argv)
    try:
        model, per_name = pick_models(args.model)
    except ValueError as error:
        p.error(str(error))

    os.makedirs(args.out, exist_ok=True)
    masks, done, failed = {}, [], 0
    for path in inputs(args.inputs):
        name = os.path.splitext(os.path.basename(path))[0]
        chosen = per_name.get(name, model)
        try:
            if chosen not in masks:
                masks[chosen] = model_mask(chosen)
            src = Image.open(path)
            im = cut(src, masks[chosen], args.edge)
            if not args.no_trim:
                im = trim(im, args.size, args.margin)
        except (OSError, ValueError) as error:
            print(f"{name}: skipped, {error}", file=sys.stderr)
            failed += 1
            continue
        target = os.path.join(args.out, f"{name}.{args.format}")
        size, q = save(im, target, args.format, args.quality, args.max_kb, xmp_of(src))
        print(f"{name}: {chosen}, {size // 1024} KB" + (f" q{q}" if q else ""))
        done.append(target)
    if args.sheet and done:
        sheet(done, args.sheet)
        print(f"sheet: {args.sheet}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
