"""Tests of the parts that need no model: the edge maths, the trim, saving, inputs and options.

python -m unittest discover -s tests
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cutout  # noqa: E402


def mask_of_pixels(mask):
    """A stand-in for the model: always answers with this mask (0 to 1)."""
    return lambda flat: Image.fromarray(np.rint(np.asarray(mask) * 255).astype(np.uint8), "L")


class Unmix(unittest.TestCase):
    def test_takes_the_white_out_of_a_soft_edge(self):
        # Pure red seen at half strength over white is (255, 128, 128).
        flat = np.full((1, 1, 3), (255, 128, 128), dtype=np.uint8)
        rgba = np.asarray(cutout.unmix(flat, np.full((1, 1), 0.5, dtype=np.float32)))
        self.assertEqual(tuple(rgba[0, 0]), (255, 1, 1, 128))

    def test_keeps_a_whole_pixel_as_it_is(self):
        flat = np.full((1, 1, 3), (250, 250, 250), dtype=np.uint8)
        rgba = np.asarray(cutout.unmix(flat, np.ones((1, 1), dtype=np.float32)))
        self.assertEqual(tuple(rgba[0, 0]), (250, 250, 250, 255))

    def test_drops_what_the_mask_barely_touches(self):
        flat = np.full((1, 1, 3), (200, 200, 200), dtype=np.uint8)
        rgba = np.asarray(cutout.unmix(flat, np.full((1, 1), cutout.EDGE / 2, dtype=np.float32)))
        self.assertEqual(rgba[0, 0, 3], 0)


class Cut(unittest.TestCase):
    def test_lays_a_transparent_picture_on_white_before_the_model_sees_it(self):
        seen = []
        src = Image.new("RGBA", (4, 4), (0, 0, 0, 0))

        def model(flat):
            seen.append(flat.getpixel((0, 0)))
            return Image.new("L", flat.size, 0)

        cutout.cut(src, model)
        self.assertEqual(seen, [(255, 255, 255)])

    def test_keeps_what_the_mask_keeps(self):
        src = Image.new("RGB", (4, 4), (255, 255, 255))
        src.putpixel((1, 2), (10, 20, 30))
        mask = np.zeros((4, 4))
        mask[2, 1] = 1
        im = cutout.cut(src, mask_of_pixels(mask))
        self.assertEqual(im.getpixel((1, 2)), (10, 20, 30, 255))
        self.assertEqual(im.getpixel((0, 0))[3], 0)


class Trim(unittest.TestCase):
    def test_centres_the_thing_in_a_square_with_its_margin(self):
        im = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        im.paste((255, 0, 0, 255), (20, 10, 100, 50))  # 80 x 40
        out = cutout.trim(im, 0, 0.1)
        self.assertEqual(out.size, (100, 100))  # 80 / (1 - 2 * 0.1)
        self.assertEqual(out.getchannel("A").getbbox(), (10, 30, 90, 70))

    def test_scales_to_the_size_asked(self):
        im = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
        im.paste((0, 0, 255, 255), (10, 10, 40, 40))
        self.assertEqual(cutout.trim(im, 64, 0.05).size, (64, 64))

    def test_says_so_when_nothing_is_left(self):
        with self.assertRaises(ValueError):
            cutout.trim(Image.new("RGBA", (10, 10), (0, 0, 0, 0)), 64, 0.05)


class Save(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        noise = np.random.default_rng(1).integers(0, 256, (384, 384, 4), dtype=np.uint8)
        noise[..., 3] = 255
        self.noise = Image.fromarray(noise, "RGBA")

    def test_lowers_the_webp_quality_while_the_file_is_too_big(self):
        path = os.path.join(self.folder.name, "a.webp")
        size, quality = cutout.save(self.noise, path, "webp", 90, 60, None)
        self.assertLess(quality, 90)
        self.assertTrue(size <= 60 * 1024 or quality == 55)

    def test_keeps_the_quality_with_no_limit(self):
        path = os.path.join(self.folder.name, "a.webp")
        self.assertEqual(cutout.save(self.noise, path, "webp", 90, 0, None)[1], 90)

    def test_keeps_the_xmp_note_in_webp(self):
        path = os.path.join(self.folder.name, "a.webp")
        xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><note>made on white</note></x:xmpmeta>'
        cutout.save(self.noise, path, "webp", 80, 0, xmp)
        with Image.open(path) as im:
            self.assertIn(b"made on white", cutout.xmp_of(im))

    def test_saves_png_as_it_is(self):
        path = os.path.join(self.folder.name, "a.png")
        self.assertIsNone(cutout.save(self.noise, path, "png", 80, 1, None)[1])
        with Image.open(path) as im:
            self.assertEqual(im.size, (384, 384))


class Options(unittest.TestCase):
    def test_a_folder_gives_its_pictures_in_name_order(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("b.webp", "a.PNG", "notes.txt", "c.jpg"):
                open(os.path.join(folder, name), "wb").close()
            names = [os.path.basename(p) for p in cutout.inputs([folder, "x.png"])]
        self.assertEqual(names, ["a.PNG", "b.webp", "c.jpg", "x.png"])

    def test_a_model_for_all_and_one_for_a_picture(self):
        model, per_name = cutout.pick_models(["isnet-general-use", "bird=birefnet-general-lite"])
        self.assertEqual(model, "isnet-general-use")
        self.assertEqual(per_name, {"bird": "birefnet-general-lite"})
        self.assertEqual(cutout.pick_models([]), (cutout.DEFAULT_MODEL, {}))

    def test_refuses_a_model_that_is_not_local(self):
        # rembg also offers cloud services and non-commercial weights; the tool does not.
        for name in ("withoutbg", "atlascloud", "bria-rmbg", "bird=withoutbg"):
            with self.assertRaises(ValueError):
                cutout.pick_models([name])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cutout.main(["x.png", "-o", "out", "--model", "withoutbg"])


if __name__ == "__main__":
    unittest.main()
