"""Draws the example pictures in examples/pictures: things painted on white, with a ground shadow.

Each one is a case where a colour threshold fails: a ball with white panels, an open book with
white pages, a snowman that is white all over. They are drawn in code so the repository carries
no art of anyone else. Run it again only to change them:

    python examples/make_samples.py
"""

import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 1024
SCALE = 2  # drawn twice as large, then scaled down for smooth edges
S = SIZE * SCALE
INK = (38, 34, 56)
SHADE = (0.80, 0.84, 0.94)  # the cool tone of a painted shadow side
LIGHT = np.array([-0.55, -0.6, 0.58])
HERE = os.path.dirname(os.path.abspath(__file__))


def canvas():
    return Image.new("RGB", (S, S), (255, 255, 255))


def ground_shadow(page, centre, width, height):
    """The pale painted shadow that the thing stands on: it must go."""
    layer = Image.new("L", (S, S), 0)
    x, y = centre
    ImageDraw.Draw(layer).ellipse(
        (x - width / 2, y - height / 2, x + width / 2, y + height / 2), 120
    )
    layer = layer.filter(ImageFilter.GaussianBlur(18 * SCALE))
    page.paste((190, 192, 206), mask=layer)


def ball_shading(page, centre, radius):
    """Cel shading of a sphere: the side away from the light gets the cool shade tone."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    nx, ny = (xx - centre[0]) / radius, (yy - centre[1]) / radius
    inside = nx * nx + ny * ny < 1
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    lit = (nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / np.linalg.norm(LIGHT)
    shade = inside & (lit < 0.3)
    pixels = np.asarray(page, dtype=np.float32)
    pixels[shade] *= np.array(SHADE, dtype=np.float32)
    return Image.fromarray(pixels.astype(np.uint8))


def polygon(centre, radius, sides, turn):
    x, y = centre
    return [
        (
            x + radius * math.cos(turn + i * 2 * math.pi / sides),
            y + radius * math.sin(turn + i * 2 * math.pi / sides),
        )
        for i in range(sides)
    ]


def ball():
    page = canvas()
    centre, r = (S / 2, S * 0.46), S * 0.30
    ground_shadow(page, (S / 2, centre[1] + r * 0.98), r * 1.7, r * 0.32)
    sphere = Image.new("RGB", (S, S), (255, 255, 255))
    draw = ImageDraw.Draw(sphere)
    turn = -math.pi / 2
    middle = polygon(centre, r * 0.32, 5, turn)
    draw.polygon(middle, INK)
    for i, corner in enumerate(middle):
        angle = turn + i * 2 * math.pi / 5
        far = (centre[0] + r * 0.86 * math.cos(angle), centre[1] + r * 0.86 * math.sin(angle))
        draw.line([corner, far], INK, width=7 * SCALE)
        draw.polygon(polygon(far, r * 0.3, 5, angle + math.pi), INK)
    sphere = ball_shading(sphere, centre, r)
    disc = Image.new("L", (S, S), 0)
    ImageDraw.Draw(disc).ellipse((centre[0] - r, centre[1] - r, centre[0] + r, centre[1] + r), 255)
    page.paste(sphere, mask=disc)
    draw = ImageDraw.Draw(page)
    draw.ellipse(
        (centre[0] - r, centre[1] - r, centre[0] + r, centre[1] + r), outline=INK, width=11 * SCALE
    )
    glint = (centre[0] - r * 0.5, centre[1] - r * 0.62)
    draw.ellipse(
        (glint[0] - r * 0.1, glint[1] - r * 0.06, glint[0] + r * 0.1, glint[1] + r * 0.06),
        (255, 255, 255),
    )
    return page


def page_edge(spine, end, top, sag, steps=40):
    """Points of a page's top or bottom edge, from the spine out, curving like an open page."""
    return [
        (spine + (end - spine) * t, top - sag * math.sin(math.pi * t) + sag * 0.6 * t)
        for t in np.linspace(0, 1, steps)
    ]


def paper(mid, reach):
    """A page painted the usual way: shaded by the spine, near white at its outer edge."""
    xx = np.abs(np.arange(S, dtype=np.float32) - mid) / (reach * 0.45)
    t = np.clip(xx, 0, 1)
    t = t * t * (3 - 2 * t)
    shade, white = np.array((214, 214, 230), np.float32), np.array((253, 252, 248), np.float32)
    row = shade + (white - shade) * t[:, None]
    return Image.fromarray(np.broadcast_to(row, (S, S, 3)).astype(np.uint8))


def book():
    page = canvas()
    mid, top, bottom, reach = S / 2, S * 0.30, S * 0.66, S * 0.36
    ground_shadow(page, (mid, bottom + S * 0.07), reach * 2.3, S * 0.08)
    draw = ImageDraw.Draw(page)
    for side in (-1, 1):
        end = mid + side * reach
        cover = page_edge(mid, end + side * S * 0.02, top + S * 0.03, S * 0.03)
        cover += page_edge(mid, end + side * S * 0.02, bottom + S * 0.06, S * 0.03)[::-1]
        draw.polygon(cover, (186, 58, 66), outline=INK, width=6 * SCALE)
        for k in range(3, 0, -1):  # the stack of pages under the top one
            lift = k * S * 0.008
            edge = (
                page_edge(mid, end, top + lift, S * 0.05)
                + page_edge(mid, end, bottom + lift, S * 0.05)[::-1]
            )
            draw.polygon(edge, (236, 232, 222), outline=INK, width=3 * SCALE)
        leaf = page_edge(mid, end, top, S * 0.05) + page_edge(mid, end, bottom, S * 0.05)[::-1]
        shape = Image.new("L", (S, S), 0)
        ImageDraw.Draw(shape).polygon(leaf, 255)
        page.paste(paper(mid, reach), mask=shape)
        draw.polygon(leaf, outline=INK, width=6 * SCALE)
        for row in range(9):  # lines of text
            y = top + S * 0.05 + row * (bottom - top - S * 0.1) / 8
            line = page_edge(mid + side * S * 0.04, end - side * S * 0.05, y, S * 0.045, 20)
            if row == 8:
                line = line[: len(line) // 2]
            draw.line(line, (176, 178, 196), width=5 * SCALE)
    draw.line([(mid, top - S * 0.01), (mid, bottom + S * 0.005)], INK, width=6 * SCALE)
    return page


def snowman():
    page = canvas()
    mid = S / 2
    balls = [(S * 0.70, S * 0.20), (S * 0.47, S * 0.15), (S * 0.27, S * 0.11)]  # centre y, radius
    ground_shadow(page, (mid, balls[0][0] + balls[0][1] * 0.95), S * 0.5, S * 0.07)
    draw = ImageDraw.Draw(page)
    for side in (-1, 1):  # stick arms behind the body
        start = (mid + side * balls[1][1] * 0.8, balls[1][0] - S * 0.02)
        hand = (mid + side * S * 0.34, balls[1][0] - S * 0.12)
        draw.line([start, hand], (112, 76, 52), width=9 * SCALE)
        twig = (hand[0] - side * S * 0.03, hand[1] - S * 0.05)
        draw.line(
            [(hand[0] - side * S * 0.05, hand[1] + S * 0.02), twig], (112, 76, 52), width=6 * SCALE
        )
    for y, r in balls:  # from the bottom up, so each ball covers the outline of the one below
        disc = Image.new("L", (S, S), 0)
        ImageDraw.Draw(disc).ellipse((mid - r, y - r, mid + r, y + r), 255)
        page.paste(ball_shading(canvas(), (mid, y), r), mask=disc)
        draw.ellipse((mid - r, y - r, mid + r, y + r), outline=INK, width=9 * SCALE)
    head_y, head_r = balls[2]
    scarf = [
        (mid - head_r * 1.05, head_y + head_r * 0.78),
        (mid + head_r * 1.05, head_y + head_r * 0.78),
        (mid + head_r * 0.95, head_y + head_r * 1.12),
        (mid - head_r * 0.95, head_y + head_r * 1.12),
    ]
    draw.polygon(scarf, (196, 54, 64), outline=INK, width=6 * SCALE)
    tail = [
        (mid + head_r * 0.45, head_y + head_r * 1.0),
        (mid + head_r * 0.85, head_y + head_r * 1.0),
    ]
    tail += [
        (mid + head_r * 0.95, head_y + head_r * 1.75),
        (mid + head_r * 0.6, head_y + head_r * 1.8),
    ]
    draw.polygon(tail, (196, 54, 64), outline=INK, width=6 * SCALE)
    brim = head_y - head_r * 0.82
    draw.rectangle(
        (mid - head_r * 0.95, brim - S * 0.02, mid + head_r * 0.95, brim + S * 0.01), INK
    )
    draw.rectangle((mid - head_r * 0.6, brim - S * 0.15, mid + head_r * 0.6, brim), INK)
    draw.rectangle(
        (mid - head_r * 0.6, brim - S * 0.04, mid + head_r * 0.6, brim - S * 0.015), (196, 54, 64)
    )
    for side in (-1, 1):
        eye = (mid + side * head_r * 0.36, head_y - head_r * 0.15)
        draw.ellipse(
            (eye[0] - S * 0.013, eye[1] - S * 0.013, eye[0] + S * 0.013, eye[1] + S * 0.013), INK
        )
    nose = [
        (mid, head_y + head_r * 0.05),
        (mid + head_r * 0.75, head_y + head_r * 0.22),
        (mid, head_y + head_r * 0.3),
    ]
    draw.polygon(nose, (240, 132, 48), outline=INK, width=4 * SCALE)
    for k in range(3):
        y = balls[1][0] - balls[1][1] * 0.45 + k * balls[1][1] * 0.45
        draw.ellipse((mid - S * 0.016, y - S * 0.016, mid + S * 0.016, y + S * 0.016), INK)
    return page


def main():
    out = os.path.join(HERE, "pictures")
    os.makedirs(out, exist_ok=True)
    for name, draw in (("ball", ball), ("book", book), ("snowman", snowman)):
        draw().resize((SIZE, SIZE), Image.LANCZOS).save(os.path.join(out, f"{name}.png"))
        print(f"{name}: {os.path.join(out, name)}.png")


if __name__ == "__main__":
    main()
