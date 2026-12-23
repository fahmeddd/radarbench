"""Derive Blip's Studio sprites from the brand mascot (run by hand; needs Pillow).

    python radarbench/studio/assets/_make_assets.py

The brand image docs/img/brand/radarbench_mascot.png is 46 x 35 "pixels" drawn as
24 x 24 screen-pixel blocks. We read the centre of every block back to the 46 x 35
grid, then enlarge by whole numbers with nearest-neighbour (no blur), so every pixel
stays a crisp square. Studio scales them further with Qt's FastTransformation.
"""

from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "docs" / "img" / "brand" / "radarbench_mascot.png"
CELL, W, H = 24, 46, 35
OX = 14  # x offset of the robot in the brand grid (oscilloscope "Scope" is on the left)
NAVY, CYAN = (10, 22, 40, 255), (62, 230, 255, 255)


def grid() -> Image.Image:
    big = Image.open(SRC).convert("RGBA")
    small = Image.new("RGBA", (W, H))
    for y in range(H):
        for x in range(W):
            small.putpixel((x, y), big.getpixel((x * CELL + CELL // 2, y * CELL + CELL // 2)))
    return small


def oops(img: Image.Image) -> Image.Image:
    """Same robot, worried face: squinting eyes and a small frown."""
    im = img.copy()
    for x0 in (OX + 10, OX + 17):  # eyes: drop the top row (squint)
        for x in range(x0, x0 + 3):
            im.putpixel((x, 13), NAVY)
    for x in range(OX + 13, OX + 17):  # mouth: move the line up one row ...
        im.putpixel((x, 17), NAVY)
        im.putpixel((x, 16), CYAN)
    for x in (OX + 12, OX + 17):  # ... and turn the corners down
        im.putpixel((x, 16), NAVY)
        im.putpixel((x, 17), CYAN)
    return im


def blink(img: Image.Image) -> Image.Image:
    """Eyes closed (one thin line) for the idle blink."""
    im = img.copy()
    for x0 in (OX + 10, OX + 17):
        for x in range(x0, x0 + 3):
            for y in (13, 14):
                im.putpixel((x, y), NAVY)
            im.putpixel((x, 15), CYAN)
    return im


def scope_wiggle(img: Image.Image) -> Image.Image:
    """Scope's trace with the echo spike moved: alternated with the normal frame it 'wiggles'."""
    im = img.copy()
    green = im.getpixel((2, 24))
    for x in range(2, 11):
        for y in range(21, 28):
            if im.getpixel((x, y))[:3] == green[:3]:
                im.putpixel((x, y), NAVY)
    trace = [24, 24, 24, 24, 24, 24, 22, 25, 24]
    for i, y in enumerate(trace):
        im.putpixel((2 + i, y), green)
    im.putpixel((8, 23), green)
    return im


def ping(img: Image.Image) -> Image.Image:
    """Antenna ping: the tip glows and the radar waves light up bright cyan."""
    im = img.copy()
    bright, light = (190, 252, 255, 255), (255, 196, 105, 255)
    for x in (OX + 14, OX + 15):
        im.putpixel((x, 2), light)
    for x, y in (
        (OX + 7, 2),
        (OX + 6, 3),
        (OX + 22, 2),
        (OX + 23, 3),
        (OX + 4, 1),
        (OX + 3, 2),
        (OX + 3, 3),
        (OX + 25, 1),
        (OX + 26, 2),
        (OX + 26, 3),
    ):
        im.putpixel((x, y), bright)
    return im


def hop(img: Image.Image) -> Image.Image:
    """Happy bounce: the robot (not Scope or the bench) one pixel higher."""
    im = img.copy()
    x0, x1 = OX + 1, W
    for y in range(1, 31):
        for x in range(x0, x1):
            im.putpixel((x, y - 1), img.getpixel((x, y)))
    for x in range(x0, x1):
        im.putpixel((x, 30), (0, 0, 0, 0))
    return im


def head(img: Image.Image) -> Image.Image:
    """Square icon: dish and head only."""
    im = img.copy()
    clear, ink = (0, 0, 0, 0), im.getpixel((OX + 8, 11))  # outline colour (dark navy)
    for y in range(8, 23):  # remove the raised arm and wrench beside the head
        for x in range(OX + 25, OX + 32):
            im.putpixel((x, y), clear)
    for y in range(13, 18):  # close the right ear's outline again
        im.putpixel((OX + 25, y), ink)
    im.putpixel((OX + 24, 20), clear)
    crop = im.crop((OX + 2, 0, OX + 28, 21))  # 26 x 21
    sq = Image.new("RGBA", (26, 26), (0, 0, 0, 0))
    sq.paste(crop, (0, 3))
    return sq


def main():
    base = grid()
    out = {
        "blip.png": base,
        "blip_oops.png": oops(base),
        "blip_blink.png": blink(base),
        "blip_scope.png": scope_wiggle(base),
        "blip_ping.png": ping(base),
        "blip_hop.png": hop(base),
        "blip_head.png": head(base),
    }
    for name, im in out.items():
        im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(HERE / name, optimize=True)
        print(HERE / name, im.width * 4, im.height * 4)


if __name__ == "__main__":
    main()
