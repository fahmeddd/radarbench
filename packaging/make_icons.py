"""Make the Studio app icons from Blip's head sprite (run by hand when the sprite changes; needs Pillow).

    python packaging/make_icons.py

Why three files: each operating system wants its own icon format.

* Windows: ``.ico`` - one file holding several sizes (16 px for lists up to 256 px for large tiles).
* macOS: ``.icns`` - the same idea, Apple's format (sizes up to 1024 px for Retina screens).
* Linux: a plain ``.png`` (256 px) named in the AppImage's ``.desktop`` file.

Blip is pixel art: every "pixel" of the drawing is a 4 x 4 block in ``blip_head.png``. Enlarging uses
nearest-neighbour (each block stays a crisp square); shrinking below the drawing's own size uses a
smooth filter, which keeps the shape readable at 16-48 px.
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "radarbench" / "studio" / "assets" / "blip_head.png"
OUT = Path(__file__).resolve().parent / "icons"
NAME = "radarbench_studio"


def square(size: int) -> Image.Image:
    """Blip's head centred on a transparent ``size`` x ``size`` square, with a small margin."""
    head = Image.open(SRC).convert("RGBA")
    head = head.crop(head.getbbox())                      # drop the empty border
    target = int(size * 0.92)
    scale = target / max(head.size)
    if scale >= 1:
        k = max(1, int(scale))                            # whole-number enlargement: crisp pixels
        head = head.resize((head.width * k, head.height * k), Image.NEAREST)
        if max(head.size) < target:                       # finish with a small smooth step if needed
            f = target / max(head.size)
            head = head.resize((round(head.width * f), round(head.height * f)), Image.NEAREST)
    else:
        head = head.resize((max(1, round(head.width * scale)), max(1, round(head.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(head, ((size - head.width) // 2, (size - head.height) // 2))
    return canvas


def main() -> None:
    OUT.mkdir(exist_ok=True)
    big = square(1024)
    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    square(256).save(OUT / f"{NAME}.ico", format="ICO", sizes=[(s, s) for s in ico_sizes],
                     append_images=[square(s) for s in ico_sizes])
    big.save(OUT / f"{NAME}.icns", format="ICNS")
    square(256).save(OUT / f"{NAME}.png", optimize=True)
    for p in sorted(OUT.iterdir()):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
