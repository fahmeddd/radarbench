"""Draw the pictures of the tutorials: docs/img/tutorials/<tutorial>_<number>.png.

Each tutorial's code is run from top to bottom, together with the plotting code that is hidden in the page (between
``<!-- notebook-code`` and ``-->``) and shown in its notebook. Whatever that plotting code draws is saved. So a picture always
shows what the code on the page really gives.

    python scripts/make_tutorial_pictures.py            # all
    python scripts/make_tutorial_pictures.py 01 02      # only these
"""

import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img" / "tutorials"
BLOCK = re.compile(r"```python\n(.*?)```|<!-- notebook-code\n(.*?)\n-->", re.S)


def main(which) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for page in sorted((ROOT / "docs" / "tutorials").glob("[0-9]*.md")):
        if which and page.stem[:2] not in which:
            continue
        scope: dict = {"__name__": "__main__"}
        n, home = 0, os.getcwd()
        with tempfile.TemporaryDirectory() as work:
            os.chdir(work)
            try:
                text = page.read_text(encoding="utf-8")
                for shown, hidden in BLOCK.findall(text):
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(shown or hidden, page.name, "exec"), scope)
                    if hidden:
                        for k in plt.get_fignums():
                            n += 1
                            name = f"{page.stem[:2]}_{n}.png"
                            if name in text:  # a page can leave one out
                                plt.figure(k).savefig(OUT / name, dpi=110, bbox_inches="tight")
                    plt.close("all")
            finally:
                os.chdir(home)
        print(f"{page.stem}: {n}")


if __name__ == "__main__":
    main(sys.argv[1:])
