#!/usr/bin/env python3
"""Build the Colab notebooks from the tutorial pages (docs/tutorials/*.md).

The tutorial markdown is the single source of truth. Each page becomes one
notebook, notebooks/<same name>.ipynb:

* prose          -> markdown cells (relative links rewritten to the docs site,
                    so they work on Colab);
* ```python      -> code cells, in the same order;
* ```text        -> a short "Expected output" markdown cell under its code cell
                    (what the page shows), so a reader can compare;
* hidden plots   -> code cells. A page may carry notebook-only plotting code
                    in an HTML comment, which the docs site does not show
                    (no code fence inside, so the site's Markdown leaves it alone):

                        <!-- notebook-code
                        import matplotlib.pyplot as plt
                        ...
                        -->

Blip, RadarBench's pixel robot, guides the reader. A tutorial page marks a
tip with a standard admonition carrying the extra class ``blip``:

    !!! tip blip "Blip's tip"
        Ping! One short idea, in plain words.

On the docs site (mkdocs-material, ``admonition`` extension) that is an
ordinary "tip" box; the ``blip`` class lets the site's CSS add Blip's face.
In the notebook it becomes a markdown cell with Blip's head beside a
speech-bubble box. The cell is plain HTML (a table, an image, inline styles,
no scripts), because Colab and Jupyter do not render Markdown inside HTML, so
the tip's inline Markdown (code, bold, italics, links) is converted here.

Two cells are added at the top: Blip's welcome (who Blip is, what the
tutorial teaches, how to run cells on Colab), and a cell that installs the
package when it is not already importable (Colab starts with an empty
environment). Notebooks are written with no outputs, to
keep the repository light; run them to see results.

Usage (from the repository folder):

    python notebooks/build_notebooks.py           # (re)write every notebook
    python notebooks/build_notebooks.py --check   # exit 1 if any notebook is out of date

Run it again after editing a tutorial, and after the package rename (the
install/import lines are taken from the tutorials' own ``import ... as orad``
line, so they follow the rename automatically).
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "docs" / "tutorials"
OUT = ROOT / "notebooks"
REPO = "fahmeddd/radarbench"
SITE = "https://fahmeddd.github.io/radarbench/"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/docs/"
INSTALL_SPEC = f"radarbench[plot] @ git+https://github.com/{REPO}"

# Either a fenced block (info string, body) or a hidden notebook-only code comment (body).
PICTURE = re.compile(r"^!\[.*\]\(\.\./img/tutorials/.*\)\n+", re.M)
FENCE = re.compile(r"```([^\n]*)\n(.*?)```|<!-- notebook-code\n(.*?)\n-->", re.S)
BADGE = re.compile(r"^\[!\[Open in Colab\]\([^)]*\)\]\([^)]*\)\s*\n", re.M)
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")

# Blip, the mascot. Images are loaded from the repository's raw files, so they work on Colab.
BLIP_TIP = re.compile(r'^!!! +tip +blip(?: +"([^"]*)")? *$')
BLIP_HEAD = "img/brand/blip_head.png"          # 26 x 26 sprite pixels, stored at 4x
BLIP_BODY = "img/brand/radarbench_mascot.png"  # 46 x 35 sprite pixels, stored at 24x
BLIP_HEAD_URL = RAW + BLIP_HEAD
BLIP_BODY_URL = RAW + BLIP_BODY
CYAN, ORANGE = "#3ee6ff", "#ff7a2a"
LEARN = re.compile(r"^\*\*What you will learn:\*\*\s+(.*?)\n\s*\n", re.M | re.S)


def colab_url(stem: str) -> str:
    return f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{stem}.ipynb"


def badge(stem: str) -> str:
    """The markdown badge line used in the tutorial pages and the README."""
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(stem)})"


def _site_link(target: str, image: bool) -> str:
    """Rewrite a link relative to docs/tutorials/ into an absolute URL that works on Colab."""
    if "://" in target or target.startswith(("#", "mailto:")):
        return target
    path, _, anchor = target.partition("#")
    rel = (TUTORIALS / path).resolve().relative_to((ROOT / "docs").resolve()).as_posix()
    if image:
        return RAW + rel
    if rel.endswith(".md"):
        rel = rel[:-3] + "/"
        rel = "" if rel == "index/" else rel
    return SITE + rel + (f"#{anchor}" if anchor else "")


def _fix_links(text: str) -> str:
    return LINK.sub(lambda m: f"{m.group(1)}[{m.group(2)}]({_site_link(m.group(3), bool(m.group(1)))})", text)


def inline_html(text: str) -> str:
    """Tip Markdown -> HTML: `code`, **bold**, *italic*, [links](...). Everything else is escaped text."""
    text = " ".join(text.split())
    codes: list[str] = []

    def stash(m: re.Match) -> str:
        codes.append(f"<code>{html.escape(m.group(1), quote=False)}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text, quote=False)
    text = LINK.sub(lambda m: f'<a href="{html.escape(_site_link(m.group(3), False))}">{m.group(2)}</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return re.sub("\x00(\\d+)\x00", lambda m: codes[int(m.group(1))], text)


def blip_html(title: str, inner_html: str, *, image: str = BLIP_HEAD_URL, width: int = 52,
              height: int = 52) -> str:
    """Blip beside a speech bubble, as one line of script-free HTML for a notebook markdown cell.

    A table keeps the picture and the bubble side by side in Colab, Jupyter and
    on GitHub; ``text-align:left`` undoes Jupyter's right-aligned table cells.
    The width is a whole multiple of the sprite size, and ``pixelated`` keeps
    the pixels square when the browser scales it.
    """
    td = "border:none;vertical-align:top;text-align:left;padding:0"
    return (
        '<table style="border:none;border-collapse:collapse;margin:0.6em 0"><tr>'
        f'<td style="{td};padding-right:12px;width:{width}px">'
        f'<img src="{image}" alt="Blip, the RadarBench robot" width="{width}" height="{height}" '
        'style="image-rendering:pixelated"/></td>'
        f'<td style="{td}"><div style="border:2px solid {CYAN};border-left:6px solid {ORANGE};'
        'border-radius:14px;padding:8px 14px;max-width:46em">'
        f'<b>{html.escape(title, quote=False)}</b><br/>{inner_html}</div></td>'
        "</tr></table>")


def blip_tip_cell(title: str, body: str) -> str:
    """The notebook cell for one ``!!! tip blip`` block of a tutorial page."""
    return blip_html(title, inline_html(body))


BETA_BOX = re.compile(r'^!!! +(?:warning +"(Beta)"|danger +"(Alpha)") *\n((?:(?: {4}.*)?\n)+)', re.M)


def beta_notes(text: str) -> str:
    """A docs ``!!! warning "Beta"`` (or ``!!! danger "Alpha"``) box becomes a quoted note in the
    notebook (Colab shows no admonitions)."""
    def repl(m: re.Match) -> str:
        body = " ".join(line.strip() for line in m.group(3).splitlines() if line.strip())
        return f"> **⚠ {m.group(1) or m.group(2)}.** {body}\n\n"
    return BETA_BOX.sub(repl, text)


def split_blip_tips(text: str) -> list[tuple[str, str, str]]:
    """Split page prose into ("md", text, "") and ("blip", title, body) pieces, in order."""
    out: list[tuple[str, str, str]] = []
    lines = text.split("\n")
    buf: list[str] = []
    i = 0
    while i < len(lines):
        m = BLIP_TIP.match(lines[i])
        if not m:
            buf.append(lines[i])
            i += 1
            continue
        out.append(("md", "\n".join(buf), ""))
        buf = []
        i += 1
        body: list[str] = []
        while i < len(lines) and (not lines[i].strip() or lines[i].startswith("    ")):
            body.append(lines[i].strip())
            i += 1
        out.append(("blip", m.group(1) or "Blip says", " ".join(b for b in body if b)))
    out.append(("md", "\n".join(buf), ""))
    return out


def welcome_cell(title: str, stem: str, learn_md: str) -> str:
    """Blip's welcome: who Blip is, what this tutorial teaches, how to run a notebook."""
    learn = inline_html(learn_md) if learn_md else "one more piece of radar, from first principles."
    inner = (
        "Ping! I'm <b>Blip</b>, the little robot who lives at the RadarBench lab bench with my "
        "pet oscilloscope, <b>Scope</b>. I love echoes: every one that comes back is a tiny postcard "
        "from the world, and it tells us two things, how far away (range) and how fast (velocity). "
        "I'll pop up in boxes like this one with tips."
        f"<br/><br/><b>In this tutorial you will learn</b> {learn}"
        "<br/><br/><b>How to run it on Colab</b><ul>"
        "<li>Click a grey code cell and press <b>Shift + Enter</b> (or the &#9654; button) to run it.</li>"
        "<li>Run the cells <b>in order, top to bottom</b>: each one uses results from the ones before. "
        "<i>Runtime &#8594; Run all</i> does them all.</li>"
        "<li>The first code cell installs RadarBench (about a minute on Colab). Nothing needs "
        "installing on your own computer.</li></ul>"
        "<b>How to read the results.</b> Every radar result is checked against the <i>truth</i> of the "
        "simulation with <code>assert</code> lines: range <b>and velocity</b> (Doppler vs truth). If a "
        "check fails, the cell stops with an <code>AssertionError</code> that says which one. Under many "
        "cells there is an <i>Expected output</i> box: what the tutorial page shows, for comparison "
        "(the last digit may differ between versions). Scope and I will be watching the asserts."
    )
    return (
        f"{title}\n\n"
        f"*This notebook is generated from the RadarBench tutorial page "
        f"[{stem}]({SITE}tutorials/{stem}/). Same text, same code, same checks.*\n\n"
        + blip_html("Welcome to the bench!", inner, image=BLIP_BODY_URL, width=138, height=105))


def package_name(md: str) -> str:
    m = re.search(r"^import (\w+) as (?:orad|rb)\b", md, re.M)
    if not m:
        raise SystemExit("tutorial has no 'import <package> as orad' (or 'as rb') line")
    return m.group(1)


def build(md_path: Path) -> nbformat.NotebookNode:
    md = md_path.read_text(encoding="utf-8")
    pkg = package_name(md)
    stem = md_path.stem
    md = BADGE.sub("", md)
    md = beta_notes(md)
    md = PICTURE.sub("", md)  # the notebook draws it itself

    cells = []

    def add_markdown(text: str) -> None:
        for kind, a, b in split_blip_tips(text):
            if kind == "blip":
                cells.append(nbformat.v4.new_markdown_cell(blip_tip_cell(a, b)))
                continue
            a = a.strip()
            if a and a != "---":
                cells.append(nbformat.v4.new_markdown_cell(_fix_links(a)))

    title, _, body = md.partition("\n")
    learn = LEARN.search(body)
    if learn:  # moved into Blip's welcome, so it is not shown twice
        body = body[:learn.start()] + body[learn.end():]
    cells.append(nbformat.v4.new_markdown_cell(welcome_cell(title, stem, learn.group(1) if learn else "")))
    cells.append(nbformat.v4.new_code_cell(
        "# Install RadarBench if it is not already available (Colab starts empty).\n"
        "import importlib.util, subprocess, sys\n"
        f"if importlib.util.find_spec({pkg!r}) is None:\n"
        f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', {INSTALL_SPEC!r}])\n"
        f"import {pkg}\n"
        f"print('RadarBench', {pkg}.__version__, 'is ready')"))

    pos = 0
    for m in FENCE.finditer(body):
        add_markdown(body[pos:m.start()])
        if m.group(3) is not None:  # hidden notebook-only code
            info, code = "python", m.group(3).rstrip("\n")
        else:
            info, code = m.group(1).strip(), m.group(2).rstrip("\n")
        if info == "python":
            cells.append(nbformat.v4.new_code_cell(code))
        elif info == "text":
            cells.append(nbformat.v4.new_markdown_cell("*Expected output (from the tutorial page):*\n\n"
                                                       "```text\n" + code + "\n```"))
        else:  # bash, bibtex, plain diagrams: show as text
            cells.append(nbformat.v4.new_markdown_cell(f"```{info}\n{code}\n```"))
        pos = m.end()
    add_markdown(body[pos:])

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "name": f"{stem}.ipynb"}
    for i, c in enumerate(nb.cells):  # stable ids, so rebuilding an unchanged page changes nothing
        c["id"] = f"{stem[:2]}-{i:03d}"
    return nb


def render(nb) -> str:
    return nbformat.writes(nb) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only report out-of-date notebooks")
    args = ap.parse_args(argv)
    stale = []
    for md_path in sorted(TUTORIALS.glob("[0-9][0-9]_*.md")):
        target = OUT / f"{md_path.stem}.ipynb"
        text = render(build(md_path))
        if target.exists() and target.read_text(encoding="utf-8") == text:
            continue
        stale.append(target.name)
        if not args.check:
            target.write_text(text, encoding="utf-8")
    if args.check:
        if stale:
            print("out of date (run python notebooks/build_notebooks.py):", ", ".join(stale))
            return 1
        print("all notebooks up to date")
        return 0
    print("wrote:", ", ".join(stale) if stale else "nothing (all up to date)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
