"""docs/start_here.md is the first page many visitors read: its code must run and print what it shows.

Why: a beginner copies the "first 10 lines of Python", runs them, and compares the output
with the page. If the numbers differ, or range is printed but speed is not, trust is lost.
This test pulls that section out of the page, runs its Python block, and compares what it
prints with the ```text block under it, the same way tests/test_readme_quickstart.py
checks the README.

Words must match exactly. Numbers may differ by at most 2 in the last printed digit (a NumPy
upgrade may round a float differently), far below one range bin (19.5 cm) or one velocity
bin (30 cm/s) of this radar. It also checks the page is first in the mkdocs nav, linked
from the top of the README, and that its local links and images exist.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "start_here.md"
NUMBER = re.compile(r"[+-]?\d+\.\d+")
HEADING = "## Your first 10 lines of Python"


def _section() -> str:
    text = PAGE.read_text(encoding="utf-8")
    start = text.index(HEADING)
    nxt = text.find("\n## ", start + 1)
    return text[start: nxt if nxt != -1 else len(text)]


def _blocks(section: str, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", section, re.S)


def test_first_lines_are_short():
    code = _blocks(_section(), "python")
    assert len(code) == 1, "the section should have exactly one python block"
    lines = [ln for ln in code[0].splitlines() if ln.strip()]
    assert len(lines) <= 12, f"the 'first 10 lines' block is {len(lines)} lines; keep it to 12 or fewer"


def test_first_lines_run_and_print_what_the_page_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    section = _section()
    code = _blocks(section, "python")[0]
    shown = _blocks(section, "text")[0]

    out = io.StringIO()
    g: dict = {"__name__": "__start_here__"}
    with contextlib.redirect_stdout(out):
        exec(compile(code, "docs/start_here.md [first lines]", "exec"), g)
    got_lines = [ln.rstrip() for ln in out.getvalue().splitlines() if ln.strip()]
    want_lines = [ln.rstrip() for ln in shown.splitlines() if ln.strip()]
    assert len(got_lines) == len(want_lines), f"printed\n{out.getvalue()}\npage shows\n{shown}"
    for got, want in zip(got_lines, want_lines):
        assert NUMBER.sub("#", got) == NUMBER.sub("#", want), f"words differ:\n  got  {got}\n  page {want}"
        for a, b in zip(NUMBER.findall(got), NUMBER.findall(want)):
            ulp = 10.0 ** -len(b.split(".")[1])
            assert abs(float(a) - float(b)) <= 2 * ulp + 1e-12, f"number {a} vs page {b} in: {got}"
        assert "speed" in got and "range" in got, "house rule: show speed as well as range against truth"

    # Physics check independent of the printed text: every target found, range and speed near the truth.
    radar, dets, truth = g["radar"], g["result"].detections, g["truth"]
    for t in truth:
        d = min(dets, key=lambda d: abs(d.range - t.range) / 0.2 + abs(d.velocity - t.velocity) / 0.3)
        assert abs(d.range - t.range) < radar.range_resolution / 10, (t.label, d.range, t.range)
        assert abs(d.velocity - t.velocity) < 0.03, (t.label, d.velocity, t.velocity)


def test_start_here_is_first_in_nav_and_linked_from_readme_top():
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    nav = nav[nav.index("\nnav:"):]
    first = re.search(r"\n\s+- [^:\n]+: (\S+\.md)", nav)
    assert first and first.group(1) == "start_here.md", "start_here.md must be the first page in the mkdocs nav"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "start_here" in readme[: readme.index("## Quickstart")], "README must link Start here above the Quickstart"


@pytest.mark.parametrize("target", re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", PAGE.read_text(encoding="utf-8")))
def test_local_links_and_images_exist(target):
    if "://" in target:
        return
    assert (PAGE.parent / target).resolve().exists(), f"start_here.md: broken link {target}"


def test_studio_gif_is_small_and_animated():
    gif = ROOT / "docs" / "img" / "studio_ab.gif"
    assert gif.stat().st_size <= 3_000_000
    assert "docs/img/studio_ab.gif" in (ROOT / "README.md").read_text(encoding="utf-8")
    pil = pytest.importorskip("PIL.Image")
    assert getattr(pil.open(gif), "n_frames", 1) > 1
