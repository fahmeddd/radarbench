"""The README quickstart is the first code most visitors read: it must run and print what it promises.

Why: a newcomer copies the quickstart, runs it, and compares the output with the README.
If the numbers differ, or range is printed but velocity is not, trust is lost in seconds.
This test pulls the ``## Quickstart`` section out of README.md, runs its Python block,
and compares what it prints with the ```text block shown under it.

Words must match exactly. Numbers may differ by at most 2 in the last printed digit
(a NumPy upgrade may round a float differently), which is still far below one range
bin (19.5 cm) or one velocity bin (30 cm/s) of the quickstart radar.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"[+-]?\d+\.\d+")


def _quickstart_section() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index("## Quickstart")
    nxt = text.find("\n## ", start + 1)
    return text[start: nxt if nxt != -1 else len(text)]


def _blocks(section: str, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", section, re.S)


def test_quickstart_is_near_the_top_and_short():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text.index("## Quickstart") < text.index("## Tutorials"), "quickstart must come before tutorials"
    code = _blocks(_quickstart_section(), "python")
    assert len(code) == 1, "the quickstart section should have exactly one python block"
    lines = [ln for ln in code[0].splitlines() if ln.strip()]
    assert len(lines) <= 15, f"quickstart is {len(lines)} lines; keep it to 15 or fewer"
    assert "pip install radarbench" in _quickstart_section()


def test_quickstart_is_the_first_python_block_in_readme():
    """tests/test_docs.py also runs the README's first python block; it should be this one."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert _blocks(text, "python")[0] == _blocks(_quickstart_section(), "python")[0]


def test_quickstart_runs_and_prints_what_the_readme_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    section = _quickstart_section()
    code = _blocks(section, "python")[0]
    shown = _blocks(section, "text")[0]

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md [Quickstart]", "exec"), {"__name__": "__readme__"})
    printed = out.getvalue()

    got_lines, want_lines = printed.strip().splitlines(), shown.strip().splitlines()
    assert len(got_lines) == len(want_lines), f"printed:\n{printed}\nREADME shows:\n{shown}"
    for got, want in zip(got_lines, want_lines):
        # same words and layout once numbers are masked
        assert NUMBER.sub("#", got).split() == NUMBER.sub("#", want).split(), (got, want)
        for g, w in zip(NUMBER.findall(got), NUMBER.findall(want)):
            last_digit = 10.0 ** -len(w.split(".")[1])
            assert float(g) == pytest.approx(float(w), abs=2.01 * last_digit), (got, want)


def test_quickstart_reports_range_and_velocity_against_truth():
    """House rule: every accuracy result shows velocity (Doppler vs truth) next to range."""
    shown = _blocks(_quickstart_section(), "text")[0].strip().splitlines()
    assert {ln.split()[0] for ln in shown} == {"pedestrian", "cyclist", "car"}
    for line in shown:
        assert "range" in line and "velocity" in line and line.count("truth") == 2, line
        r_meas, r_true, v_meas, v_true = map(float, NUMBER.findall(line))
        assert abs(r_meas - r_true) < 0.3 * 0.195, line      # well inside one 19.5 cm range bin
        assert abs(v_meas - v_true) < 0.25 * 0.303, line     # well inside one 30 cm/s velocity bin
