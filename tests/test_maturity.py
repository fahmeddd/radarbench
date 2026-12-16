"""The alpha/beta/stable levels stay honest and consistent everywhere they appear."""
import pkgutil
import re
from pathlib import Path

import pytest

import radarbench
from radarbench import maturity as mat

ROOT = Path(__file__).resolve().parents[1]


def test_every_top_level_module_has_a_status():
    """A new module must be classified (alpha, beta or stable) before it ships."""
    covered = set()
    for e in mat.all_entries():
        for w in e.where.replace("(", "/").split("/"):
            w = w.strip().split(" ")[0]
            if not w:
                continue
            w = w if w.startswith("radarbench") else "radarbench." + w
            parts = w.split(".")
            if len(parts) >= 2:
                covered.add(parts[1])
    skip = {"maturity", "devices"}  # this registry itself; devices are listed one by one
    for m in pkgutil.iter_modules(radarbench.__path__):
        if m.name.startswith("_") or m.name in skip:
            continue
        assert m.name in covered, f"radarbench.{m.name} has no maturity entry in radarbench/maturity.py"


def test_levels_are_alpha_beta_or_stable_and_lower_levels_say_what_would_move_them_up():
    for e in mat.all_entries():
        assert e.status in mat.LEVELS, e
        assert e.level == e.status
        assert e.evidence.strip(), e.name
        if e.status != mat.STABLE:
            assert e.to_prove.strip(), f"{e.name}: an alpha or beta entry must say what would move it up"
            assert not e.pending_reaudit and not e.unmet, f"{e.name}: only a stable entry can await re-audit"


def _filled(e, field):
    v = getattr(e, field)
    return bool(v.strip()) if isinstance(v, str) else bool(v)


REAL_DATA_FIELDS = ("scope", "bar", "datasets", "evidence_test", "final_exam", "reviewed", "not_covered")
MATHS_FIELDS = ("scope", "bar", "evidence_test", "reviewed", "not_covered")


def test_every_stable_entry_ticks_its_boxes_or_shows_re_audit_pending():
    """Stable means all ten boxes (maths: boxes 1, 8, 9, 10 against closed-form results). An entry
    labelled stable before the ladder existed may carry pending_reaudit=True, but must then list the
    open boxes, which the docs page prints beside it; it still states its scope, what is not
    covered and the test that re-runs its evidence."""
    for e in mat.all_entries():
        if e.status != mat.STABLE:
            continue
        assert e.evidence_type in (mat.MATHS, mat.REAL_DATA), f"{e.name}: say whether the evidence is maths"
        need = MATHS_FIELDS if e.evidence_type == mat.MATHS else REAL_DATA_FIELDS
        missing = [f for f in need if not _filled(e, f)]
        if e.pending_reaudit:
            assert e.unmet, f"{e.name}: re-audit pending must list the boxes still open"
            boxes = mat.MATHS_BOXES if e.evidence_type == mat.MATHS else tuple(mat.STABLE_BOXES)
            assert set(e.unmet) <= set(boxes), (e.name, e.unmet)
            for f in ("scope", "evidence_test", "not_covered"):
                assert _filled(e, f), f"{e.name}: {f} is required even while re-audit is pending"
            if e.evidence_type == mat.REAL_DATA:
                assert _filled(e, "datasets"), e.name
            # an open box 5 or 9 means no final exam / no review may be claimed
            if 5 in e.unmet:
                assert not e.final_exam, e.name
            if 9 in e.unmet:
                assert e.reviewed is None, e.name
        else:
            assert not missing, f"{e.name}: stable needs {missing} (or pending_reaudit=True with the open boxes)"
            assert not e.unmet, e.name


def test_re_audit_pending_is_visible_on_the_docs_page():
    page = (ROOT / "docs" / "maturity.md").read_text(encoding="utf-8")
    for e in mat.all_entries():
        if e.pending_reaudit:
            row = next(ln for ln in page.splitlines() if ln.startswith(f"| {e.name} |"))
            assert "re-audit pending" in row and mat.stable_label(e) in row, e.name


def test_every_named_evidence_test_exists():
    for e in mat.all_entries():
        if e.status in (mat.BETA, mat.STABLE):
            assert e.evidence_test, f"{e.name}: name the test that re-runs the evidence"
        if not e.evidence_test:
            continue
        path, _, node = e.evidence_test.partition("::")
        f = ROOT / path
        assert f.is_file(), f"{e.name}: evidence test {path} does not exist"
        if node:
            assert re.search(rf"^def {re.escape(node)}\(", f.read_text(encoding="utf-8"), re.M), \
                f"{e.name}: {node} not found in {path}"


def test_maths_entries_declare_their_evidence_type():
    for where in ("detection_theory", "budget", "ambiguity", "codes", "metrics", "registry", "maturity"):
        e = next(x for x in mat.all_entries() if where in x.where)
        assert e.evidence_type == mat.MATHS, e.name


def test_device_status_follows_hardware_verified():
    from radarbench.devices import get_device, list_devices
    for item in list_devices():
        name = item[0]
        if name == "radarbench":
            continue
        want = mat.STABLE if getattr(get_device(name), "hardware_verified", False) else mat.ALPHA
        assert mat.status(name) == want, name
    # only readers proven on real files are verified: today, the two coffee-can readers
    assert mat.status("coffeecan-ranging") == mat.STABLE and mat.status("coffeecan-doppler") == mat.STABLE
    assert mat.status("ti-dca1000") == mat.ALPHA


@pytest.mark.parametrize("name,expected", [
    ("tracking", "beta"), ("radarbench.cfar", "beta"), ("pipeline", "stable"), ("detection", "stable"),
    ("live", "alpha"), ("radarsimpy", "alpha"), ("_cupy", "alpha"), ("aeris10", "alpha"),
    ("TDMMIMO", "stable"), ("angle", "stable"), ("calibration", "stable"),
    ("studio", "beta"), ("FMCW", "stable"), ("CWDoppler", "stable"), ("egomotion", "stable"),
    ("vitals", "stable"), ("microdoppler", "stable"), ("detection_theory", "stable"),
])
def test_status_lookup(name, expected):
    assert mat.status(name) == expected


def test_unknown_name_raises():
    with pytest.raises(KeyError):
        mat.status("no_such_part")


def test_every_beta_or_alpha_page_carries_its_banner_and_no_stable_page_does():
    for pages, level, start in ((mat.BETA_PAGES, mat.BETA, mat.BANNER_START),
                                (mat.ALPHA_PAGES, mat.ALPHA, mat.ALPHA_BANNER_START)):
        for page, where in pages.items():
            assert mat.status(where.removeprefix("radarbench.")) == level or where == "radarbench.devices", page
            text = (ROOT / "docs" / page).read_text(encoding="utf-8")
            assert start in text, f"docs/{page} is about a {level} part but has no {level} banner"
    for page in ("vitals.md", "egomotion.md", "coffeecan.md", "sar.md", "detection_theory.md", "ml.md"):
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        assert mat.BANNER_START not in text and mat.ALPHA_BANNER_START not in text, page


def test_banners_match_the_registry():
    """Banner text is generated: when an entry changes, the pages must be regenerated (re-insert the banner)."""
    for page, where in {**mat.BETA_PAGES, **mat.ALPHA_PAGES}.items():
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        want = mat.banner(where, "../" if "/" in page else "").rstrip("\n")
        assert want in text, f"docs/{page}: banner is out of date with radarbench/maturity.py"


def test_maturity_page_is_up_to_date():
    page = (ROOT / "docs" / "maturity.md").read_text(encoding="utf-8")
    assert page.strip() == mat.table().strip(), "regenerate: python -m radarbench.maturity > docs/maturity.md"


def test_readme_module_map_agrees_with_the_registry():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme[readme.index("| Module | What's in it | Status |"):]
    table = table[:table.index("\n\n")]
    for row in table.splitlines()[2:]:
        name = re.match(r"\| `([a-z_]+)`", row).group(1)
        cell = row.rstrip(" |").rsplit("|", 1)[1]
        if name in ("waveforms", "devices", "datasets"):
            continue  # mixed rows, written out by hand
        want = mat.status(name)
        assert (want == "stable") == ("**stable**" in cell), f"README module map row {name!r}: {cell!r} vs {want}"
        if want != "stable":
            assert f"*{want}*" in cell, f"README module map row {name!r}: {cell!r} vs {want}"
