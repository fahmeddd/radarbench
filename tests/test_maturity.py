"""The stable/beta tags stay honest and consistent everywhere they appear."""
import pkgutil
import re
from pathlib import Path

import pytest

import radarbench
from radarbench import maturity as mat

ROOT = Path(__file__).resolve().parents[1]


def test_every_top_level_module_has_a_status():
    """A new module must be classified (stable or beta) before it ships."""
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
        assert m.name in covered, f"radarbench.{m.name} has no stable/beta entry in radarbench/maturity.py"


def test_statuses_are_only_stable_or_beta_and_beta_says_what_would_prove_it():
    for e in mat.all_entries():
        assert e.status in (mat.STABLE, mat.BETA), e
        assert e.evidence.strip(), e.name
        if e.status == mat.BETA:
            assert e.to_prove.strip(), f"{e.name}: a beta entry must say what would prove it"


def test_device_status_follows_hardware_verified():
    from radarbench.devices import get_device, list_devices
    for item in list_devices():
        name = item[0]
        if name == "radarbench":
            continue
        want = mat.STABLE if getattr(get_device(name), "hardware_verified", False) else mat.BETA
        assert mat.status(name) == want, name
    # only readers proven on real files are verified: today, the two coffee-can readers
    assert mat.status("coffeecan-ranging") == mat.STABLE and mat.status("coffeecan-doppler") == mat.STABLE
    assert mat.status("ti-dca1000") == mat.BETA


@pytest.mark.parametrize("name,expected", [
    ("tracking", "beta"), ("radarbench.cfar", "stable"), ("pipeline", "stable"), ("detection", "stable"),
    ("TDMMIMO", "stable"), ("angle", "stable"), ("calibration", "stable"),
    ("studio", "beta"), ("FMCW", "stable"), ("CWDoppler", "stable"), ("egomotion", "stable"),
    ("vitals", "stable"), ("microdoppler", "stable"), ("detection_theory", "stable"),
])
def test_status_lookup(name, expected):
    assert mat.status(name) == expected


def test_unknown_name_raises():
    with pytest.raises(KeyError):
        mat.status("no_such_part")


def test_every_beta_page_carries_the_banner_and_no_stable_page_does():
    for page, where in mat.BETA_PAGES.items():
        assert mat.status(where.removeprefix("radarbench.")) == mat.BETA or where == "radarbench.devices", page
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        assert mat.BANNER_START in text, f"docs/{page} is about a beta part but has no Beta banner"
    for page in ("vitals.md", "egomotion.md", "coffeecan.md", "sar.md", "detection_theory.md", "ml.md"):
        assert mat.BANNER_START not in (ROOT / "docs" / page).read_text(encoding="utf-8"), page


def test_banners_match_the_registry():
    """Banner text is generated: when an entry changes, the pages must be regenerated (re-insert the banner)."""
    for page, where in mat.BETA_PAGES.items():
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        want = mat.banner(where, "../" if "/" in page else "").rstrip("\n")
        assert want in text, f"docs/{page}: Beta banner is out of date with radarbench/maturity.py"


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
