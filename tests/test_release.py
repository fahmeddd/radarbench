"""Release plumbing: the rename script, single-sourced version, workflow files.

These guard the publishing machinery rather than radar physics: a wrong rename
would silently break imports for every user, and a version mismatch would publish
a package whose number disagrees with ``__version__``.
"""

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The old project name, split so the rename script (which rewrites this file too) cannot change it.
O = "open" + "rad"
U, T = O.upper(), O.capitalize()


def _load_rename():
    spec = importlib.util.spec_from_file_location("rename_script", ROOT / "scripts" / "rename_to_radarbench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rename_keeps_case_and_leaves_third_party_names():
    convert = _load_rename().convert
    assert convert(f"import {O} as orad") == "import radarbench as orad"
    assert convert(f"python -m {O}.studio") == "python -m radarbench.studio"
    assert convert(f'pip install "{O}[studio]"') == 'pip install "radarbench[studio]"'
    assert convert(f"ISO_TO_{U} x_{O} {T}Native") == "ISO_TO_RADARBENCH x_radarbench RadarBenchNative"
    assert convert(f"{O} Studio window") == "RadarBench Studio window"
    # Column padding after the name shrinks by the 3 added characters, so tables stay aligned.
    row = f"{O:<21s}raw     x"
    assert convert(row) == f"{'radarbench':<21s}raw     x" and len(convert(row)) == len(row)
    assert convert(f"# {O}  ok") == "# radarbench  ok"           # never below 2 spaces
    # PreSense OpenRadar is a different project: never touched.
    assert convert("OpenRadar openradar github.com/PreSenseRadar/OpenRadar") == \
        "OpenRadar openradar github.com/PreSenseRadar/OpenRadar"
    # Idempotent: converting twice is the same as once.
    s = f"from {O}.devices import ros  # see OpenRadar"
    assert convert(convert(s)) == convert(s)


def test_rename_script_on_a_tiny_project(tmp_path):
    rename = _load_rename()
    (tmp_path / "pyproject.toml").write_text(f'name = "{O}"\nversion = {{attr = "{O}.__version__"}}\n')
    pkg = tmp_path / O
    pkg.mkdir()
    (pkg / "__init__.py").write_text('__version__ = "1.0"\n"""Uses OpenRadar\'s layout."""\n')
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(f"import {O}\n")
    (tmp_path / "CHANGELOG.md").write_text(f"formerly {O}\n")
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                     "source": [f"if importlib.util.find_spec('{O}') is None:\n", f"    import {O}\n"]}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "01.ipynb").write_text(json.dumps(nb, indent=1))

    assert rename.main(["--root", str(tmp_path), "--check"]) == 1        # old name present
    assert rename.main(["--root", str(tmp_path), "--dry-run"]) == 0
    assert pkg.exists()                                                  # dry run wrote nothing
    assert rename.main(["--root", str(tmp_path)]) == 0
    assert not pkg.exists() and (tmp_path / "radarbench" / "__init__.py").exists()
    assert (tmp_path / "tests" / "test_x.py").read_text() == "import radarbench\n"
    assert "OpenRadar's" in (tmp_path / "radarbench" / "__init__.py").read_text()
    assert (tmp_path / "CHANGELOG.md").read_text() == f"formerly {O}\n"   # history kept
    nb_after = json.loads((tmp_path / "notebooks" / "01.ipynb").read_text())   # still valid JSON
    assert nb_after["cells"][0]["source"] == ["if importlib.util.find_spec('radarbench') is None:\n",
                                              "    import radarbench\n"]
    assert rename.main(["--root", str(tmp_path), "--check"]) == 0        # nothing left
    assert rename.main(["--root", str(tmp_path)]) == 0                   # second run: no-op


def test_version_is_single_sourced():
    tomllib = pytest.importorskip("tomllib")  # stdlib from Python 3.11
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" in cfg["project"]["dynamic"] and "version" not in cfg["project"]
    mod, attr = cfg["tool"]["setuptools"]["dynamic"]["version"]["attr"].rsplit(".", 1)
    src = (ROOT / Path(*mod.split(".")) / "__init__.py").read_text(encoding="utf-8")
    values = [n.value.value for n in ast.parse(src).body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == attr]
    assert len(values) == 1 and re.fullmatch(r"\d+\.\d+\.\d+([ab]\d+|rc\d+)?", values[0])
    pkg = __import__(mod)
    assert pkg.__version__ == values[0]


def test_workflows_are_valid_yaml_and_use_no_cache_provider():
    yaml = pytest.importorskip("yaml")
    wf = ROOT / ".github" / "workflows"
    for name in ("ci.yml", "release.yml", "docs.yml"):
        data = yaml.safe_load((wf / name).read_text(encoding="utf-8"))
        assert data["jobs"], name
    ci = (wf / "ci.yml").read_text(encoding="utf-8")
    assert "pytest -q -p no:cacheprovider tests" in ci
    for v in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{v}"' in ci


def test_installer_workflow_smoke_tests_every_installer_before_upload():
    """installers.yml: manual + release triggers, called by release.yml, and in every build job the
    wrapped installer is smoke-tested (packaging/smoke_test.py) before the upload step."""
    yaml = pytest.importorskip("yaml")
    wf = ROOT / ".github" / "workflows"
    d = yaml.safe_load((wf / "installers.yml").read_text(encoding="utf-8"))
    on = d.get("on", d.get(True))
    assert "workflow_dispatch" in on and on["release"]["types"] == ["published"] and "workflow_call" in on
    for job in ("windows", "macos", "linux"):
        steps = d["jobs"][job]["steps"]
        runs = [s.get("run", "") for s in steps]
        smoke = next(i for i, r in enumerate(runs) if "packaging/smoke_test.py" in r)
        upload = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("actions/upload-artifact@"))
        assert smoke < upload, job
        for s in steps:
            if "uses" in s:
                assert re.search(r"@v\d+$", s["uses"]), s["uses"]
    assert d["jobs"]["attach"]["permissions"] == {"contents": "write"}
    rel = yaml.safe_load((wf / "release.yml").read_text(encoding="utf-8"))
    assert rel["jobs"]["installers"]["uses"] == "./.github/workflows/installers.yml"
    # the files the jobs use exist
    for f in ("packaging/studio.spec", "packaging/smoke_test.py", "packaging/windows/radarbench_studio.iss",
              "packaging/linux/make_tarball.sh", "packaging/linux/install.sh", "packaging/icons/radarbench_studio.ico",
              "packaging/icons/radarbench_studio.icns", "packaging/icons/radarbench_studio.png"):
        assert (ROOT / f).is_file(), f
    iss = (ROOT / "packaging/windows/radarbench_studio.iss").read_text(encoding="utf-8")
    assert "{group}" in iss and "{uninstallexe}" in iss and "LicenseFile=LICENSE" in iss


def _studio_entry():
    spec = importlib.util.spec_from_file_location("studio_entry", ROOT / "packaging" / "studio_entry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frozen_app_entry_writes_a_startup_log(tmp_path, monkeypatch, capsys):
    """packaging/studio_entry.py: every start leaves startup.log (how it started, exit code, any error);
    the windowed launcher (no stdout / stderr) sends Studio's output there too."""
    entry = _studio_entry()
    monkeypatch.setenv("RADARBENCH_STUDIO_LOG_DIR", str(tmp_path))
    assert entry.log_dir() == tmp_path
    assert entry.run(["--list"]) == 0
    log = (tmp_path / "startup.log").read_text(encoding="utf-8")
    assert "launcher: console" in log and "arguments: ['--list']" in log and log.endswith("exit code 0\n")
    assert "scenarios:" in capsys.readouterr().out       # console: output still on the terminal
    assert entry.run(["--batch"]) == 2                    # a command-line mistake keeps its exit code
    assert "exit code 2" in (tmp_path / "startup.log").read_text(encoding="utf-8")
    # windowed: no streams at all; output and a crash both land in the log
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(entry, "_tell_user", lambda text: None)
    try:
        assert entry.run(["--list"]) == 0
        log = (tmp_path / "startup.log").read_text(encoding="utf-8")
        assert "launcher: windowed" in log and "scenarios:" in log
        import radarbench.studio.__main__ as m
        monkeypatch.setattr(m, "main", lambda argv=None: 1 / 0)
        assert entry.run([]) == 1
        log = (tmp_path / "startup.log").read_text(encoding="utf-8")
        assert "Studio stopped with an error" in log and "ZeroDivisionError" in log
    finally:
        import faulthandler
        faulthandler.disable()
    # platform folders when no override is set
    monkeypatch.delenv("RADARBENCH_STUDIO_LOG_DIR")
    assert entry.log_dir().name in ("logs", "RadarBench Studio", "radarbench-studio")


def test_installer_bundles_a_windowed_and_a_console_launcher():
    spec = (ROOT / "packaging" / "studio.spec").read_text(encoding="utf-8")
    assert '_launcher(APP_NAME, console=False)' in spec and '_launcher(f"{APP_NAME}-cli", console=True)' in spec
    assert "AppImage" not in spec
    wf = (ROOT / ".github" / "workflows" / "installers.yml").read_text(encoding="utf-8")
    smoke = [line for line in wf.splitlines() if "python packaging/smoke_test.py" in line]
    assert len(smoke) == 3 and all("-cli" in line for line in smoke)
    assert wf.count("--windowed") == 3
    iss = (ROOT / "packaging" / "windows" / "radarbench_studio.iss").read_text(encoding="utf-8")
    assert '#define AppExe "RadarBenchStudio.exe"' in iss          # Start menu = the windowed launcher
