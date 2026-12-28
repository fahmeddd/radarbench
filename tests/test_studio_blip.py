"""Blip, the tutorial guide inside RadarBench Studio: tip table, panel, settings memory, sprites."""

import math
import os
import re
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from radarbench.studio import blip, core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_SRC = (ROOT / "radarbench" / "studio" / "app.py").read_text(encoding="utf-8")
BLIP_SRC = (ROOT / "radarbench" / "studio" / "blip.py").read_text(encoding="utf-8")
TRIMMED = ROOT / "examples" / "plugins" / "trimmed_mean_cfar.py"


def emitted_events() -> set:
    """Every event name the app (and Blip's own panel) can emit, read from the source."""
    out = set()
    for m in re.finditer(r'blip_event\(\s*"(\w+)"(?:\s+if\s+\w+\s+else\s+"(\w+)")?', APP_SRC):
        out.update(x for x in m.groups() if x)
    out.update(re.findall(r'emit\(\s*"(\w+)"', BLIP_SRC))  # chain-setting controls
    out.update(re.findall(r'(?:on_event|event_tip)\(\s*"(\w+)"', BLIP_SRC))  # welcome, general
    return out


# --------------------------------------------------------------------------
# the tip table (no window needed)
# --------------------------------------------------------------------------


def test_tip_table_covers_every_event_the_app_emits():
    ev = emitted_events()
    assert {"welcome", "scenario", "recording", "setting", "run_done", "plugin_loaded", "sar_mode",
            "error"} <= ev
    assert ev <= set(blip.TIPS), f"events without a tip: {ev - set(blip.TIPS)}"
    assert set(blip.TIPS) <= ev, f"tips no code ever shows: {set(blip.TIPS) - ev}"
    assert blip.EVENTS == tuple(blip.TIPS)
    for event in blip.EVENTS:
        tip = blip.event_tip(event, name="x.bin", desc="", stages="cfar/x", chain="B", error="ValueError: bad")
        assert tip.text and "{" not in tip.text and tip.title
        assert len(re.findall(r"[.!?](?:\s|$)", tip.text)) <= 4, (event, tip.text)  # short: one idea per tip


def test_every_chain_setting_option_has_a_tip():
    n = 0
    for key in blip.SETTING_KEYS:
        assert key in blip.SETTING_FLAVOUR and key in blip.SETTING_NAMES
        opts = blip.stage_options(key)
        if not opts:  # numeric / on-off settings
            value = {"pfa": "1e-6", "guard": (2, 2), "train": (4, 8), "os_k": 0.75, "sar_upsample": 8,
                     "sar_autofocus": "on"}[key]
            tip = blip.setting_tip(key, value)
            assert len(tip.text) > 60
            continue
        for name, desc in opts:
            text, known = blip.option_text(key, name, desc or None)
            if desc or name in core.BUILTIN.get(key, [name]):  # stages without a description: other tests' leftovers
                assert known and text, (key, name)
            tip = blip.setting_tip(key, name, "B", desc or None)
            assert f"{name}:" in tip.text and len(tip.text) > 60
            n += 1
    assert n > 40
    # tracker / window / SAR help is reused, not duplicated
    assert blip.option_text("association", "gnn")[0].startswith("global nearest neighbour")
    assert "13 dB" in blip.setting_tip("range_window", "rect").text
    assert "1 cell in 100,000" in blip.setting_tip("pfa", "1e-5").text
    # a user's plugin with no description still gets a friendly tip that points at range AND velocity
    t = blip.setting_tip("cfar", "my_new_cfar").text
    assert "my_new_cfar" in t and "range AND velocity" in t


def _summary(pd, fa, rr, vr, n=20):
    return {"pd": pd, "false_per_frame": fa, "range_rmse": rr, "velocity_rmse": vr, "angle_rmse": 0.1,
            "detections_per_frame": 3, "mean_ms": 10, "n_frames": n, "range_bin": 0.15, "velocity_bin": 0.2,
            "has_truth": True}


def test_result_tip_reports_range_and_velocity_and_noise():
    tie = blip.result_tip(_summary(1.0, 0.0, 0.010, 0.020), _summary(1.0, 0.0, 0.0101, 0.0201)).text
    assert "Range error" in tie and "Velocity error" in tie
    assert tie.count("within noise") == 2 and "practically a hug" in tie
    win = blip.result_tip(_summary(1.0, 0.0, 0.010, 0.050), _summary(1.0, 0.0, 0.010, 0.020)).text
    vel_line = [ln for ln in win.splitlines() if ln.startswith("- Velocity")][0]
    assert "B is better" in vel_line and "bigger than noise" in vel_line
    assert "B wins" in win and "echo received" in win
    drama = blip.result_tip(_summary(1.0, 0.0, 0.01, 0.02), _summary(1.0, 1.0, 0.01, 0.02)).text
    assert "The horror" in drama and "Chain B" in drama
    nt = blip.result_tip({"detections_per_frame": 4, "has_truth": False, "pd": math.nan},
                         {"detections_per_frame": 7, "has_truth": False, "pd": math.nan}).text
    assert "no truth" in nt and "range" in nt and "velocity" in nt
    sar = blip.sar_result_tip({"has_truth": True}, {"has_truth": True}).text
    assert "velocity" in sar and "range" in sar


def test_error_tips_are_kind_first_and_helpful():
    for event in ("error", "plugin_error", "chain_failed", "sar_failed"):
        tip = blip.event_tip(event, chain="B", error="FileNotFoundError: no such file: x.bin")
        assert tip.mood == "oops"
        assert re.match(r"(Don't worry|Oh no|That didn't work)", tip.text), tip.text
        assert "x.bin" in tip.text
    assert "Browse" in blip.event_tip("error", error="no such file").text
    assert "missing ')'" in blip.event_tip("error", error="SyntaxError: invalid syntax").text
    assert blip.error_hint("something odd") == blip.GENERIC_HINT


def test_option_lines_parser():
    got = blip.option_lines("Title.\n\nBody.\n- mti1 / mti2: subtract.\n- gnn (global nn): best.\n- ca: mean.")
    assert got == {"mti1": "subtract.", "mti2": "subtract.", "gnn": "global nn - best.", "ca": "mean."}


def test_personality_catchphrases_present():
    text = " ".join(t for v in blip.TIPS.values() for t in v)
    for phrase in ("Ping!", "Scope", "Clutter: my nemesis.", "A false alarm! The horror.",
                   "Range is half the story. What did the velocity say?"):
        assert phrase in text
    assert "...echo received." in BLIP_SRC


# --------------------------------------------------------------------------
# sprites ship with the package
# --------------------------------------------------------------------------


def test_sprites_load_from_the_installed_package():
    base = files("radarbench.studio") / "assets"
    for name in blip.ASSETS:
        data = (base / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", name
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if "assets/*.png" not in pyproject:
        pytest.xfail("pyproject.toml lacks [tool.setuptools.package-data] for radarbench/studio/assets "
                     "(owner: main) - a built wheel would not contain Blip's sprites")


# --------------------------------------------------------------------------
# the panel (offscreen Qt)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                             str(tmp_path_factory.mktemp("qsettings")))
    return app


def _wait(app, win, timeout_s=300):
    from PySide6 import QtCore
    if win.worker is None:
        return
    loop = QtCore.QEventLoop()
    win.worker.finished.connect(loop.quit)
    QtCore.QTimer.singleShot(int(timeout_s * 1000), loop.quit)
    if win.worker.isRunning():
        loop.exec()
    app.processEvents()


def _window(app, **kw):
    from radarbench.studio import app as studio_app
    win = studio_app.build_window(**kw)
    win.show()
    app.processEvents()  # Blip arms itself once start-up settings are applied
    return win


def test_sprite_pixmaps_are_crisp(qapp):
    pm = blip.pixmap("blip.png", 2)
    assert (pm.width(), pm.height()) == (368, 280)
    img = pm.toImage()
    # nearest-neighbour: every 8x8 block (one brand pixel at 4x then 2x) is a single colour
    for x, y in ((120, 100), (200, 60), (40, 200)):
        bx, by = x - x % 8, y - y % 8
        assert len({img.pixel(bx + i, by + j) for i in range(8) for j in range(8)}) == 1


def test_panel_shows_hides_and_remembers(qapp):
    win = _window(qapp, scenario="street_77ghz", n_frames=2)
    dock = win.blip
    assert not dock.isHidden() and dock.armed
    assert dock.history[-1][0] == "welcome" and "A/B" in dock.text()
    view = [a for a in win.menuBar().actions() if a.text() == "&View"][0].menu()
    assert dock.toggleViewAction() in view.actions()
    dock.toggleViewAction().trigger()  # user hides Blip via View > Blip
    assert dock.isHidden() and blip._truthy(dock.settings.value(blip.KEY_VISIBLE)) is False
    win.close()
    win2 = _window(qapp)
    assert win2.blip.isHidden()  # remembered
    win2.blip.toggleViewAction().trigger()
    assert not win2.blip.isHidden() and blip._truthy(win2.blip.settings.value(blip.KEY_VISIBLE))
    win2.blip.b_hide.click()
    assert win2.blip.isHidden() and not win2.blip.remembered_visible()
    win2.blip.set_shown(True)
    # never modal: no welcome window offscreen, and "Don't show again" is respected
    assert win2.blip.maybe_welcome() is None
    dlg = blip.WelcomeDialog(win2.blip.settings, win2)
    assert not dlg.isModal()
    dlg.dont.setChecked(True)
    dlg.accept()
    assert blip._truthy(win2.blip.settings.value(blip.KEY_SKIP_WELCOME), False)
    n = len(win2.blip.history)
    win2.blip.b_next.click()
    win2.blip.b_next.click()
    assert [e for e, _ in win2.blip.history[n:]] == ["general", "general"]
    assert win2.blip.history[-1][1].text != win2.blip.history[-2][1].text
    win2.close()


def test_events_reach_blip_and_run_gives_range_and_velocity(qapp):
    win = _window(qapp, scenario="street_77ghz", n_frames=3, plugins=[str(TRIMMED)])
    seen = []
    win.blip.tip_shown.connect(lambda ev, text: seen.append((ev, text)))
    # every option in every chain-setting dropdown explains itself in Blip's bubble
    for panel in (win.chain_a, win.chain_b):
        for cb in [*panel.combos.values(), panel.rwin, panel.dwin, panel.assoc, panel.motion, panel.sar_method,
                   panel.sar_window, panel.sar_aperture]:
            for i in range(cb.count()):
                cb.blockSignals(True)
                cb.setCurrentIndex(-1)  # so that picking item i is always a change
                cb.blockSignals(False)
                seen.clear()
                cb.setCurrentIndex(i)
                value = cb.itemData(i) or cb.itemText(i)
                assert seen and seen[-1][0] == "setting" and f"{value}:" in seen[-1][1], (value, seen)
    win.chain_b.guard_r.setValue(3)
    assert seen[-1][0] == "setting" and "Guard cells" in seen[-1][1]
    win.chain_a.set_spec(core.ChainSpec())
    win.chain_b.set_spec(core.parse_chain_arg("cfar=trimmed_mean"))
    # a scenario change explains what is on screen
    win.scenario.setCurrentIndex(win.scenario.findData("crowded_street_77ghz"))
    assert seen[-1][0] == "scenario" and "crowded_street_77ghz" in seen[-1][1]
    win.scenario.setCurrentIndex(win.scenario.findData("street_77ghz"))
    # loading a plugin
    win.open_plugin(str(TRIMMED))
    assert seen[-1][0] == "plugin_loaded" and "cfar/trimmed_mean" in seen[-1][1]
    # a run ends with a result tip on range AND velocity
    win.run()
    assert seen[-1][0] == "run_started"
    _wait(qapp, win)
    ev, text = seen[-1]
    assert ev == "run_done"
    assert "Range error" in text and "Velocity error" in text and "Detections (pd)" in text
    assert "False alarms" in text
    # errors: friendly, worried face
    win.src_file.setChecked(True)
    win.file_params = None
    win.run()
    assert seen[-1][0] == "error" and "That didn't work" in seen[-1][1] and win.blip._mood == "oops"
    # SAR mode
    win.src_sar.setChecked(True)
    assert seen[-1][0] == "sar_mode" and "velocity" in seen[-1][1]
    win.close()


def test_plugin_error_tip(qapp, tmp_path):
    bad = tmp_path / "bad_plugin.py"
    bad.write_text("def f(:\n")
    win = _window(qapp, plugin_dir=tmp_path / "none")
    win.open_plugin(str(bad))
    ev, tip = win.blip.history[-1]
    assert ev == "plugin_error" and "bad_plugin.py" in tip.text and tip.mood == "oops"
    win.close()


def test_batch_mode_never_loads_blip_or_qt():
    code = ("import sys\nfrom radarbench.studio.__main__ import main\n"
            "rc = main(['--batch', '--scenario', 'street_77ghz', '--frames', '1'])\n"
            "assert rc == 0, rc\n"
            "bad = [m for m in ('radarbench.studio.blip', 'radarbench.studio.app', 'PySide6') if m in sys.modules]\n"
            "assert not bad, bad\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_idle_animation_advances_and_stops_when_hidden(qapp):
    from PySide6 import QtCore
    win = _window(qapp)
    dock = win.blip
    dock.set_reduce_motion(False)
    assert not dock.animating()  # off by default offscreen (tests, CI, screenshots)
    dock.set_animation_enabled(True)
    assert dock.animating() and dock.anim.interval() == blip.TICK_MS
    seen = set()
    for _ in range(len(blip.IDLE_CYCLE)):
        dock._animate()
        seen.add(dock.frame_name)
    assert {"blip.png", "blip_blink.png", "blip_scope.png"} <= seen  # blink + Scope's wiggle
    dock.next_tip()  # a new tip: hop and antenna ping
    dock._animate()
    assert dock.frame_name == blip.CHEER[0] == "blip_hop.png"
    dock._animate()
    assert dock.frame_name == "blip_ping.png"
    # really driven by the QTimer
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(4 * blip.TICK_MS + 100, loop.quit)
    t0 = dock._tick + len(dock._queue)
    loop.exec()
    assert dock._tick + len(dock._queue) != t0 or dock._tick > 0
    # hidden -> timer stopped, no CPU use; shown again -> runs
    dock.set_shown(False)
    assert not dock.animating()
    dock.set_shown(True)
    qapp.processEvents()
    assert dock.animating()
    # minimised window -> stopped
    win.showMinimized()
    qapp.processEvents()
    dock._update_timer()
    if win.windowState() & QtCore.Qt.WindowMinimized:
        assert not dock.animating()
    win.showNormal()
    qapp.processEvents()
    dock._update_timer()
    # reduce motion: remembered, stops the timer, Blip rests on the still frame
    dock.reduce_motion_action.trigger()
    assert dock.reduce_motion() and not dock.animating() and dock.frame_name == "blip.png"
    win.close()
    win2 = _window(qapp)
    win2.blip.set_animation_enabled(True)
    assert win2.blip.reduce_motion_action.isChecked() and not win2.blip.animating()
    win2.blip.set_reduce_motion(False)
    assert win2.blip.animating()
    win2.close()


def test_missing_sprite_never_breaks_studio(monkeypatch):
    """Blip is optional: if a sprite file is missing, Studio gets an empty picture instead of an error."""
    pytest.importorskip("PySide6")
    from radarbench.studio import blip

    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(blip, "asset_bytes", missing)
    from PySide6 import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert blip.pixmap("blip.png").isNull()
