"""Studio accepts the tracker's ``motion="adaptive"`` mode and scores it like any other.

Why this matters: Studio is where people compare two processing chains (A and B) on the same
data. The adaptive motion mode averages a steady target's speed over several frames, so a user
should be able to pick it for chain B and see its range AND velocity errors next to chain A's.
"""
import math

import pytest

from radarbench.studio import core


def test_parse_accepts_adaptive_and_rejects_unknown():
    spec = core.parse_chain_arg("motion=adaptive")
    assert spec.motion == "adaptive"
    assert "motion=adaptive" in spec.label()
    with pytest.raises(ValueError, match="adaptive"):
        core.parse_chain_arg("motion=wobbly")


def test_help_text_explains_adaptive():
    help_text = core.TOOLTIPS["motion"] if hasattr(core, "TOOLTIPS") else ""
    if not help_text:
        # Fall back to searching any module-level dict that holds the motion help.
        for value in vars(core).values():
            if isinstance(value, dict) and isinstance(value.get("motion"), str):
                help_text = value["motion"]
                break
    assert "adaptive" in help_text


def test_adaptive_beats_default_on_a_weak_target_in_studio():
    """Chain A = default tracker, chain B = adaptive, on Studio's near-the-limit scenario.

    Measured when added (60 frames): radial velocity 5.37 -> 3.95 cm/s and range 1.97 -> 1.68 cm.
    Both errors are reported, and adaptive must not make either worse.

    The scenario is a simulated point target, whose per-peak error bars are its whole error, so both chains
    use them (uncertainty=crb). With the default error bars (a floor for real objects' wander, 17 Dec 2026)
    the default tracker already averages the Doppler (about 4.0 cm/s) and adaptive adds nothing.
    """
    res = core.run_batch("weak_target_77ghz", core.parse_chain_arg("uncertainty=crb"),
                         core.parse_chain_arg("uncertainty=crb,motion=adaptive"), n_frames=60, out=lambda *a, **k: None)
    default, adaptive = res["tracking"]
    for t in (default, adaptive):
        assert math.isfinite(t["range_rmse"]) and math.isfinite(t["radial_velocity_rmse"])
        assert t["n_false_tracks"] == 0
    assert adaptive["radial_velocity_rmse"] < 0.9 * default["radial_velocity_rmse"]
    assert adaptive["range_rmse"] <= default["range_rmse"] * 1.05


def test_uncertainty_option_reaches_the_pipeline():
    """Studio's ``uncertainty`` key (17 Dec 2026): default = the pipeline's realistic error bars, ``crb`` = the
    old per-peak ones; anything else is refused."""
    assert core.parse_chain_arg("").to_settings().uncertainty_model == "extended"
    spec = core.parse_chain_arg("uncertainty=crb")
    assert spec.to_settings().uncertainty_model == "crb" and spec.options_changed() == {"uncertainty": "crb"}
    with pytest.raises(ValueError, match="uncertainty must be"):
        core.parse_chain_arg("uncertainty=cramer")


def test_uncertainty_drop_down_round_trips_in_the_gui(tmp_path):
    """The chain panel's "Uncertainty" drop-down (extended / crb) reaches spec() and back via set_spec()."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from radarbench.studio import app as studio_app
    win = studio_app.build_window(plugin_dir=tmp_path)
    p = win.chain_b
    assert [p.uncertainty.itemText(i) for i in range(p.uncertainty.count())] == ["extended", "crb"]
    assert p.spec().uncertainty == "extended" and p.spec() == core.ChainSpec(real_data=False)
    spec = core.parse_chain_arg("uncertainty=crb,cfar=os")
    p.set_spec(spec)
    assert p.spec() == core.ChainSpec(uncertainty="crb", cfar="os", real_data=False) and p.uncertainty.currentText() == "crb"
    assert p.spec().to_settings().uncertainty_model == "crb"
    p.uncertainty.setCurrentText("extended")
    assert p.spec().uncertainty == "extended"
    assert "crb" in p.uncertainty.toolTip()
    win.close()
