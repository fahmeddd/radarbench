"""The full chain on real raw ADC data (TI AWR1843, Gao et al.), and the reader's data layout.

The real-data tests need the dataset under $RADARBENCH_DATA_DIR/gao_rawadc/Automotive/<sequence>/
(see docs/validation.md); they are skipped otherwise. The layout test always runs.
"""
import numpy as np
import pytest

import radarbench as rb
from radarbench.validation import raw_adc_awr1843 as V

SEQS = {p.name: p for p in V.sequences()}
needs_seq = lambda name: pytest.mark.skipif(name not in SEQS, reason=f"{name} not under RADARBENCH_DATA_DIR/gao_rawadc")  # noqa: E731


def test_reader_layout_round_trip(tmp_path):
    """A simulated frame saved in the dataset's (samples, loops, rx, tx) layout comes back right:
    range, velocity (with its sign) and angle of a known target, through the standard pipeline."""
    scipy = pytest.importorskip("scipy.io")
    wf = V.waveform()
    tgt = rb.Target(range=9.0, velocity=-1.2, angle_deg=12.0, snr_db=25)
    raw = rb.simulate_frame(wf, [tgt], rng=1)                        # (rx, loop*2+tx, sample)
    adc = np.transpose(raw.reshape(4, 255, 2, 128), (3, 1, 0, 2))    # -> (sample, loop, rx, tx)
    scipy.savemat(tmp_path / "000010.mat", {"adcData": adc})
    back = V.read_frame(tmp_path / "000010.mat")
    assert np.array_equal(back, raw)
    d = max(rb.RadarPipeline(wf).process(back).detections, key=lambda d: d.snr_db)
    assert d.range == pytest.approx(9.0, abs=0.5 * wf.range_resolution)
    assert d.velocity == pytest.approx(-1.2, abs=0.25 * wf.velocity_resolution)   # velocity vs truth, sign included
    assert d.angle_deg == pytest.approx(12.0, abs=1.0)


def test_waveform_matches_the_dataset_config():
    wf = V.waveform()
    assert wf.base.range_resolution == pytest.approx(0.223, abs=0.001)
    assert wf.base.max_range == pytest.approx(28.55, abs=0.05)
    assert wf.max_velocity == pytest.approx(8.08, abs=0.01)
    assert wf.n_rx == 8


def _check(seq, *, min_found, max_chance):
    cr = V.run_chain(SEQS[seq], track=True)
    lab = V.read_labels(SEQS[seq])
    for kind, pf in (("detections", cr.detections), ("tracks", cr.tracks)):
        s = V.score(pf, lab, kind=kind)
        assert s["found"] >= min_found, (kind, s)
        assert V.chance_level(pf, lab) <= max_chance, kind
        assert abs(s["range_error_median"]) < 1.0, (kind, s)          # camera depth is coarse
        assert abs(s["angle_error_median"]) < 3.0, (kind, s)
        assert abs(s["velocity_error_median"]) < 0.15, (kind, s)       # Doppler vs the labelled range rate
        assert s["velocity_sign_agrees"] >= 0.9, (kind, s)
        assert s["velocity_off_by_2"] <= 0.05, (kind, s)
    return cr, lab


@needs_seq("2019_04_09_pms1000")
def test_pedestrian_conventions_and_accuracy():
    cr, lab = _check("2019_04_09_pms1000", min_found=0.95, max_chance=0.3)
    # the three conventions the dataset does not state are measured here, and match the constants
    assert V.fit_conventions(cr.detections, lab) == V.CONVENTIONS


@needs_seq("2019_04_09_bms1000")
def test_cyclist_held_out_accuracy():
    """Conventions fitted on the pedestrian, applied unchanged: a held-out check."""
    _check("2019_04_09_bms1000", min_found=0.75, max_chance=0.05)
