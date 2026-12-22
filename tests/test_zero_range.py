"""Removing the receivers' offset before the range FFT (``PipelineSettings.chirp_offset``), without recorded data.

Docs: docs/validation.md, section 16. Bar: ``tests/zero_range_bar.json``. The recordings are scored in
``tests/test_validation_zero_range.py``."""
from __future__ import annotations

import numpy as np
import pytest

import radarbench as rb
from radarbench.processing import chirp_offset_noise, get_window, remove_chirp_offset
from radarbench.validation import raw_adc_awr1843 as gao
from radarbench.validation import zero_range as zr


def test_offset_and_line_go_and_whole_turn_tones_stay():
    n = np.arange(64)
    tone = np.exp(2j * np.pi * 5 * n / 64)
    offs = np.array([3 - 2j, -1j])[:, None]
    assert np.allclose(remove_chirp_offset(tone + offs), tone, atol=1e-12)
    assert np.allclose(remove_chirp_offset(offs + (1 + 2j) * n, order=1), 0, atol=1e-10)
    x = tone + offs
    before = x.copy()
    remove_chirp_offset(x, 1)
    assert np.array_equal(x, before)          # the caller's samples are not changed
    with pytest.raises(ValueError):
        remove_chirp_offset(x, 2)


@pytest.mark.parametrize("order", (0, 1))
@pytest.mark.parametrize("n_fft", (64, 256))
def test_noise_left_in_every_bin_matches_the_formula_and_a_measurement(order, n_fft):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20000, 64)) + 1j * rng.normal(size=(20000, 64))
    w = get_window("hann", 64)
    p0 = np.mean(np.abs(np.fft.fft(x * w, n_fft)) ** 2, 0)
    p1 = np.mean(np.abs(np.fft.fft(remove_chirp_offset(x, order) * w, n_fft)) ** 2, 0)
    left = chirp_offset_noise("hann", 64, n_fft, order)
    assert np.allclose(p1 / p0, left, atol=0.02)
    if order == 0 and n_fft == 64:
        assert left[0] == pytest.approx(1 / 3, abs=0.02)   # exactly 1/3 for a periodic Hann window
        assert left[1] == left[-1] == pytest.approx(5 / 6, abs=0.01)
        assert np.all(left[2:-1] > 0.9999)


def test_default_is_unchanged_and_other_radars_refuse_the_option():
    assert rb.PipelineSettings().chirp_offset == "keep"
    with pytest.raises(ValueError, match="chirp_offset"):
        rb.RadarPipeline(gao.waveform(), rb.PipelineSettings(chirp_offset="median"))
    for wf in (rb.CWDoppler(fc=24e9, sample_rate=1000.0, n_samples=256),):
        rb.RadarPipeline(wf)
        with pytest.raises(ValueError, match="FMCW"):
            rb.RadarPipeline(wf, rb.PipelineSettings(chirp_offset="mean"))


def test_slow_receiver_noise_fills_bin_0_and_the_last_bin():
    """An FFT is circular, so a Hann window puts bin 0's residue in bin 1 and in the last bin too. A minimum range
    drops the points at 0 m and leaves those at the far end; taking each chirp's mean out removes both."""
    wf, rng = gao.waveform(), np.random.default_rng(3)
    names = ("base", "mean+half_bin", "half_bin")
    pipes = {n: rb.RadarPipeline(wf, zr.settings(n)) for n in names}
    count = {n: [0, 0] for n in names}
    for _ in range(12):
        raw = rb.simulate_frame(wf, [], rng=rng) + zr.slow_noise(wf, rng)
        for n, p in pipes.items():
            b = [d.range_bin for d in p.process(raw).detections]
            count[n][0] += b.count(0)
            count[n][1] += b.count(127)
    assert count["base"][0] > 12 and count["base"][1] > 2
    assert count["half_bin"][0] == 0 and count["half_bin"][1] == count["base"][1]
    assert count["mean+half_bin"] == [0, 0]


@pytest.mark.parametrize("complex_adc", (True, False))
@pytest.mark.parametrize("r0", (0.3, 0.5, 1.0, 1.5))
def test_close_targets_keep_range_and_speed(r0, complex_adc):
    """Moving and still targets close to the radar: found as often as before, range and speed as good."""
    wf = gao.waveform() if complex_adc else zr.real_adc_waveform()
    for row in zr.close_targets(("base", "mean+half_bin"), [r0], [0.0, 1.0], [25], wf=wf, n_runs=8):
        assert row["mean+half_bin"]["found"] == row["base"]["found"] == 1.0
        assert row["mean+half_bin"]["range_error"] < 0.1 * wf.range_resolution
        assert row["mean+half_bin"]["velocity_error"] < 0.1 * wf.velocity_resolution


def test_a_target_in_the_last_range_bin_survives():
    wf = gao.waveform()
    (row,) = zr.close_targets(("base", "mean+half_bin"), [127 * wf.range_resolution], [1.0], [25], n_runs=8)
    assert row["mean+half_bin"]["found"] == row["base"]["found"] == 1.0


def test_false_alarm_rate_near_zero_range_is_not_raised():
    """Without scaling bins 0, 1 and 127 back, CFAR would take their missing noise for a quieter neighbourhood and
    give over twice the alarms in bins 2 to 11."""
    r = zr.noise_rates(("base", "mean+half_bin"), n_frames=30, pfa=1e-2)
    assert r["mean+half_bin"]["rate"]["bins 2-11"] < 1.2 * r["base"]["rate"]["bins 2-11"]
    assert r["mean+half_bin"]["rate"]["bins 12+"] == pytest.approx(r["base"]["rate"]["bins 12+"], rel=0.02)


def test_zero_padded_range_fft():
    wf, rng = gao.waveform(), np.random.default_rng(5)
    s = rb.PipelineSettings(chirp_offset="mean", range_fft_size=512)
    raw = rb.simulate_frame(wf, [rb.Target(0.3 - 0.0153, 1.0, snr_db=-10)], rng=rng) + zr.slow_noise(wf, rng)
    best = max(rb.RadarPipeline(wf, s).process(raw).detections, key=lambda d: d.power)
    assert best.range == pytest.approx(0.3, abs=0.02) and best.velocity == pytest.approx(1.0, abs=0.01)
