"""Synthetic target injection (radarbench.inject): physics checks with fixed seeds.

What is checked, and why:

* **Linearity is exact.** Injecting B into a recording of A must give exactly the
  recording of A + B with the same noise, for every waveform family (FMCW real and
  complex, pulsed, CW, stepped-frequency, TDM-MIMO, PMCW). That is the whole basis of
  injection.
* **The injected target is found where it was put**: range error < 0.3 range bin AND
  velocity error < 0.3 velocity bin, with real targets already in the recording,
  which must not move.
* **Its strength is right**: SNR mode lands within 0.5 dB of the requested SNR, and the
  detection rate in pure noise follows the detection-theory Pd curve (Swerling 0,
  square-law detector) within binomial statistics.
* **The clipping guard** works on int16 ADC data; records survive a JSON round-trip;
  the external-cube wrapper gets axes, conjugation and the velocity sign right; ADC
  scale calibration from a corner reflector recovers a known scale.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection_theory import probability_of_detection
from radarbench.inject import (
    InjectionClippingError,
    InjectionRecord,
    calibrate_adc_scale,
    estimate_noise_power,
    from_external_cube,
    inject_echo,
    inject_targets,
    score,
    score_table,
    suggest_convention,
)
from radarbench.waveforms import PMCW, TDMMIMO, CWDoppler, LFMPulse, Pulsed, SteppedFrequency, codes


def _fmcw(**kw):
    base = dict(fc=77e9, bandwidth=300e6, chirp_duration=40e-6, sample_rate=6.4e6, n_samples=256,
                n_chirps=64, idle_time=10e-6, n_rx=4)
    base.update(kw)
    return rb.FMCW(**base)


EXISTING = [rb.Target(12.0, 3.0, 10.0, snr_db=-15, label="car"),
            rb.Target(45.0, -6.0, -15.0, snr_db=-18, label="walker")]


def _centred(wf, r_bin, v_bin, angle=0.0, **kw):
    """A target whose dwell-centre range and velocity sit exactly on bin centres."""
    v = float(wf.velocity_axis()[v_bin])
    r = float(wf.range_axis()[r_bin])
    return rb.Target(r - v * wf.dwell_time / 2, v, angle, **kw)


# ---------------------------------------------------------------------------- linearity
WAVEFORMS = {
    "fmcw": (rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 32, n_rx=2), 30.0, 50.0),
    "fmcw_real": (rb.FMCW(24e9, 250e6, 100e-6, 1e6, 64, 32, complex_adc=False), 15.0, 22.0),
    "pulsed": (Pulsed(3e9, LFMPulse(10e-6, 5e6), 1e-4, 32, 10e6, n_rx=2), 3000.0, 5000.0),
    "cw": (CWDoppler(24.125e9, 10e3, 512, 2, rx_spacing=0.006), 30.0, 10.0),
    "cw_real": (CWDoppler(10.525e9, 8e3, 1024, complex_adc=False), 30.0, 10.0),
    "stepped": (SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=32, n_rx=2),
                30.0, 50.0),
    "tdm_mimo": (TDMMIMO(rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 64, n_rx=4), 2), 30.0, 50.0),
    "pmcw": (PMCW(fc=79e9, code=tuple(codes.mls(7)), chip_rate=500e6, n_periods=64, n_receivers=2), 10.0, 20.0),
    "pmcw_mimo": (PMCW(fc=79e9, code=tuple(codes.zadoff_chu(127, 3)), chip_rate=200e6, n_periods=64,
                       n_receivers=2, n_tx=2), 30.0, 50.0),
}


@pytest.mark.parametrize("name", list(WAVEFORMS))
def test_injection_is_exactly_the_linear_sum(name):
    """recording(A) + echo(B) == recording(A + B), same noise, every waveform family."""
    wf, ra, rb_ = WAVEFORMS[name]
    a = [rb.Target(ra, 2.0, 5.0, snr_db=0.0)]
    b = [rb.Target(rb_, -1.5, -10.0 if wf.n_rx > 1 else 0.0, snr_db=-5.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both = rb.simulate_frame(wf, a + b, rng=3)
        only_a = rb.simulate_frame(wf, a, rng=3)
        new, rec = inject_targets(only_a, wf, b, noise_power=1.0, snr_reference="sample")
    assert new.dtype == only_a.dtype and new.shape == only_a.shape
    assert np.max(np.abs(new - both)) < 1e-9 * np.max(np.abs(both))
    assert rec.targets[0].snr_db_sample == pytest.approx(-5.0, abs=1e-9)


@pytest.mark.parametrize("name", ["fmcw", "fmcw_real", "pulsed", "cw_real", "tdm_mimo", "pmcw"])
def test_noise_floor_is_measured_from_the_data(name):
    """The robust (median) noise estimate ignores the targets and works in any units.

    A median over N noise cells scatters by about 1.44/sqrt(N) (0.2-0.35 dB for these small
    cubes), so five recordings are averaged: within 0.3 dB on average, each within 1 dB."""
    wf, ra, _ = WAVEFORMS[name]
    errs = []
    for seed in range(5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = 250.0 * rb.simulate_frame(wf, [rb.Target(ra, 2.0, 0.0, snr_db=10.0)], rng=seed)
        errs.append(10 * math.log10(estimate_noise_power(raw, wf) / 250.0**2))
    assert abs(float(np.mean(errs))) < 0.3 and max(abs(e) for e in errs) < 1.0, errs


# ---------------------------------------------------------------------------- detection + accuracy
def _inject_scene(seed, snr_db=20.0):
    wf = _fmcw()
    raw = rb.simulate_frame(wf, EXISTING, rng=seed)
    tgt = rb.Target(27.3, -2.2, 5.0, snr_db=snr_db, label="injected")
    new, rec = inject_targets(raw, wf, [tgt])
    return wf, raw, new, rec


def test_injected_target_found_with_sub_bin_range_and_velocity():
    worst_r = worst_v = 0.0
    for seed in range(6):
        wf, raw, new, rec = _inject_scene(seed)
        res = rb.RadarPipeline(wf).process(new)
        (s,) = score(res, rec)
        assert s.detected, score_table([s])
        worst_r, worst_v = max(worst_r, abs(s.range_error_bins)), max(worst_v, abs(s.velocity_error_bins))
    assert worst_r < 0.3, f"range error {worst_r:.3f} bin"
    assert worst_v < 0.3, f"velocity error {worst_v:.3f} bin"


def test_existing_targets_are_unchanged():
    wf, raw, new, rec = _inject_scene(11)
    before = rb.RadarPipeline(wf).process(raw)
    after = rb.RadarPipeline(wf).process(new)
    rbin, vbin = rec.range_bin, rec.velocity_bin
    for truth in EXISTING:
        mb = rb.match_detections(before.detections, [truth])[0]
        ma = rb.match_detections(after.detections, [truth])[0]
        assert mb.matched and ma.matched
        assert abs(ma.range_error - mb.range_error) < 0.01 * rbin
        assert abs(ma.velocity_error - mb.velocity_error) < 0.01 * vbin
    # and the only thing added is the noise-free echo of the injected target
    echo = rb.simulate_frame(wf, [rb.Target(27.3, -2.2, 5.0, snr_db=rec.targets[0].snr_db_sample)],
                             noise=False) * math.sqrt(rec.noise_power)
    assert np.allclose(new - raw, echo, atol=1e-12)


def test_truth_is_at_the_dwell_centre():
    wf, _raw, _new, rec = _inject_scene(0)
    t = rec.targets[0]
    assert t.range_at_start == 27.3
    assert t.range == pytest.approx(27.3 - 2.2 * wf.dwell_time / 2)
    assert t.velocity == -2.2


# ---------------------------------------------------------------------------- strength
@pytest.mark.parametrize("requested", [15.0, 20.0, 25.0])
def test_snr_mode_lands_on_the_requested_snr(requested):
    """Detection.snr_db of a bin-centred injected target, averaged over 8 noise draws, within 0.5 dB."""
    wf = _fmcw()
    got = []
    for seed in range(8):
        raw = rb.simulate_frame(wf, EXISTING, rng=100 + seed)
        new, rec = inject_targets(raw, wf, [_centred(wf, 60, 28, snr_db=requested)])
        (s,) = score(rb.RadarPipeline(wf).process(new), rec)
        assert s.detected
        got.append(s.measured_snr_db)
    # E|s + n|^2 = S + N: the measured peak includes one noise power
    expect = 10 * math.log10(10 ** (requested / 10) + 1)
    assert abs(float(np.mean(got)) - expect) < 0.5


def test_snr_mode_scales_to_the_recordings_units():
    """A recording in ADC counts (noise 300 counts rms) gets an echo in counts too."""
    wf = _fmcw(n_rx=1)
    raw = 300.0 * rb.simulate_frame(wf, [], rng=4)
    new, rec = inject_targets(raw, wf, [rb.Target(30.0, 1.0, snr_db=-10.0)], snr_reference="sample")
    assert 10 * math.log10(rec.noise_power / 300.0**2) == pytest.approx(0.0, abs=0.5)
    added = new - raw
    assert 10 * math.log10(np.mean(np.abs(added) ** 2) / rec.noise_power) == pytest.approx(-10.0, abs=1e-6)


def _binom_tail(k: int, n: int, p: float) -> float:
    """Two-sided binomial tail probability of a count as extreme as k."""
    def pmf(i):
        if p in (0.0, 1.0):
            return float(i == round(n * p))
        return math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * math.log(p) + (n - i) * math.log1p(-p))
    lo = sum(pmf(i) for i in range(0, k + 1))
    hi = sum(pmf(i) for i in range(k, n + 1))
    return min(1.0, 2 * min(lo, hi))


def test_detection_rate_follows_the_pd_curve():
    """Inject into pure noise at several SNRs; a single-cell square-law detector at Pfa = 1e-3,
    thresholded on the noise the injector *measured*, must detect at the Swerling-0 rate."""
    wf = rb.FMCW(fc=24e9, bandwidth=250e6, chirp_duration=50e-6, sample_rate=2e6, n_samples=64, n_chirps=32,
                 idle_time=10e-6)
    wr, wd = rb.get_window("hann", 64), rb.get_window("hann", 32)
    cell_gain = float(np.sum(wr**2) * np.sum(wd**2))  # noise power of one range-Doppler cell / noise per sample
    pfa, k, j, n = 1e-3, 20, 20, 300
    fa = cells = 0
    for snr in (5.0, 8.0, 10.0, 12.0, 14.0):
        hits = 0
        for trial in range(n):
            raw = rb.simulate_frame(wf, [], rng=7919 * int(snr) + trial)
            new, rec = inject_targets(raw, wf, [_centred(wf, j, k, snr_db=snr)])
            p = np.abs(rb.range_doppler(new, wf, static_clutter_removal=False)[0]) ** 2
            thr = rec.noise_power * cell_gain * -math.log(pfa)
            hits += bool(p[k, j] > thr)
            m = np.ones(p.shape, bool)
            m[k - 3:k + 4, j - 3:j + 4] = False
            fa += int(np.count_nonzero(p[m] > thr))
            cells += int(m.sum())
        theory = probability_of_detection(snr, pfa, 1, 0)
        assert _binom_tail(hits, n, theory) > 1e-4, f"SNR {snr} dB: Pd {hits / n:.3f} vs theory {theory:.3f}"
    # and the threshold built on the measured noise gives the false-alarm rate it promises
    assert abs(fa / cells - pfa) < 4 * math.sqrt(pfa / cells) + 0.1 * pfa


# ---------------------------------------------------------------------------- RCS mode + calibration
HW = rb.RadarHardware(tx_power_w=0.01, tx_gain_db=12, rx_gain_db=12, noise_figure_db=12)


@pytest.mark.parametrize("reflector_range", [20.0, 20.27])
def test_adc_scale_from_a_corner_reflector(reflector_range):
    """Recording = 37 counts per sqrt(kT0FB) x (echo + noise 1.6x thermal). Calibration finds 37 within 2 %."""
    wf = _fmcw()
    rng = np.random.default_rng(1)
    clean = rb.simulate_frame(wf, [rb.Target(reflector_range, 0.0, 0.0, rcs=10.0),
                                   rb.Target(45.0, 4.0, 20.0, snr_db=-12)], hardware=HW, noise=False)
    noise = 1.6 * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)) / math.sqrt(2)
    scale = calibrate_adc_scale(37.0 * (clean + noise), wf, reflector_range, 10.0, HW)
    assert scale == pytest.approx(37.0, rel=0.02)


def test_rcs_mode_with_calibrated_scale_matches_a_real_echo():
    """An RCS-mode injected target is exactly as strong as the same target recorded for real."""
    wf = _fmcw(n_rx=1)
    noise = 1.6 * rb.simulate_frame(wf, [], rng=2)
    real = 37.0 * (rb.simulate_frame(wf, [rb.Target(33.0, 2.0, rcs=0.5)], hardware=HW, noise=False) + noise)
    new, rec = inject_targets(37.0 * noise, wf, [rb.Target(33.0, 2.0, rcs=0.5)], HW, scale=37.0)
    assert np.allclose(new, real)
    t = rec.targets[0]
    assert t.mode == "rcs" and t.rcs == 0.5 and rec.scale_mode == "adc_scale"
    # its SNR is reported against this recording's measured noise (1.6x thermal = -4.1 dB)
    from radarbench.budget import per_sample_snr
    thermal = 10 * math.log10(per_sample_snr(wf, HW, 0.5, 33.0))
    assert t.snr_db_sample == pytest.approx(thermal - 20 * math.log10(1.6), abs=0.5)


def test_rcs_mode_needs_hardware():
    wf = _fmcw(n_rx=1)
    with pytest.raises(ValueError, match="hardware"):
        inject_targets(rb.simulate_frame(wf, [], rng=0), wf, [rb.Target(20.0, 1.0, rcs=1.0)])


# ---------------------------------------------------------------------------- clipping guard
def test_clipping_guard_on_int16():
    wf = _fmcw(n_rx=1, complex_adc=False)
    raw = np.rint(300.0 * rb.simulate_frame(wf, [], rng=9)).astype(np.int16)
    # a sensible target fits: result stays int16 and differs only by the rounded echo
    new, rec = inject_targets(raw, wf, [rb.Target(30.0, 1.0, snr_db=20.0)])
    assert new.dtype == np.int16 and rec.clipping["n_clipped"] == 0
    assert rec.clipping["limits"] == [-32768.0, 32767.0]
    # a huge one would overflow the ADC: refused by default ...
    big = [rb.Target(30.0, 1.0, snr_db=-80.0 + 200.0)]
    with pytest.raises(InjectionClippingError):
        inject_targets(raw, wf, big)
    # ... or clipped like a real ADC, with a warning
    with pytest.warns(UserWarning, match="ADC range"):
        new, rec = inject_targets(raw, wf, big, on_clip="warn")
    assert new.dtype == np.int16 and rec.clipping["n_clipped"] > 0
    assert new.max() == 32767 and new.min() == -32768


def test_clipping_guard_on_normalised_float_and_already_clipped_warning():
    wf = _fmcw(n_rx=1)
    raw = 0.01 * rb.simulate_frame(wf, [], rng=1)
    with pytest.raises(InjectionClippingError):
        inject_targets(raw, wf, [rb.Target(30.0, 1.0, snr_db=80.0)], adc_limits=1.0)
    clipped = raw.copy()
    clipped[0, 0, 0] = 1.0 + 0j
    with pytest.warns(UserWarning, match="already touches"):
        inject_targets(clipped, wf, [rb.Target(30.0, 1.0, snr_db=10.0)], adc_limits=1.0)


# ---------------------------------------------------------------------------- record
def test_record_json_round_trip(tmp_path):
    wf, _raw, _new, rec = _inject_scene(0)
    path = tmp_path / "inj.json"
    rec.save(path)
    back = InjectionRecord.load(path)
    assert back == rec
    assert back.truth()[0].range == rec.targets[0].range
    # CW: no range, NaN must survive JSON (stored as the string "nan")
    cw = WAVEFORMS["cw"][0]
    _, rec_cw = inject_targets(rb.simulate_frame(cw, [], rng=0), cw, [rb.Target(10.0, 1.0, snr_db=20.0)])
    back_cw = InjectionRecord.from_json(rec_cw.to_json())
    assert math.isnan(back_cw.range_bin) and back_cw.targets[0].velocity == 1.0


def test_score_reports_misses():
    wf = _fmcw(n_rx=1)
    raw = rb.simulate_frame(wf, [], rng=0)
    new, rec = inject_targets(raw, wf, [rb.Target(30.0, 1.0, snr_db=-10.0, label="too_weak")])
    (s,) = score(rb.RadarPipeline(wf).process(new), rec)
    assert not s.detected and math.isnan(s.range_error) and math.isnan(s.velocity_error)
    assert "missed" in score_table([s])


# ---------------------------------------------------------------------------- external cubes
def test_external_cube_axes_and_conjugation_round_trip():
    wf = _fmcw(n_rx=4, n_chirps=32, n_samples=128)
    tgt = rb.Target(25.0, 3.0, 12.0, snr_db=0.0)
    ours = rb.simulate_frame(wf, [tgt], noise=False)
    foreign = np.conj(np.transpose(ours, (1, 2, 0)))  # (chirp, sample, rx), opposite phase convention
    back, wf2 = from_external_cube(foreign, wf, axes="pulse,sample,channel", conjugate=True)
    assert wf2 is wf and np.array_equal(back, ours)
    frames = np.stack([foreign, foreign])
    back4, _ = from_external_cube(frames, wf, axes="frame,chirp,sample,rx", conjugate=True)
    assert back4.shape == (2,) + wf.raw_shape and np.array_equal(back4[1], ours)
    one = ours[0]
    back1, _ = from_external_cube(one.T, _fmcw(n_rx=1, n_chirps=32, n_samples=128), axes="sample,chirp")
    assert np.array_equal(back1[0], one)
    with pytest.raises(ValueError, match="expects"):
        from_external_cube(foreign, wf, axes="sample,pulse,rx")
    # the helper spots the conjugated convention from one known target
    sug = suggest_convention(foreign, wf, tgt, axes="chirp,sample,rx")
    assert sug["conjugate"] is True and sug["doppler_sign"] == 1


@pytest.mark.parametrize("velocity", [3.0, -4.5])
def test_external_cube_doppler_sign(velocity):
    """doppler_sign=-1 negates every velocity (like the device readers), and range stays right."""
    wf = _fmcw(n_rx=1)
    tgt = rb.Target(30.0, velocity, snr_db=-15.0)
    cube = rb.simulate_frame(wf, [tgt], noise=False)
    noise = rb.simulate_frame(wf, [], rng=4)
    for sign in (1, -1):
        raw, wf2 = from_external_cube(cube, wf, axes="rx,chirp,sample", doppler_sign=sign)
        if sign == -1:
            assert wf2.chirps_reversed is True
            assert np.array_equal(raw, rb.simulate_frame(wf2, [tgt], noise=False))
        new, rec = inject_echo(noise, wf2, raw, [tgt.at(wf.dwell_time / 2)])
        res = rb.RadarPipeline(wf2).process(new)
        m = rb.match_detections(res.detections, [rb.Target(tgt.at(wf.dwell_time / 2).range, sign * velocity)],
                                max_range_error=3 * rec.range_bin, max_velocity_error=3 * rec.velocity_bin)[0]
        assert m.matched, f"sign {sign}: velocity should read {sign * velocity:+.1f} m/s"
        assert abs(m.range_error) < 0.3 * rec.range_bin
        assert abs(m.velocity_error) < 0.3 * rec.velocity_bin
    sug = suggest_convention(cube, wf, rb.Target(30.0, -velocity))
    assert sug["conjugate"] is False and sug["doppler_sign"] == -1


def test_inject_echo_snr_scaling_and_score():
    wf = _fmcw(n_rx=2)
    tgt = _centred(wf, 70, 40, snr_db=0.0)
    echo = 1e-3 * rb.simulate_frame(wf, [tgt], noise=False)  # arbitrary units from "another simulator"
    raw = rb.simulate_frame(wf, EXISTING, rng=8)
    new, rec = inject_echo(raw, wf, echo, [tgt.at(wf.dwell_time / 2)], snr_db=20.0)
    assert rec.targets[0].snr_db_range_doppler == pytest.approx(20.0)
    (s,) = score(rb.RadarPipeline(wf).process(new), rec)
    assert s.detected and abs(s.range_error_bins) < 0.3 and abs(s.velocity_error_bins) < 0.3
    assert abs(s.measured_snr_db - 20.0) < 1.0


def test_suggest_convention_mid_range_tie_is_broken_by_angle_or_flagged():
    """Reviewer case: complex FMCW, target near max_range/2, so the conjugated mirror lands in the same bin.
    With 4 receivers the known angle (+10 deg; conjugation flips it) settles it; with 1 receiver it is
    reported as ambiguous instead of silently picking a wrong row."""
    wf = rb.FMCW(77e9, 1.2e9, 40e-6, 6.4e6, 256, 64, n_rx=4)
    tgt = rb.Target(wf.max_range / 2 + 0.02, 7.0, 10.0, snr_db=0.0)
    foreign = np.conj(rb.simulate_frame(wf, [tgt], noise=False))
    sug = suggest_convention(foreign, wf, tgt)
    assert (sug["conjugate"], sug["doppler_sign"]) == (True, 1) and not sug["ambiguous"]
    wf1 = rb.FMCW(77e9, 1.2e9, 40e-6, 6.4e6, 256, 64, n_rx=1)
    foreign1 = np.conj(rb.simulate_frame(wf1, [rb.Target(tgt.range, 7.0, snr_db=0.0)], noise=False))
    with pytest.warns(UserWarning, match="ambiguous"):
        sug1 = suggest_convention(foreign1, wf1, rb.Target(tgt.range, 7.0))
    assert sug1["ambiguous"]
