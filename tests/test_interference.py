"""Mutual radar interference vs closed-form theory (radarbench.interference).

Every test compares the simulation with an independent prediction: burst
duration = IF band width / |slope difference|, Friis' one-way equation for the
received power, the Parseval floor rise 1 + INR f, the equal-slope ghost formula,
each mitigation's SINR vs its own loss formula, and chirp randomization's
coherent-gain loss. Real targets are always scored on range AND velocity vs
truth. Fixed seeds throughout.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from radarbench.budget import RadarHardware
from radarbench.interference import (
    CWEmitter,
    FMCWEmitter,
    HoppingFMCW,
    InterferingRadar,
    PulsedEmitter,
    adaptive_noise_cancel,
    burg,
    burst_duration,
    detect_interference,
    interference_subspace,
    interpolate_corrupted,
    mitigate,
    mvdr_beam,
    noise_floor_rise_db,
    one_way_inr,
    reference_channel,
    spatial_null,
    steering_raw,
    zero_corrupted,
)
from radarbench.pipeline import PipelineSettings, RadarPipeline
from radarbench.processing import doppler_process, get_window
from radarbench.simulate import CartesianTarget, Target, simulate_frame
from radarbench.waveforms import FMCW, CWDoppler, Pulsed, RectPulse
from radarbench.waveforms.base import C

HW = RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)


def fmcw77(n_rx=8, complex_adc=True, n_chirps=128):
    """0.195 m range bins to 50 m (complex), 0.30 m/s velocity bins to +-19.4 m/s."""
    return FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                n_samples=256, n_chirps=n_chirps, n_rx=n_rx, complex_adc=complex_adc)


def offset_for_burst(wf, em, d, t_burst, f_target):
    """Timing offset that puts the beat frequency at ``f_target`` at fast time ``t_burst``
    (same chirp period for both radars). Solves f_v + S_v t - f_i - S_i (t - Delta) = f_target."""
    delta = (f_target - (wf.fc - em.start_frequency) - (wf.slope - em.slope) * t_burst) / em.slope
    return (delta - d / C) % em.period


def rd_power(wf, x):
    rd = doppler_process(wf.range_compress(x, "hann"), "hann", wf.n_pulses)
    return np.sum(np.abs(rd) ** 2, axis=0)


def sinr_db(wf, x, tgt):
    """(P_cell - F) / F at the target's cell; F = mean power away from the target."""
    p = rd_power(wf, x)
    i = int(np.argmin(abs(wf.range_axis() - tgt.range)))
    j = int(np.argmin(abs(wf.velocity_axis() - tgt.velocity)))
    keep = np.ones_like(p, bool)
    keep[:, max(0, i - 6):i + 7] = False
    keep[:, :4] = False
    f = p[keep].mean()
    return 10 * np.log10(max(p[j, i] - f, 1e-12) / f)


def score(wf, x, tgt):
    """(n detections, range error, velocity error) of the detection nearest the truth."""
    fr = RadarPipeline(wf).process(x)
    if not fr.detections:
        return 0, math.inf, math.inf
    d = min(fr.detections, key=lambda d: abs(d.range - tgt.range) / 0.2 + abs(d.velocity - tgt.velocity) / 0.3)
    return len(fr.detections), d.range - tgt.range, d.velocity - tgt.velocity


# ---------------------------------------------------------------------------
# 1. burst duration = IF band width / |S_v - S_i|
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("complex_adc", [True, False])
@pytest.mark.parametrize("b_i, f0", [(0.8e9, 0.0), (0.4e9, 0.0), (-1.2e9, 1.2e9)])
def test_burst_duration_matches_band_over_slope_difference(complex_adc, b_i, f0):
    wf = fmcw77(n_rx=1, complex_adc=complex_adc)
    em = FMCWEmitter.like(wf, bandwidth=b_i, start_frequency=wf.fc + f0)  # a down-chirp starts high
    lo, hi = (0.0, wf.sample_rate) if complex_adc else (-wf.sample_rate / 2, wf.sample_rate / 2)
    off = offset_for_burst(wf, em, 30.0, 12e-6, 0.5 * (lo + hi))
    ir = InterferingRadar(em, position=(0, 30, 0), inr_db=20, timing_offset=off)
    e = ir.echo(wf, 0.0, [], None, None)[0]
    n_on = (np.abs(e) > 0).sum(axis=1)
    theory = burst_duration(wf, em) * wf.sample_rate  # samples
    assert theory == pytest.approx(wf.sample_rate / abs(wf.slope - em.slope) * wf.sample_rate)
    assert np.all(np.abs(n_on - theory) <= 1), (n_on[:5], theory)


def test_quasi_static_filter_matches_oversampled_fft_filter():
    """The instantaneous-frequency brick wall vs filtering an 8x oversampled mixer output
    with an ideal FFT filter [0, fs) and decimating: same burst, same samples. The
    quasi-static picture needs a burst time-bandwidth product fs^2/|dS| >> 1 (here 20);
    below that, the filter's own response (Fresnel ripples) blurs the edges by
    about sqrt(1/|dS|)."""
    wf = fmcw77(n_rx=1, n_chirps=4)
    L = 8
    wf_os = FMCW(fc=wf.fc, bandwidth=wf.bandwidth, chirp_duration=wf.chirp_duration, idle_time=wf.idle_time,
                 sample_rate=wf.sample_rate * L, n_samples=wf.n_samples * L, n_chirps=4, n_rx=1)
    em = FMCWEmitter.like(wf, bandwidth=1.0e9)
    off = offset_for_burst(wf, em, 25.0, 12.8e-6, 5e6)
    kw = dict(position=(0, 25, 0), inr_db=0.0, timing_offset=off, phase=0.3)
    fast = InterferingRadar(em, **kw).echo(wf, 0.0, [], None, None)[0]
    wide = InterferingRadar(em, if_band=(-wf_os.sample_rate / 2, wf_os.sample_rate / 2), **kw)
    x = wide.echo(wf_os, 0.0, [], None, None)[0]
    f = np.fft.fftfreq(x.shape[1], 1 / wf_os.sample_rate)
    ref = np.fft.ifft(np.fft.fft(x, axis=1) * ((f >= 0) & (f < wf.sample_rate)), axis=1)[:, ::L]
    t_fast = np.abs(fast) ** 2 > 0.25
    t_ref = np.abs(ref) ** 2 > 0.25  # a brick wall cuts a sweeping tone at half amplitude (Fresnel edge)
    assert np.all(np.abs(t_fast.sum(1) - t_ref.sum(1)) <= 2)  # <= 1 sample at each edge
    assert np.sum(np.abs(ref) ** 2) == pytest.approx(np.sum(np.abs(fast) ** 2), rel=0.1)  # same energy
    core = t_fast & np.roll(t_fast, 2, 1) & np.roll(t_fast, -2, 1)  # away from the edges
    err = np.abs(fast[core] - ref[core]) / np.abs(fast[core])
    assert np.median(err) < 0.25  # Fresnel ripple of a TB = 20 burst: ~1/sqrt(TB) in amplitude


# ---------------------------------------------------------------------------
# 2. received power: one-way (Friis) radar equation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("complex_adc", [True, False])
def test_interference_power_follows_one_way_equation(complex_adc):
    wf = fmcw77(n_rx=1, complex_adc=complex_adc)
    em = FMCWEmitter.like(wf, bandwidth=0.8e9)
    for d in (20.0, 80.0):
        off = offset_for_burst(wf, em, d, 12e-6, 0.0 if not complex_adc else 5e6)
        ir = InterferingRadar(em, position=(0, d, 0), tx_power_w=0.01, tx_gain_db=12, timing_offset=off)
        e = ir.echo(wf, 0.0, [], HW, None)[0]
        x = e if complex_adc else e.real
        on = np.abs(e) > 0
        lam = C / em.centre_frequency
        pr = 0.01 * 10 ** 1.2 * 10 ** 1.0 * lam ** 2 / (4 * np.pi * d) ** 2
        pn = 1.380649e-23 * 290 * 10 ** 1.4 * wf.noise_bandwidth
        assert np.mean(np.abs(x[on]) ** 2) == pytest.approx(pr / pn, rel=0.02)
    # one-way: 4x the distance -> 12 dB less (an echo would lose 24 dB)
    assert 10 * np.log10(one_way_inr(1, 0, 0, 0.004, 20, 1e6, 0) / one_way_inr(1, 0, 0, 0.004, 80, 1e6, 0)) \
        == pytest.approx(12.04, abs=0.01)


# ---------------------------------------------------------------------------
# 3. noise-floor rise vs INR and duty (Parseval)
# ---------------------------------------------------------------------------

def _burst_fraction_theory(wf, em, d, off, n_chirps):
    """Closed-form share of samples inside a burst: intersect, chirp by chirp, the
    interval where the other radar's ramp is on with the interval where the linear
    beat frequency lies inside [0, fs) and with the sampling window."""
    ts = wf.n_samples / wf.sample_rate
    total = 0.0
    for m in range(n_chirps):
        tm = m * wf.pri
        for k in range(int((tm - d / C - off) // em.period) - 1, int((tm + ts - d / C - off) // em.period) + 2):
            a = k * em.period + d / C + off - tm  # when ramp k is heard, in victim fast time
            on = (max(a, 0.0), min(a + em.chirp_duration, ts))
            # beat(t) = (f_v - f_i) + S_v t - S_i (t - a) = c0 + ds t
            c0, ds = wf.fc - em.start_frequency + em.slope * a, wf.slope - em.slope
            t1, t2 = sorted(((0.0 - c0) / ds, (wf.sample_rate - c0) / ds))
            lo, hi = max(on[0], t1), min(on[1], t2)
            total += max(0.0, hi - lo)
    return total / (n_chirps * ts)


@pytest.mark.parametrize("inr_db", [10.0, 25.0])
def test_noise_floor_rise_matches_inr_times_duty(inr_db):
    wf = fmcw77(n_rx=1)
    em = FMCWEmitter.like(wf, bandwidth=0.5e9, idle_time=wf.idle_time + 37e-9)  # PRIs differ by 37 ns
    d = 35.0
    off = offset_for_burst(wf, em, d, 10e-6, 5e6)
    ir = InterferingRadar(em, position=(0, d, 0), inr_db=inr_db, timing_offset=off, seed=4)
    clean = simulate_frame(wf, [], rng=1)
    raw = simulate_frame(wf, [], rng=1, effects=[ir])
    duty = _burst_fraction_theory(wf, em, d, off, wf.n_chirps)
    assert 0.02 < duty < 0.1
    pred = noise_floor_rise_db(10 ** (inr_db / 10), duty)
    # rectangular range window: Parseval says the mean over range bins is exactly sum |x|^2
    rise = 10 * np.log10(np.mean(np.abs(np.fft.fft(raw, axis=-1)) ** 2) / np.mean(np.abs(np.fft.fft(clean, axis=-1)) ** 2))
    assert rise == pytest.approx(pred, abs=0.15), (rise, pred)
    # the burst sweeps the whole band, so the energy is spread over range: the *median*
    # of the range-Doppler map rises too (a rise of the noise floor, not one peak)
    med = 10 * np.log10(np.median(rd_power(wf, raw)) / np.median(rd_power(wf, clean)))
    assert med > pred - 4.0


# ---------------------------------------------------------------------------
# 4. equal slopes: ghosts at the predicted range and velocity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vy, df", [(0.0, 0.0), (-6.0, 0.0), (4.0, 1e3), (-10.0, -2.5e3)])
def test_equal_slope_ghost_range_and_velocity(vy, df):
    wf = fmcw77()
    em = FMCWEmitter.like(wf, start_frequency=wf.fc + df)
    ir = InterferingRadar(em, position=(3, 40, 0), velocity=(0, vy, 0), timing_offset=15e-9, inr_db=-5,
                          inr_ref_m=40, seed=1)
    car = CartesianTarget(x=-4, y=30, vx=2.0, vy=-5.0, snr_db=-12, label="car")
    t_mid = wf.dwell_time / 2
    raw = simulate_frame(wf, [car], rng=3, effects=[ir])
    fr = RadarPipeline(wf, PipelineSettings(clutter="none")).process(raw)  # keep a 0 m/s ghost
    gr, gv = ir.ghost_truth(wf, t_mid)
    truth = car.at(t_mid)
    near = lambda r, v: min(fr.detections, key=lambda d: abs(d.range - r) / 0.2 + abs(d.velocity - v) / 0.3)  # noqa: E731
    g, c = near(gr, gv), near(truth.range, truth.velocity)
    assert abs(g.range - gr) < 0.25 * wf.range_resolution, (g.range, gr)
    assert abs(g.velocity - gv) < 0.25 * wf.velocity_resolution, (g.velocity, gv)
    assert abs(c.range - truth.range) < 0.25 * wf.range_resolution
    assert abs(c.velocity - truth.velocity) < 0.25 * wf.velocity_resolution
    if vy:  # the ghost moves at HALF the closing speed (one-way path, radar divides by 2)
        assert gv == pytest.approx(vy * 40 / math.hypot(3, 40) / 2 + C * (wf.fc - em.start_frequency)
                                   / (2 * wf.centre_frequency), abs=0.05)


# ---------------------------------------------------------------------------
# 5. mitigation: SINR and detection recovery, range AND velocity vs truth
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def jammed():
    wf = fmcw77()
    tgt = Target(25.0, -6.0, -10.0, snr_db=-30)
    em = FMCWEmitter.like(wf, bandwidth=0.8e9, idle_time=wf.idle_time + 20e-9)
    az, d = math.radians(35), 40.0
    ir = InterferingRadar(em, position=(d * math.sin(az), d * math.cos(az), 0), inr_db=35,
                          timing_offset=offset_for_burst(wf, em, d, 12.8e-6, 5e6), seed=3)
    raw = simulate_frame(wf, [tgt], rng=5, effects=[ir])
    clean = simulate_frame(wf, [tgt], rng=5)
    return wf, tgt, ir, raw, clean, detect_interference(raw)


def _window_sinr_loss_db(w, keep, noise_extra=None):
    """SINR change of a coherent sum when samples are dropped (keep = 0/1 weights per sample)
    or carry extra noise power: signal ~ (sum w keep)^2, noise ~ sum w^2 (keep^2 + extra)."""
    extra = 0 if noise_extra is None else noise_extra
    s = (np.sum(w * keep) / np.sum(w)) ** 2
    n = np.sum(w ** 2 * (keep ** 2 + extra)) / np.sum(w ** 2)
    return 10 * np.log10(s / n)


def test_detector_flags_the_bursts(jammed):
    wf, tgt, ir, raw, clean, m = jammed
    truth = np.abs(ir.echo(wf, 0.0, [], None, None)[0]) > 0
    assert m[0][truth].all()  # every corrupted sample found
    assert m[0][~truth].mean() < 0.025  # few clean samples thrown away (2 guard samples each side)
    md = detect_interference(raw, method="derivative")
    assert md[0][truth].mean() > 0.99
    assert detect_interference(clean).mean() < 0.01


def test_each_mitigation_recovers_sinr_and_detection(jammed):
    wf, tgt, ir, raw, clean, m = jammed
    ref = reference_channel([ir], wf, 0.0, coupling_db=-6, rng=7)
    s_clean, s_raw = sinr_db(wf, clean, tgt), sinr_db(wf, raw, tgt)
    assert s_raw < s_clean - 15  # the floor rose by ~21 dB: the target is buried
    n, dr, dv = score(wf, raw, tgt)
    assert not (abs(dr) < 0.2 and abs(dv) < 0.3 and n < 4)
    w = get_window("hann", wf.n_samples)
    keep = (~m[0, 0]).astype(float)  # bursts sit at the same fast time in every chirp here
    pred = {"zero": _window_sinr_loss_db(w, keep), "interpolate": 0.0,
            "anc": _window_sinr_loss_db(w, np.ones_like(w), noise_extra=(1 - keep) * 10 ** 0.6),
            "null": 10 * np.log10(8 / 7)}  # N/(N-1): one noise dimension removed, target ~kept
    for meth, tol in (("zero", 0.7), ("window", None), ("interpolate", 0.7), ("anc", 0.7), ("null", 0.5)):
        out, _ = mitigate(raw, meth, reference=ref, mask=m)
        s = sinr_db(wf, out, tgt)
        assert s - s_raw > 15, meth
        if tol is not None:
            assert s - s_clean == pytest.approx(pred[meth], abs=tol), (meth, s - s_clean, pred[meth])
        n, dr, dv = score(wf, out, tgt)
        assert abs(dr) < 0.25 * wf.range_resolution and abs(dv) < 0.25 * wf.velocity_resolution, (meth, dr, dv)


def test_windowed_zeroing_lowers_leakage_of_a_strong_target():
    """A hard-edged hole leaks a strong target into other range bins; tapered edges leak less."""
    wf = fmcw77(n_rx=1, n_chirps=8)
    raw = simulate_frame(wf, [Target(20.0, 0.0, snr_db=40)], rng=0)
    m = np.zeros(raw.shape, bool)
    m[..., 100:110] = True
    leak = []
    for taper in (0, 12):
        x, _ = zero_corrupted(raw, m, taper=taper)
        p = np.abs(wf.range_compress(x, "hann")).mean(axis=(0, 1)) ** 2
        i = int(np.argmin(abs(wf.range_axis() - 20)))
        far = np.r_[0:i - 20, i + 20:len(p)]
        leak.append(10 * np.log10(p[far].mean() / p[i]))
    assert leak[1] < leak[0] - 6


def test_burg_recovers_ar_coefficients_and_fills_gaps():
    rng = np.random.default_rng(0)
    # AR(2) with poles at 0.9 exp(+-j 0.6): a = [1, -2 r cos w, r^2]
    r, w0 = 0.9, 0.6
    a_true = np.array([1, -2 * r * math.cos(w0), r * r])
    e = rng.standard_normal(20000)
    x = np.zeros_like(e)
    for n in range(2, len(e)):
        x[n] = e[n] - a_true[1] * x[n - 1] - a_true[2] * x[n - 2]
    a = burg([x[:10000], x[10000:]], 2)
    assert np.allclose(a.real, a_true, atol=0.02)
    # two tones through a 30-sample gap: interpolation error far below the tones
    t = np.arange(256)
    s = np.exp(2j * np.pi * 0.11 * t) + 0.5 * np.exp(2j * np.pi * 0.27 * t + 1)
    m = np.zeros(256, bool)
    m[120:150] = True
    out, _ = interpolate_corrupted((s * np.where(m, 30, 1))[None, None], m[None, None], order=8)
    assert np.max(np.abs(out[0, 0, m] - s[m])) < 1e-3


def test_anc_residual_matches_wiener_prediction(jammed):
    """Residual inside the bursts = the reference's own noise scaled by |w|^2 = 1/coupling."""
    wf, tgt, ir, raw, clean, m = jammed
    for coupling in (-6.0, 0.0, 6.0):
        ref = reference_channel([ir], wf, 0.0, coupling_db=coupling, rng=11)
        out, _ = adaptive_noise_cancel(raw, ref, mask=m, taps=1)
        resid = np.mean(np.abs(out - clean)[m] ** 2)
        # (+ a small floor ~0.03 from the array's dispersion: the burst's frequency changes by
        # ~13 MHz while it lasts, so element-to-element phase is not one constant)
        assert 10 * np.log10(resid) == pytest.approx(-coupling, abs=0.6)


def test_spatial_null_and_mvdr_beam(jammed):
    wf, tgt, ir, raw, clean, m = jammed
    U = interference_subspace(raw, m)
    out, _ = spatial_null(raw, mask=m, subspace=U)
    # the projection removes the interference everywhere: residual P x_interference well below
    # the unit noise (it was 35 dB above it)
    resid, _ = spatial_null(ir.echo(wf, 0.0, [], None, None), mask=m, subspace=U)
    assert np.mean(np.abs(resid) ** 2) < 0.05
    fr = RadarPipeline(wf).process(out)
    d = min(fr.detections, key=lambda d: abs(d.range - tgt.range))
    assert abs(d.range - tgt.range) < 0.05 and abs(d.velocity - tgt.velocity) < 0.08
    assert abs(d.angle_deg - tgt.angle_deg) < 2.0
    # MVDR beam toward the target: the interference (35 dB) is suppressed to below the noise
    y, _ = mvdr_beam(raw, steering_raw(wf, tgt.angle_deg), mask=m)
    yi, _ = mvdr_beam(ir.echo(wf, 0.0, [], None, None), steering_raw(wf, tgt.angle_deg), mask=m)
    assert np.mean(np.abs(yi) ** 2) > 0  # sanity
    wf1 = fmcw77(n_rx=1)
    p = rd_power(wf1, y)
    i = int(np.argmin(abs(wf.range_axis() - tgt.range)))
    j = int(np.argmin(abs(wf.velocity_axis() - tgt.velocity)))
    assert np.unravel_index(p.argmax(), p.shape) == (j, i)


def test_real_adc_mitigation():
    wf = fmcw77(n_rx=2, complex_adc=False)
    tgt = Target(18.0, 3.0, 0.0, snr_db=-27)
    em = FMCWEmitter.like(wf, bandwidth=0.7e9, idle_time=wf.idle_time + 15e-9)
    ir = InterferingRadar(em, position=(0, 30, 0), inr_db=30, timing_offset=offset_for_burst(wf, em, 30, 12e-6, 0.0))
    raw = simulate_frame(wf, [tgt], rng=2, effects=[ir])
    assert raw.dtype.kind == "f"
    out, m = interpolate_corrupted(raw)
    assert out.dtype.kind == "f" and m.any()
    n, dr, dv = score(wf, out, tgt)
    assert abs(dr) < 0.25 * wf.range_resolution and abs(dv) < 0.25 * wf.velocity_resolution


# ---------------------------------------------------------------------------
# 6. chirp randomization spreads the ghost by the predicted amount
# ---------------------------------------------------------------------------

def _ghost_setup(wf_victim):
    plain = fmcw77(n_rx=1)
    vbin = plain.velocity_resolution
    em = FMCWEmitter.like(plain)
    # closing at 2 x 16 velocity bins -> ghost exactly on Doppler bin -16 (no scalloping)
    ir = InterferingRadar(em, position=(0, 40, 0), velocity=(0, -2 * 16 * vbin, 0), timing_offset=20e-9,
                          inr_db=0, inr_ref_m=40, phase=0.0)
    return ir


def test_random_chirp_phases_spread_ghost_by_coherent_gain():
    plain = fmcw77(n_rx=1)
    hop = HoppingFMCW.randomized(plain, phases=True, seed=9)
    ir = _ghost_setup(plain)
    gr, gv = ir.ghost_truth(plain, plain.dwell_time / 2)
    i = int(np.argmin(abs(plain.range_axis() - gr)))
    j = int(np.argmin(abs(plain.velocity_axis() - gv)))
    p0 = rd_power(plain, ir.echo(plain, 0.0, [], None, None))
    p1 = rd_power(hop, ir.echo(hop, 0.0, [], None, None))
    w = get_window("hann", plain.n_chirps)
    pred = 10 * np.log10(np.sum(w) ** 2 / np.sum(w ** 2))  # N / 1.5 = 19.3 dB for 128 chirps
    drop = 10 * np.log10(p0[j, i] / p1[:, i].mean())
    assert drop == pytest.approx(pred, abs=0.5), (drop, pred)
    assert p1[:, i].sum() == pytest.approx(p0[:, i].sum(), rel=0.1)  # energy conserved, only spread
    assert 10 * np.log10(p1[:, i].max() / p1[:, i].mean()) < 9  # no coherent peak left
    # own targets untouched: range AND velocity vs truth with and without randomization
    tgt = Target(22.0, 4.2, 0.0, snr_db=-15)
    for wf in (plain, hop):
        n, dr, dv = score(wf, simulate_frame(wf, [tgt], rng=1), tgt)
        assert abs(dr) < 0.03 and abs(dv) < 0.03


def test_start_frequency_hops_split_ghost_as_predicted():
    plain = fmcw77(n_rx=1)
    step = plain.sample_rate / plain.n_samples  # one range bin of beat frequency
    # hops 4 range bins apart: a Hann range window leaks only into +-1 bin, so the 8 groups
    # of chirps do not overlap and each forms its own, smaller, coherent ghost
    hop = HoppingFMCW.randomized(plain, phases=False, hop_span_hz=32 * step, hop_step_hz=4 * step, seed=4)
    ir = _ghost_setup(plain)
    gr, gv = ir.ghost_truth(plain, plain.dwell_time / 2)
    i = int(np.argmin(abs(plain.range_axis() - gr)))
    j = int(np.argmin(abs(plain.velocity_axis() - gv)))
    p0 = rd_power(plain, ir.echo(plain, 0.0, [], None, None))
    p1 = rd_power(hop, ir.echo(hop, 0.0, [], None, None))
    w = get_window("hann", plain.n_chirps)
    bins = np.round(np.asarray(hop.chirp_offsets) / step).astype(int)
    for h in np.unique(bins):  # each hop value h moves its chirps' ghost by h bins
        pred = 10 * np.log10((np.sum(w[bins == h]) / np.sum(w)) ** 2)
        got = 10 * np.log10(p1[j, i + h] / p0[j, i])
        assert got == pytest.approx(pred, abs=0.5), (h, got, pred)
    tgt = Target(22.0, -4.2, 0.0, snr_db=-15)
    n, dr, dv = score(hop, simulate_frame(hop, [tgt], rng=1), tgt)
    assert abs(dr) < 0.03 and abs(dv) < 0.03


# ---------------------------------------------------------------------------
# 7. other victims and emitters
# ---------------------------------------------------------------------------

def test_pulsed_and_cw_victims_hear_fmcw_as_bursts():
    em = FMCWEmitter(start_frequency=76.9e9, bandwidth=1e9, chirp_duration=50e-6, idle_time=10e-6)
    pul = Pulsed(fc=77.2e9, pulse=RectPulse(1e-6), pri=60e-6, n_pulses=16, sample_rate=20e6)
    cw = CWDoppler(fc=77.2e9, sample_rate=40e6, n_samples=4800)
    for wf in (pul, cw):
        ir = InterferingRadar(em, position=(0, 20, 0), inr_db=10, timing_offset=3e-6)
        e = ir.echo(wf, 0.0, [], None, None)[0].ravel()
        on = np.abs(e) > 0
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])))[::2]
        # victim slope 0: duration = fs / S_i
        assert np.all(np.abs(runs - burst_duration(wf, em) * wf.sample_rate) <= 1), (runs, wf.family)


def test_cw_and_pulsed_emitters_into_fmcw():
    wf = fmcw77(n_rx=1, n_chirps=8)
    f0 = wf.fc + wf.slope * 10e-6  # the victim sweeps past this tone 10 us into each chirp
    e = InterferingRadar(CWEmitter(f0), position=(0, 20, 0), inr_db=0).echo(wf, 0.0, [], None, None)[0]
    n_on = (np.abs(e) > 0).sum(axis=1)
    assert np.all(np.abs(n_on - burst_duration(wf, CWEmitter(f0)) * wf.sample_rate) <= 1)
    pe = PulsedEmitter(f0, width=0.5e-6, pri=7e-6)
    e = InterferingRadar(pe, position=(0, 20, 0), inr_db=0, timing_offset=0).echo(wf, 0.0, [], None, None)[0]
    assert (np.abs(e) > 0).sum() <= (np.abs(InterferingRadar(CWEmitter(f0), position=(0, 20, 0), inr_db=0)
                                            .echo(wf, 0.0, [], None, None)[0]) > 0).sum()


def test_effect_needs_power_information():
    wf = fmcw77(n_rx=1, n_chirps=2)
    with pytest.raises(ValueError):
        InterferingRadar(FMCWEmitter.like(wf)).echo(wf, 0.0, [], None, None)


def test_hopping_scatterers_render_like_targets():
    """Effects' scatterers on a HoppingFMCW carry the per-chirp hop exactly like a Target
    (regression: the fast FMCW renderer used to skip it)."""
    import radarbench.simulate as sim
    from radarbench.simulate import Scatterers, _render_fmcw_separable, _render_scatterers
    wf = fmcw77(n_rx=4)
    hop = HoppingFMCW.randomized(wf, phases=True, hop_span_hz=50e6, seed=1)
    errs = {}
    for w in (wf, hop):
        t = simulate_frame(w, [Target(30.0, 2.0, 15.0, snr_db=0)], noise=False)
        sc = Scatterers(30.0 + 2.0 * w.dwell_time / 2, 2.0, 15.0, amplitude=1.0)
        exact = _render_fmcw_separable(w, sc, np.ones((1, w.raw_shape[1]), complex), tol=1e-10)
        errs[w is hop] = np.max(np.abs(_render_scatterers(w, sc) - t)) / np.max(np.abs(t))
        assert np.max(np.abs(exact - t)) / np.max(np.abs(t)) < 1e-6
        sim._FAST_FMCW = False
        try:
            assert np.max(np.abs(_render_scatterers(w, sc) - t)) / np.max(np.abs(t)) < 1e-6
        finally:
            sim._FAST_FMCW = True
    assert errs[True] == pytest.approx(errs[False], rel=0.05)  # default Taylor tolerance, same as plain FMCW
    fr = RadarPipeline(hop).process(_render_scatterers(hop, sc) + simulate_frame(hop, [], rng=0))
    d = max(fr.detections, key=lambda d: d.snr_db)
    assert abs(d.range - 30.0) < 0.03 and abs(d.velocity - 2.0) < 0.03


def test_radar_street_scenario_mitigation_recovers_detections():
    """Studio scene: bursts cause false alarms and hide a faint walker; interpolation fixes both
    and keeps range AND velocity accuracy at the interference-free level."""
    from radarbench.bench import run_chain
    from radarbench.interference import radar_street_scenario
    sc = radar_street_scenario().with_(n_frames=3)
    base = run_chain(sc, PipelineSettings()).summary
    fixed = run_chain(sc, PipelineSettings(clutter="mitigate_interp")).summary
    quiet = run_chain(sc.with_(effects=[]), PipelineSettings()).summary
    assert base["false_per_frame"] > 10 and base["pd_per_target"]["far walker"] < 1
    assert fixed["pd"] == 1.0 and fixed["false_per_frame"] <= 2
    assert fixed["range_rmse"] < 1.2 * quiet["range_rmse"] + 1e-3
    assert fixed["velocity_rmse"] < 1.2 * quiet["velocity_rmse"] + 1e-3
