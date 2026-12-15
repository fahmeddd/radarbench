"""Scanning beams (radarbench.scanning) against closed-form theory.

Every simulation test compares with a prediction worked out from the beam
pattern alone (two-way pattern, hits per scan = theta3 / omega x PRF, Blake's
beam-shape loss, the coherent CPI gain |sum w g|^2 / |sum w|^2) and, where a
target is detected, reports range AND velocity errors vs truth. Seeds are fixed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.processing import doppler_process
from radarbench.scanning import (
    BeamPattern,
    PlotExtractor,
    Scan,
    ScannedEffect,
    ScanTracker,
    beam_shape_loss_db,
    blake_beam_shape_loss_db,
    polar_to_xy,
    ppi_image,
    simulate_scan,
    steering_loss_db,
    wrap_deg,
)
from radarbench.simulate import Scatterers, sample_times
from radarbench.waveforms import LFMPulse, Pulsed

NO_NOTCH = rb.PipelineSettings(static_clutter_removal=False)


def _marine(n_pulses=16, prf=4000.0):
    """Coherent X-band (9.41 GHz) marine-style pulse radar: 4 us LFM, 2.5 MHz, one channel."""
    return Pulsed(fc=9.41e9, pulse=LFMPulse(4e-6, 2.5e6), pri=1 / prf, n_pulses=n_pulses, sample_rate=3e6)


def _cell_power(wf, raw, r, v, window="hann"):
    """Power of the range-Doppler cell nearest (r, v), after range compression and a Doppler FFT."""
    rd = doppler_process(wf.range_compress(raw), window)
    ir = int(np.argmin(np.abs(wf.range_axis() - r)))
    iv = int(np.argmin(np.abs(wf.velocity_axis() - v)))
    return float(np.sum(np.abs(rd[:, iv, ir]) ** 2))


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-300))


# ---------------------------------------------------------------------------
# beam pattern maths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["gaussian", "sinc"])
def test_pattern_one_way_3db_width_and_two_way(kind):
    p = BeamPattern(2.0, kind)
    assert p.one_way_power(1.0) == pytest.approx(0.5, abs=1e-5)  # half power at +-theta3/2
    assert p.two_way_power(0.0) == 1.0
    assert p.two_way_power(1.0) == pytest.approx(0.25, abs=1e-5)  # -6 dB two-way at the one-way 3 dB edge
    w2 = p.two_way_beamwidth_deg
    assert p.two_way_power(w2 / 2) == pytest.approx(0.5, abs=1e-6)
    if kind == "gaussian":
        assert w2 == pytest.approx(2.0 / math.sqrt(2), rel=1e-12)
    else:  # first sidelobe of a uniform aperture: -13.26 dB one-way, -26.5 dB two-way
        u = np.linspace(1.0, 3.0, 20001) * 2.0 / 0.88589
        assert _db(p.one_way_power(u)).max() == pytest.approx(-13.26, abs=0.02)


def test_blake_beam_shape_loss_closed_form():
    assert blake_beam_shape_loss_db() == pytest.approx(1.67, abs=0.005)
    assert beam_shape_loss_db("gaussian") == pytest.approx(blake_beam_shape_loss_db(), abs=1e-6)
    # coherent integration over the same span: (mean two-way voltage)^2 = [sqrt(pi/(4 ln2)) erf(sqrt(ln2))]^2
    coh = -20 * math.log10(math.sqrt(math.pi / (4 * math.log(2))) * math.erf(math.sqrt(math.log(2))))
    assert beam_shape_loss_db("gaussian", integration="coherent") == pytest.approx(coh, abs=1e-6)
    assert beam_shape_loss_db("gaussian", n_hits=1) == 0.0
    assert steering_loss_db(60.0) == pytest.approx(20 * math.log10(2), abs=1e-9)


# ---------------------------------------------------------------------------
# target amplitude vs beam position follows the two-way pattern
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["gaussian", "sinc"])
def test_amplitude_vs_beam_position_follows_two_way_pattern(kind):
    """Step the beam across a target in 0.05-beamwidth steps; the echo's peak power vs
    beam position must be the two-way pattern G^2, with the right 3 dB and 6 dB widths."""
    wf = _marine()
    th3 = 2.0
    pos = np.round(np.arange(-2.5, 2.5001, 0.05), 6) * th3
    scan = Scan.step(pos, wf.dwell_time, th3, kind, steering_loss=False)
    v_bin = wf.velocity_axis()[5]  # on a Doppler bin: the cell holds the full coherent sum
    tgt = rb.Target(2000.0, v_bin, angle_deg=0.0, snr_db=0.0)
    meas = np.array([_cell_power(wf, f.raw, tgt.at(f.dwell.t_mid).range, v_bin)
                     for f in simulate_scan(wf, scan, [tgt], n_scans=1, noise=False)])
    meas_db = _db(meas / meas[np.argmin(np.abs(pos))])
    theory_db = _db(scan.pattern.two_way_power(pos))
    ok = theory_db > -40
    err = np.abs(meas_db - theory_db)[ok]
    print(f"\n{kind}: max |measured - two-way pattern| = {err.max():.4f} dB over {ok.sum()} positions")
    assert err.max() < 0.02

    def width(level_db):  # full width where the measured curve crosses level_db (linear interpolation in dB)
        main = (meas_db > level_db) & (np.abs(pos) < 1.5 * th3)
        i_lo, i_hi = np.flatnonzero(main)[[0, -1]]
        lo = np.interp(level_db, [meas_db[i_lo - 1], meas_db[i_lo]], [pos[i_lo - 1], pos[i_lo]])
        hi = np.interp(level_db, [meas_db[i_hi + 1], meas_db[i_hi]], [pos[i_hi + 1], pos[i_hi]])
        return hi - lo

    w3, w6 = width(-3.0), width(-6.0)
    print(f"two-way 3 dB width {w3:.4f} deg (theory {scan.pattern.two_way_beamwidth_deg:.4f}); "
          f"-6 dB two-way width {w6:.4f} deg = one-way 3 dB width {th3}")
    assert w3 == pytest.approx(scan.pattern.two_way_beamwidth_deg, rel=0.01)
    assert w6 == pytest.approx(th3, rel=0.01)

    # the same scan with noise: detection on the beam axis, range AND velocity vs truth
    pipe = rb.RadarPipeline(wf, NO_NOTCH)
    er, ev = [], []
    for f in simulate_scan(wf, scan, [tgt], n_scans=1, rng=7):
        if abs(f.dwell.pointing_deg) > 0.25 * th3:
            continue
        dets = pipe.process(f.raw).detections
        tr = f.truth[0]
        d = min(dets, key=lambda x: abs(x.range - tr.range))
        er.append(d.range - tr.range)
        ev.append(d.velocity - tr.velocity)
    print(f"on-axis detections ({len(er)}): range error rms {np.sqrt(np.mean(np.square(er))):.2f} m, "
          f"velocity error rms {np.sqrt(np.mean(np.square(ev))):.3f} m/s")
    assert np.sqrt(np.mean(np.square(er))) < 0.25 * wf.range_resolution
    assert np.sqrt(np.mean(np.square(ev))) < 0.25 * wf.velocity_resolution


def test_rotating_beam_modulates_every_pulse_and_hits_per_scan():
    """Mechanical rotation: the range-compressed echo of each pulse, divided by the echo
    with the beam held on the target, equals the two-way voltage gain at that pulse's time;
    the number of pulses above the one-way 3 dB level equals theta3 / omega x PRF."""
    for rpm, th3, prf in [(24.0, 2.0, 4000.0), (12.0, 1.2, 2000.0), (48.0, 1.8, 3000.0)]:
        wf = _marine(prf=prf)
        scan = Scan.rotating(rpm, th3)
        az = 10.0
        tgt = rb.Target(2500.0, 3.0, angle_deg=az, snr_db=0.0)
        t_cross = az / scan.rotation_rate_dps
        t_start = t_cross - 2 * th3 / scan.rotation_rate_dps
        ratios, gains = [], []
        for f in simulate_scan(wf, scan, [tgt], duration=4 * th3 / scan.rotation_rate_dps, t_start=t_start,
                               noise=False):
            held = rb.simulate_frame(wf, [tgt], t0=f.dwell.t0, noise=False)
            rc, rc0 = wf.range_compress(f.raw)[0], wf.range_compress(held)[0]
            ir = int(np.argmax(np.sum(np.abs(rc0) ** 2, axis=0)))
            ratios.append(np.abs(rc[:, ir]) / np.abs(rc0[:, ir]))
            tp = sample_times(wf, f.dwell.t0)[0][:, 0]
            gains.append(scan.gain(tp, az))
        ratios, gains = np.concatenate(ratios), np.concatenate(gains)
        assert np.max(np.abs(ratios - gains)) < 1e-6
        hits_data = int(np.sum(ratios >= 0.5))  # two-way voltage 0.5 = one-way power 0.5 (3 dB)
        hits_theory = scan.hits_per_scan(prf)
        print(f"\n{rpm:g} rpm, {th3:g} deg, PRF {prf:g}: hits in 3 dB beam {hits_data} vs "
              f"theta3/omega x PRF = {hits_theory:.2f}")
        assert abs(hits_data - hits_theory) <= 1.0


# ---------------------------------------------------------------------------
# scan loss vs theory
# ---------------------------------------------------------------------------

def test_cpi_scan_loss_and_beam_shape_loss_vs_theory():
    th3 = 2.0
    az = 20.0
    # (a) each CPI of a passage loses exactly |sum w g|^2 / |sum w|^2 (Hann Doppler window)
    wf = _marine()
    scan = Scan.rotating(24.0, th3)
    v_bin = wf.velocity_axis()[10]
    tgt = rb.Target(3000.0, v_bin, angle_deg=az, snr_db=0.0)
    t_cross = az / scan.rotation_rate_dps
    worst = 0.0
    for f in simulate_scan(wf, scan, [tgt], duration=3 * th3 / scan.rotation_rate_dps,
                           t_start=t_cross - 1.5 * th3 / scan.rotation_rate_dps, noise=False):
        r = tgt.at(f.dwell.t_mid).range
        held = rb.simulate_frame(wf, [tgt], t0=f.dwell.t0, noise=False)
        loss_meas = _db(_cell_power(wf, f.raw, r, v_bin) / _cell_power(wf, held, r, v_bin))
        loss_theory = _db(scan.cpi_gain(wf, f.dwell.t0, az, "hann"))
        if loss_theory > -20:
            worst = max(worst, abs(loss_meas - loss_theory))
    print(f"\nper-CPI loss: max |measured - |sum w g|^2/|sum w|^2| = {worst:.5f} dB")
    assert worst < 0.01

    # (b) many short CPIs across the beam, integrated non-coherently: Blake's 1.67 dB
    slow = Scan.rotating(3.0, th3)  # 18 deg/s: about 28 CPIs of 4 ms per beamwidth
    t_cross = az / slow.rotation_rate_dps
    ratio, pred = [], []
    for f in simulate_scan(wf, slow, [tgt], duration=1.2 * th3 / slow.rotation_rate_dps,
                           t_start=t_cross - 0.6 * th3 / slow.rotation_rate_dps, noise=False):
        if abs(float(wrap_deg(az - f.dwell.pointing_deg))) > th3 / 2:
            continue
        r = tgt.at(f.dwell.t_mid).range  # the target moves through the range bin: compare with the held beam
        held = _cell_power(wf, rb.simulate_frame(wf, [tgt], t0=f.dwell.t0, noise=False), r, v_bin)
        ratio.append(_cell_power(wf, f.raw, r, v_bin) / held)
        pred.append(slow.cpi_gain(wf, f.dwell.t0, az, "hann"))
    p_in = ratio
    loss = -_db(np.mean(ratio))
    discrete = -_db(np.mean(pred))
    print(f"beam-shape loss over {len(p_in)} CPIs within +-theta3/2: measured {loss:.3f} dB, "
          f"same offsets {discrete:.3f} dB, Blake (continuous) {blake_beam_shape_loss_db():.3f} dB")
    assert loss == pytest.approx(discrete, abs=0.01)
    assert loss == pytest.approx(blake_beam_shape_loss_db(), abs=0.05)

    # (c) one CPI that spans exactly one beamwidth, rectangular Doppler window: coherent beam-shape loss
    n = 64
    wf64 = _marine(n_pulses=n)
    rpm = th3 / wf64.dwell_time * 60 / 360  # the beam turns theta3 during the CPI
    sc = Scan.rotating(rpm, th3)
    v64 = wf64.velocity_axis()[40]
    tg64 = rb.Target(3000.0, v64, angle_deg=az, snr_db=0.0)
    t0 = az / sc.rotation_rate_dps - wf64.dwell_time / 2  # CPI centred on the target
    raw = simulate_frame_scan(wf64, sc, tg64, t0)
    held = rb.simulate_frame(wf64, [tg64], t0=t0, noise=False)
    r = tg64.at(t0 + wf64.dwell_time / 2).range
    meas = -_db(_cell_power(wf64, raw, r, v64, "rect") / _cell_power(wf64, held, r, v64, "rect"))
    theory = beam_shape_loss_db("gaussian", n_hits=n, integration="coherent")
    print(f"one CPI across one beamwidth (coherent, rect window): measured {meas:.3f} dB, theory {theory:.3f} dB "
          f"(non-coherent would be {beam_shape_loss_db('gaussian', n_hits=n):.3f} dB)")
    assert meas == pytest.approx(theory, abs=0.01)


def simulate_frame_scan(wf, scan, tgt, t0):
    from radarbench.scanning import scan_effects
    return rb.simulate_frame(wf, [], t0=t0, noise=False, effects=scan_effects(scan, [tgt]))


def test_electronic_step_scan_straddle_and_steering_loss():
    """Phased array: a target halfway between beams spaced one beamwidth apart loses 6 dB
    (Gaussian); a beam steered to 45 deg loses cos^2 = 3.01 dB and is 1/cos = 1.414x wider."""
    wf = _marine()
    th3 = 2.0
    v_bin = wf.velocity_axis()[6]
    scan = Scan.step([0.0, th3], wf.dwell_time, th3, steering_loss=False)
    tgt = rb.Target(2000.0, v_bin, angle_deg=th3 / 2, snr_db=0.0)
    p = [_cell_power(wf, f.raw, tgt.at(f.dwell.t_mid).range, v_bin)
         for f in simulate_scan(wf, scan, [tgt], n_scans=1, noise=False)]
    held = _cell_power(wf, rb.simulate_frame(wf, [tgt], noise=False), tgt.at(wf.dwell_time / 2).range, v_bin)
    print(f"\nstraddle loss halfway between beams: {-_db(p[0] / held):.3f} / {-_db(p[1] / held):.3f} dB (theory 6.021)")
    assert -_db(p[0] / held) == pytest.approx(6.0206, abs=0.01)

    steer = 45.0
    pos = steer + np.linspace(-3, 3, 121)
    sc = Scan.step(pos, wf.dwell_time, th3, steering_loss=True)
    tg = rb.Target(2000.0, v_bin, angle_deg=steer, snr_db=0.0)
    meas = np.array([_cell_power(wf, f.raw, tg.at(f.dwell.t_mid).range, v_bin)
                     for f in simulate_scan(wf, sc, [tg], n_scans=1, noise=False)])
    peak_loss = -_db(meas.max() / held)
    m_db = _db(meas / meas.max())
    above = pos[m_db > -6.0]
    print(f"steered to 45 deg: peak loss {peak_loss:.3f} dB (theory {steering_loss_db(steer):.3f}), "
          f"one-way 3 dB width {np.ptp(above):.2f} deg (theory {th3 / math.cos(math.radians(steer)):.2f})")
    assert peak_loss == pytest.approx(steering_loss_db(steer), abs=0.02)
    assert np.ptp(above) == pytest.approx(th3 / math.cos(math.radians(steer)), abs=0.06)


# ---------------------------------------------------------------------------
# timing: pointing, dwell iterator, revisit
# ---------------------------------------------------------------------------

def test_pointing_dwells_and_revisit_timing():
    wf = _marine()
    cw = Scan.rotating(24.0, 2.0)
    ccw = Scan.rotating(24.0, 2.0, direction="ccw", start_deg=90.0)
    assert cw.scan_period == pytest.approx(2.5)
    assert float(cw.pointing(0.5)) == pytest.approx(72.0)
    assert float(ccw.pointing(0.5)) == pytest.approx(18.0)
    # dwell iterator: back-to-back CPIs tagged with mid-CPI pointing and scan number
    dw = list(cw.dwells(wf, n_scans=2))
    assert len(dw) == int(5.0 / wf.dwell_time)
    assert all(d.t_mid == pytest.approx(d.t0 + wf.dwell_time / 2) for d in dw)
    assert all(float(cw.pointing(d.t_mid)) == pytest.approx(d.pointing_deg) for d in dw)
    assert [d.scan_index for d in dw].count(0) == len(dw) // 2
    # revisit: the beam points at az exactly once per rotation
    for az in (-170.0, 0.0, 33.3, 179.0):
        ts = cw.illumination_times(az, 0.0, 10.0)
        assert np.allclose(np.diff(ts), cw.revisit_time(az))
        assert np.allclose(wrap_deg(cw.pointing(ts) - az), 0, atol=1e-9)
        assert cw.next_illumination(az, ts[0]) == pytest.approx(ts[1])
    # sector scan (back and forth over 300..60 deg clockwise): alternating revisit intervals
    sec = Scan.rotating(10.0, 2.0, sector_deg=(300.0, 60.0))
    assert sec.sector_width_deg == pytest.approx(120.0)
    assert sec.scan_period == pytest.approx(2.0)  # 120 deg at 60 deg/s
    tt = np.linspace(0, 8, 8001)
    p = sec.pointing(tt)
    assert np.all(wrap_deg(p - 300.0) % 360 <= 120.0 + 1e-9)
    assert np.max(np.abs(np.diff(np.unwrap(np.radians(p))))) < math.radians(0.07)  # continuous: no flyback
    ts = sec.illumination_times(20.0, 0.0, 8.0)
    gaps = np.diff(ts)
    assert np.allclose(gaps[::2] + gaps[1::2][: len(gaps[::2])], 4.0)  # two looks per 2 sweeps
    assert max(gaps) == pytest.approx(sec.revisit_time(20.0))
    assert np.allclose(wrap_deg(sec.pointing(ts) - 20.0), 0, atol=1e-9)
    assert len(sec.illumination_times(180.0, 0, 8)) == 0
    # electronic: whole CPIs per dwell, frame time = revisit
    es = Scan.step([-10, 0, 10], [3 * wf.dwell_time, 2 * wf.dwell_time, wf.dwell_time], 3.0)
    d = list(es.dwells(wf, n_scans=2))
    assert [x.beam_index for x in d] == [0, 0, 0, 1, 1, 2] * 2
    assert [x.pointing_deg for x in d[:6]] == [-10, -10, -10, 0, 0, 10]
    assert es.revisit_time() == pytest.approx(6 * wf.dwell_time)
    assert np.allclose(np.diff(es.illumination_times(1.0, 0, 1.0)), es.scan_period)
    with pytest.raises(ValueError):
        list(Scan.step([0], wf.dwell_time / 2, 2.0).dwells(wf, n_scans=1))


def test_scanned_effect_modulates_other_echoes():
    """A clutter-like effect (a scatterer at azimuth 30 deg) is weighted by the beam too."""

    class Patch:
        def scatterers(self, wf, t0, targets, hardware, rng):
            return Scatterers(np.array([1500.0]), 0.0, 30.0, 0.0, 3.0, narrowband=True)

    wf = _marine()
    th3 = 2.0
    scan = Scan.step([30.0, 30.0 + th3], wf.dwell_time, th3, steering_loss=False)
    from radarbench.scanning import scan_effects
    eff = scan_effects(scan, [], [Patch()])
    assert isinstance(eff[1], ScannedEffect)
    p = [_cell_power(wf, rb.simulate_frame(wf, [], t0=d.t0, noise=False, effects=eff), 1500.0, 0.0)
         for d in scan.dwells(wf, n_scans=1)]
    assert _db(p[1] / p[0]) == pytest.approx(_db(scan.pattern.two_way_power(th3)), abs=0.01)  # -12.04 dB


# ---------------------------------------------------------------------------
# a rotating marine-style radar: detection and track continuity across scans
# ---------------------------------------------------------------------------

N_SCANS = 4


@pytest.fixture(scope="module")
def marine_run():
    wf = _marine()
    scan = Scan.rotating(24.0, 2.0)  # 2 deg beam, 24 rpm: 55.6 pulses / 3.5 CPIs per beamwidth
    targets = [rb.CartesianTarget(x=1500, y=2000, vx=-5, vy=3, snr_db=0.0, label="ferry"),
               rb.Target(3000, -6.0, angle_deg=-120.0, snr_db=0.0, label="inbound"),
               rb.CartesianTarget(x=-2500, y=-1200, vx=8, vy=0, snr_db=0.0, label="crosser"),
               rb.CartesianTarget(x=800, y=-3000, vx=0, vy=6, snr_db=0.0, label="tug")]
    pipe = rb.RadarPipeline(wf, NO_NOTCH)
    ex = PlotExtractor(range_gate=60.0, velocity_gate=4.0)
    raw_dets, plots = [], [[] for _ in range(N_SCANS + 1)]
    polar, pointing = [], []
    for f in simulate_scan(wf, scan, targets, n_scans=N_SCANS, rng=2026):
        res = pipe.process(f.raw)
        polar.append(res.power.max(axis=0))
        pointing.append(f.dwell.pointing_deg)
        for d in res.detections:
            raw_dets.append((f.dwell.t_mid, d, f.truth))
        for p in ex.add(f.dwell, res.detections):
            plots[int(p.t // scan.scan_period)].append(p)
    for p in ex.flush():
        plots[min(int(p.t // scan.scan_period), N_SCANS - 1)].append(p)
    tracker = rb.Tracker(sigma_a=0.5, angle_std_deg=0.15, confirm_hits=2, confirm_window=3, max_misses=1)
    st = ScanTracker(tracker, scan)
    confirmed = []
    for k in range(N_SCANS):
        confirmed.append([(tr.id, st.track_time(tr), tr.range, tr.radial_velocity, tr.angle_deg,
                           tr.state[2], tr.state[3])
                          for tr in st.process_scan(plots[k], k * scan.scan_period, (k + 1) * scan.scan_period)])
    return dict(wf=wf, scan=scan, targets=targets, raw_dets=raw_dets, plots=plots[:N_SCANS], tracker=tracker,
                confirmed=confirmed, polar=np.array(polar), pointing=np.array(pointing), pipe=pipe)


def _nearest(targets, t, az):
    truth = [tg.at(t) for tg in targets]
    j = int(np.argmin([abs(float(wrap_deg(s.angle_deg - az))) for s in truth]))
    return j, truth[j]


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def test_marine_radar_detections_and_tracks_continuous_across_scans(marine_run):
    m = marine_run
    tg, scan = m["targets"], m["scan"]
    # raw per-CPI detections: those within 2 range and 2 Doppler bins of a target are hits; the rest are
    # false alarms, about Pfa x (cells tested) of them (pfa 1e-6, 16 x 750 cells per CPI, 2500 CPIs)
    wf = m["wf"]
    er, ev, n_fa = [], [], 0
    for t, d, truth in m["raw_dets"]:
        s = min(truth, key=lambda x: abs(x.range - d.range) / wf.range_resolution
                + abs(x.velocity - d.velocity) / wf.velocity_resolution)
        if abs(d.range - s.range) > 2 * wf.range_resolution or abs(d.velocity - s.velocity) > 2 * wf.velocity_resolution:
            n_fa += 1
            continue
        er.append(d.range - s.range)
        ev.append(d.velocity - s.velocity)
    n_cells = len(m["pointing"]) * wf.raw_shape[1] * wf.raw_shape[2]
    print(f"\nper-CPI target detections: {len(er)}; range error rms {_rms(er):.2f} m, velocity error rms "
          f"{_rms(ev):.3f} m/s; false alarms {n_fa} (Pfa x cells = {1e-6 * n_cells:.0f})")
    assert _rms(er) < 0.15 * wf.range_resolution and _rms(ev) < 0.1 * wf.velocity_resolution
    assert n_fa < 3 * 1e-6 * n_cells

    # plots: exactly one per target per scan
    print("scan  target    hits  range err (m)  velocity err (m/s)  azimuth err (deg)")
    pr, pv, pa = [], [], []
    for k, plots in enumerate(m["plots"]):
        owners = []
        for p in plots:
            j, s = _nearest(tg, p.t, p.detection.angle_deg)
            owners.append(j)
            pr.append(p.detection.range - s.range)
            pv.append(p.detection.velocity - s.velocity)
            pa.append(float(wrap_deg(p.detection.angle_deg - s.angle_deg)))
            print(f"{k:4d}  {tg[j].label:8s}  {p.hits:4d}  {pr[-1]:13.2f}  {pv[-1]:18.3f}  {pa[-1]:17.3f}")
        assert sorted(owners) == list(range(len(tg))), f"scan {k}: plots {owners}"
    print(f"plots: range rms {_rms(pr):.2f} m, velocity rms {_rms(pv):.3f} m/s, azimuth rms {_rms(pa):.3f} deg "
          f"({_rms(pa) / scan.beamwidth_deg:.3f} beamwidths)")
    assert _rms(pr) < 0.15 * m["wf"].range_resolution
    assert _rms(pv) < 0.1 * m["wf"].velocity_resolution
    assert _rms(pa) < 0.1 * scan.beamwidth_deg

    # tracks: one confirmed track per target from scan 2 on, same id to the end, no others
    ids_per_scan = []
    for k, conf in enumerate(m["confirmed"]):
        ids = {}
        for (tid, t, r, vr, az, vx, vy) in conf:
            j, _ = _nearest(tg, t, az)
            ids.setdefault(j, []).append(tid)
        ids_per_scan.append(ids)
        if k >= 1:
            assert sorted(ids) == list(range(len(tg))) and all(len(v) == 1 for v in ids.values()), (k, ids)
    for j in range(len(tg)):
        assert len({ids_per_scan[k][j][0] for k in range(1, N_SCANS)}) == 1, f"target {j} changed track id"
    # revisit: each track was updated once per scan, at the time the beam crossed it
    for tr in m["tracker"].tracks:
        ts = np.array([h[0] for h in tr.history])
        assert np.all(np.abs(np.diff(ts) - scan.scan_period) < 0.1), np.diff(ts)

    # track accuracy in the last scan: range, radial velocity AND ground velocity vs truth
    tr_r, tr_v, tr_g = [], [], []
    print("last scan tracks: target    range err  radial-vel err  ground-vel err (m/s)")
    for (tid, t, r, vr, az, vx, vy) in m["confirmed"][-1]:
        j, s = _nearest(tg, t, az)
        g = tg[j]
        if isinstance(g, rb.Target):
            a = math.radians(g.angle_deg)
            gvx, gvy = g.velocity * math.sin(a), g.velocity * math.cos(a)
        else:
            gvx, gvy = g.vx, g.vy
        tr_r.append(r - s.range)
        tr_v.append(vr - s.velocity)
        tr_g.append(math.hypot(vx - gvx, vy - gvy))
        print(f"   {tg[j].label:8s}  {tr_r[-1]:8.2f}  {tr_v[-1]:14.3f}  {tr_g[-1]:14.2f}")
    print(f"tracks: range rms {_rms(tr_r):.2f} m, radial velocity rms {_rms(tr_v):.3f} m/s, "
          f"ground velocity rms {_rms(tr_g):.2f} m/s after {N_SCANS} scans")
    assert _rms(tr_r) < 10.0 and _rms(tr_v) < 0.3 and _rms(tr_g) < 3.0


def test_ppi_image_puts_targets_where_they_are(marine_run):
    m = marine_run
    last = m["pointing"].shape[0] // N_SCANS  # the first rotation
    img, ext = ppi_image(m["polar"][:last], m["pointing"][:last], m["pipe"].range_axis, n_pixels=801,
                         max_range=4000.0)
    assert img.shape == (801, 801)
    px = (ext[1] - ext[0]) / 801
    # target pixels must be bright where truth says they are (at the time the beam crossed them)
    for tg in m["targets"]:
        s0 = tg.at(0.0)
        t = (s0.angle_deg % 360.0) / m["scan"].rotation_rate_dps
        s = tg.at(t)
        x, y = polar_to_xy(s.range, s.angle_deg)
        ix, iy = int(round((x - ext[0]) / px - 0.5)), int(round((y - ext[2]) / px - 0.5))
        win = img[iy - 12: iy + 13, ix - 12: ix + 13]
        assert np.nanmax(win) > 10 * np.nanmedian(img), tg.label  # ~20 dB integrated SNR
    # synthetic check: a single bright cell lands on the right pixel
    az = np.arange(0, 360, 1.0)
    rax = np.arange(0, 1000, 10.0)
    pol = np.zeros((len(az), len(rax)))
    pol[60, 50] = 1.0  # azimuth 60 deg, 500 m
    img, ext = ppi_image(pol, az, rax, n_pixels=201)
    iy, ix = np.unravel_index(np.nanargmax(img), img.shape)
    px = (ext[1] - ext[0]) / 201
    x0, y0 = polar_to_xy(500.0, 60.0)
    assert abs(ext[0] + (ix + 0.5) * px - x0) <= 1.5 * px and abs(ext[2] + (iy + 0.5) * px - y0) <= 1.5 * px
    assert np.isnan(img[0, 0])  # corners lie beyond max range


def test_azimuth_from_beam_split_vs_truth():
    """Many beam passages at random azimuths: azimuth from the power centroid and from a
    log-parabola (Gaussian beam) fit, vs truth; plus the plots' range AND velocity errors."""
    wf = _marine()
    th3 = 2.0
    scan = Scan.rotating(24.0, th3)
    rng = np.random.default_rng(11)
    pipe = rb.RadarPipeline(wf, NO_NOTCH)
    err = {"centroid": [], "gaussian": []}
    er, ev = [], []
    for i in range(24):
        az = float(rng.uniform(-180, 180))
        tgt = rb.Target(float(rng.uniform(1500, 4000)), float(rng.uniform(-10, 10)), angle_deg=az, snr_db=3.0)
        t_cross = (az % 360.0) / scan.rotation_rate_dps
        ex = {k: PlotExtractor(range_gate=60.0, velocity_gate=4.0, azimuth_method=k) for k in err}
        out = {k: [] for k in err}
        for f in simulate_scan(wf, scan, [tgt], duration=6 * th3 / scan.rotation_rate_dps,
                               t_start=t_cross - 3 * th3 / scan.rotation_rate_dps, rng=100 + i):
            dets = pipe.process(f.raw).detections
            for k in err:
                out[k] += ex[k].add(f.dwell, dets)
        for k in err:
            out[k] += ex[k].flush()
            assert len(out[k]) == 1, (i, k, len(out[k]))
            p = out[k][0]
            s = tgt.at(p.t)
            err[k].append(float(wrap_deg(p.detection.angle_deg - s.angle_deg)))
            if k == "gaussian":
                er.append(p.detection.range - s.range)
                ev.append(p.detection.velocity - s.velocity)
    for k, e in err.items():
        print(f"\n{k}: azimuth bias {np.mean(e):+.3f} deg, rms {_rms(e):.3f} deg ({_rms(e) / th3:.3f} beamwidths)")
        assert abs(np.mean(e)) < 0.04 * th3 and _rms(e) < 0.1 * th3
    print(f"plots: range error rms {_rms(er):.2f} m, velocity error rms {_rms(ev):.3f} m/s")
    assert _rms(er) < 0.15 * wf.range_resolution and _rms(ev) < 0.1 * wf.velocity_resolution


# ---------------------------------------------------------------------------
# docs and simulator integration
# ---------------------------------------------------------------------------

def test_docs_scanning_examples_run(tmp_path, monkeypatch):
    """docs/scanning.md is runnable: its python blocks execute in order (they assert range AND velocity)."""
    import re
    from pathlib import Path
    monkeypatch.chdir(tmp_path)
    text = (Path(__file__).resolve().parents[1] / "docs" / "scanning.md").read_text(encoding="utf-8")
    ns: dict = {}
    for code in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(compile(code, "docs/scanning.md", "exec"), ns)


def _has_scan_hook() -> bool:
    import inspect
    return "scan" in inspect.signature(rb.simulate_frame).parameters


@pytest.mark.skipif(not _has_scan_hook(), reason="simulate_frame(scan=...) integration patch not applied yet")
def test_simulate_frame_scan_argument_matches_wrapper():
    """simulate_frame(..., scan=) is bit-identical to the effects-hook path, and a target found with it on the
    beam axis has range AND velocity errors within a bin."""
    from radarbench.scanning import scan_effects
    wf = _marine()
    scan = Scan.rotating(24.0, 2.0)
    tgt = [rb.Target(2500.0, 3.0, angle_deg=0.3, snr_db=0.0)]
    a = rb.simulate_frame(wf, tgt, t0=0.0, rng=5, scan=scan)
    b = rb.simulate_frame(wf, [], t0=0.0, rng=5, effects=scan_effects(scan, tgt))
    assert np.array_equal(a, b)
    frames = list(rb.simulate_scene(wf, tgt, 3, wf.dwell_time, rng=6, scan=scan))
    d = max(rb.RadarPipeline(wf, NO_NOTCH).process(frames[0][1]).detections, key=lambda x: x.snr_db)
    tr = frames[0][2][0]
    print(f"\nscan= hook: range error {d.range - tr.range:+.2f} m, velocity error {d.velocity - tr.velocity:+.3f} m/s")
    assert abs(d.range - tr.range) < wf.range_resolution and abs(d.velocity - tr.velocity) < wf.velocity_resolution
