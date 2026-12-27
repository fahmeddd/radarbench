"""The effects hook: extra scatterers / echo cubes for every waveform family.

Every check compares with a closed form: a scatterer must produce exactly the echo
a target with the same range, velocity, angle and SNR produces; its per-sample power
must equal its SNR; and a detection on it reports range AND velocity vs truth.
"""

import time

import numpy as np
import pytest

import radarbench as rb
from radarbench import simulate as S
from radarbench.simulate import Scatterers, Target, simulate_frame
from radarbench.waveforms import PMCW, TDMMIMO, CWDoppler, LFMPulse, Pulsed, SteppedFrequency, codes, ura

WAVEFORMS = {
    "fmcw": (rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 32, n_rx=2), 30.0, 5.0),
    "fmcw_real": (rb.FMCW(24e9, 250e6, 100e-6, 1e6, 64, 32, complex_adc=False), 15.0, 3.0),
    "fmcw_ura": (rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 32, n_rx=4, rx_positions=ura(2, 2, 1.9e-3, 2.1e-3)), 20.0, 4.0),
    "pulsed": (Pulsed(3e9, LFMPulse(10e-6, 5e6), 1e-4, 32, 10e6, n_rx=2), 3000.0, 20.0),
    "cw": (CWDoppler(24.125e9, 10e3, 512, 2, rx_spacing=0.006), 30.0, 10.0),
    "cw_real": (CWDoppler(10.525e9, 8e3, 1024, complex_adc=False), 30.0, 10.0),
    "stepped": (SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=32, n_rx=2),
                30.0, 5.0),
    "tdm_mimo": (TDMMIMO(rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 64, n_rx=4), 2), 30.0, 5.0),
    "tdm_mimo_rev": (TDMMIMO(rb.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 63, n_rx=4, chirps_reversed=True), 3), 25.0, 3.0),
    "pmcw": (PMCW(fc=79e9, code=tuple(codes.mls(7)), chip_rate=500e6, n_periods=64, n_receivers=2), 10.0, 5.0),
    "pmcw_mimo": (PMCW(fc=79e9, code=tuple(codes.zadoff_chu(127, 3)), chip_rate=200e6, n_periods=64,
                       n_receivers=2, n_tx=2), 30.0, 5.0),
}


class _Echo:
    def __init__(self, cube):
        self.cube = cube

    def echo(self, wf, t0, targets, hardware, rng):
        return self.cube


class _Sc:
    def __init__(self, sc):
        self.sc = sc

    def scatterers(self, wf, t0, targets, hardware, rng):
        return self.sc


class _Nothing:
    def scatterers(self, wf, t0, targets, hardware, rng):
        return None


def _clean(wf, raw):
    raw = raw if wf.complex_adc else raw.real
    m = wf.receive_mask()
    return raw if m is None else raw * m


@pytest.mark.parametrize("name", list(WAVEFORMS))
def test_no_effects_is_bit_identical(name):
    wf, r, v = WAVEFORMS[name]
    tg = [Target(r, v, 10, snr_db=10), Target(0.6 * r, -v / 2, -20, snr_db=3)]
    a = simulate_frame(wf, tg, t0=0.2, rng=5)
    for eff in ((), [], [_Nothing()]):
        assert np.array_equal(a, simulate_frame(wf, tg, t0=0.2, rng=5, effects=eff))


@pytest.mark.parametrize("name", list(WAVEFORMS))
def test_scatterer_equals_target(name):
    """A scatterer (state at mid-dwell) renders the same echo as a target, every family."""
    wf, r, v = WAVEFORMS[name]
    t0 = 0.1
    tg = Target(r, v, 12, snr_db=6)
    ref = simulate_frame(wf, [tg], t0=t0, noise=False)
    mid = tg.at(t0 + wf.dwell_time / 2)
    sc = Scatterers.from_snr_db(mid.range, 6.0, velocity=v, azimuth_deg=12)
    got = simulate_frame(wf, [], t0=t0, noise=False, effects=[_Sc(sc)])
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-5
    S._FAST_FMCW = False  # the generic per-sample renderer, the reference
    try:
        got2 = simulate_frame(wf, [], t0=t0, noise=False, effects=[_Sc(sc)])
    finally:
        S._FAST_FMCW = True
    assert np.linalg.norm(got2 - ref) / np.linalg.norm(ref) < 1e-8


@pytest.mark.parametrize("name", list(WAVEFORMS))
def test_narrowband_close_to_exact(name):
    wf, r, _ = WAVEFORMS[name]
    rng = np.random.default_rng(3)
    k = 40
    kw = dict(velocity=rng.uniform(-2, 2, k), azimuth_deg=rng.uniform(-50, 50, k),
              elevation_deg=rng.uniform(-10, 10, k) if wf.has_elevation else 0.0,
              amplitude=np.exp(2j * np.pi * rng.random(k)))
    rr = rng.uniform(0.5 * r, 1.2 * r, k)
    ex = S._render_scatterers(wf, Scatterers(rr, **kw))
    nb = S._render_scatterers(wf, Scatterers(rr, narrowband=True, **kw))
    assert np.linalg.norm(ex - nb) / np.linalg.norm(ex) < 5e-3


@pytest.mark.parametrize("name", ["fmcw", "fmcw_real", "fmcw_ura", "tdm_mimo", "tdm_mimo_rev"])
@pytest.mark.parametrize("vmax", [0.0, 3.0, 15.0])
def test_fmcw_separable_fast_path_matches_reference(name, vmax):
    """The matrix-product FMCW renderer equals the per-sample one (with pulse gains)."""
    wf, r, _ = WAVEFORMS[name]
    rng = np.random.default_rng(int(vmax) + 1)
    k = 60
    kw = dict(velocity=rng.uniform(-vmax, vmax, k), azimuth_deg=rng.uniform(-50, 50, k),
              elevation_deg=rng.uniform(-10, 10, k), amplitude=np.exp(2j * np.pi * rng.random(k)),
              pulse_gain=np.exp(0.3j * rng.standard_normal((k, wf.raw_shape[1]))))
    rr = rng.uniform(3, 40, k)
    fast = S._render_scatterers(wf, Scatterers(rr, **kw))
    S._FAST_FMCW = False
    try:
        ref = S._render_scatterers(wf, Scatterers(rr, **kw))
    finally:
        S._FAST_FMCW = True
    assert np.linalg.norm(fast - ref) / np.linalg.norm(ref) < 1e-4


def test_fmcw_fast_path_speed():
    wf = rb.FMCW(77e9, 1.2e9, 40e-6, 10e6, 256, 128, 10e-6, 8)
    rng = np.random.default_rng(0)
    k = 3000
    sc = Scatterers(rng.uniform(5, 60, k), 0.0, rng.uniform(-60, 60, k), 0.0, 1.0, narrowband=True,
                    pulse_gain=np.exp(0.1j * rng.standard_normal((k, 128))))
    dt = np.inf
    for _ in range(5):  # the best of a few tries: a machine busy with something else says nothing about the code
        t = time.perf_counter()
        S._render_scatterers(wf, sc)
        dt = min(dt, time.perf_counter() - t)
        if dt < 5.0:
            break
    print(f"3000 stationary scatterers, 8 rx x 128 chirps x 256 samples: {dt:.2f} s")
    assert dt < 5.0  # generous for slow CI; about 0.5 s on 2 cores


def test_scatterer_power_and_detection():
    """Per-sample power = SNR; the detection reports the scatterer's range and velocity."""
    wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                 sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
    sc = Scatterers.from_snr_db(np.array([18.0]), 0.0, velocity=-4.2, azimuth_deg=-12)
    clean = simulate_frame(wf, [], noise=False, effects=[_Sc(sc)])
    assert np.mean(np.abs(clean) ** 2) == pytest.approx(1.0, rel=1e-5)  # |amplitude|^2 = SNR
    raw = simulate_frame(wf, [], rng=1, effects=[_Sc(Scatterers.from_snr_db([18.0], -5.0, velocity=-4.2,
                                                                           azimuth_deg=-12))])
    truth = Target(18.0, -4.2, -12)
    m = rb.match_detections(rb.RadarPipeline(wf).process(raw).detections, [truth])[0]
    print(f"scatterer: range error {m.range_error * 1e3:+.1f} mm, velocity error {m.velocity_error * 1e3:+.1f} mm/s")
    assert abs(m.range_error) < 0.02 and abs(m.velocity_error) < 0.02


def test_pulse_gain_and_echo_effect():
    wf, r, v = WAVEFORMS["fmcw"]
    sc = Scatterers.from_snr_db([r], 0.0, velocity=v)
    one = simulate_frame(wf, [], noise=False, effects=[_Sc(sc)])
    sc2 = Scatterers.from_snr_db([r], 0.0, velocity=v, pulse_gain=np.full((1, wf.raw_shape[1]), 2.0))
    assert np.allclose(simulate_frame(wf, [], noise=False, effects=[_Sc(sc2)]), 2 * one)
    # an echo cube is added before the noise, once
    cube = np.full(wf.raw_shape, 0.5 + 0.5j)
    noisy = simulate_frame(wf, [], rng=4, effects=[_Echo(cube)])
    assert np.allclose(noisy - simulate_frame(wf, [], rng=4), cube)
    with pytest.raises(ValueError):
        simulate_frame(wf, [], effects=[_Echo(np.zeros((1, 2, 3)))])
    with pytest.raises(ValueError):
        simulate_frame(wf, [], effects=[_Sc(Scatterers([r], pulse_gain=np.ones((1, 3))))])


def test_scenario_passes_effects():
    sc = rb.bench.SCENARIOS["weak_target_77ghz"].with_(n_frames=1)
    cube = np.zeros(sc.waveform.raw_shape, complex)
    cube[0, 0, 0] = 100.0
    a = next(sc.frames())[1]
    b = next(sc.with_(effects=[_Echo(cube)]).frames())[1]
    assert b[0, 0, 0] - a[0, 0, 0] == pytest.approx(100.0)
    assert np.array_equal(np.delete(a.ravel(), 0), np.delete(b.ravel(), 0))


@pytest.mark.parametrize("radar", [
    rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6, sample_rate=5e6, n_samples=256,
            n_chirps=4, n_rx=1),
    Pulsed(10e9, LFMPulse(1e-6, 50e6), 1e-5, 4, 100e6, n_rx=1),
], ids=["fmcw", "pulsed"])
@pytest.mark.parametrize("pol", ["H", "V"])
def test_scatterer_phase_convention_two_ray_lobing(radar, pol):
    """Amplitude phase is canonical: two-ray power over a lossy sea follows |F|^4 on every family.

    F = 1 + Gamma D exp(-j k dR) (one way); the received power relative to free space
    is |F|^4. With the wrong phase convention FMCW came out with Gamma conjugated
    (3.8 dB off for V-pol); here both families must be within 0.5 dB where |F|^4 > -6 dB.
    """
    from radarbench.multipath import Multipath, Surface
    mp = Multipath(radar_height=3.0, surface=Surface("sea"), polarization=pol)
    errs = []
    for y in np.arange(300.0, 420.0, 4.0):
        tg = rb.CartesianTarget(x=0.0, y=float(y), z=2.0, snr_db=0.0)  # 5 m above the sea
        d = radar.range_compress(simulate_frame(radar, [tg], noise=False), window=None)
        tot = radar.range_compress(simulate_frame(radar, [tg], noise=False, effects=[mp]), window=None)
        b = np.argmax(np.abs(d[0, 0]))
        meas = 20 * np.log10(np.abs(tot[0, :, b].sum() / d[0, :, b].sum()))
        f4 = 40 * np.log10(abs(mp.propagation_factor(tg, radar.dwell_time / 2, rb.waveforms.C / radar.wavelength)))
        if f4 > -6:
            errs.append(meas - f4)
    print(f"{type(radar).__name__} {pol}: max |measured - |F|^4| = {np.max(np.abs(errs)):.2f} dB over {len(errs)} ranges")
    assert len(errs) > 10 and np.max(np.abs(errs)) < 0.5


NEW_PRESETS = ["low_boat_multipath_10ghz", "ground_clutter_street_77ghz", "sea_clutter_harbour_9ghz", "rain_77ghz"]


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_clutter_multipath_presets(name):
    """Listed in Studio, reproducible bit for bit, and every scored mover found with range AND velocity close to truth."""
    from radarbench.studio import core
    assert name in [n for n, _ in core.scenario_names()]
    sc = core.get_scenario(name, n_frames=2)
    a = [raw for _, raw, _, _ in sc.frames_full()]
    b = [raw for _, raw, _, _ in core.get_scenario(name, n_frames=2).frames_full()]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    s = rb.bench.run_chain(sc).summary
    print(f"{name}: Pd {s['pd']:.2f}, range RMSE {s['range_rmse'] * 100:.1f} cm ({s['range_rmse'] / s['range_bin']:.3f} bin), "
          f"velocity RMSE {s['velocity_rmse'] * 1000:.1f} mm/s ({s['velocity_rmse'] / s['velocity_bin']:.3f} bin), "
          f"false alarms/frame {s['false_per_frame']:.1f}")
    assert s["pd"] >= 0.75
    assert s["range_rmse"] < 0.15 * s["range_bin"] and s["velocity_rmse"] < 0.1 * s["velocity_bin"]
