"""The tools added for real-data validation, checked in simulation where the answer is known:
measuring a map's noise averaging, grouping one object's detections, and fitting channel
calibration from a moving reference."""
import numpy as np
import pytest

import radarbench as rb
from radarbench import cfar as C
from radarbench.validation.raw_adc_awr1843 import waveform as awr1843_waveform

# ---------------------------------------------------------------- noise averaging (n_integrated)


def _maps(K, rng, targets=True, shape=(6, 64, 256)):
    nd, nr = shape[1:]
    trend = np.linspace(1, 0.2, nr)[None, :] * (1 + 0.3 * np.sin(np.arange(nd) / 7))[:, None]
    p = rng.gamma(K, 1 / K, shape) * trend           # Gamma(K) noise with mean 1, on a slow level trend
    if targets:
        p[:, 10:13, 40:44] *= 300                     # a strong compact target
        p[:, 50, 100:200] *= 30                       # a long sidelobe ridge
    return p


@pytest.mark.parametrize("K", [1, 4, 8, 24, 64])
def test_estimate_n_integrated_on_clean_noise(K):
    est = C.estimate_n_integrated(_maps(K, np.random.default_rng(K), targets=False))
    assert est == pytest.approx(K, rel=0.06, abs=1)


@pytest.mark.parametrize("K", [1, 8, 24])
def test_estimate_n_integrated_with_targets_and_a_ridge(K):
    est = C.estimate_n_integrated(_maps(K, np.random.default_rng(10 + K)))
    assert est == pytest.approx(K, rel=0.15, abs=1)


def test_windowing_does_not_bias_the_estimate():
    """A Hann window correlates neighbouring range cells but leaves each cell's distribution alone."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 8, 64, 512)) + 1j * rng.normal(size=(4, 8, 64, 512))
    X = np.fft.fft(x * np.hanning(512), axis=-1)[..., :256]
    assert C.estimate_n_integrated((np.abs(X) ** 2).sum(axis=1)) == pytest.approx(8, abs=1)


def test_cfar_told_the_measured_averaging_hits_its_design_rate():
    """The point of the estimate: CA-CFAR on smooth noise (24 looks) false-alarms at its design rate
    when told the measured K, and far below it when told a wrong, smaller K."""
    rng = np.random.default_rng(5)
    p = rng.gamma(24, 1 / 24, (40, 64, 256))
    k = C.estimate_n_integrated(p[:6])
    rate = lambda kk: np.mean([C.ca_cfar_2d(m, pfa=1e-2, n_integrated=kk).mask.mean() for m in p])  # noqa: E731
    assert rate(k) == pytest.approx(1e-2, rel=0.25)
    assert rate(8) < 0.2e-2


def test_estimate_n_integrated_rejects_bad_input():
    with pytest.raises(ValueError):
        C.estimate_n_integrated(np.ones(50))
    with pytest.raises(ValueError):
        C.estimate_n_integrated(np.ones((5, 5)))


# ---------------------------------------------------------------- grouping detections


def _det(r, v, a=0.0, p=1.0):
    return rb.Detection(range=r, velocity=v, angle_deg=a, snr_db=10 * np.log10(p) + 20, power=p,
                        range_bin=0, doppler_bin=0)


def test_cluster_merges_one_objects_spread_and_keeps_others():
    person = [_det(10.0, 1.2, 5, 100), _det(10.3, 2.4, 6, 40), _det(10.1, -0.4, 5, 30)]   # torso + limbs
    other = [_det(20.0, 1.0, 5, 80), _det(10.0, -6.0, 5, 60)]                             # far / fast
    out = rb.cluster_detections(person + other)
    assert len(out) == 3
    merged = [d for d in out if abs(d.range - 10.1) < 0.3 and abs(d.velocity) < 3][0]
    assert merged.power == pytest.approx(170)
    assert merged.snr_db == pytest.approx(40)                          # the strongest member's SNR
    # power-weighted centre in velocity
    assert merged.velocity == pytest.approx((100 * 1.2 + 40 * 2.4 + 30 * -0.4) / 170)


def test_seeded_grouping_does_not_chain_into_a_neighbour():
    """A chain of detections links two objects 3 m apart; seed-based grouping keeps them apart."""
    strong = _det(10.0, 1.0, 0, 100)
    bridge = [_det(10.8, 1.0, 0, 5), _det(11.6, 1.0, 0, 5), _det(12.4, 1.0, 0, 5)]
    weak = _det(13.0, 1.0, 0, 20)
    seeded = rb.cluster_detections([strong, *bridge, weak], velocity_gap=1.0)
    chain = rb.cluster_detections([strong, *bridge, weak], velocity_gap=1.0, method="chain")
    assert len(chain) == 1
    assert any(abs(d.range - 13.0) < 0.5 for d in seeded) and any(abs(d.range - 10.0) < 0.5 for d in seeded)


def test_peak_position_and_no_angle():
    ds = [_det(10.0, 1.0, float("nan"), 100), _det(10.5, 1.5, float("nan"), 50)]
    out = rb.cluster_detections(ds, position="peak", angle_gap_deg=None)
    assert len(out) == 1 and out[0].range == 10.0 and out[0].velocity == 1.0


def test_cluster_edge_cases():
    assert rb.cluster_detections([]) == []
    one = [_det(1.0, 1.0)]
    assert rb.cluster_detections(one) == one
    with pytest.raises(ValueError):
        rb.cluster_detections(one * 2, method="kmeans")
    with pytest.raises(ValueError):
        rb.cluster_detections(one * 2, position="middle")


# ---------------------------------------------------------------- calibration from a moving reference


def test_calibration_from_a_moving_reference_with_varying_strength():
    """Snapshots of a target at a different angle each time, some strong and many weak (a person
    walking): the least-squares fit recovers the channel errors."""
    wf = awr1843_waveform()
    rng = np.random.default_rng(7)
    err = np.exp(1j * np.radians([0, 18, 3, -15, 8, -10, 25, 4]))
    az = rng.uniform(-30, 30, 400)
    amp = np.where(rng.random(400) < 0.2, 10.0, 0.3)                    # 20% strong, 80% weak
    a = np.array([rb.angle.cfg_steering(wf, t)[0] for t in az])
    noise = (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)) * 0.05
    x = (a * err[None, :] * amp[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, (400, 1)))) + noise
    cal = rb.estimate_calibration(x, wf, az, amplitude=False)
    resid = np.degrees(np.angle(cal * err))
    assert np.max(np.abs(resid)) < 2.0


def test_calibration_single_snapshot_unchanged():
    wf = awr1843_waveform()
    a = rb.angle.cfg_steering(wf, 10.0)[0]
    err = np.exp(1j * np.linspace(0, 1, 8))
    cal = rb.estimate_calibration(a * err, wf, 10.0)
    assert np.allclose(cal * err, (cal * err)[0])
