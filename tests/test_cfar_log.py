"""Tests for log-CFAR (CA-CFAR on log-detected power)."""

from __future__ import annotations

import numpy as np

import radarbench as orad
from radarbench.cfar import cfar_1d, log_cfar_2d


def test_log_cfar_exponential_pfa():
    rng = np.random.default_rng(42)
    noise = rng.exponential(1.0, size=1_000_000)
    guard, train, pfa = 2, 8, 1e-3
    res = cfar_1d(noise, guard=guard, train=train, pfa=pfa, method="log")
    # Drop edge cells whose training window used reflected padding.
    pad = guard + train
    interior = res.mask[pad:-pad]
    measured = float(interior.mean())
    assert pfa / 1.5 <= measured <= 1.5 * pfa, f"measured Pfa {measured:.6f} out of range for {pfa}"


def test_log_cfar_resists_interferer_masking():
    power = np.ones(128, dtype=float)
    target_idx = 60
    interferer_idx = 64  # 4 cells away -> inside the lag training window when guard=2, train=8
    power[target_idx] = 10 ** (15 / 10)
    power[interferer_idx] = 10 ** (30 / 10)

    log_res = cfar_1d(power, guard=2, train=8, pfa=1e-3, method="log")
    ca_res = cfar_1d(power, guard=2, train=8, pfa=1e-3, method="ca")

    assert bool(log_res.mask[target_idx]), "log-CFAR should detect 15 dB target next to 30 dB interferer"
    assert not bool(ca_res.mask[target_idx]), "CA-CFAR is masked by the 30 dB interferer 4 cells away"


def test_log_cfar_2d_and_pipeline_77ghz_two_targets():
    radar = orad.FMCW(
        fc=77e9,
        bandwidth=1.2e9,
        chirp_duration=40e-6,
        idle_time=10e-6,
        sample_rate=10e6,
        n_samples=256,
        n_chirps=128,
        n_rx=4,
    )
    targets = [
        orad.Target(range=15.0, velocity=3.2, angle_deg=10.0, snr_db=22.0, label="car"),
        orad.Target(range=28.0, velocity=-4.5, angle_deg=-15.0, snr_db=18.0, label="cyclist"),
    ]
    raw = orad.simulate_frame(radar, targets, rng=0)
    settings = orad.PipelineSettings(cfar_method="log")
    result = orad.RadarPipeline(radar, settings).process(raw)

    truth = [t.at(radar.dwell_time / 2) for t in targets]
    scores = orad.match_detections(result.detections, truth, max_range_error=1.0, max_velocity_error=1.0)
    assert all(m.matched for m in scores), f"missed target: {scores}"
    for m in scores:
        assert abs(m.range_error) < 0.3 * radar.range_resolution
        assert abs(m.velocity_error) < 0.25 * radar.velocity_resolution

    # Direct 2-D helper smoke check matches stage output shape and type.
    res2d = log_cfar_2d(result.power)
    assert res2d.mask.shape == result.power.shape
