"""``simulate_scene`` passes its options on to ``simulate_frame``."""

import numpy as np

import radarbench as rb


def test_a_scene_sees_the_antenna_and_the_phase_noise():
    wf = rb.FMCW(24e9, 500e6, 32e-6, 4e6, 128, 32, 5e-6, 2)
    targets = [rb.Target(10.0, 3.0, angle_deg=40, snr_db=10)]
    options = dict(antenna=rb.Antenna(azimuth=((-90, 0, 90), (-30, 0, -30))), phase_noise=rb.PhaseNoise((1e4, 1e6), (-70, -90)))
    (_, scene, _), *_ = rb.simulate_scene(wf, targets, 2, 0.1, rng=1, **options)
    frame = rb.simulate_frame(wf, targets, rng=1, **options)
    plain = rb.simulate_frame(wf, targets, rng=1)
    assert np.array_equal(scene, frame) and not np.allclose(scene, plain)
