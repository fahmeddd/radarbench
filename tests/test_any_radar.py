"""Radars nobody has recorded: the settings are drawn at random, and the answer must be right for each of them.

A recording proves one radar. RadarBench is for any radar, so this draws the frequency, bandwidth, number of samples, chirps and
antennas, and the kind of signal, puts one object at a random place, and compares what comes out with where it was put. The object
stays within what physics lets that radar measure: closer than its longest range, slower than its speed limit, and fast enough
to be told from things that stand still.
"""

import numpy as np
import pytest

import radarbench as rb
from radarbench.simulate import C
from radarbench.waveforms import codes

KINDS = ("fmcw", "fmcw real samples", "tdm", "ddm", "pulsed", "phase coded", "stepped", "pmcw", "cw")


def _radar(kind: str, rng):
    pick = lambda *options: options[rng.integers(len(options))]  # noqa: E731
    fc, n_rx = pick(5.8e9, 10e9, 24e9, 60e9, 77e9), int(pick(1, 2, 3, 4, 8))
    n_samples, n_chirps = int(pick(64, 100, 128, 255, 256)), int(pick(31, 64, 128))
    if kind in ("fmcw", "fmcw real samples", "tdm", "ddm"):
        rate = pick(4e6, 10e6)
        chirp = dict(fc=fc, bandwidth=pick(150e6, 500e6, 1e9), chirp_duration=n_samples / rate * pick(1, 1.2), sample_rate=rate)
        if kind == "tdm":
            n_tx = int(pick(2, 3))
            base = rb.FMCW(**chirp, n_samples=n_samples, n_chirps=n_chirps * n_tx, idle_time=5e-6, n_rx=n_rx)
            return rb.TDMMIMO(base, tx_positions=tuple((i * n_rx * C / fc / 2, 0.0) for i in range(n_tx)))
        if kind == "ddm":
            return rb.DDMMIMO(rb.FMCW(**chirp, n_samples=n_samples, n_chirps=128, idle_time=5e-6, n_rx=n_rx), n_tx=2)
        idle, iq = pick(0, 5e-6, 20e-6), kind == "fmcw"
        return rb.FMCW(**chirp, n_samples=n_samples, n_chirps=n_chirps, idle_time=idle, n_rx=n_rx, complex_adc=iq)
    if kind in ("pulsed", "phase coded"):
        rate = pick(10e6, 20e6)
        pulse = rb.LFMPulse(4e-6, rate / 2) if kind == "pulsed" else rb.PhaseCodedPulse(rb.barker(13), 2 / rate)
        return rb.Pulsed(fc=fc, pulse=pulse, pri=pick(60e-6, 100e-6), n_pulses=n_chirps, sample_rate=rate, n_rx=n_rx)
    if kind == "stepped":
        steps = dict(n_steps=int(pick(32, 64)), freq_step=pick(1e6, 2e6), step_interval=10e-6)
        return rb.SteppedFrequency(fc=fc, **steps, n_bursts=n_chirps, n_rx=n_rx)
    if kind == "pmcw":
        code = tuple(codes.mls(8))
        return rb.PMCW(fc=fc, code=code, chip_rate=pick(200e6, 500e6), n_periods=n_chirps, n_receivers=n_rx, accumulate=8)
    return rb.CWDoppler(fc=fc, sample_rate=pick(4e3, 2e4), n_samples=int(pick(256, 1024)), n_rx=n_rx)


@pytest.mark.parametrize("kind", KINDS)
def test_random_radars_measure_a_known_object(kind):
    rng, tried = np.random.default_rng(KINDS.index(kind)), 0
    while tried < 25:
        radar = _radar(kind, rng)
        timing = radar.base if kind == "ddm" else radar
        step = C / timing.fc / 2 / timing.dwell_time  # the smallest difference in speed it can see, m/s
        slowest, fastest = 3 * step, 0.8 * min(radar.max_velocity, 100.0)
        if fastest <= slowest:
            continue
        reach, cell = (timing.max_range, timing.range_resolution) if timing.measures_range else (100.0, 0.0)
        nearest = max(6 * cell, getattr(timing, "min_range", 0) or 0, 1.0)
        if nearest >= 0.8 * reach:
            continue
        tried += 1
        velocity = rng.uniform(slowest, fastest) * rng.choice([-1, 1])
        angle = rng.uniform(-40, 40) if timing.n_rx > 1 else 0.0
        gain = 10 * np.log10(np.prod(timing.raw_shape))
        if kind in ("pulsed", "phase coded"):  # the echo fills only the pulse, not the whole listening time
            gain -= 10 * np.log10(timing.raw_shape[2] / (80 if kind == "pulsed" else 26))
        target = rb.Target(rng.uniform(nearest, 0.8 * reach), velocity, angle, snr_db=35 - gain)
        raw = rb.simulate_frame(radar, [target], rng=int(rng.integers(1 << 30)))
        if kind == "ddm":
            raw, radar = radar.decode(raw)
        found = rb.RadarPipeline(radar).process(raw).detections
        what = f"{radar} with {target}"
        assert found, "missed: " + what
        best = max(found, key=lambda d: d.snr_db)
        if cell:
            assert abs(best.range - target.at(timing.dwell_time / 2).range) < 0.6 * cell, what
        assert abs(best.velocity - velocity) < 0.6 * step, what
        if radar.n_rx > 1:
            beam = 102 / max(len(radar.positions), 2) / np.cos(np.radians(angle))  # its width, degrees
            assert abs(best.angle_deg - angle) < 0.35 * beam, what


def test_an_object_just_past_the_blind_zone_is_found():
    """A pulsed radar cannot hear while it sends. The first echo it can hear may peak at a range step just inside that zone."""
    radar = rb.Pulsed(fc=10e9, pulse=rb.LFMPulse(4.42e-6, 5e6), pri=40e-6, n_pulses=64, sample_rate=10e6, n_rx=4)
    target = rb.Target(radar.min_range + 1.0, 20.0, 10.0, snr_db=5)
    found = rb.RadarPipeline(radar).process(rb.simulate_frame(radar, [target], rng=1)).detections
    assert any(abs(d.range - target.range) < radar.range_resolution and abs(d.velocity - 20) < 5 for d in found)
