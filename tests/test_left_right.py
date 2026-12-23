"""Right is right: the TI AWR1843 helper of the validation recordings puts a target on the side it is on
(docs/validation.md section 18; pass rule in ``tests/evidence/left_right/bar.json``).

Simulating with a waveform and processing with the same waveform cannot show a mirror: a wrong antenna list cancels
itself. So the echo here is written from the distance to each antenna, with TI's own antenna positions, and never
reads :func:`raw_adc_awr1843.waveform`. The real-data tests need the recordings under ``RADARBENCH_DATA_DIR``.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.devices.ti_mmwave import GEOMETRY_PRESETS
from radarbench.validation import filters_real as fr
from radarbench.validation import raw_adc_awr1843 as gao

C = 299792458.0
HERE = Path(__file__).parent


def echo_from_distances(rng_m: float, vel: float, az_deg: float) -> np.ndarray:
    """Raw samples (receiver, chirp, sample) of one far target, from path lengths alone.

    Axes: x to the right, y ahead. TI numbers the antennas from right to left: receiver n at x = -n and transmitter
    slots at x = 0 and -4 half wavelengths. The mixer gives a tone whose phase is 2 pi (f0 + S t) times the delay."""
    f0, slope, t_chirp, fs = 77e9, 21e12, 60e-6, 4e6                 # the data set's config.py
    half = 0.5 * C / (f0 + 0.5 * slope * 128 / fs)
    geo = GEOMETRY_PRESETS["awr1843boost"]
    rx = [geo["rx"][n][0] * half for n in range(4)]
    tx = [geo["tx"][m][0] * half for m in (0, 2)]                    # the two transmitters of the horizontal line
    assert rx[3] < rx[0] and tx[1] < tx[0]                           # right to left
    t = np.arange(128) / fs
    out = np.empty((4, 510, 128), complex)
    for p in range(510):
        r = rng_m + vel * p * t_chirp
        x, y = r * math.sin(math.radians(az_deg)), r * math.cos(math.radians(az_deg))
        for n in range(4):
            # plane wave: an antenna at x_a is nearer by x_a sin(az)
            path = 2 * math.hypot(x, y) - (rx[n] + tx[p % 2]) * math.sin(math.radians(az_deg))
            out[n, p] = np.exp(2j * np.pi * (f0 + slope * t) * path / C)
    return out


@pytest.mark.parametrize("az", (25.0, 8.0, -8.0, -25.0))
def test_a_target_on_the_right_comes_out_on_the_right(az):
    raw = echo_from_distances(9.0, -1.2, az)
    raw = raw + 0.05 * np.random.default_rng(1).standard_normal(raw.shape)
    wf = gao.waveform()
    d = max(rb.RadarPipeline(wf).process(raw).detections, key=lambda d: d.power)
    assert d.angle_deg == pytest.approx(az, abs=0.5)
    # range and speed right too, so the sample and chirp order (and with them the phase's sign) are as recorded
    assert d.range == pytest.approx(9.0, abs=0.1)
    assert d.velocity == pytest.approx(-1.2, abs=0.05)


def test_the_old_antenna_list_gives_the_mirror_image():
    """Left to right instead of right to left: same range and speed, opposite side."""
    raw = echo_from_distances(9.0, -1.2, 25.0)
    old = rb.TDMMIMO(base=replace(gao.waveform().base, rx_positions=None), n_tx=2)
    best = [max(rb.RadarPipeline(w).process(raw).detections, key=lambda d: d.power) for w in (old, gao.waveform())]
    assert best[0].angle_deg == pytest.approx(-best[1].angle_deg, abs=1e-4) and best[1].angle_deg > 20
    assert best[0].range == pytest.approx(best[1].range, abs=1e-9)
    assert best[0].velocity == pytest.approx(best[1].velocity, abs=1e-9)


def test_only_the_helper_changed():
    """The helper's list equals TI's; a waveform built without positions still runs left to right, as before."""
    wf = gao.waveform()
    half = wf.base.wavelength / 2
    assert np.allclose(wf.positions[:, 0] / half, -np.arange(8)) and not wf.positions[:, 1].any()
    assert gao.CONVENTIONS == {"frame_offset": 2, "x_sign": 1, "doppler_sign": 1}
    own = rb.TDMMIMO(base=rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=4e6, n_samples=128,
                                  n_chirps=64, n_rx=4), n_tx=2)
    assert np.allclose(own.positions[:, 0] / (own.wavelength / 2), np.arange(8))


def test_the_default_tracker_has_no_preferred_side():
    """Mirrored detections give mirrored tracks (to rounding), with the same range and radial velocity."""
    from radarbench.detection import Detection
    from radarbench.tracking_gnn import GNNTracker

    gold = json.loads((HERE / "evidence/gnn_port/golden.json").read_text())
    case, fields = gold["cases"]["ti_pms1000_first30"], gold["detection_fields"]
    kw = {k: v for k, v in case["settings"].items() if k not in ("association", "filter")}
    a, b = GNNTracker(**kw), GNNTracker(**kw)
    seen = 0
    for f in case["frames"]:
        dets = [Detection(**dict(zip(fields, row))) for row in f["detections"]]
        for s, m in zip(
            a.update(dets, f["t"]), b.update([replace(d, angle_deg=-d.angle_deg) for d in dets], f["t"]), strict=True
        ):
            seen += s.range > 1.0
            assert s.id == m.id
            # x and vx flip, y and vy stay. Not to the last digit: as in Stone Soup, slopes are taken by a small step in
            # +x
            tol = 1e-5 if s.range > 1.0 else 1e-3     # points at 0 m: the angle turns quickly there
            assert np.allclose(s.state[:4] * [-1, 1, -1, 1], m.state[:4], rtol=0, atol=tol)
            assert s.range == pytest.approx(m.range, abs=tol)
            assert s.radial_velocity == pytest.approx(m.radial_velocity, abs=tol)
    assert seen >= 50


# ---------------------------------------------------------------------------------------------- recordings

def _need(name):
    p = fr.find_sequence(name)
    if p is None:
        pytest.skip(f"needs {name} under RADARBENCH_DATA_DIR")
    return p


@pytest.mark.realdata
@pytest.mark.parametrize("name,frames", (("2019_04_09_pms1000", {150: -1, 300: 1}), ("2019_04_09_cms1000", {150: 1})))
def test_people_and_cars_are_on_the_side_the_camera_shows(name, frames):
    """Side seen in the camera's own pictures (looked at by eye): the walker on the left in picture 150 and on the
    right in picture 300; the car on the right in picture 150. Label and radar must both say so."""
    path = _need(name)
    labels = gao.read_labels(path)
    pipe = rb.RadarPipeline(gao.waveform())
    for k, side in frames.items():
        _uid, _cls, px, py = labels[k][0]
        assert np.sign(px) == side
        raw = gao.read_frame(path / "radar_raw_frame" / f"{k + gao.CONVENTIONS['frame_offset']:06d}.mat")
        near = [d for d in pipe.process(raw).detections if abs(d.range - math.hypot(px, py)) < 1.0]
        best = max(near, key=lambda d: d.power)
        assert np.sign(best.angle_deg) == side
        assert abs(best.angle_deg - math.degrees(math.atan2(px, py))) < 8.0


def carrier_against_range(rec, tone: float = 300.0) -> tuple[int, float]:
    """``(cells, share)`` of strong ColoRadar cells whose range, from the first to the second half of a frame *in file
    order*, moves the way that TI's phase rule (receding = growing phase) says. Range from the FFT peak needs no
    carrier phase, so a share well under 0.5 means that the stored carrier phase turns the other way."""
    from radarbench.validation import point_cloud_coloradar as cr

    c, dr = cr.CHIRP, cr.waveform().range_axis(None)[1] / 8
    half = c["loops"] // 2
    step = c["tx"] * (c["idle_s"] + c["ramp_end_s"])
    speed = (np.arange(half) - half // 2) / (half * step) * C / 78.3e9 / 2
    agree = []
    for _block, k in rec.frames:
        x = rec.raw(k)[:, ::-1].reshape(4, c["loops"], 3, 128).transpose(2, 0, 1, 3).reshape(12, c["loops"], 128)
        f = np.fft.fft(x * np.hanning(128), 1024, axis=-1)
        w = np.hanning(half)[None, :, None]
        a, b = ((np.abs(np.fft.fftshift(np.fft.fft(h * w, axis=1), axes=1)) ** 2).sum(0) for h in (f[:, :half], f[:, half:]))
        floor = tone * np.median(a)
        for d in np.flatnonzero(np.abs(speed) > 0.4):
            for lo in range(64, 720, 64):
                p = lo + int(np.argmax(a[d, lo:lo + 64]))
                q = p - 8 + int(np.argmax(b[d, p - 8:p + 9]))
                if a[d, p] < floor or not lo + 8 <= p <= lo + 55 or q in (p - 8, p + 8):
                    continue

                def top(y, i):
                    return i + 0.5 * (y[i - 1] - y[i + 1]) / (y[i - 1] - 2 * y[i] + y[i + 1])
                agree.append((top(b[d], q) - top(a[d], p)) * dr * speed[d] > 0)
    return len(agree), float(np.mean(agree))


@pytest.mark.realdata
def test_coloradar_the_same_board_numbered_from_right_to_left():
    """A second rig with the same board, judged by a lidar. ColoRadar's file holds the complex conjugate of TI's carrier
    phase: ranges grow while the phase says "approaching". Conjugate phases mirror an array, so the left-to-right list
    that agrees with the lidar there (section 17) means antennas running from right to left."""
    from radarbench.validation import point_cloud_coloradar as cr

    p = cr.find(cr.split()["roles"]["tuning"][0])
    if p is None:
        pytest.skip("needs the ColoRadar tuning recording under RADARBENCH_DATA_DIR")
    n, share = carrier_against_range(cr.Recording(p))
    assert n > 1000 and share < 0.35
    x = cr.waveform().base.positions[:, 0]
    assert np.all(np.diff(x) > 0)      # left to right for conjugated phases


def test_stored_comparison_of_both_orders():
    """``evidence/left_right/results.json``: detections keep range, speed and found share and flip azimuth; the
    walker's narrow pass is a pass; of the tracker scores one does not overlap, as section 18 says."""
    res = json.loads((HERE / "evidence/left_right/results.json").read_text())
    for name, v in res["sections_5_and_6"].items():
        if name.endswith("/detections"):
            assert all(v[q]["old"] == v[q]["new"] for q in ("found", "range_error_median", "velocity_error_median"))
            assert v["angle_error_median"]["old"] == -v["angle_error_median"]["new"]
    walker = res["sections_5_and_6"]["pms1000/raw/tracks, today's defaults"]["velocity_sign_agrees"]
    assert 0.90 <= walker["new_range"][0] <= walker["new"] < 0.91

    def flags(d):
        if isinstance(d, dict):
            if "ranges_overlap" in d:
                yield d["ranges_overlap"]
            for v in d.values():
                yield from flags(v)
    assert list(flags(res)).count(False) == 1
    held = res["section_14"]["held_out"]["failed_checks"]
    assert held["old"] == held["new"] == [["P1_off_moving_short"]] * 6
