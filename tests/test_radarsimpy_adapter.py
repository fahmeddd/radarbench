"""RadarSimPy bridge (radarbench/devices/radarsimpy.py), tested WITHOUT RadarSimPy.

RadarSimPy is GPL-3.0 and is never imported by RadarBench. These tests build fake
``sim_radar`` results and fake ``Radar`` objects that follow RadarSimPy's *documented*
shapes and conventions exactly (sources in radarbench.devices.radarsimpy.DOCS):

* ``baseband`` / ``noise`` / ``timestamp`` are ``[frame*tx*rx, pulses, samples]``, Frame -> Tx -> Rx;
* ``timestamp[ch, p, s] = frame_start + delay[tx] + pulse_start[p] + s / fs`` with
  ``pulse_start = cumsum(prp) - prp[0]`` (user_guide/system_model.html);
* the mixer output is ``TX x conj(RX)`` (user_guide/doppler_convention.html), so a linear chirp from
  f0 with slope S and round-trip delay tau gives phase ``2 pi (f0 tau + S t tau - S tau^2 / 2)``;
  a constant-frequency radar gives ``exp(+j 2 pi f0 tau)`` times the conjugated transmit envelope;
* axes: x forward (boresight), y LEFT, z up (user_guide/coordinate_systems.html).

The fake computes exact spherical path lengths at every timestamp (first principles), and
one test checks it agrees with RadarBench's own simulator. Every end-to-end check reports
range AND velocity against truth.
"""

from __future__ import annotations

import math
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import radarbench as rb
from radarbench import devices
from radarbench.devices import radarsimpy as rs
from radarbench.inject import inject_echo, score, suggest_convention

C = 299_792_458.0
F0, BW, TCH, FS, SPP, NP, PRP = 77e9, 0.3e9, 40e-6, 6.4e6, 256, 64, 50e-6
LAM = C / (F0 + BW / 2)
D = LAM / 2


# ------------------------------------------------------------------------------------------- the fake
def _kwargs(n_tx=1, n_rx=4, spacing=D, delays=None, prp=PRP, pulses=NP, f=(F0, F0 + BW), t=(0.0, TCH), fs=FS,
            bb_type="complex", frame_time=0.0, tx_extra=None, rotation=(0.0, 0.0, 0.0)):
    """RadarSimPy constructor kwargs: receivers along -y (RadarBench +h), transmitters n_rx*D apart."""
    delays = [0.0] * n_tx if delays is None else delays
    txch = [dict(location=(0.0, -m * n_rx * spacing, 0.0), delay=delays[m], **(tx_extra or {})) for m in range(n_tx)]
    rxch = [dict(location=(0.0, -n * spacing, 0.0)) for n in range(n_rx)]
    return {"transmitter": dict(f=list(f) if np.ndim(f) else f, t=list(t) if np.ndim(t) else t, pulses=pulses,
                                prp=prp, channels=txch),
            "receiver": dict(fs=fs, bb_type=bb_type, channels=rxch),
            "frame_time": frame_time, "rotation": rotation}


def _norm_ft(kw):
    tx, rx = kw["transmitter"], kw["receiver"]
    f = np.atleast_1d(np.asarray(tx["f"], float))
    t = np.atleast_1d(np.asarray(tx["t"], float))
    f = np.r_[f, f] if f.size == 1 else f
    t = np.r_[0.0, t] if t.size == 1 else t
    return f, t, float(rx["fs"])


def fake_sim_radar(kw, targets, noise_std=None, seed=0):
    """What RadarSimPy's sim_radar returns, per its documentation, for ideal point targets (radar at rest)."""
    tx, rx = kw["transmitter"], kw["receiver"]
    f, t, fs = _norm_ft(kw)
    T = t[-1] - t[0]
    slope = (f[-1] - f[0]) / T
    P = tx["pulses"]
    prp = np.full(P, tx["prp"])
    S = int(round(T * fs))
    pstart = np.cumsum(prp) - prp[0]
    st = np.arange(S) / fs
    frames = np.atleast_1d(kw.get("frame_time", 0.0))
    txch, rxch = tx["channels"], rx["channels"]
    M, N = len(txch), len(rxch)
    pulse = rs._pulse_from_mod(txch[0].get("mod_t"), txch[0].get("amp"), txch[0].get("phs"))
    bb = np.zeros((len(frames) * M * N, P, S), complex)
    ts = np.zeros(bb.shape)
    for k, f_start in enumerate(frames):
        for m, tch in enumerate(txch):
            for n, rch in enumerate(rxch):
                ch = (k * M + m) * N + n
                tt = f_start + tch.get("delay", 0.0) + pstart[:, None] + st[None, :]
                ts[ch] = tt
                for tg in targets:
                    pos = np.asarray(tg["location"], float) + np.asarray(tg.get("speed", (0, 0, 0)), float) * tt[..., None]
                    tau = (np.linalg.norm(pos - np.asarray(tch["location"]), axis=-1)
                           + np.linalg.norm(pos - np.asarray(rch["location"]), axis=-1)) / C
                    amp = 10 ** (tg.get("rcs", 0.0) / 20)
                    if pulse is None:  # TX x conj(RX) of a linear chirp (slope 0 = CW)
                        ph = 2 * np.pi * (f[0] * tau + slope * st[None, :] * tau - 0.5 * slope * tau**2)
                        bb[ch] += amp * np.exp(1j * ph)
                    else:  # unmodulated LO x conj(gated, coded echo)
                        x = st[None, :] - tau
                        if pulse["type"] == "rect":
                            env = ((x >= 0) & (x < pulse["width"])).astype(complex)
                        else:
                            code = np.exp(1j * np.radians(pulse["code_deg"]))
                            idx = np.floor(x / pulse["chip_width"]).astype(int)
                            inside = (idx >= 0) & (idx < len(code))
                            env = np.where(inside, code[np.clip(idx, 0, len(code) - 1)], 0)
                        bb[ch] += amp * np.conj(env) * np.exp(2j * np.pi * f[0] * tau)
    real = rx.get("bb_type", "complex") == "real"
    if real:
        bb = bb.real
    rng = np.random.default_rng(seed)
    noise = None
    if noise_std is not None:
        noise = noise_std * (rng.standard_normal(bb.shape) if real else
                             (rng.standard_normal(bb.shape) + 1j * rng.standard_normal(bb.shape)) / math.sqrt(2))
    return {"baseband": bb, "noise": noise, "interference": None, "timestamp": ts}


def fake_radar(kw, result=None, noise_std=None):
    """An object with RadarSimPy Radar's documented attributes (api/radar.html), and nothing else."""
    tx, rx = kw["transmitter"], kw["receiver"]
    f, t, fs = _norm_ft(kw)
    P = tx["pulses"]
    prp = np.full(P, tx["prp"])
    txch, rxch = tx["channels"], rx["channels"]
    T = t[-1] - t[0]
    transmitter = SimpleNamespace(
        rf_prop={"tx_power": 10.0, "pn_f": None, "pn_power": None},
        waveform_prop={"f": f, "t": t, "bandwidth": float(np.ptp(f)), "pulse_length": T, "pulses": P,
                       "f_offset": np.zeros(P), "prp": prp, "pulse_start_time": np.cumsum(prp) - prp[0]},
        txchannel_prop={"size": len(txch), "delay": np.array([c.get("delay", 0.0) for c in txch]),
                        "locations": np.array([c["location"] for c in txch], float),
                        "pulse_mod": np.ones((len(txch), P), complex)},
        frequency=f, pulse_length=T, num_pulses=P, num_channels=len(txch),
        channel_locations=np.array([c["location"] for c in txch], float))
    receiver = SimpleNamespace(
        rf_prop={"rf_gain": 20.0, "noise_figure": 10.0},
        bb_prop={"fs": fs, "load_resistor": 500.0, "baseband_gain": 30.0, "bb_type": rx.get("bb_type", "complex"),
                 "gate_delay": 0.0},
        rxchannel_prop={"size": len(rxch), "locations": np.array([c["location"] for c in rxch], float)},
        sampling_rate=fs, gate_delay=0.0, num_channels=len(rxch))
    ts = result["timestamp"] if result is not None else None
    return SimpleNamespace(
        transmitter=transmitter, receiver=receiver,
        radar_prop={"transmitter": transmitter, "receiver": receiver, "location": np.zeros(3), "speed": np.zeros(3),
                    "rotation": np.radians(kw.get("rotation", (0, 0, 0))), "rotation_rate": np.zeros(3)},
        time_prop={"timestamp_shape": None if ts is None else ts.shape, "timestamp": ts},
        sample_prop={"samples_per_pulse": int(round(T * fs)), "noise": noise_std},
        array_prop={"size": len(txch) * len(rxch)},
        chirp_slope=(f[-1] - f[0]) / T, samples_per_pulse=int(round(T * fs)),
        num_channels=len(txch) * len(rxch))


def _rs_target(rng_m, az_rs_deg, v_radial, el_deg=0.0, rcs=0.0):
    """A RadarSimPy point target at range/azimuth (RadarSimPy azimuth: + toward +y = LEFT), moving radially."""
    az, el = math.radians(az_rs_deg), math.radians(el_deg)
    u = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return {"location": tuple(rng_m * u), "speed": tuple(v_radial * u), "rcs": rcs}


def _match(res, truth, wf):
    rbin = wf.range_resolution if wf.measures_range else 1.0
    return rb.match_detections(res.detections, truth, max_range_error=3 * rbin,
                               max_velocity_error=3 * wf.velocity_resolution)


# ------------------------------------------------------------------------------------------- licence
def test_radarsimpy_is_never_imported():
    src = open(rs.__file__, encoding="utf-8").read()
    assert "import radarsimpy" not in src and "from radarsimpy" not in src
    if "radarsimpy" not in sys.modules:  # unless the user's own environment imported it
        devices.list_devices()
        assert "radarsimpy" not in sys.modules


# ------------------------------------------------------------------------------------------- waveform
def test_waveform_parameters_from_object_kwargs_and_flat_dict():
    kw = _kwargs(n_tx=1, n_rx=4, prp=PRP)
    res = fake_sim_radar(kw, [], noise_std=None)
    wf_obj = rs.waveform_from_radarsimpy(fake_radar(kw, res))
    wf_kw = rs.waveform_from_radarsimpy(kw)
    wf_flat = rs.waveform_from_radarsimpy(rs.radarsimpy_params(kw))
    assert wf_obj == wf_kw == wf_flat
    assert isinstance(wf_obj, rb.FMCW)
    assert (wf_obj.fc, wf_obj.bandwidth, wf_obj.chirp_duration, wf_obj.sample_rate) == (F0, BW, TCH, FS)
    assert (wf_obj.n_samples, wf_obj.n_chirps, wf_obj.complex_adc) == (SPP, NP, True)
    assert wf_obj.idle_time == pytest.approx(PRP - TCH, abs=1e-15) and wf_obj.pri == pytest.approx(PRP)
    # receivers at y = 0, -D, -2D, -3D (RadarSimPy: y LEFT) -> RadarBench h = 0, +D, +2D, +3D (to the RIGHT)
    assert np.allclose(wf_obj.positions, [[n * D, 0.0] for n in range(4)])
    assert wf_obj.raw_shape == (4, NP, SPP)


def test_waveform_tdm_simultaneous_real_cw_pulsed():
    wf = rs.waveform_from_radarsimpy(_kwargs(n_tx=3, n_rx=4, delays=[0, PRP, 2 * PRP], prp=3 * PRP))
    assert isinstance(wf, rb.TDMMIMO) and wf.n_tx == 3 and wf.base.n_chirps == 3 * NP
    assert wf.base.pri == pytest.approx(PRP) and wf.pri == pytest.approx(3 * PRP)
    assert np.allclose(wf.positions[:, 0], np.arange(12) * D)  # gap-free 12-element virtual ULA
    # firing order differs from channel order: slots follow the delays
    wf2 = rs.waveform_from_radarsimpy(_kwargs(n_tx=3, n_rx=4, delays=[0, 2 * PRP, PRP], prp=3 * PRP))
    assert np.allclose(wf2.tx_pos[:, 0], [0, 8 * D, 4 * D])
    sim = rs.waveform_from_radarsimpy(_kwargs(n_tx=2, n_rx=4))
    assert isinstance(sim, rb.FMCW) and sim.n_rx == 8 and np.allclose(sim.positions[:, 0], np.arange(8) * D)
    real = rs.waveform_from_radarsimpy(_kwargs(bb_type="real"))
    assert real.complex_adc is False
    cw = rs.waveform_from_radarsimpy(_kwargs(n_rx=2, f=24.125e9, t=16e-3, prp=16e-3, pulses=32, fs=4000.0))
    assert isinstance(cw, rb.CWDoppler) and cw.n_samples == 32 * 64 and cw.sample_rate == 4000.0
    pk = _pulsed_kwargs()
    pw = rs.waveform_from_radarsimpy(pk)
    assert isinstance(pw, rb.Pulsed) and isinstance(pw.pulse, rb.PhaseCodedPulse) and len(pw.pulse.code) == 13
    assert pw.pulse.chip_width == pytest.approx(1e-7) and pw.pri == pytest.approx(20e-6)
    assert np.allclose(np.real(pw.pulse.code), rb.waveforms.barker(13))


def test_unsupported_setups_say_why():
    with pytest.raises(NotImplementedError, match="down-chirp"):
        rs.waveform_from_radarsimpy(_kwargs(f=(F0 + BW, F0)))
    kw = _kwargs()
    kw["receiver"]["gate_delay"] = 1e-7
    with pytest.raises(NotImplementedError, match="gate_delay"):
        rs.waveform_from_radarsimpy(kw)
    with pytest.raises(NotImplementedError, match="not evenly spaced"):
        rs.waveform_from_radarsimpy(_kwargs(n_tx=3, delays=[0, PRP, 2.5 * PRP], prp=3 * PRP))
    with pytest.raises(NotImplementedError, match="must be n_tx"):
        rs.waveform_from_radarsimpy(_kwargs(n_tx=2, delays=[0, PRP], prp=3 * PRP))
    kw = _kwargs()
    kw["transmitter"]["prp"] = np.tile([PRP, 1.2 * PRP], NP // 2)
    with pytest.raises(NotImplementedError, match="staggered"):
        rs.waveform_from_radarsimpy(kw)
    kw = _kwargs(n_tx=2, tx_extra={"pulse_phs": np.r_[np.zeros(NP // 2), 180 * np.ones(NP // 2)]})
    with pytest.raises(NotImplementedError, match="slow-time codes"):
        rs.waveform_from_radarsimpy(kw)
    with pytest.raises(NotImplementedError, match="neither constant nor one linear"):
        rs.waveform_from_radarsimpy(_kwargs(f=(F0, F0 + BW, F0 + BW), t=(0, TCH / 2, TCH)))


# ------------------------------------------------------------------------------------------- layout
@pytest.mark.parametrize("n_tx,delays,prp", [(1, None, PRP), (2, None, PRP), (3, [0, 2 * PRP, PRP], 3 * PRP)])
def test_layout_round_trip_multi_frame(n_tx, delays, prp):
    """Every RadarSimPy entry lands at the documented place (index-coded data, 3 frames)."""
    kw = _kwargs(n_tx=n_tx, n_rx=4, delays=delays, prp=prp, pulses=8, frame_time=[0.0, 0.1, 0.2])
    plan = rs._plan(rs.radarsimpy_params(kw))
    M, N, K, P = n_tx, 4, 3, 8
    bb = np.arange(K * M * N * P * SPP, dtype=float).reshape(K * M * N, P, SPP) * (1 + 1j)
    raw, wf = rs.from_radarsimpy(bb, kw)
    assert raw.shape == (K,) + wf.raw_shape
    rng = np.random.default_rng(1)
    for _ in range(200):
        k, m, n, p, s = (int(rng.integers(x)) for x in (K, M, N, P, SPP))
        src = bb[(k * M + m) * N + n, p, s]
        if plan.mode == "tdm":
            slot = int(np.where(plan.slot_order == m)[0][0])
            assert raw[k, n, p * M + slot, s] == src
        else:
            assert raw[k, m * N + n, p, s] == src
    assert np.array_equal(rs.to_radarsimpy_layout(raw, kw), bb)
    one, _ = rs.from_radarsimpy(bb, kw, frame=2)
    assert np.array_equal(one, raw[2])


def test_cw_and_pulsed_layout_round_trip():
    kw = _kwargs(n_rx=2, f=24.125e9, t=16e-3, prp=16e-3, pulses=32, fs=4000.0, frame_time=[0.0, 1.0])
    bb = (np.arange(2 * 2 * 32 * 64) * (1 - 2j)).reshape(4, 32, 64)
    raw, wf = rs.from_radarsimpy(bb, kw)
    assert raw.shape == (2, 2, 2048, 1) and raw[1, 1, 64 * 3 + 5, 0] == np.conj(bb[3, 3, 5])  # conjugated
    assert np.array_equal(rs.to_radarsimpy_layout(raw, kw), bb)
    pk = _pulsed_kwargs()
    bb = (np.arange(2 * 128 * 200) * (1 + 1j)).reshape(2, 128, 200)
    raw, wf = rs.from_radarsimpy(bb, pk)  # one receiver: two channels = two frames
    assert raw.shape == (2,) + wf.raw_shape and np.array_equal(raw[:, 0], np.conj(bb))
    assert np.array_equal(rs.to_radarsimpy_layout(raw, pk), bb)


# ------------------------------------------------------------------------------------------- physics
def test_fake_agrees_with_radarbench_simulator():
    """The documented RadarSimPy signal model (spherical paths, Tx*conj(Rx)) equals RadarBench's FMCW raw data."""
    for n_tx, delays, prp in [(1, None, PRP), (2, [0.0, PRP], 2 * PRP)]:
        kw = _kwargs(n_tx=n_tx, n_rx=4, delays=delays, prp=prp)
        tg = _rs_target(30.0, 20.0, -4.0)
        raw, wf = rs.from_radarsimpy(fake_sim_radar(kw, [tg]), kw, frame=0)
        (truth0,) = rs.truth_from_radarsimpy([tg], kw, t=0.0)
        ours = rb.simulate_frame(wf, [rb.Target(truth0.range, truth0.velocity, truth0.angle_deg, snr_db=0.0)],
                                 noise=False)
        corr = abs(np.vdot(ours, raw)) / (np.linalg.norm(ours) * np.linalg.norm(raw))
        assert corr > 0.9999, f"{n_tx} Tx: correlation {corr:.6f}"
        assert truth0.angle_deg == pytest.approx(-20.0)  # RadarSimPy left = RadarBench negative azimuth


def test_documented_conventions_verified_with_suggest_convention():
    """inject.suggest_convention on the *unconjugated* reordered data: FMCW needs nothing, CW and pulsed a conjugate."""
    kw = _kwargs(n_rx=4)
    tg = _rs_target(23.0, -14.0, 6.0)
    res = fake_sim_radar(kw, [tg])
    raw, wf = rs.from_radarsimpy(res, kw, frame=0, conjugate=False)
    (truth,) = rs.truth_from_radarsimpy([tg], kw)
    sug = suggest_convention(raw, wf, truth)
    assert (sug["conjugate"], sug["doppler_sign"], sug["ambiguous"]) == (False, 1, False)
    cw = _kwargs(n_rx=2, spacing=C / 24.125e9 / 2, f=24.125e9, t=16e-3, prp=16e-3, pulses=32, fs=4000.0)
    tgc = _rs_target(15.0, 20.0, -3.0)  # off-axis: for CW, conjugating also flips the angle (reversal does not)
    raw, wfc = rs.from_radarsimpy(fake_sim_radar(cw, [tgc]), cw, frame=0, conjugate=False)
    sug = suggest_convention(raw, wfc, rs.truth_from_radarsimpy([tgc], cw)[0])
    assert (sug["conjugate"], sug["doppler_sign"]) == (True, 1)
    pk = _pulsed_kwargs(n_rx=2)  # a real (Barker) code: conjugation looks like a Doppler flip unless the angle shows it
    tgp = _rs_target(1200.0, 25.0, 40.0)
    raw, wfp = rs.from_radarsimpy(fake_sim_radar(pk, [tgp]), pk, frame=0, conjugate=False)
    sug = suggest_convention(raw, wfp, rs.truth_from_radarsimpy([tgp], pk)[0])
    assert (sug["conjugate"], sug["doppler_sign"]) == (True, 1)
    # runtime self-check on the documented conversion: ok, including TDM (first transmitter's chirps)
    tdm = _kwargs(n_tx=2, n_rx=4, delays=[0.0, PRP], prp=2 * PRP)
    r2 = fake_sim_radar(tdm, [tg])
    chk = rs.check_convention(r2, tdm, rs.truth_from_radarsimpy([tg], tdm)[0])
    assert chk["ok"] and chk["family"] == "TDM-MIMO FMCW"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rs.from_radarsimpy(res, kw, check_target=truth)  # documented convention: no warning
    with pytest.warns(UserWarning, match="does not match"):
        rs.from_radarsimpy(res, kw, conjugate=True, check_target=truth)


def _pulsed_kwargs(pulses=128, n_rx=1):
    fs, prp = 10e6, 20e-6
    n = int(round(prp * fs))
    mod_t = np.arange(n) / fs
    code = rb.waveforms.barker(13)
    amp = np.zeros(n)
    amp[:13] = 1.0
    phs = np.zeros(n)
    phs[:13] = np.where(code > 0, 0.0, 180.0)
    return _kwargs(n_rx=n_rx, spacing=C / 10e9 / 2, f=10e9, t=prp, prp=prp, pulses=pulses, fs=fs,
                   tx_extra={"mod_t": mod_t, "amp": amp, "phs": phs})


def _end_to_end(kw, targets, noise_std, frame=0, doppler_sign=1, seed=3):
    res = fake_sim_radar(kw, targets, noise_std=noise_std, seed=seed)
    radar = fake_radar(kw, res, noise_std)
    # a Radar object does not document where its fast-time pulse gate is stored: a pulsed radar read from
    # the object needs pulse= (here taken from the constructor kwargs, as a user would pass RectPulse(...))
    pulse = rs.radarsimpy_params(kw)["pulse"]
    raw, wf = rs.from_radarsimpy(res, radar, add_noise=True, doppler_sign=doppler_sign, pulse=pulse)
    truth = rs.truth_from_radarsimpy(targets, radar, frame=frame, pulse=pulse)
    out = rb.RadarPipeline(wf).process(raw[frame])
    return _match(out, truth, wf), truth, wf


def test_fmcw_range_velocity_angle_vs_truth_and_sign():
    """Approaching reads negative velocity; a target to RadarSimPy's LEFT reads negative azimuth."""
    kw = _kwargs(n_rx=4)
    tgts = [_rs_target(22.3, 18.0, -5.2), _rs_target(61.7, -25.0, 7.9)]  # approaching left, receding right
    ms, truth, wf = _end_to_end(kw, tgts, noise_std=3.0)
    assert truth[0].velocity == pytest.approx(-5.2) and truth[1].velocity == pytest.approx(7.9)
    assert truth[0].angle_deg == pytest.approx(-18.0) and truth[1].angle_deg == pytest.approx(25.0)
    for m in ms:
        assert m.matched
        assert abs(m.range_error) < 0.15 * wf.range_resolution
        assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution
        assert abs(m.angle_error_deg) < 3.0
        assert math.copysign(1, m.truth.velocity + m.velocity_error) == math.copysign(1, m.truth.velocity)


def test_tdm_mimo_multi_frame_range_velocity_angle():
    kw = _kwargs(n_tx=3, n_rx=4, delays=[0.0, 2 * PRP, PRP], prp=3 * PRP, pulses=32, frame_time=[0.0, 0.05])
    tgts = [_rs_target(35.0, 12.0, -3.1), _rs_target(48.0, -30.0, 2.4)]
    for frame in (0, 1):
        ms, truth, wf = _end_to_end(kw, tgts, noise_std=3.0, frame=frame)
        assert isinstance(wf, rb.TDMMIMO)
        for m in ms:
            assert m.matched, f"frame {frame}: {m.truth}"
            assert abs(m.range_error) < 0.15 * wf.range_resolution
            assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution
            assert abs(m.angle_error_deg) < 1.5  # 12-element virtual array: only right if TDM order/motion are right
    assert truth[0].range == pytest.approx(35.0 - 3.1 * (0.05 + wf.dwell_time / 2))  # frame 1 truth moved on


def test_doppler_sign_minus_one_negates_velocity_only():
    for kw in (_kwargs(n_rx=4), _kwargs(n_tx=2, n_rx=4, delays=[0.0, PRP], prp=2 * PRP)):
        tgts = [_rs_target(30.0, 15.0, -6.0)]
        ms, truth, wf = _end_to_end(kw, tgts, noise_std=3.0, doppler_sign=-1)
        flipped = [rb.Target(t.range, -t.velocity, t.angle_deg) for t in truth]
        res = fake_sim_radar(kw, tgts, noise_std=3.0, seed=3)
        raw, wf = rs.from_radarsimpy(res, kw, add_noise=True, doppler_sign=-1, frame=0)
        (m,) = _match(rb.RadarPipeline(wf).process(raw), flipped, wf)
        assert m.matched and abs(m.range_error) < 0.15 * wf.range_resolution
        assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution and abs(m.angle_error_deg) < 3.0


def test_real_adc_fmcw():
    kw = _kwargs(n_rx=2, bb_type="real")
    ms, truth, wf = _end_to_end(kw, [_rs_target(41.0, 0.0, -2.7)], noise_std=3.0)
    (m,) = ms
    assert wf.complex_adc is False and m.matched
    assert abs(m.range_error) < 0.15 * wf.range_resolution and abs(m.velocity_error) < 0.15 * wf.velocity_resolution


def test_cw_velocity_vs_truth():
    kw = _kwargs(n_rx=1, f=24.125e9, t=16e-3, prp=16e-3, pulses=32, fs=4000.0)
    ms, truth, wf = _end_to_end(kw, [_rs_target(15.0, 0.0, -3.3), _rs_target(25.0, 0.0, 5.1)], noise_std=1.0)
    for m in ms:
        assert m.matched and abs(m.velocity_error) < 0.15 * wf.velocity_resolution
        assert math.isnan(m.range_error)  # CW measures no range


def test_pulsed_range_velocity_vs_truth():
    """Barker-13 pulse built from RadarSimPy's held (zero-order-hold) mod_t/amp/phs values.

    Targets sit on whole range samples at mid-dwell: a held-value pulse is not band-limited, so a
    delay between two samples reads up to one sample (c / 2 fs) long; checked separately below.
    """
    pk = _pulsed_kwargs()
    dr = C / (2 * 10e6)
    dwell_mid = 128 * 20e-6 / 2
    # held values: the echo's first chip starts at the first sample AFTER the true delay (ceil), so put each
    # target a hair (0.02 sample) before a whole sample for the whole dwell
    tgts = [_rs_target(79.98 * dr + 41.0 * dwell_mid, 0.0, -41.0), _rs_target(146.98 * dr - 77.0 * dwell_mid, 0.0, 77.0)]
    ms, truth, wf = _end_to_end(pk, tgts, noise_std=1.0)
    for m in ms:
        assert m.matched
        assert abs(m.range_error) < 0.15 * dr  # noise-limited interpolation at ~30 dB
        assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution
    (m,) = _end_to_end(pk, [_rs_target(80.4 * dr, 0.0, -41.0)], noise_std=1.0)[0]
    assert m.matched and -0.05 * dr < m.range_error < 1.0 * dr  # sample-and-hold: up to one sample long


def test_truth_follows_radar_attitude():
    """A target straight ahead of a radar yawed 30 deg and pitched 10 deg (nose up) sits on boresight."""
    kw = _kwargs(rotation=(30.0, 10.0, 0.0))
    rot = rs._rotation_matrix(30.0, 10.0, 0.0)
    loc = rot @ np.array([40.0, 0.0, 0.0])
    assert loc[2] > 0  # nose up points the boresight upward
    (t,) = rs.truth_from_radarsimpy([{"location": loc, "speed": rot @ np.array([-3.0, 0, 0])}],
                                    fake_radar(kw), t=0.0)
    assert t.range == pytest.approx(40.0) and t.velocity == pytest.approx(-3.0)
    assert t.angle_deg == pytest.approx(0.0, abs=1e-9) and t.elevation_deg == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------------------------- recordings
def test_npz_round_trip_through_registry_and_studio(tmp_path):
    kw = _kwargs(n_tx=2, n_rx=4, delays=[0.0, PRP], prp=2 * PRP, pulses=32, frame_time=[0.0, 0.05, 0.1])
    tgts = [_rs_target(27.0, 10.0, -4.0)]
    res = fake_sim_radar(kw, tgts, noise_std=3.0)
    radar = fake_radar(kw, res, 3.0)
    path = rs.save_radarsimpy_recording(tmp_path / "run1", res, radar, targets=tgts, notes="unit test")
    assert path.name == "run1.rsim.npz"
    assert devices.guess_device(path) == ["radarsimpy"]
    frames = list(devices.open_recording(path))
    raw_all, wf = rs.from_radarsimpy(res, radar, add_noise=True)
    assert len(frames) == 3
    for k, fr in enumerate(frames):
        assert np.array_equal(fr.raw, raw_all[k]) and fr.waveform == wf
        assert fr.t == pytest.approx([0.0, 0.05, 0.1][k])
        (tt,) = fr.meta["truth"]
        assert tt.velocity == pytest.approx(-4.0) and tt.angle_deg == pytest.approx(-10.0)
        (m,) = _match(rb.RadarPipeline(fr.waveform).process(fr.raw), fr.meta["truth"], wf)
        assert m.matched and abs(m.range_error) < 0.15 * wf.range_resolution
        assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution
    rec = rs.read_radarsimpy_recording(path)
    assert np.array_equal(rec.baseband, res["baseband"]) and rec.notes == "unit test" and rec.n_frames == 3
    clean = next(devices.open_recording(path, add_noise=False))
    assert np.allclose(clean.raw, raw_all[0] - rs.from_radarsimpy({"baseband": res["noise"]}, radar)[0][0])
    from radarbench.studio import core

    src = core.make_device_source(str(path))
    assert type(src).__name__ == "TruthRecording"
    _, raw0, scored, _ = next(src.frames_full())
    assert raw0.shape == wf.raw_shape and len(scored) == 1
    # an unrelated .npz is not claimed
    np.savez(tmp_path / "other.npz", a=np.zeros(3))
    assert "radarsimpy" not in devices.guess_device(tmp_path / "other.npz")


# ------------------------------------------------------------------------------------------- injection
def test_radarsimpy_echo_injected_into_another_recording_and_scored():
    """RadarSimPy's noise-free baseband is exactly the 'echo alone' that injection adds to a recording."""
    kw = _kwargs(n_rx=4)
    radar = fake_radar(kw)
    wf = rs.waveform_from_radarsimpy(radar)
    recording = rb.simulate_frame(wf, [rb.Target(40.0, 3.0, 5.0, snr_db=-5.0)], rng=11)  # "another recording"
    tg = _rs_target(18.4, 22.0, -6.3)  # stands in for a 3-D model target
    echo, _ = rs.from_radarsimpy(fake_sim_radar(kw, [tg]), radar, frame=0)
    truth = rs.truth_from_radarsimpy([tg], radar)
    new, record = inject_echo(recording, wf, echo, truth, snr_db=18.0)
    (s,) = score(rb.RadarPipeline(wf).process(new), record)
    assert s.detected
    assert abs(s.range_error_bins) < 0.2 and abs(s.velocity_error_bins) < 0.2
    assert abs(s.measured_snr_db - 18.0) < 1.5


# ------------------------------------------------------------------------------------------- the docs
def test_docs_worked_example_runs_against_a_documented_model_stand_in(tmp_path, monkeypatch):
    """docs/radarsimpy.md section 6, executed as printed, with a stand-in for the user's RadarSimPy install
    (the fake above, registered under RadarSimPy's documented import names for this test only)."""
    import re
    import types
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "radarsimpy.md").read_text(encoding="utf-8")
    block = re.search(r"```python\n(# radarsimpy_to_radarbench.py.*?)```", text, re.S).group(1)

    class Transmitter(dict):
        def __init__(self, **kw):
            super().__init__(kw)

    class Receiver(Transmitter):
        pass

    def Radar(transmitter, receiver, frame_time=0.0):
        kw = {"transmitter": dict(transmitter), "receiver": dict(receiver), "frame_time": frame_time}
        obj = fake_radar(kw, fake_sim_radar(kw, []), 3.0)
        obj._kw = kw
        return obj

    mod = types.ModuleType("radarsimpy")
    mod.Transmitter, mod.Receiver, mod.Radar = Transmitter, Receiver, Radar
    sim = types.ModuleType("radarsimpy.simulator")
    sim.sim_radar = lambda radar, targets: fake_sim_radar(radar._kw, targets, noise_std=3.0)
    mod.simulator = sim
    monkeypatch.setitem(sys.modules, "radarsimpy", mod)
    monkeypatch.setitem(sys.modules, "radarsimpy.simulator", sim)
    monkeypatch.chdir(tmp_path)
    ns: dict = {}
    exec(compile(block, "docs/radarsimpy.md:example", "exec"), ns)
    (truth,) = ns["truth"]
    assert truth.velocity == pytest.approx(-5.0) and truth.angle_deg == pytest.approx(-15.0)
    wf = ns["wf"]
    assert isinstance(wf, rb.TDMMIMO)
    (m,) = rb.match_detections(ns["res"].detections, ns["truth"], max_range_error=3 * wf.range_resolution,
                               max_velocity_error=3 * wf.velocity_resolution)
    assert m.matched and abs(m.range_error) < 0.15 * wf.range_resolution
    assert abs(m.velocity_error) < 0.15 * wf.velocity_resolution and abs(m.angle_error_deg) < 1.5
    assert devices.guess_device(ns["path"]) == ["radarsimpy"]


@pytest.mark.parametrize("licensed", [True, False])
def test_check_script_against_a_documented_model_stand_in(tmp_path, monkeypatch, licensed):
    """scripts/check_radarsimpy.py, which users run with their own RadarSimPy. The stand-in treats the 3-D plate
    as a point, so this tests the script and not RadarSimPy."""
    import importlib.util
    import types
    from pathlib import Path

    def Radar(transmitter, receiver):
        kw = {"transmitter": transmitter, "receiver": receiver, "frame_time": 0.0}
        obj = fake_radar(kw, fake_sim_radar(kw, []), 0.05)
        obj._kw = kw
        return obj

    mod, sim = types.ModuleType("radarsimpy"), types.ModuleType("radarsimpy.simulator")
    mod.Transmitter = mod.Receiver = lambda **kw: kw
    mod.Radar, mod.is_licensed = Radar, lambda: licensed
    sign = [1.0]
    sim.sim_radar = lambda radar, targets: fake_sim_radar(
        radar._kw, [{**t, "speed": tuple(sign[0] * v for v in t["speed"])} for t in targets], noise_std=0.05)
    monkeypatch.setitem(sys.modules, "radarsimpy", mod)
    monkeypatch.setitem(sys.modules, "radarsimpy.simulator", sim)
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_radarsimpy.py"
    spec = importlib.util.spec_from_file_location("check_radarsimpy", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cases = script.main(tmp_path)["cases"]
    assert len(cases) == (7 if licensed else 5) and all(c["pass"] for c in cases.values()), cases
    assert (tmp_path / "radarsimpy_check.json").exists()
    sign[0] = -1.0  # a simulator with the opposite velocity sign must be caught
    assert not any(c["pass"] for c in script.main(tmp_path)["cases"].values())


# ------------------------------------------------------------------------------------------- the real thing
def test_with_real_radarsimpy_if_installed():
    """Runs only on a machine where the user installed RadarSimPy themselves (never in CI)."""
    radarsimpy = pytest.importorskip("radarsimpy")
    from radarsimpy.simulator import sim_radar  # noqa: F401  (user-installed, GPL; imported only here)

    tx = radarsimpy.Transmitter(f=[F0, F0 + BW], t=[0, TCH], tx_power=15, prp=PRP, pulses=NP,
                                channels=[{"location": (0, 0, 0)}])
    rx = radarsimpy.Receiver(fs=FS, noise_figure=8, rf_gain=20, load_resistor=500, baseband_gain=30,
                             channels=[{"location": (0, -n * D, 0)} for n in range(4)])
    radar = radarsimpy.Radar(transmitter=tx, receiver=rx)
    tg = _rs_target(25.0, 15.0, -5.0, rcs=20.0)
    result = sim_radar(radar, [tg])
    (truth,) = rs.truth_from_radarsimpy([tg], radar)
    chk = rs.check_convention(result, radar, truth)
    assert chk["ok"], chk
    raw, wf = rs.from_radarsimpy(result, radar, add_noise=True, frame=0)
    (m,) = _match(rb.RadarPipeline(wf).process(raw), [truth], wf)
    assert m.matched and abs(m.range_error) < 0.3 * wf.range_resolution
    assert abs(m.velocity_error) < 0.3 * wf.velocity_resolution
