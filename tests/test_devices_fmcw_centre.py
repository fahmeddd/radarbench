"""FMCW centre frequency, followed end to end through every FMCW adapter.

First principles
----------------
During one chirp the transmit frequency sweeps from f_first (at the first ADC
sample) up by the sampled bandwidth B. From one chirp to the next a moving
target's delay grows by dtau = 2 v T / c, so every sample's phase moves by
2 pi f(t) dtau, where f(t) is the frequency *at that sample*. The range FFT
averages over the samples, so the peak's phase steps by 2 pi f_centre dtau,
with f_centre = f_first + B/2. Velocity (and angle) must therefore be computed
at the centre of the sampled sweep. Using f_first instead makes speeds read too
fast by f_centre / f_first: 0.66 % for a 1 GHz sweep at 77 GHz, 3.4 % for
58-62 GHz.

How these tests prove it
------------------------
The ADC data are written by hand from each device's *own configuration
numbers* (TI startFreq + slope * adcStartTime, BGT60 lower frequency, Phaser
output_freq + slope * 10 % of the ramp). They do not reuse the adapter's fc or
radarbench's simulator. The target velocity sits exactly on a Doppler bin
computed at the true centre frequency. So the pipeline must return it to 0.3 %.
A start-frequency wavelength would miss by the ratio above, which is larger
than 0.3 % in every case here (checked in each test). Range and angle are
checked too.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from radarbench.devices import adi_phaser as P
from radarbench.devices import infineon as I
from radarbench.devices import native as N
from radarbench.devices import open_recording
from radarbench.devices import sigmf as S
from radarbench.devices import ti_mmwave as ti
from radarbench.pipeline import PipelineSettings, RadarPipeline
from radarbench.waveforms import FMCW, C

VEL_TOL = 0.003  # 0.3 % of truth


def strongest(res):
    assert res.detections, "no detection"
    return max(res.detections, key=lambda d: d.snr_db)


def beat(f_first, slope, t_fast, t_abs, r0, v, path):
    """Dechirped FMCW sample, radarbench sign (Tx * conj(Rx)): exp(j 2 pi ((f_first + S t) tau - S tau^2 / 2)).

    ``t_fast`` is time since the first ADC sample, ``t_abs`` the absolute time
    of each sample (for target motion), ``path`` the extra one-way delay saving
    of this antenna (h sin(az) / c).
    """
    tau = 2 * (r0 + v * t_abs) / C - path
    return np.exp(2j * np.pi * ((f_first + slope * t_fast) * tau - 0.5 * slope * tau ** 2))


# --------------------------------------------------------------------------
# TI mmWave + DCA1000, 77 GHz, 3 TX TDM-MIMO, 1-4 GHz sampled sweeps
# --------------------------------------------------------------------------

def ti_cfg(slope_mhz_us):
    return f"""dfeDataOutputMode 1
channelCfg 15 7 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
profileCfg 0 77 7 6 60 0 0 {slope_mhz_us} 1 256 5000 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
chirpCfg 2 2 0 0 0 0 0 2
frameCfg 0 2 32 0 100 1 0
"""


@pytest.mark.parametrize("slope", [20.0, 40.0, 70.0])  # sampled sweep 1.024, 2.048, 3.584 GHz
def test_ti_dca1000_velocity_range_angle_at_centre(tmp_path, slope):
    cfg = ti_cfg(slope)
    s = slope * 1e12
    fs, n, loops, n_tx = 5e6, 256, 32, 3
    idle, adc_start, ramp_end = 7e-6, 6e-6, 60e-6
    tc = idle + ramp_end
    f_first = 77e9 + s * adc_start  # by hand from the cfg, not from the adapter
    f_centre = f_first + s * n / fs / 2
    v_res = C / f_centre / (2 * loops * n_tx * tc)
    v_true, r0, az = 10 * v_res, 6.0, 15.0  # exactly on Doppler bin +10 at the centre frequency
    assert f_centre / f_first - 1 > 2 * VEL_TOL  # a start-frequency wavelength would fail this test

    wf = ti.parse_cfg(cfg).waveform(geometry="xwr1843boost")
    txp, rxp = wf.tx_pos[:, 0], wf.base.positions[:, 0]  # geometry is tested elsewhere; frequency here
    u = math.sin(math.radians(az))
    t_fast = np.arange(n) / fs
    m = np.arange(loops * n_tx)
    t_abs = (m * tc + idle + adc_start)[:, None] + t_fast[None, :]
    rng = np.random.default_rng(7)
    cube = np.zeros((4, loops * n_tx, n), complex)
    for r in range(4):
        path = ((txp[m % n_tx] + rxp[r]) * u / C)[:, None]
        cube[r] = 1000 * beat(f_first, s, t_fast, t_abs, r0, v_true, path)
    cube += 5 * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    p = tmp_path / "adc_data.bin"
    ti.encode_dca1000(cube, n_tx).tofile(p)

    (fr,) = list(open_recording(p, device="ti-dca1000", cfg=cfg, geometry="xwr1843boost"))
    assert fr.waveform.fc == pytest.approx(f_first)  # adapter passes the first-ADC-sample frequency
    assert fr.waveform.wavelength == pytest.approx(C / f_centre)
    d = strongest(RadarPipeline(fr.waveform, PipelineSettings(max_detections=8)).process(fr.raw))
    r_mid = r0 + v_true * (t_abs[0, 0] + loops * n_tx * tc / 2)
    assert abs(d.velocity - v_true) < VEL_TOL * v_true, (d.velocity, v_true)
    assert abs(d.range - r_mid) < 0.5 * fr.waveform.range_resolution, (d.range, r_mid)
    assert abs(d.angle_deg - az) < 1.0, d.angle_deg


# --------------------------------------------------------------------------
# Infineon BGT60, real ADC, 58-62 GHz (4 GHz sweep centred on 60 GHz)
# --------------------------------------------------------------------------

IFX = {"device_config": {"fmcw_single_shape": {
    "rx_antennas": [1, 2, 3], "tx_antennas": [1], "lower_frequency_Hz": 58e9, "upper_frequency_Hz": 62e9,
    "num_chirps_per_frame": 64, "num_samples_per_chirp": 256, "chirp_repetition_time_s": 3e-4,
    "frame_repetition_time_s": 0.05, "sample_rate_Hz": 2e6}}}


@pytest.mark.parametrize("sign", [1, -1])
def test_bgt60_60ghz_4ghz_sweep_velocity_range_angle(tmp_path, sign):
    fs, n, nch, tc = 2e6, 256, 64, 3e-4
    s = 4e9 / (n / fs)  # the configured band is swept while the ADC samples
    f_first, f_centre = 58e9, 60e9
    v_res = C / f_centre / (2 * nch * tc)
    v_true, r0, az = sign * 8 * v_res, 2.0, 12.0
    assert f_centre / f_first - 1 > 10 * VEL_TOL

    wf = I.bgt60_waveform(IFX)
    pos = wf.positions[:, 0]
    u = math.sin(math.radians(az))
    t_fast = np.arange(n) / fs
    t_abs = (np.arange(nch) * tc)[:, None] + t_fast[None, :]
    rng = np.random.default_rng(3)
    x = np.stack([beat(f_first, s, t_fast, t_abs, r0, v_true, pos[r] * u / C).real for r in range(3)])
    x += 0.01 * rng.standard_normal(x.shape)  # real ADC: cos(.) = the beat's real part
    np.save(tmp_path / "rec.npy", I.quantize12(x[None], 1000.0))
    (tmp_path / "rec.json").write_text(json.dumps(IFX))

    (fr,) = list(open_recording(tmp_path / "rec.npy", device="infineon-bgt60"))
    assert fr.waveform.fc == pytest.approx(f_first) and fr.waveform.centre_frequency == pytest.approx(f_centre)
    d = strongest(RadarPipeline(fr.waveform).process(fr.raw))
    r_mid = r0 + v_true * nch * tc / 2
    assert abs(d.velocity - v_true) < VEL_TOL * abs(v_true), (d.velocity, v_true)
    assert abs(d.range - r_mid) < 0.5 * fr.waveform.range_resolution, (d.range, r_mid)
    assert abs(d.angle_deg - az) < 1.0, d.angle_deg


# --------------------------------------------------------------------------
# ADI Phaser (CN0566), 10 GHz, 500 MHz ramp, first 10 % of each ramp discarded
# --------------------------------------------------------------------------

def test_phaser_velocity_range_at_centre(tmp_path):
    cfg = dict(P.RANGE_DOPPLER_DEFAULTS)
    fs, ramp, pri = cfg["sample_rate"], cfg["ramp_time_s"], cfg["frame_length_ms"] / 1e3
    s = cfg["chirp_bw"] / ramp
    n = P.good_ramp_samples(fs, ramp)
    nch = cfg["num_chirps"]
    t_begin = 0.1 * ramp
    f_first = cfg["output_freq"] + s * t_begin  # radiated frequency at the first kept sample
    f_centre = f_first + s * n / fs / 2
    v_res = C / f_centre / (2 * nch * pri)
    v_true, r0 = 4 * v_res, 10.0
    assert f_centre / f_first - 1 > 5 * VEL_TOL

    s0, pri_n = P.start_offset_samples(fs, ramp), int(pri * fs)
    t_fast = np.arange(n) / fs
    t_abs = (np.arange(nch) * pri + t_begin)[:, None] + t_fast[None, :]
    n_abs = s0 + np.arange(nch)[:, None] * pri_n + np.arange(n)[None, :]
    data = np.exp(2j * np.pi * cfg["signal_freq"] * n_abs / fs) * beat(f_first, s, t_fast, t_abs, r0, v_true, 0.0)
    data += 0.01 * np.random.default_rng(1).standard_normal(data.shape)
    P.save_npy(tmp_path / "phaser.npy", data[None].astype(np.complex64), **cfg)

    (fr,) = list(open_recording(tmp_path / "phaser.npy", device="adi-phaser"))
    assert fr.waveform.fc == pytest.approx(f_first) and fr.waveform.centre_frequency == pytest.approx(f_centre)
    d = strongest(RadarPipeline(fr.waveform).process(fr.raw))
    assert abs(d.velocity - v_true) < VEL_TOL * v_true, (d.velocity, v_true)
    assert abs(d.range - (r0 + v_true * nch * pri / 2)) < 0.5 * fr.waveform.range_resolution


# --------------------------------------------------------------------------
# radarbench native and SigMF: the waveform (fc = first ADC sample) survives the file
# --------------------------------------------------------------------------

WF77 = FMCW(fc=77e9, bandwidth=4e9, chirp_duration=40e-6, sample_rate=6.4e6, n_samples=256, n_chirps=64,
            idle_time=10e-6, n_rx=4)


def _wf77_frame(v_true, r0=5.0, az=-20.0):
    wf = WF77
    t_fast = wf.fast_time()
    t_abs = (np.arange(wf.n_chirps) * wf.pri)[:, None] + t_fast[None, :]
    u = math.sin(math.radians(az))
    pos = wf.positions[:, 0]
    rng = np.random.default_rng(2)
    x = np.stack([beat(wf.fc, wf.slope, t_fast, t_abs, r0, v_true, pos[r] * u / C) for r in range(4)])
    return x + 0.01 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))


@pytest.mark.parametrize("fmt", ["native", "sigmf"])
def test_native_and_sigmf_keep_fc_and_centre(tmp_path, fmt):
    wf = WF77
    f_first = 77e9
    f_centre = f_first + wf.slope * wf.n_samples / wf.sample_rate / 2  # 79 GHz
    assert f_centre == pytest.approx(77e9 + 1e14 * 40e-6 / 2)  # slope 1e14 Hz/s, 40 us sampled
    v_true, r0, az = 12 * C / f_centre / (2 * wf.n_chirps * wf.pri), 5.0, -20.0
    raw = _wf77_frame(v_true, r0, az)
    if fmt == "native":
        from radarbench.devices import Frame

        p = N.write_recording(tmp_path / "rec.orad.npz", [Frame(t=0.0, raw=raw, waveform=wf)])
        (fr,) = list(open_recording(p))
    else:
        S.write_frames(tmp_path / "rec", [raw], wf)
        meta = json.loads((tmp_path / "rec.sigmf-meta").read_text())
        assert meta["captures"][0]["core:frequency"] == pytest.approx(f_centre)  # SigMF: centre frequency
        assert meta["global"]["radarbench:waveform"]["fc"] == f_first  # exact first-ADC-sample frequency
        (fr,) = list(open_recording(tmp_path / "rec.sigmf-meta"))
    assert fr.waveform.fc == f_first and fr.waveform.centre_frequency == pytest.approx(f_centre)
    d = strongest(RadarPipeline(fr.waveform).process(fr.raw))
    assert abs(d.velocity - v_true) < VEL_TOL * v_true, (d.velocity, v_true)
    assert abs(d.range - (r0 + v_true * wf.dwell_time / 2)) < 0.5 * wf.range_resolution
    assert abs(d.angle_deg - az) < 1.0
