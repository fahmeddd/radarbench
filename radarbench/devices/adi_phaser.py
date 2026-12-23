"""Analog Devices CN0566 "Phaser": a 10 GHz FMCW phased-array radar kit on an ADALM-Pluto.

What the hardware is (from ADI's documentation and BSD-licensed example code)
-----------------------------------------------------------------------------
* An **8-element** linear patch array, element spacing ``d = 0.015 m``
  (``CN0566.element_spacing`` in pyadi-iio ``adi/cn0566.py``), around 10 GHz.
  Two ADAR1000 beamformer chips each phase-shift and sum **4 elements**; the
  two sums go to the Pluto's **two receive channels** (Rx1 = ``voltage0``,
  Rx2 = ``voltage1``). The example programs simply add them:
  ``sum_data = chan1 + chan2`` - i.e. one beam, one channel.
* An **ADF4159** ramping PLL makes the local oscillator (LO). Its VCO is set
  to ``vco_freq = output_freq + signal_freq + center_freq`` and it ramps up by
  ``chirp_BW`` in ``ramp_time``. The same chirping LO drives the transmit and
  the receive mixers ("stretch processing").
* The Pluto transmits a **steady tone at** ``signal_freq`` (100 kHz) above its
  ``center_freq`` (2.1 GHz). The board mixes it with the LO; the lower
  sideband ``LO - IF = output_freq + ramp`` is radiated.

Working the phases through (LO phase ``phi(t)``, echo delay ``tau``), the
receive mixer output, after the Pluto shifts it down by ``center_freq``, is

    exp(j 2 pi signal_freq t) * exp(j 2 pi (f0 tau + S tau t - S tau^2 / 2))

with ``f0`` the radiated frequency and ``S = chirp_BW / ramp_time`` the slope:
the 100 kHz tone with the FMCW beat ``S tau`` added on top. ADI's code says the
same: ``dist = (freq - signal_freq) * c / (2 * slope)``. The second factor is
exactly radarbench's FMCW raw-data model (``Tx * conj(Rx)``), so after removing
the tone (multiply by ``exp(-j 2 pi signal_freq n / fs)`` with ``n`` counted on
the continuous Pluto sample clock) the data go straight into
:class:`~radarbench.pipeline.RadarPipeline`. A receding target then has a phase
that grows from chirp to chirp, which radarbench (and ADI's range-Doppler plot,
whose velocity axis runs ``-max..+max`` over ``fftshift(fft2)``) shows as
positive velocity.

TDD chirp-synchronised mode (``Range_Doppler_Plot.py``,
``*_ChirpSync.py``): the Pluto's TDD engine fires ``num_chirps`` ramps
(``single_sawtooth_burst``) spaced ``frame_length_ms`` apart (PRI =
``ramp_time + 0.2 ms`` in the range-Doppler example), all inside one receive
buffer. The code keeps, from each PRI, ``good_ramp_samples = int(0.9 *
ramp_time * fs)`` samples starting ``start_offset_samples = int((on_ms +
0.1 * ramp_time) * fs)`` after the frame start (the first 10 % of the ramp is
discarded while the PLL settles). With ``save_data = True`` it saves

* ``<name>.npy``: ``all_data``, complex, ``(n_frames, num_chirps, good_ramp_samples)``
* ``<name>_config.npy``: ``[sample_rate, signal_freq, output_freq, num_chirps,
  chirp_BW, ramp_time_s, frame_length_ms]``

which is what :class:`PhaserNPY` reads. Example defaults: 4 MSPS, 100 kHz IF,
output_freq 9.9 GHz, 500 MHz in 300 us, 256 chirps, PRI 0.5 ms.

radarbench waveform: :func:`phaser_fmcw` keeps the slope, PRI and sample rate and
describes only the *kept* part of each ramp: ``chirp_duration =
good_ramp_samples / fs``, ``bandwidth = S * chirp_duration``, ``fc =
output_freq + S * t_begin`` (the frequency at the first kept sample),
``idle_time = PRI - chirp_duration``.

Status: ``hardware_verified = False``. Nothing here has run on a Phaser. On
real hardware check first: (1) a target walking away shows positive velocity
(if not, ``doppler_sign=-1``); (2) the tone removal: with
``remove_if=True`` the Tx cyclic buffer (``N = 2**18`` samples) holds a
non-integer number of 100 kHz cycles, so the tone phase may jump where the
buffer wraps; if Doppler spectra look smeared try ``remove_if=False`` (the
tone then stays in the data and every range reads too far by
``signal_freq * c / (2 S)``, given in ``Frame.meta["range_offset"]``);
(3) the range at a known distance
(PLL ramp start latency adds a constant offset); (4) which Pluto channel
carries which 4-element half (``subarray_order``) when using both channels.

Sources:
https://wiki.analog.com/phaser ,
https://analogdevicesinc.github.io/system-level/solutions/platforms/phaser/labs/radar-fmcw/ ,
https://github.com/analogdevicesinc/pyadi-iio/blob/main/adi/cn0566.py ,
https://github.com/jonkraft/PhaserRadarLabs (Range_Doppler_Plot.py, Range_Doppler_Processing.py).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ..waveforms import FMCW
from ..waveforms.base import C
from . import Adapter, Frame, register_device

ELEMENT_SPACING = 0.015  # m, adi/cn0566.py
N_ELEMENTS = 8
SUBARRAY_SIZE = 4

#: Defaults of ADI's Range_Doppler_Plot.py (TDD chirp-synchronised range-Doppler example).
RANGE_DOPPLER_DEFAULTS = dict(
    sample_rate=4e6,
    signal_freq=100e3,
    output_freq=9.9e9,
    num_chirps=256,
    chirp_bw=500e6,
    ramp_time_s=300e-6,
    frame_length_ms=0.5,
)


def good_ramp_samples(sample_rate: float, ramp_time_s: float, begin_offset_frac: float = 0.1) -> int:
    """Samples kept per ramp, exactly as ADI's examples compute it."""
    return int((ramp_time_s - begin_offset_frac * ramp_time_s) * sample_rate)


def start_offset_samples(
    sample_rate: float, ramp_time_s: float, begin_offset_frac: float = 0.1, on_ms: float = 0.0
) -> int:
    """First kept sample of each PRI (TDD channel on-time + 10 % of the ramp)."""
    return int((on_ms / 1e3 + begin_offset_frac * ramp_time_s) * sample_rate)


def phaser_fmcw(
    sample_rate: float = 4e6,
    signal_freq: float = 100e3,
    output_freq: float = 9.9e9,
    num_chirps: int = 256,
    chirp_bw: float = 500e6,
    ramp_time_s: float = 300e-6,
    frame_length_ms: float = 0.5,
    begin_offset_frac: float = 0.1,
    n_rx: int = 1,
    subarray_order: tuple = (0, 1),
    n_samples: int | None = None,
) -> FMCW:
    """radarbench FMCW waveform for a Phaser TDD (chirp-sync) configuration.

    ``n_rx=1``: the summed beam (what ADI's examples save). ``n_rx=2``: the
    two Pluto channels kept apart; each is a 4-element sub-array whose phase
    centres are ``4 * 0.015 = 0.06 m`` apart (about 2 wavelengths at 10 GHz,
    so angle from two channels alone is ambiguous: grating lobes).
    ``signal_freq`` is not part of the waveform (it is removed on reading).
    ``n_samples`` overrides the kept samples per chirp (default: ADI's formula).
    """
    slope = chirp_bw / ramp_time_s
    n = int(n_samples) if n_samples else good_ramp_samples(sample_rate, ramp_time_s, begin_offset_frac)
    t_kept = n / sample_rate
    t_begin = begin_offset_frac * ramp_time_s
    pri = frame_length_ms / 1e3
    if pri < ramp_time_s:
        raise ValueError("frame_length_ms (the PRI) is shorter than the ramp")
    pos = None
    if n_rx == 2:
        centre = (SUBARRAY_SIZE - 1) / 2 * ELEMENT_SPACING
        xs = [centre + SUBARRAY_SIZE * ELEMENT_SPACING * i for i in subarray_order]
        pos = tuple((x, 0.0) for x in xs)
    elif n_rx != 1:
        raise ValueError("the Phaser has 2 receive channels: n_rx is 1 (summed) or 2")
    return FMCW(
        fc=output_freq + slope * t_begin,
        bandwidth=slope * t_kept,
        chirp_duration=t_kept,
        sample_rate=sample_rate,
        n_samples=n,
        n_chirps=int(num_chirps),
        idle_time=pri - t_kept,
        n_rx=n_rx,
        rx_positions=pos,
        complex_adc=True,
    )


def element_positions() -> np.ndarray:
    """``(8, 2)`` positions of the eight elements (horizontal, vertical), metres."""
    return np.column_stack([np.arange(N_ELEMENTS) * ELEMENT_SPACING, np.zeros(N_ELEMENTS)])


def config_to_dict(config) -> dict:
    """The 7-value ``*_config.npy`` array as a dict."""
    c = [float(v) for v in np.asarray(config).ravel()]
    if len(c) < 7:
        raise ValueError(
            "Phaser config needs 7 values: sample_rate, signal_freq, output_freq, num_chirps, "
            "chirp_BW, ramp_time_s, frame_length_ms"
        )
    return dict(
        sample_rate=c[0],
        signal_freq=c[1],
        output_freq=c[2],
        num_chirps=int(c[3]),
        chirp_bw=c[4],
        ramp_time_s=c[5],
        frame_length_ms=c[6],
    )


def save_npy(
    path, all_data, sample_rate, signal_freq, output_freq, num_chirps, chirp_bw, ramp_time_s, frame_length_ms
) -> tuple[Path, Path]:
    """Write data exactly as ADI's ``Range_Doppler_Plot.py`` does (``np.save(f, all_data)`` and
    ``np.save(f[:-4] + "_config.npy", [...])``)."""
    f = str(path)
    np.save(f, np.asarray(all_data))
    cfg = f[:-4] + "_config.npy"
    np.save(cfg, [sample_rate, signal_freq, output_freq, num_chirps, chirp_bw, ramp_time_s, frame_length_ms])
    return Path(f), Path(cfg)


def remove_if_tone(
    chirps: np.ndarray,
    signal_freq: float,
    sample_rate: float,
    start_offset: int,
    pri_samples: int,
    first_chirp_index: int = 0,
) -> np.ndarray:
    """Shift the 100 kHz IF tone to 0 Hz using the absolute Pluto sample index.

    ``chirps`` is ``(..., n_chirps, n_samples)``; chirp m's first sample is
    ``start_offset + (first_chirp_index + m) * pri_samples`` in the buffer.
    """
    n_ch, n = chirps.shape[-2], chirps.shape[-1]
    n_abs = start_offset + (first_chirp_index + np.arange(n_ch))[:, None] * pri_samples + np.arange(n)[None, :]
    return chirps * np.exp(-2j * np.pi * signal_freq * n_abs / sample_rate)


def to_phaser_chirps(
    raw: np.ndarray, signal_freq: float, sample_rate: float, start_offset: int, pri_samples: int
) -> np.ndarray:
    """Inverse of reading: put a radarbench raw cube back into Phaser form (add the IF tone). For tests/simulation."""
    n_ch, n = raw.shape[-2], raw.shape[-1]
    n_abs = start_offset + np.arange(n_ch)[:, None] * pri_samples + np.arange(n)[None, :]
    return raw * np.exp(2j * np.pi * signal_freq * n_abs / sample_rate)


def iter_frames(
    all_data: np.ndarray,
    cfg: dict,
    begin_offset_frac: float = 0.1,
    on_ms: float = 0.0,
    remove_if: bool = True,
    doppler_sign: int = 1,
    subarray_order: tuple = (0, 1),
    sum_channels: bool = False,
):
    """Frames from Phaser chirp data ``(n_frames, n_chirps, n)`` (summed) or ``(n_frames, 2, n_chirps, n)``."""
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")
    a = np.asarray(all_data)
    if a.ndim == 2:
        a = a[None]
    if a.ndim == 3:
        a = a[:, None]
    if a.ndim != 4 or a.shape[1] not in (1, 2):
        raise ValueError(f"expected (n_frames, n_chirps, n) or (n_frames, 2, n_chirps, n), got {np.shape(all_data)}")
    if sum_channels and a.shape[1] == 2:
        a = a.sum(axis=1, keepdims=True)
    n_rx = a.shape[1]
    fs = cfg["sample_rate"]
    wf = phaser_fmcw(
        fs,
        cfg["signal_freq"],
        cfg["output_freq"],
        a.shape[2],
        cfg["chirp_bw"],
        cfg["ramp_time_s"],
        cfg["frame_length_ms"],
        begin_offset_frac,
        n_rx,
        subarray_order,
    )
    if a.shape[3] != wf.n_samples:
        # ADI computes int((ramp_time_s - 0.1 * ramp_time_s) * fs), which floating point can put
        # one sample either side of the exact value: trust the data's length then.
        if abs(a.shape[3] - wf.n_samples) > 1:
            raise ValueError(
                f"{a.shape[3]} samples per chirp but the config implies {wf.n_samples} "
                "(int(0.9 * ramp_time * sample_rate)); set begin_offset_frac"
            )
        wf = phaser_fmcw(
            fs,
            cfg["signal_freq"],
            cfg["output_freq"],
            a.shape[2],
            cfg["chirp_bw"],
            cfg["ramp_time_s"],
            cfg["frame_length_ms"],
            begin_offset_frac,
            n_rx,
            subarray_order,
            n_samples=a.shape[3],
        )
    pri_samples = int(cfg["frame_length_ms"] / 1e3 * fs)  # ADI: N_frame = int(PRI * sample_rate)
    s0 = start_offset_samples(fs, cfg["ramp_time_s"], begin_offset_frac, on_ms)
    slope = cfg["chirp_bw"] / cfg["ramp_time_s"]
    if doppler_sign == -1:  # chirps stored backwards: the waveform must say so (FMCW.chirps_reversed)
        wf = dataclasses.replace(wf, chirps_reversed=True)
    for k in range(a.shape[0]):
        cube = a[k].astype(np.complex128)
        if remove_if:
            cube = remove_if_tone(cube, cfg["signal_freq"], fs, s0, pri_samples)
        if doppler_sign == -1:
            cube = cube[:, ::-1, :]
        yield Frame(
            t=k * wf.n_chirps * wf.pri + wf.dwell_time / 2,
            raw=cube,
            waveform=wf,
            meta={
                "frame_number": k,
                "signal_freq": cfg["signal_freq"],
                "range_offset": 0.0 if remove_if else cfg["signal_freq"] * C / (2 * slope),
                "device_convention": "Pluto IQ = IF tone + FMCW beat (high-side LO, beat above "
                "signal_freq); receding -> phase grows chirp to chirp",
                "doppler_sign": doppler_sign,
            },
        )


def _find_config(path: Path) -> Path:
    cfg = Path(str(path)[:-4] + "_config.npy")
    if not cfg.exists():
        raise FileNotFoundError(
            f"{cfg.name} not found next to {path.name}: pass the 7 config values as "
            "config=[sample_rate, signal_freq, output_freq, num_chirps, chirp_BW, "
            "ramp_time_s, frame_length_ms]"
        )
    return cfg


def sigmf_params(cfg: dict, begin_offset_frac: float = 0.1, on_ms: float = 0.0, n_rx: int = 1) -> dict:
    """Keywords for the ``sigmf`` adapter to read a raw Pluto receive buffer saved as SigMF.

    For one ``my_sdr.rx()`` buffer per recording (chirps start at the TDD
    frame starts). Concatenated buffers: mark each chirp start with a
    ``chirp`` annotation and add ``timing="annotations"``. With ``n_rx=1`` pass
    a recording whose channels were summed; for the raw 2-channel buffer use
    ``n_rx=2`` (or sum them yourself first, like ADI's examples).
    """
    fs = cfg["sample_rate"]
    wf = phaser_fmcw(
        fs,
        cfg["signal_freq"],
        cfg["output_freq"],
        cfg["num_chirps"],
        cfg["chirp_bw"],
        cfg["ramp_time_s"],
        cfg["frame_length_ms"],
        begin_offset_frac,
        n_rx,
    )
    return dict(
        waveform=wf,
        timing="pri",
        pri_samples=int(cfg["frame_length_ms"] / 1e3 * fs),
        pulse_offset=start_offset_samples(fs, cfg["ramp_time_s"], begin_offset_frac, on_ms),
        if_frequency=cfg["signal_freq"],
        channels=list(range(n_rx)),
    )


@register_device
class PhaserNPY(Adapter):
    """ADI CN0566 Phaser data saved by ADI's Range_Doppler_Plot.py (``x.npy`` + ``x_config.npy``).

    Params: ``config`` (7 values or dict, if no ``_config.npy``), ``begin_offset_frac`` (0.1),
    ``on_ms`` (TDD channel on-time, 0), ``remove_if`` (True), ``doppler_sign`` (+1, unproven on
    hardware), ``subarray_order``, ``sum_channels``. A ``*_config.npy`` file itself is skipped.
    Data also may be shaped ``(n_frames, 2, n_chirps, n)`` to keep both Pluto channels.
    Not verified on hardware (see module docstring).
    """

    name = "adi-phaser"
    description = "Analog Devices CN0566 Phaser (Pluto) FMCW range-Doppler data (.npy + _config.npy)"
    kind = "raw"
    file_patterns = ("*.npy",)
    vendor_docs = (
        "https://wiki.analog.com/phaser",
        "https://analogdevicesinc.github.io/system-level/solutions/platforms/phaser/labs/radar-fmcw/",
        "https://github.com/analogdevicesinc/pyadi-iio/blob/main/adi/cn0566.py",
        "https://github.com/jonkraft/PhaserRadarLabs",
    )
    hardware_verified = False

    def matches(self, path) -> bool:
        # Claim an .npy only when ADI's <stem>_config.npy sidecar sits next to it (many datasets use .npy).
        p = str(path)
        return super().matches(path) and not p.lower().endswith("_config.npy") and Path(p[:-4] + "_config.npy").exists()

    def open(
        self,
        path,
        config=None,
        begin_offset_frac: float = 0.1,
        on_ms: float = 0.0,
        remove_if: bool = True,
        doppler_sign: int = 1,
        subarray_order: tuple = (0, 1),
        sum_channels: bool = False,
        **_,
    ):
        path = Path(path)
        if config is None:
            cfg = config_to_dict(np.load(_find_config(path), allow_pickle=False))
        elif isinstance(config, dict):
            cfg = dict(config)
        else:
            cfg = config_to_dict(config)
        data = np.load(path, allow_pickle=False)
        return iter_frames(data, cfg, begin_offset_frac, on_ms, remove_if, doppler_sign, subarray_order, sum_channels)
