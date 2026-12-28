"""Texas Instruments mmWave radars (IWR/AWR 14xx, 16xx, 18xx, 68xx incl. AOP, L-series).

What this module gives you
--------------------------
1. :func:`parse_cfg` reads the **chirp configuration file** (``.cfg``) you send
   to the radar's command-line port, and :meth:`TIConfig.waveform` turns it into
   the matching radarbench :class:`~radarbench.waveforms.FMCW` or
   :class:`~radarbench.waveforms.TDMMIMO`, so a raw recording can go straight into
   :class:`~radarbench.pipeline.RadarPipeline`.
2. :data:`GEOMETRY_PRESETS`: antenna layouts of TI evaluation boards, where TI
   documents them; or the geometry written in the ``.cfg`` itself
   (``antGeometry0`` / ``antGeometry1``).
3. :class:`TLVStreamParser`: the binary **UART output** of TI's demos (detected
   points, side info, range/noise profiles, heatmaps, statistics, tracker
   output), with stream resynchronisation. Adapter ``ti-uart`` (kind
   ``points``).
4. Adapter ``ti-dca1000`` (kind ``raw``): ``adc_data.bin`` captured with a
   DCA1000 board + your ``.cfg`` -> frames + the right waveform. It reuses
   :func:`radarbench.datasets.read_ti_dca1000` for the byte layout.

First principles: what a chirp configuration says
-------------------------------------------------
A TI mmWave chip is an FMCW radar (see :mod:`radarbench.waveforms.fmcw`). Its
transmitter sweeps up in frequency ("chirps") and the receiver mixes the echo
with the transmitted chirp, leaving a *beat tone* whose frequency is
proportional to range. The ``.cfg`` file is a list of text commands, one per
line, that set every number of that process. The ones that matter for
processing raw data (mmWave SDK 2.x/3.x, xWR14xx/16xx/18xx/68xx):

``channelCfg <rxMask> <txMask> <cascading>``
    Which receivers (bit 0 = RX1 ... bit 3 = RX4) and transmitters (bit 0 =
    TX1 ...) are switched on. ``15 7`` = 4 RX, 3 TX.
``adcCfg <numADCBits> <adcOutputFmt>``
    ADC resolution (0/1/2 = 12/14/16 bit) and format: 0 = real samples only,
    1 = complex (I and Q, "complex 1x"), 2 = complex 2x (image band kept).
    Complex sampling sees beat frequencies 0..fs; real sampling only 0..fs/2.
``adcbufCfg <subFrameIdx> <fmt 0=complex,1=real> <IQswap> <chanInterleave> <chirpThreshold>``
    How samples are laid out in the chip's buffer (SDK 1.x had no subFrameIdx).
``profileCfg <id> <startFreq GHz> <idleTime us> <adcStartTime us> <rampEndTime us> <txPower> <txPhase> <slope MHz/us>
<txStartTime us> <numAdcSamples> <sampleRate ksps> <hpf1> <hpf2> <rxGain>``
    The chirp itself. Timeline of one chirp period::

        |<- idle ->|<-------------- rampEndTime -------------->|
                   ^ ramp starts at startFreq, rises at `slope`
                   |<- adcStart ->|<- numAdcSamples / fs ->|

    * chirp period ``Tc = idle + rampEnd``;
    * swept bandwidth while sampling ``B = slope * numAdcSamples / fs``,
      which sets range resolution ``c / (2 B)``;
    * the frequency at the first ADC sample is ``startFreq + slope * adcStart``.
``chirpCfg <startIdx> <endIdx> <profileId> <fVar> <slopeVar> <idleVar> <adcVar> <txMask>``
    Gives chirps (by index) a profile and a transmitter. With several
    transmitters each chirp uses one of them in turn: *time-division MIMO*.
``frameCfg <chirpStart> <chirpEnd> <numLoops> <numFrames> <periodicity ms> <trigger> <delay ms>``
    A frame plays chirps ``chirpStart..chirpEnd`` (one per transmitter) and
    repeats that block ``numLoops`` times. Each transmitter therefore fires
    every ``n_tx * Tc``; velocity resolution is
    ``lambda / (2 * numLoops * n_tx * Tc)`` and the largest unambiguous speed
    ``lambda / (4 * n_tx * Tc)``.
``compRangeBiasAndRxChanPhase <rangeBias m> <re im> ...``
    Per virtual antenna I/Q correction (Q15 values written as floats) measured
    with TI's calibration procedure; kept in :attr:`TIConfig.rx_phase_comp`.
``antGeometry0/1``, ``antPhaseRot`` (people-counting/tracking demos)
    Position of each virtual antenna in azimuth / elevation, in units of half
    a wavelength, and a +1/-1 phase flip per virtual antenna built into the
    board. Used for the waveform geometry when present.

The L-series (xWRL6432/1432, MMWAVE-L-SDK) uses ``chirpComnCfg``,
``chirpTimingCfg`` and a burst-based ``frameCfg``; those are parsed too
(see :meth:`TIConfig.waveform`).

How the cfg maps onto radarbench's FMCW model
------------------------------------------
radarbench's FMCW model starts its fast-time axis at the first ADC sample, so the
mapping is: ``fc = startFreq + slope * adcStartTime``, ``chirp_duration =
rampEnd - adcStart``, ``idle_time = idle + adcStart`` (so the repetition period
is still exactly ``Tc``), ``bandwidth = slope * chirp_duration``. Range and
Doppler axes then agree exactly with TI's formulas.

Conventions (TI vs radarbench)
---------------------------
* **Raw data**: a receiver whose beat tone appears at *positive* frequency
  produces exactly radarbench's FMCW signal model, so range bins and the Doppler
  sign follow from the physics: velocity + = receding. If a target at a known
  range shows up mirrored (at ``max_range - R``) your I/Q are swapped: pass
  ``conjugate=True`` (which also flips the Doppler sign back to correct).
* **UART points**: TI's demos report ``x`` (lateral), ``y`` (boresight),
  ``z`` (up) in metres and a radial velocity in m/s. TI's output documentation
  does not state the velocity sign; TI's visualisers and community use treat
  positive as moving away, which equals radarbench's convention, so the default
  is ``doppler_sign=+1``. The side of ``+x`` is not stated either: pass
  ``x_sign=-1`` if a target on your right appears on the left.
* Antenna geometry: TI's ``antGeometry0`` numbers grow negative with RX index;
  they are used literally (column 0 of positions = antGeometry0 * lambda/2) and
  ``azimuth_sign=-1`` mirrors them.

How far this is checked on hardware
-----------------------------------
Raw DCA1000 files of an IWR6843 have been read with range and velocity confirmed (docs/validation/25_a_real_ti_board.md).
Everything else here (``ti-uart``, antenna geometry, angles, other chips) is written from TI's public documentation
and tested on synthetic byte streams. First things to check on a real device: (1) a corner reflector at a measured range lands in the right
range bin (layout, I/Q order); (2) a target walking *away* gives positive
velocity (Doppler sign, both raw and UART); (3) a target on your right gives
positive azimuth / ``x`` (geometry sign); (4) for xWR14xx (4 LVDS lanes) and
real-ADC captures the DCA1000 layout differs — not supported here.

TLV layouts and how sure we are: types 1-9 (SDK 3.x) follow TI's OOB UART
document and the mmWave SDK user guide; types 301-309 follow the MMWAVE-L-SDK
5.4 motion/presence demo page (struct text readable, numeric type IDs not
listed there); types 1010/1011/1012/1020/1021 follow TI's radar toolbox 3.0
"Understanding UART Data Output Format" page, which is rendered by JavaScript
and could only be checked partially (the 8-byte compressed point
elevation/azimuth/doppler/range/snr is confirmed by a published paper; the
numeric IDs and the order of the five float units are not). Treat 301-309 IDs
and 1010-1021 as "to confirm on hardware".
"""

from __future__ import annotations

import io
import math
import re
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from ..pointcloud import PointCloud
from ..waveforms import FMCW, TDMMIMO, C
from . import Adapter, Frame, register_device

DOCS_UART = (
    "https://dev.ti.com/tirex/content/radar_toolbox_3_00_00_05/software_docs/Understanding_UART_Data_Output_Format.html",
    "https://dev.ti.com/tirex/explore/content/mmwave_industrial_toolbox_4_10_0/labs/Out_Of_Box_Demo/docs/understanding_oob_uart_data.html",
    "https://e2e.ti.com/cfs-file/__key/communityserver-discussions-components-files/1023/understand_5F00_OOB_5F00_output.pdf",
    "https://software-dl.ti.com/ra-processors/esd/MMWAVE-L-SDK/05_04_00_01/exports/api_guide_xwrL64xx/MOTION_AND_PRESENCE_DETECTION_DEMO.html",
    "https://arxiv.org/pdf/2401.17949",
)
DOCS_CFG = (
    "https://dr-download.ti.com/software-development/software-development-kit-sdk/MD-PIrUeCYr3X/03.06.00.00-LTS/mmwave_sdk_user_guide.pdf",
    "https://software-dl.ti.com/ra-processors/esd/MMWAVE-L-SDK/05_04_00_01/exports/api_guide_xwrL64xx/MOTION_AND_PRESENCE_DETECTION_DEMO.html",
    "https://e2e.ti.com/cfs-file/__key/communityserver-discussions-components-files/1023/6683.3DPeoplecountingDemo_5F00_ConfigurationDetails.pdf",
)

# ===========================================================================
# 1. Chirp configuration (.cfg)
# ===========================================================================


@dataclass
class ProfileCfg:
    """One ``profileCfg`` line (units as in the file: GHz, us, MHz/us, ksps)."""

    profile_id: int
    start_freq_ghz: float
    idle_us: float
    adc_start_us: float
    ramp_end_us: float
    tx_power: float = 0.0
    tx_phase: float = 0.0
    slope_mhz_us: float = 0.0
    tx_start_us: float = 0.0
    n_adc_samples: int = 0
    sample_rate_ksps: float = 0.0
    hpf1: float = 0.0
    hpf2: float = 0.0
    rx_gain: float = 0.0


@dataclass
class ChirpCfg:
    """One ``chirpCfg`` line: chirps ``start_idx..end_idx`` use ``profile_id`` and ``tx_mask``."""

    start_idx: int
    end_idx: int
    profile_id: int
    start_freq_var: float = 0.0
    slope_var: float = 0.0
    idle_var: float = 0.0
    adc_start_var: float = 0.0
    tx_mask: int = 1


@dataclass
class FrameCfg:
    """``frameCfg`` (SDK 2.x/3.x): chirps ``chirp_start..chirp_end`` repeated ``n_loops`` times."""

    chirp_start: int
    chirp_end: int
    n_loops: int
    n_frames: int = 0
    period_ms: float = 0.0
    trigger: int = 1
    delay_ms: float = 0.0


def _bits(mask: int) -> list[int]:
    return [i for i in range(32) if (int(mask) >> i) & 1]


def _num(tok: str) -> float:
    t = tok.strip()
    if t.lower().startswith("0x"):
        return float(int(t, 16))
    return float(t)


@dataclass
class TIConfig:
    """Everything read from a TI ``.cfg`` file. Build with :func:`parse_cfg`.

    Raw command arguments are in :attr:`commands` (name -> list of argument
    lists, in file order) so nothing is lost; the fields below are the decoded
    ones radarbench uses.
    """

    commands: dict = field(default_factory=dict)
    rx_mask: int = 0
    tx_mask: int = 0
    adc_bits: int | None = None
    adc_fmt: int | None = None  # adcCfg: 0 real, 1 complex1x, 2 complex2x
    adcbuf_fmt: int | None = None  # adcbufCfg: 0 complex, 1 real
    iq_swap: int | None = None
    chan_interleave: int | None = None
    dfe_mode: int = 1
    profiles: dict = field(default_factory=dict)
    chirps: list = field(default_factory=list)
    frame: FrameCfg | None = None
    ant_geometry0: tuple | None = None
    ant_geometry1: tuple | None = None
    ant_phase_rot: tuple | None = None
    range_bias: float | None = None
    rx_phase_comp: np.ndarray | None = None  # complex, per virtual antenna (TI's own phase convention)
    sdk: str = "mmwave-sdk"  # or "mmwave-l-sdk"

    # ---- receivers / transmitters -----------------------------------------
    @property
    def rx_channels(self) -> list[int]:
        """Enabled physical receivers, 0-based (0 = RX1)."""
        return _bits(self.rx_mask)

    @property
    def n_rx(self) -> int:
        return len(self.rx_channels)

    @property
    def complex_adc(self) -> bool:
        if self.sdk == "mmwave-l-sdk":
            return False  # see TIConfig.waveform: overridable
        if self.adc_fmt is not None:
            return self.adc_fmt != 0
        if self.adcbuf_fmt is not None:
            return self.adcbuf_fmt == 0
        return True

    def _chirp_for(self, idx: int) -> ChirpCfg:
        for c in reversed(self.chirps):  # later lines override earlier ones
            if c.start_idx <= idx <= c.end_idx:
                return c
        raise ValueError(f"no chirpCfg covers chirp index {idx}")

    @property
    def tx_sequence(self) -> list[int]:
        """Transmitter (0 = TX1) used by each chirp of one loop, in firing order."""
        if self.sdk == "mmwave-l-sdk":
            pat = int(self._l("chirpComnCfg", 4, 0))
            txs = _bits(self.tx_mask)
            if pat == 4:
                raise NotImplementedError("BPM (ChirpTxMimoPatSel=4) is not TDM; not supported")
            if pat == 1:
                return txs
            return txs[:1]
        if self.frame is None:
            raise ValueError("the cfg has no frameCfg (advanced frames: see TIConfig.waveform)")
        seq = []
        for i in range(self.frame.chirp_start, self.frame.chirp_end + 1):
            b = _bits(self._chirp_for(i).tx_mask)
            if len(b) > 1 and self.frame.chirp_start == self.frame.chirp_end:
                return b[:1]  # the same transmitters together in every chirp: to the receivers that is one transmitter
            if len(b) != 1:
                raise NotImplementedError(
                    f"chirp {i} enables transmitters {[x + 1 for x in b]} at once (beamforming/BPM); "
                    "radarbench's TDMMIMO needs one transmitter per chirp"
                )
            seq.append(b[0])
        return seq

    @property
    def n_tx(self) -> int:
        """Chirps per loop = TDM slots (one transmitter each)."""
        return len(self.tx_sequence)

    @property
    def profile(self) -> ProfileCfg:
        """The (single) profile used by the frame's chirps."""
        if self.sdk == "mmwave-l-sdk":
            return self._l_profile()
        ids = {self._chirp_for(i).profile_id for i in range(self.frame.chirp_start, self.frame.chirp_end + 1)}
        if len(ids) != 1:
            raise NotImplementedError(f"frame mixes profiles {sorted(ids)}; one profile per frame is supported")
        return self.profiles[ids.pop()]

    # ---- L-SDK helpers -------------------------------------------------------
    def _l(self, name, i, default=None):
        try:
            return self.commands[name][-1][i]
        except (KeyError, IndexError):
            if default is None:
                raise ValueError(f"cfg is missing {name} argument {i}") from None
            return default

    def _l_profile(self) -> ProfileCfg:
        fs = 100e6 / self._l("chirpComnCfg", 0)
        skip = self._l("chirpTimingCfg", 1, 0.0)
        return ProfileCfg(
            profile_id=0,
            start_freq_ghz=self._l("chirpTimingCfg", 4),
            idle_us=self._l("chirpTimingCfg", 0),
            adc_start_us=skip / fs * 1e6,
            ramp_end_us=self._l("chirpComnCfg", 5),
            slope_mhz_us=self._l("chirpTimingCfg", 3),
            tx_start_us=self._l("chirpTimingCfg", 2, 0.0),
            n_adc_samples=int(self._l("chirpComnCfg", 3)),
            sample_rate_ksps=fs / 1e3,
        )

    # ---- timing -------------------------------------------------------------
    @property
    def n_loops(self) -> int:
        """Chirps per transmitter per frame (= Doppler FFT input length)."""
        if self.sdk == "mmwave-l-sdk":
            per_burst = int(self._l("frameCfg", 0))
            bursts = int(self._l("frameCfg", 3))
            return bursts if per_burst == self.n_tx else (per_burst // self.n_tx) * bursts
        return self.frame.n_loops

    @property
    def n_samples(self) -> int:
        return int(self.profile.n_adc_samples)

    @property
    def sample_rate(self) -> float:
        return self.profile.sample_rate_ksps * 1e3

    @property
    def slope(self) -> float:
        """Chirp slope, Hz/s."""
        return self.profile.slope_mhz_us * 1e12

    @property
    def chirp_period(self) -> float:
        """``Tc = idle + rampEnd`` (s): time from one chirp's start to the next."""
        p = self.profile
        return (p.idle_us + p.ramp_end_us) * 1e-6

    @property
    def slow_time_period(self) -> float:
        """Time between two chirps of the same transmitter, s."""
        if self.sdk == "mmwave-l-sdk" and int(self._l("frameCfg", 0)) == self.n_tx:
            return self._l("frameCfg", 2) * 1e-6  # burst periodicity
        return self.n_tx * self.chirp_period

    @property
    def fc(self) -> float:
        """Frequency at the first ADC sample (Hz) — radarbench's ``fc``."""
        p = self.profile
        return p.start_freq_ghz * 1e9 + self.slope * p.adc_start_us * 1e-6

    @property
    def wavelength(self) -> float:
        """Wavelength at the centre of the sampled sweep (what velocity depends on)."""
        return C / (self.fc + 0.5 * self.slope * self.n_samples / self.sample_rate)

    @property
    def frame_period(self) -> float:
        if self.sdk == "mmwave-l-sdk":
            return self._l("frameCfg", 4) * 1e-3
        return self.frame.period_ms * 1e-3 if self.frame else float("nan")

    # ---- TI's own performance formulas (for hand checks) ----------------------
    @property
    def sampled_bandwidth(self) -> float:
        return self.slope * self.n_samples / self.sample_rate

    @property
    def range_resolution(self) -> float:
        """``c / (2 * slope * N / fs)``."""
        return C / (2 * self.sampled_bandwidth)

    @property
    def max_range(self) -> float:
        """Beat frequency limit: ``fs`` (complex) or ``fs/2`` (real), times ``c / (2 slope)``.

        TI's demos quote ~0.9 of this because the IF filter rolls off near the edge."""
        f = self.sample_rate if self.complex_adc else self.sample_rate / 2
        return f * C / (2 * self.slope)

    @property
    def velocity_resolution(self) -> float:
        """``lambda / (2 * n_loops * T_slow)`` with ``T_slow = n_tx * Tc``."""
        return self.wavelength / (2 * self.n_loops * self.slow_time_period)

    @property
    def max_velocity(self) -> float:
        """``lambda / (4 * T_slow)``."""
        return self.wavelength / (4 * self.slow_time_period)

    @property
    def range_fft_size(self) -> int:
        return 1 << max(0, (self.n_samples - 1).bit_length())

    @property
    def doppler_fft_size(self) -> int:
        return 1 << max(0, (self.n_loops - 1).bit_length())

    # ---- calibration -----------------------------------------------------------
    def channel_calibration(self, include_rx_phase_comp: bool = False, conjugate: bool = True):
        """Per virtual channel correction for ``PipelineSettings.channel_calibration``.

        ``antPhaseRot`` (+1/-1, a 180 degree flip built into the board) is
        sign-convention free and always applied. ``compRangeBiasAndRxChanPhase``
        coefficients are in TI's phase convention; radarbench conjugates the range
        FFT, so by default they are conjugated (``conjugate=True``). Off by
        default until confirmed on hardware. Returns None if the cfg has neither.
        """
        out = None
        if self.ant_phase_rot is not None:
            out = np.asarray(self.ant_phase_rot, dtype=complex)
        if include_rx_phase_comp and self.rx_phase_comp is not None:
            c = np.conj(self.rx_phase_comp) if conjugate else self.rx_phase_comp
            out = c if out is None else out * c[: len(out)]
        return out

    # ---- waveform --------------------------------------------------------------
    def waveform(
        self,
        geometry: str | dict | None = None,
        azimuth_sign: int = 1,
        complex_adc: bool | None = None,
        design_freq: float | None = None,
        reverse_chirps: bool = False,
    ):
        """The radarbench waveform for this configuration.

        Parameters
        ----------
        geometry : name in :data:`GEOMETRY_PRESETS`, a preset-like dict, or None.
            None uses ``antGeometry0/1`` from the cfg when present, otherwise a
            uniform line of receivers at lambda/2 with transmitters spaced by
            one receive aperture (gap-free virtual array), in TI's antGeometry
            sign convention (horizontal position decreasing with RX index and
            TX slot), so presets, antGeometry and the default agree.
        azimuth_sign : +1 uses TI's horizontal positions as written; -1 mirrors.
        complex_adc : override the ADC type (default from adcCfg; L-SDK: real).
        design_freq : frequency (Hz) at which the antenna spacing is lambda/2;
            default: the waveform's ``fc`` (so the spacing is exactly lambda/2).

        Notes
        -----
        Returns FMCW (one chirp per loop) or TDMMIMO (several transmitters).
        The raw data shape it expects is ``(n_rx, n_tx * n_loops, n_samples)``,
        chirps in firing order — what ``read_ti_dca1000(layout='physical')`` gives.

        ``reverse_chirps=True`` describes data whose chirp sequence was reversed
        in time (the DCA1000 adapter's ``doppler_sign=-1``): the TX firing order
        inside each loop is reversed too.
        """
        p = self.profile
        fs = self.sample_rate
        adc_start = p.adc_start_us * 1e-6
        ramp = p.ramp_end_us * 1e-6
        dur = ramp - adc_start
        n = self.n_samples
        if n / fs > dur * (1 + 1e-9):
            raise ValueError(
                f"ADC window ({n} samples at {fs / 1e6:g} Msps = {n / fs * 1e6:.2f} us) "
                f"ends after the ramp (rampEnd - adcStart = {dur * 1e6:.2f} us)"
            )
        n_tx = self.n_tx
        slow = self.slow_time_period
        idle = slow / n_tx - dur  # keeps the per-transmitter repetition exact
        if self.sdk == "mmwave-l-sdk":
            per_burst = int(self._l("frameCfg", 0))
            if per_burst != n_tx and int(self._l("frameCfg", 3)) != 1:
                raise NotImplementedError(
                    "L-SDK frames with several loops per burst and several bursts have non-uniform chirp timing"
                )
            if per_burst != n_tx:
                idle = self.chirp_period - dur
                slow = n_tx * self.chirp_period
            elif abs(slow - n_tx * self.chirp_period) > 1e-9:
                warnings.warn(
                    "burst period > n_tx * chirp period: radarbench models the TX slots as evenly "
                    "spaced over the burst period, which only affects TDM motion compensation",
                    stacklevel=2,
                )
            if self._l("frameCfg", 1, 0) not in (0, 0.0):
                warnings.warn(
                    "NumOfChirpsAccum > 0: the chip averages chirps; timing model is approximate", stacklevel=2
                )
        fc = self.fc
        cadc = self.complex_adc if complex_adc is None else bool(complex_adc)
        lam_d = C / (design_freq or fc)
        rx_pos, tx_pos = self._geometry(geometry, lam_d / 2, azimuth_sign)
        base = FMCW(
            fc=fc,
            bandwidth=self.slope * dur,
            chirp_duration=dur,
            sample_rate=fs,
            n_samples=n,
            n_chirps=self.n_loops * n_tx,
            idle_time=max(idle, 0.0),
            n_rx=self.n_rx,
            rx_positions=rx_pos,
            complex_adc=cadc,
            chirps_reversed=bool(reverse_chirps),
        )
        if n_tx == 1:
            return base
        return TDMMIMO(base=base, tx_positions=tx_pos[::-1] if reverse_chirps else tx_pos)

    def _geometry(self, geometry, d, sign):
        rxs, txs = self.rx_channels, self.tx_sequence
        if geometry is None and self.ant_geometry0 is not None:
            g0 = np.asarray(self.ant_geometry0, float)
            g1 = np.asarray(self.ant_geometry1 if self.ant_geometry1 is not None else np.zeros_like(g0), float)
            nv = len(txs) * len(rxs)
            if len(g0) < nv or len(g1) < nv:
                raise ValueError(f"antGeometry lists {len(g0)} virtual antennas; the cfg uses {nv}")
            v = np.column_stack([g0[:nv], g1[:nv]]).reshape(len(txs), len(rxs), 2)
            rx = v[0] - v[0, 0]
            tx = v[:, 0, :]
            if not np.allclose(tx[:, None, :] + rx[None], v):
                raise ValueError("antGeometry is not a sum of TX and RX positions; pass geometry= explicitly")
        else:
            preset = GEOMETRY_PRESETS[geometry] if isinstance(geometry, str) else geometry
            if preset is None:
                rx = np.column_stack([-np.arange(len(rxs)), np.zeros(len(rxs))])  # TI convention
                tx = np.column_stack([-np.arange(len(txs)) * len(rxs), np.zeros(len(txs))])
            else:
                rx = np.array([preset["rx"][i] for i in rxs], float)
                tx = np.array([preset["tx"][i] for i in txs], float)
        scale = np.array([sign * d, d])
        rx_pos = tuple(map(tuple, rx * scale))
        tx_pos = tuple(map(tuple, tx * scale))
        return rx_pos, tx_pos

    def summary(self) -> str:
        rows = [
            ("Receivers", f"{self.n_rx} {[r + 1 for r in self.rx_channels]}"),
            ("TDM transmitter order", f"{[t + 1 for t in self.tx_sequence]}"),
            ("Loops (chirps per TX)", f"{self.n_loops}"),
            (
                "Samples per chirp",
                f"{self.n_samples} @ {self.sample_rate / 1e6:g} Msps ({'complex' if self.complex_adc else 'real'})",
            ),
            ("Slope", f"{self.slope / 1e12:g} MHz/us"),
            ("fc (first sample)", f"{self.fc / 1e9:.4f} GHz"),
            ("Range resolution", f"{self.range_resolution:.4f} m"),
            ("Max range", f"{self.max_range:.2f} m"),
            ("Velocity resolution", f"{self.velocity_resolution:.4f} m/s"),
            ("Max |velocity|", f"{self.max_velocity:.3f} m/s"),
            ("Frame period", f"{self.frame_period * 1e3:g} ms"),
        ]
        w = max(len(k) for k, _ in rows)
        return "\n".join(f"{k:<{w}}  {v}" for k, v in rows)


def studio_log_to_cfg(text: str) -> str:
    """Turn mmWave Studio's log (``..._LogFile.txt``) into the ``.cfg`` lines that say the same.

    Studio logs every call to the chip as ``API:Name,number,number,...`` in the chip's own units: times in steps of
    10 ns (frame period: 5 ns), frequency in steps of 3.6 GHz / 2^26 and slope in steps of 3.6 GHz x 900 / 2^26 per
    microsecond (48.28 kHz/us); on 60 GHz chips both use 2.7 GHz instead of 3.6 GHz. The last value of each setting counts.
    """
    calls: dict = {}
    chirps: dict = {}
    profiles: dict = {}
    for line in text.splitlines():
        if "API:" not in line:
            continue
        name, *args = [x.strip() for x in line.split("API:", 1)[1].split(",")]
        args = [a for a in args if a]
        if name == "ChirpConfig":
            chirps[tuple(args[:2])] = args
        elif name == "ProfileConfig":
            profiles[int(args[0])] = [int(float(v)) for v in args]
        else:
            calls[name] = args
    missing = [n for n in ("ChannelConfig", "AdcOutConfig", "FrameConfig") if n not in calls]
    missing += [n for n, found in (("ProfileConfig", profiles), ("ChirpConfig", chirps)) if not found]
    if missing:
        raise ValueError(f"this mmWave Studio log lacks {', '.join(missing)}")
    number = re.search(
        r"\d{4}", (calls.get("select_chip_version") or [""])[0]
    )  # 1642, 1843, 2944: 77 GHz; 6843: 60 GHz
    if number is None:
        raise ValueError(
            "this mmWave Studio log does not name the chip (select_chip_version), which sets the frequency scale"
        )
    vco = 2.7e9 if number.group().startswith("6") else 3.6e9
    lines = [
        f"channelCfg {calls['ChannelConfig'][1]} {calls['ChannelConfig'][0]} 0",
        f"adcCfg {calls['AdcOutConfig'][0]} {calls['AdcOutConfig'][1]}",
    ]
    for p in profiles.values():
        start_ghz, slope = p[1] * vco / 2**26 / 1e9, p[7] * vco * 900 / 2**26 / 1e6  # GHz, MHz/us
        lines.append(
            f"profileCfg {p[0]} {start_ghz:.9f} {p[2] / 100} {p[3] / 100} {p[4] / 100} 0 0 {slope:.9f} {p[8] / 100} "
            f"{p[9]} {p[10]} 0 0 {p[13]}"
        )
    f = calls["FrameConfig"]
    for c in chirps.values():
        if int(c[1]) < int(f[0]) or int(c[0]) > int(f[1]):
            continue  # left over from an earlier setup: the frame does not play it
        if any(float(v) for v in c[3:7]):
            raise NotImplementedError("chirps that differ in start frequency, slope or timing are not supported")
        lines.append(f"chirpCfg {c[0]} {c[1]} {c[2]} 0 0 0 0 {c[7]}")
    lines.append(f"frameCfg {f[0]} {f[1]} {f[3]} {f[2]} {int(f[4]) * 5e-6} 1 0")
    return "\n".join(lines)


def parse_cfg(source) -> TIConfig:
    """Parse a TI mmWave ``.cfg`` (path, text, or iterable of lines) into a :class:`TIConfig`.

    The ``..._LogFile.txt`` that mmWave Studio writes beside a capture works too (:func:`studio_log_to_cfg`).

    Comments (``%`` or ``#``) and unknown commands are ignored (unknown ones
    are still stored in ``commands``).
    """
    if isinstance(source, TIConfig):
        return source
    if isinstance(source, (str, Path)) and "\n" not in str(source) and Path(str(source)).is_file():
        text = Path(source).read_text(errors="replace")
    elif isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and len(source.split()) < 2):
        raise FileNotFoundError(f"no configuration file at {str(source)!r}")
    elif isinstance(source, str):
        text = source
    else:
        text = "\n".join(source)
    if "API:ProfileConfig" in text:
        text = studio_log_to_cfg(text)
    cfg = TIConfig()
    for line in text.splitlines():
        line = line.split("%")[0].split("#")[0].strip()
        if not line:
            continue
        name, *args = line.split()
        try:
            vals = [_num(a) for a in args]
        except ValueError:
            vals = args
        cfg.commands.setdefault(name, []).append(vals)
        if name == "channelCfg":
            cfg.rx_mask, cfg.tx_mask = int(vals[0]), int(vals[1])
        elif name == "adcCfg":
            cfg.adc_bits, cfg.adc_fmt = int(vals[0]), int(vals[1])
        elif name == "adcbufCfg":
            v = vals[1:] if len(vals) >= 5 else vals  # SDK 1.x had no subFrameIdx
            cfg.adcbuf_fmt, cfg.iq_swap, cfg.chan_interleave = int(v[0]), int(v[1]), int(v[2])
        elif name == "dfeDataOutputMode":
            cfg.dfe_mode = int(vals[0])
        elif name == "profileCfg":
            pr = ProfileCfg(int(vals[0]), *vals[1:9], int(vals[9]), *vals[10:14])
            cfg.profiles[pr.profile_id] = pr
        elif name == "chirpCfg":
            cfg.chirps.append(ChirpCfg(int(vals[0]), int(vals[1]), int(vals[2]), *vals[3:7], int(vals[7])))
        elif name == "frameCfg" and len(vals) >= 7 and "chirpComnCfg" not in cfg.commands:
            cfg.frame = FrameCfg(int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]), vals[4], int(vals[5]), vals[6])
        elif name == "antGeometry0":
            cfg.ant_geometry0 = tuple(vals)
        elif name == "antGeometry1":
            cfg.ant_geometry1 = tuple(vals)
        elif name == "antPhaseRot":
            cfg.ant_phase_rot = tuple(vals)
        elif name == "compRangeBiasAndRxChanPhase":
            cfg.range_bias = vals[0]
            iq = np.asarray(vals[1:], float)
            cfg.rx_phase_comp = iq[0::2] + 1j * iq[1::2]
    if "chirpComnCfg" in cfg.commands:
        cfg.sdk = "mmwave-l-sdk"
        cfg.frame = None
    if cfg.dfe_mode == 3:
        warnings.warn(
            "advanced frame config (dfeDataOutputMode 3): radarbench uses the first subframe only "
            "(from subFrameCfg when frameCfg is absent)",
            stacklevel=2,
        )
        if cfg.frame is None and "subFrameCfg" in cfg.commands:
            s = cfg.commands["subFrameCfg"][0]  # subFrameNum forceProfile chirpStart numChirps numLoops burstPer...
            cfg.frame = FrameCfg(int(s[2]), int(s[2] + s[3] - 1), int(s[4]), 0, s[9] if len(s) > 9 else 0.0)
    return cfg


# ===========================================================================
# 2. Antenna geometry presets
# ===========================================================================
# Units: half wavelengths. "rx"/"tx" map physical index (0 = RX1/TX1) -> (horizontal, vertical).
# Numbers follow TI's antGeometry convention (horizontal values decrease with RX index).

GEOMETRY_PRESETS: dict = {
    # xWR6843ISK: TI 3D people counting configuration details give, for virtual antennas
    # TX1 RX1-4, TX2 RX1-4, TX3 RX1-4: antGeometry0 = 0 -1 -2 -3 -2 -3 -4 -5 -4 -5 -6 -7 and
    # antGeometry1 = -1 -1 -1 -1 0 0 0 0 -1 -1 -1 -1 (TX2 one half-wavelength higher).
    "iwr6843isk": {
        "rx": {0: (0, 0), 1: (-1, 0), 2: (-2, 0), 3: (-3, 0)},
        "tx": {0: (0, 0), 1: (-2, 1), 2: (-4, 0)},
        "source": DOCS_CFG[2],
        "note": "TX1/TX3 azimuth (channelCfg tx mask 5), TX2 elevated (mask 7), per mmWave SDK user guide",
    },
    # xWR1642BOOST: mmWave SDK user guide: azimuth with TX1+TX2 (mask 3). Two TX one receive
    # aperture (4 x lambda/2) apart give the 8-element virtual line the SDK demo uses.
    "xwr1642boost": {
        "rx": {0: (0, 0), 1: (-1, 0), 2: (-2, 0), 3: (-3, 0)},
        "tx": {0: (0, 0), 1: (-4, 0)},
        "source": DOCS_CFG[0],
        "note": "TX spacing (2 lambda) implied by the SDK's 8-antenna virtual ULA; confirm on hardware",
    },
    # xWR1843BOOST / xWR1443BOOST: the SDK describes the same 3-TX arrangement as the ISK
    # (TX1/TX3 azimuth, TX2 elevated by lambda/2 between them).
    "xwr1843boost": {
        "rx": {0: (0, 0), 1: (-1, 0), 2: (-2, 0), 3: (-3, 0)},
        "tx": {0: (0, 0), 1: (-2, 1), 2: (-4, 0)},
        "source": DOCS_CFG[0],
        "note": "same layout as iwr6843isk per TI SDK demo docs; verify elevation offset on hardware",
    },
}
GEOMETRY_PRESETS["xwr1443boost"] = GEOMETRY_PRESETS["xwr1843boost"]
GEOMETRY_PRESETS["awr1843boost"] = GEOMETRY_PRESETS["xwr1843boost"]
GEOMETRY_PRESETS["iwr1843boost"] = GEOMETRY_PRESETS["xwr1843boost"]
GEOMETRY_PRESETS["iwr1443boost"] = GEOMETRY_PRESETS["xwr1843boost"]
GEOMETRY_PRESETS["awr1642boost"] = GEOMETRY_PRESETS["xwr1642boost"]
GEOMETRY_PRESETS["iwr1642boost"] = GEOMETRY_PRESETS["xwr1642boost"]
GEOMETRY_PRESETS["xwr6843isk"] = GEOMETRY_PRESETS["iwr6843isk"]
# xWR6843AOP: TI publishes its geometry only inside the demo .cfg files (antGeometry0/1 +
# antPhaseRot); the values circulating differ between demos/orientations, so no preset is
# hardcoded: use the AOP .cfg from TI's demo and leave geometry=None.


# ===========================================================================
# 3. UART TLV output
# ===========================================================================
MAGIC = struct.pack("<4H", 0x0102, 0x0304, 0x0506, 0x0708)  # 02 01 04 03 06 05 08 07
HEADER_FMT = "<8s8I"  # magic, version, totalPacketLen, platform, frameNumber, timeCpuCycles,
HEADER_LEN = struct.calcsize(HEADER_FMT)  # numDetectedObj, numTLVs, subFrameNumber  (40 bytes)
HEADER_FMT_V1 = "<8s7I"  # SDK 1.x: no subFrameNumber (36 bytes)

TLV_NAMES = {
    1: "DETECTED_POINTS",
    2: "RANGE_PROFILE",
    3: "NOISE_PROFILE",
    4: "AZIMUTH_STATIC_HEATMAP",
    5: "RANGE_DOPPLER_HEATMAP",
    6: "STATS",
    7: "DETECTED_POINTS_SIDE_INFO",
    8: "AZIMUTH_ELEVATION_STATIC_HEATMAP",
    9: "TEMPERATURE_STATS",
    301: "EXT_DETECTED_POINTS",
    302: "EXT_RANGE_PROFILE_MAJOR",
    303: "EXT_RANGE_PROFILE_MINOR",
    304: "EXT_RANGE_AZIMUTH_HEATMAP_MAJOR",
    305: "EXT_RANGE_AZIMUTH_HEATMAP_MINOR",
    306: "EXT_STATS",
    307: "EXT_PRESENCE",
    308: "EXT_TARGET_LIST",
    309: "EXT_TARGET_INDEX",
    1010: "TRACKER_3D_TARGET_LIST",
    1011: "TRACKER_TARGET_INDEX",
    1012: "TRACKER_TARGET_HEIGHT",
    1020: "COMPRESSED_POINTS",
    1021: "PRESENCE_INDICATION",
}
_TARGET_FMT = "<I9f16f2f"  # tid, pos xyz, vel xyz, acc xyz, ec[16], g, confidence  (112 bytes)
_TARGET_LEN = struct.calcsize(_TARGET_FMT)


@dataclass
class TIFrame:
    """One decoded UART packet. Arrays are empty when the TLV was absent.

    ``points`` keys: x, y, z (m), doppler (m/s, TI's sign), snr_db, noise_db
    (nan when not sent), plus range_idx / doppler_idx / peak for SDK 1.x/2.x
    points. ``extras`` holds every other TLV decoded (or raw bytes if unknown).
    """

    version: int = 0
    platform: int = 0
    frame_number: int = 0
    time_cpu_cycles: int = 0
    num_detected: int = 0
    subframe: int = 0
    points: dict = field(default_factory=dict)
    tlv_types: list = field(default_factory=list)
    extras: dict = field(default_factory=dict)

    @property
    def sdk_version(self) -> tuple:
        v = self.version
        return (v >> 24 & 0xFF, v >> 16 & 0xFF, v >> 8 & 0xFF, v & 0xFF)


def _empty_points(n=0):
    nan = np.full(n, np.nan)
    return {
        "x": np.zeros(n),
        "y": np.zeros(n),
        "z": np.zeros(n),
        "doppler": np.zeros(n),
        "snr_db": nan.copy(),
        "noise_db": nan.copy(),
    }


def _tlv_points(body: bytes, n_det: int, cfg: "TIConfig | None", version: int) -> dict:
    """Type 1: detected points, as SDK 3.x (floats) or SDK 1.x/2.x (whole numbers with a common scale) send them."""
    ln = len(body)
    legacy = (
        (version >> 24) in (1, 2)
        and ln >= 4
        and (ln - 4) % 12 == 0
        and struct.unpack_from("<H", body, 0)[0] * 12 + 4 == ln
    )
    if not legacy and ln % 16 == 0:  # SDK 3.x / L-SDK: float x, y, z, velocity
        if ln != 16 * n_det:
            warnings.warn(
                f"numDetectedObj={n_det} but point TLV holds {ln // 16} points; using the TLV length",
                stacklevel=3,
            )
        a = np.frombuffer(body, "<f4").reshape(-1, 4).astype(float)
        pts = _empty_points(len(a))
        pts.update(x=a[:, 0], y=a[:, 1], z=a[:, 2], doppler=a[:, 3])
    elif ln >= 4 and (ln - 4) % 12 == 0:  # SDK 1.x/2.x: descriptor + Q-format objects
        n, q = struct.unpack_from("<2H", body, 0)
        if 4 + 12 * n != ln:
            raise ValueError("legacy point TLV length mismatch")
        rec = np.frombuffer(
            body,
            dtype=np.dtype([("r", "<u2"), ("d", "<i2"), ("p", "<u2"), ("x", "<i2"), ("y", "<i2"), ("z", "<i2")]),
            count=n,
            offset=4,
        )
        s = 2.0**-q
        pts = _empty_points(n)
        pts.update(
            x=rec["x"] * s,
            y=rec["y"] * s,
            z=rec["z"] * s,
            range_idx=rec["r"].astype(int),
            doppler_idx=rec["d"].astype(int),
            peak=rec["p"].astype(float),
        )
        if cfg is not None:
            nd = cfg.doppler_fft_size
            di = rec["d"].astype(int)
            di = np.where(di >= nd // 2, di - nd, di)  # SDK 1.x sends 0..N-1
            pts["doppler"] = di * cfg.velocity_resolution
        else:
            pts["doppler"] = np.full(n, np.nan)
    else:
        raise ValueError(f"point TLV length {ln} fits neither 16*{n_det} nor 4+12*n")
    return pts


def _tlv_points_fixed(body: bytes) -> tuple[dict, tuple]:
    """Type 301 (L-SDK): points as small whole numbers, with their units in front."""
    xyz_u, dop_u, snr_u, noi_u, n_maj, n_min = struct.unpack_from("<4f2H", body, 0)
    n = n_maj + n_min
    rec = np.frombuffer(
        body,
        dtype=np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("d", "<i2"), ("s", "u1"), ("n", "u1")]),
        count=n,
        offset=20,
    )
    pts = {
        "x": rec["x"] * float(xyz_u),
        "y": rec["y"] * float(xyz_u),
        "z": rec["z"] * float(xyz_u),
        "doppler": rec["d"] * float(dop_u),
        "snr_db": rec["s"] * float(snr_u),
        "noise_db": rec["n"] * float(noi_u),
    }
    return pts, (n_maj, n_min)


def _tlv_points_spherical(body: bytes) -> dict:
    """Type 1020: compressed points in range and angles."""
    el_u, az_u, dop_u, rng_u, snr_u = struct.unpack_from("<5f", body, 0)
    rec = np.frombuffer(
        body, dtype=np.dtype([("e", "i1"), ("a", "i1"), ("d", "<i2"), ("r", "<u2"), ("s", "<u2")]), offset=20
    )
    r = rec["r"] * float(rng_u)
    az = rec["a"] * float(az_u)
    el = rec["e"] * float(el_u)
    return {
        "x": r * np.cos(el) * np.sin(az),
        "y": r * np.cos(el) * np.cos(az),
        "z": r * np.sin(el),
        "doppler": rec["d"] * float(dop_u),
        "snr_db": rec["s"] * float(snr_u),
        "noise_db": np.full(len(r), np.nan),
    }


def _tlv_targets(body: bytes) -> list:
    """Types 308 and 1010: what the board's own tracker follows."""
    names = ("id", "x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az")
    out = []
    for i in range(len(body) // _TARGET_LEN):
        a = struct.unpack_from(_TARGET_FMT, body, i * _TARGET_LEN)
        out.append({**dict(zip(names, a)), "ec": a[10:26], "g": a[26], "confidence": a[27]})
    return out


def _tlv_profile(name: str):
    def decode(body: bytes) -> dict:
        v = np.frombuffer(body, "<u2").astype(float)
        return {name + "_q9": v, name + "_db": v / 512.0 * 20 * math.log10(2)}  # sum of log2|x| in Q9 -> dB

    return decode


def _tlv_numbers(name: str, kind: str, to=float):
    return lambda body: {name: np.frombuffer(body, kind).astype(to)}


def _tlv_antennas(name: str):
    def decode(body: bytes) -> dict:
        iq = np.frombuffer(body, "<i2").astype(float)
        return {name: iq[1::2] + 1j * iq[0::2]}  # stored imag first, then real

    return decode


def _tlv_stats(body: bytes) -> dict:
    names = (
        "inter_frame_processing_time_us",
        "transmit_output_time_us",
        "inter_frame_processing_margin_us",
        "inter_chirp_processing_margin_us",
        "active_frame_cpu_load_pct",
        "inter_frame_cpu_load_pct",
    )
    return {"stats": dict(zip(names, struct.unpack("<6I", body)))}


def _tlv_stats_l_sdk(body: bytes) -> dict:
    a = struct.unpack_from("<2I4H4h", body, 0)
    return {
        "stats": {
            "inter_frame_processing_time_us": a[0],
            "transmit_output_time_us": a[1],
            "power_measured_100uW": a[2:6],
            "temperature_c": a[6:10],
        }
    }


def _tlv_temperature(body: bytes) -> dict:
    a = struct.unpack("<2I10H", body)
    names = {"valid": a[0], "time_ms": a[1], "rx_c": a[2:6], "tx_c": a[6:9], "pm_c": a[9], "dig_c": a[10:12]}
    return {"temperature": names}


def _tlv_heights(body: bytes) -> dict:
    rows = (struct.unpack_from("<I2f", body, i * 12) for i in range(len(body) // 12))
    return {"target_height": [dict(zip(("id", "max_z", "min_z"), row)) for row in rows]}


#: What to do with each message type that is not a list of points: ``type: (is this length right?, body -> extras)``.
#: To read another type, add a line here.
_any = lambda ln: True  # noqa: E731
_TLV_EXTRAS = {
    2: (_any, _tlv_profile("range_profile")),
    3: (_any, _tlv_profile("noise_profile")),
    4: (_any, _tlv_antennas("azimuth_heatmap")),
    5: (_any, _tlv_numbers("range_doppler_heatmap_raw", "<u2")),
    6: (lambda ln: ln == 24, _tlv_stats),
    8: (_any, _tlv_antennas("azimuth_elevation_heatmap")),
    9: (lambda ln: ln == 28, _tlv_temperature),
    302: (_any, _tlv_numbers("range_profile_major", "<u4")),
    303: (_any, _tlv_numbers("range_profile_minor", "<u4")),
    304: (_any, _tlv_numbers("range_azimuth_heatmap_major", "<u4")),
    305: (_any, _tlv_numbers("range_azimuth_heatmap_minor", "<u4")),
    306: (lambda ln: ln >= 24, _tlv_stats_l_sdk),
    307: (_any, lambda body: {"presence": body}),
    308: (_any, lambda body: {"targets": _tlv_targets(body)}),
    309: (_any, _tlv_numbers("target_index", "u1", int)),
    1010: (_any, lambda body: {"targets": _tlv_targets(body)}),
    1011: (_any, _tlv_numbers("target_index", "u1", int)),
    1012: (_any, _tlv_heights),
    1021: (_any, lambda body: {"presence": struct.unpack("<I", body[:4])[0]}),
}


def _decode_tlvs(
    pkt: memoryview,
    hdr_len: int,
    n_tlv: int,
    n_det: int,
    cfg: TIConfig | None,
    side_info_lsb_db: float,
    version: int = 0,
) -> tuple[dict, list, dict]:
    """A packet is a header and then ``n_tlv`` messages, each a type, a length and a body (TLV = type, length, value)."""
    pts: dict = {}
    extras: dict = {}
    types = []
    off = hdr_len
    side = None
    for _ in range(n_tlv):
        if off + 8 > len(pkt):
            raise ValueError("TLV header past end of packet")
        t, ln = struct.unpack_from("<2I", pkt, off)
        off += 8
        if off + ln > len(pkt):
            raise ValueError(f"TLV type {t} length {ln} past end of packet")
        body = bytes(pkt[off : off + ln])
        off += ln
        types.append(t)
        if t == 1:
            pts = _tlv_points(body, n_det, cfg, version)
        elif t == 7:  # side info: int16 snr, int16 noise, 0.1 dB
            side = np.frombuffer(body, "<i2").reshape(-1, 2).astype(float) * side_info_lsb_db
        elif t == 301:
            pts, extras["num_points_major_minor"] = _tlv_points_fixed(body)
        elif t == 1020:
            pts, extras["compressed_snr_is_ratio"] = _tlv_points_spherical(body), True
        elif t in _TLV_EXTRAS and _TLV_EXTRAS[t][0](ln):
            extras.update(_TLV_EXTRAS[t][1](body))
        else:
            extras[f"tlv_{t}"] = body
    if side is not None:
        if not pts:
            pts = _empty_points(len(side))
        m = min(len(side), len(pts["x"]))
        pts["snr_db"] = pts["snr_db"].copy()
        pts["noise_db"] = pts["noise_db"].copy()
        pts["snr_db"][:m], pts["noise_db"][:m] = side[:m, 0], side[:m, 1]
    return pts, types, extras


def decode_packet(
    pkt: bytes, cfg: TIConfig | None = None, header_len: int | str = "auto", side_info_lsb_db: float = 0.1
) -> TIFrame:
    """Decode one complete packet (starting with the magic word). Raises ValueError if malformed."""
    mv = memoryview(pkt)
    if bytes(mv[:8]) != MAGIC:
        raise ValueError("packet does not start with the magic word")
    lens = (HEADER_LEN, 36) if header_len == "auto" else (int(header_len),)
    err = None
    for hl in lens:
        try:
            if hl == HEADER_LEN:
                _, ver, total, plat, fn, cyc, ndet, ntlv, sub = struct.unpack_from(HEADER_FMT, mv, 0)
            else:
                _, ver, total, plat, fn, cyc, ndet, ntlv = struct.unpack_from(HEADER_FMT_V1, mv, 0)
                sub = 0
            if total > len(mv) or total < hl:
                raise ValueError("bad totalPacketLen")
            pts, types, extras = _decode_tlvs(mv[:total], hl, ntlv, ndet, cfg, side_info_lsb_db, ver)
            fr = TIFrame(ver, plat, fn, cyc, ndet, sub, pts or _empty_points(), types, extras)
            if cfg is not None:
                _shape_heatmaps(fr, cfg)
            return fr
        except (ValueError, struct.error) as e:
            err = e
    raise ValueError(f"malformed TI UART packet: {err}")


def _shape_heatmaps(fr: TIFrame, cfg: TIConfig) -> None:
    nr, nd = cfg.range_fft_size, cfg.doppler_fft_size
    v = fr.extras.get("range_doppler_heatmap_raw")
    if v is not None and v.size == nr * nd:
        fr.extras["range_doppler_heatmap"] = v.reshape(nr, nd)  # range-major (TI detection matrix)
    for key in ("azimuth_heatmap", "azimuth_elevation_heatmap"):
        z = fr.extras.get(key)
        if z is not None and z.size % nr == 0:
            fr.extras[key] = z.reshape(nr, -1)  # (range bin, virtual antenna)


class TLVStreamParser:
    """Incremental parser for a TI UART byte stream (serial port or recorded file).

    Feed arbitrary chunks with :meth:`feed`; complete, valid packets come out.
    Resynchronisation: bytes before a magic word are discarded; a packet whose
    header or TLVs are inconsistent (e.g. bytes lost on the serial line, so the
    next frame's magic word lands inside it) is dropped and the search resumes
    one byte after its magic word. Counters: ``bytes_skipped``, ``bad_packets``.
    """

    def __init__(
        self, cfg: TIConfig | None = None, max_packet: int = 1 << 20, header_len="auto", side_info_lsb_db: float = 0.1
    ):
        self.cfg = parse_cfg(cfg) if cfg is not None else None
        self.max_packet = max_packet
        self.header_len = header_len
        self.side_info_lsb_db = side_info_lsb_db
        self.buf = bytearray()
        self.bytes_skipped = 0
        self.bad_packets = 0

    def feed(self, data: bytes, final: bool = False) -> list[TIFrame]:
        """Add bytes; return the packets completed so far. ``final=True`` at end of stream."""
        self.buf += data
        out = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                keep = 0 if final else len(MAGIC) - 1
                if len(self.buf) > keep:
                    self.bytes_skipped += len(self.buf) - keep
                    del self.buf[: len(self.buf) - keep]
                return out
            if i:
                self.bytes_skipped += i
                del self.buf[:i]
            if len(self.buf) < 16:
                return out
            total = struct.unpack_from("<I", self.buf, 12)[0]
            if total < 36 or total > self.max_packet:
                self._drop()
                continue
            if len(self.buf) < total:
                if not final:
                    return out  # wait for the rest (a truncated packet fails to decode later)
                self._drop()
                continue
            try:
                fr = self._decode(bytes(self.buf[:total]))
            except ValueError:
                self._drop()
                continue
            # Truncation check: bytes lost inside this packet pull the next packet's start into it.
            # If a magic word inside it starts a packet that decodes, this one was corrupted.
            j = self.buf.find(MAGIC, 8, total)
            if j > 0:
                verdict = self._starts_packet(j, final)
                if verdict is None:
                    return out  # need more bytes to decide
                if verdict:
                    self.bad_packets += 1
                    self.bytes_skipped += j
                    del self.buf[:j]
                    continue
            out.append(fr)
            del self.buf[:total]

    def flush(self) -> list[TIFrame]:
        """Decode what is left at the end of a stream."""
        return self.feed(b"", final=True)

    def _starts_packet(self, j: int, final: bool):
        if len(self.buf) < j + 16:
            return False if final else None
        tot = struct.unpack_from("<I", self.buf, j + 12)[0]
        if tot < 36 or tot > self.max_packet:
            return False
        if len(self.buf) < j + tot:
            return False if final else None
        try:
            self._decode(bytes(self.buf[j : j + tot]))
            return True
        except ValueError:
            return False

    def _decode(self, pkt):
        return decode_packet(pkt, self.cfg, self.header_len, self.side_info_lsb_db)

    def _drop(self):
        self.bad_packets += 1
        self.bytes_skipped += 1
        del self.buf[:1]


def iter_uart_frames(source, cfg=None, chunk: int = 65536, **kw) -> Iterator[TIFrame]:
    """Yield :class:`TIFrame` from a path, bytes, or binary file-like object."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        fh = io.BytesIO(bytes(source))
    elif hasattr(source, "read"):
        fh = source
    else:
        fh = open(source, "rb")
    p = TLVStreamParser(cfg, **kw)
    try:
        while True:
            data = fh.read(chunk)
            if not data:
                break
            yield from p.feed(data)
        yield from p.flush()
    finally:
        if fh is not source:
            fh.close()


DEVICE_CONVENTION_UART = (
    "TI UART: x lateral, y boresight, z up (m); doppler m/s, sign not stated in TI docs "
    "(visualizers treat + as moving away); radarbench: x right, + = receding"
)


def to_pointcloud(fr: TIFrame, t: float = 0.0, doppler_sign: int = 1, x_sign: int = 1) -> PointCloud:
    """Convert a decoded frame's points to a radarbench PointCloud (see module conventions)."""
    p = fr.points or _empty_points()
    x = np.asarray(p["x"], float) * x_sign
    y = np.asarray(p["y"], float)
    z = np.asarray(p["z"], float)
    n = len(x)
    r = np.sqrt(x * x + y * y + z * z)
    return PointCloud(
        x=x,
        y=y,
        z=z,
        range=r,
        velocity=np.asarray(p["doppler"], float) * doppler_sign,
        azimuth_deg=np.degrees(np.arctan2(x, y)),
        elevation_deg=np.degrees(np.arctan2(z, np.hypot(x, y))),
        snr_db=np.asarray(p["snr_db"], float),
        frame=np.full(n, fr.frame_number, dtype=int),
        time=np.full(n, t, dtype=float),
    )


def _snr_db_is(fr: TIFrame) -> str | None:
    """What the points' ``snr_db`` really holds, or None when it is a true SNR in dB.

    TLV 7 (side info, 0.1 dB) and TLV 301 give SNR in dB. The compressed TLV 1020 sends
    a linear SNR *ratio*; legacy/float point TLVs without TLV 7 carry no SNR (NaN).
    """
    if fr.extras.get("compressed_snr_is_ratio"):
        return "snr_linear_ratio"
    p = fr.points
    if p and len(p["x"]) and np.all(np.isnan(np.asarray(p["snr_db"], float))):
        return "none (NaN)"
    return None


def _frame_from_tiframe(fr: TIFrame, cfg, t, doppler_sign, x_sign) -> Frame:
    meta = {
        "frame_number": fr.frame_number,
        "subframe": fr.subframe,
        "sdk_version": fr.sdk_version,
        "platform": hex(fr.platform),
        "tlv_types": fr.tlv_types,
        "device_convention": DEVICE_CONVENTION_UART,
    }
    meta.update({k: v for k, v in fr.extras.items() if k != "targets"})
    snr_is = _snr_db_is(fr)
    if snr_is:  # contract v3: say so whenever PointCloud.snr_db is not a true SNR in dB
        meta["snr_db_is"] = snr_is
    rd = rd_axes = None
    hm = fr.extras.get("range_doppler_heatmap")
    if hm is not None and cfg is not None:
        nr, nd = hm.shape
        m = np.fft.fftshift(hm, axes=1).T  # (doppler, range), zero velocity in the middle
        vel = (np.arange(nd) - nd // 2) * cfg.velocity_resolution * doppler_sign
        if doppler_sign < 0:
            m, vel = m[::-1], vel[::-1]
        rng = np.arange(nr) * cfg.sample_rate / nr * C / (2 * cfg.slope)
        rd, rd_axes = m, {"dims": ("doppler", "range"), "range": rng, "velocity": vel, "units": "TI log2 Q9"}
    tracks = None
    if "targets" in fr.extras:
        tracks = [dict(d, x=d["x"] * x_sign, vx=d["vx"] * x_sign, ax=d["ax"] * x_sign) for d in fr.extras["targets"]]
    return Frame(
        t=t, points=to_pointcloud(fr, t, doppler_sign, x_sign), rd=rd, rd_axes=rd_axes, tracks=tracks, meta=meta
    )


@register_device
class TIUart(Adapter):
    """TI mmWave demo UART output (recorded byte stream) -> point clouds.

    Params: ``cfg`` (path/text, optional: needed for heatmap axes and SDK 1.x/2.x
    velocities), ``doppler_sign`` (+1 default, see module notes), ``x_sign``,
    ``side_info_lsb_db`` (0.1), ``frame_period`` (s, for ``Frame.t`` when no cfg).
    ``path`` may also be bytes or an open binary file.
    hardware_verified = False.
    """

    name = "ti-uart"
    description = "TI mmWave demo UART output (TLV byte stream: points, side info, heatmaps, tracks)"
    kind = "points"
    file_patterns = ("*.tlv", "*.uart", "*uart*.bin", "*uart*.dat")
    vendor_docs = DOCS_UART

    def open(
        self,
        path,
        cfg=None,
        doppler_sign: int = 1,
        x_sign: int = 1,
        side_info_lsb_db: float = 0.1,
        frame_period: float | None = None,
    ):
        c = parse_cfg(cfg) if cfg is not None else None
        fp = frame_period if frame_period is not None else (c.frame_period if c is not None else 0.0)
        first = None
        for fr in iter_uart_frames(path, c, side_info_lsb_db=side_info_lsb_db):
            first = fr.frame_number if first is None else first
            yield _frame_from_tiframe(fr, c, (fr.frame_number - first) * fp, doppler_sign, x_sign)


def open_serial(port: str, cfg=None, baudrate: int = 921600, timeout: float = 0.1, **kw) -> Iterator[TIFrame]:
    """Read frames live from the demo's data UART (needs ``pyserial``; imported lazily).

    The out-of-box demo sends data on the second (data) port at 921600 baud;
    the configuration goes to the first (CLI) port at 115200 — see :func:`send_cfg`.
    """
    import serial  # optional dependency

    p = TLVStreamParser(cfg, **kw)
    with serial.Serial(port, baudrate, timeout=timeout) as s:
        while True:
            data = s.read(4096)
            if data:
                yield from p.feed(data)


def send_cfg(port: str, cfg_text: str, baudrate: int = 115200, delay: float = 0.03) -> list[str]:
    """Send a .cfg line by line to the CLI port (needs ``pyserial``); returns the replies."""
    import time

    import serial  # optional dependency

    replies = []
    with serial.Serial(port, baudrate, timeout=0.5) as s:
        for line in cfg_text.splitlines():
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            s.write((line + "\n").encode())
            time.sleep(delay)
            replies.append(s.read(s.in_waiting or 1).decode(errors="replace"))
    return replies


# ===========================================================================
# 4. DCA1000 raw capture
# ===========================================================================
DEVICE_CONVENTION_RAW = (
    "TI DCA1000 complex int16 (I0 I1 Q0 Q1 groups, 2 LVDS lanes), chirps in firing order; "
    "positive beat frequency -> radarbench FMCW model directly (+ velocity = receding)"
)


def _check_capture_size(parts, c: "TIConfig") -> None:
    """Warn when the file cannot come from these settings. The file is bare numbers: read with the wrong settings it still
    gives frames, only scrambled ones."""
    frame = c.n_samples * c.n_loops * c.n_tx * c.n_rx * 4  # 2 bytes each for I and Q
    size = sum(p.stat().st_size for p in parts)
    planned = c.frame.n_frames if c.frame is not None else 0
    settings = f"{c.n_samples} samples, {c.n_loops * c.n_tx} chirps, {c.n_rx} receivers"
    if size % frame:
        why = f"it holds {size / frame:.2f} frames of these settings ({settings}), not a whole number"
    elif planned and size // frame > planned:
        why = f"it holds {size // frame} frames of these settings ({settings}), but they ask for {planned}"
    else:
        return
    warnings.warn(
        f"{parts[0].name} may not belong to these settings: {why}. Either the capture was cut off, or the .cfg or log is that of "
        "another recording, and then every distance and speed is wrong",
        stacklevel=3,
    )


@register_device
class TIDCA1000(Adapter):
    """TI mmWave + DCA1000 raw ADC capture (``adc_data.bin``) + the ``.cfg`` used -> raw frames.

    Params: ``cfg`` (path, text or TIConfig; the ``..._LogFile.txt`` that mmWave Studio writes also works, and is
    found by itself when it lies beside ``..._Raw_0.bin``), ``geometry`` (preset name,
    see :data:`GEOMETRY_PRESETS`; None = cfg antGeometry or a uniform line),
    ``azimuth_sign``, ``conjugate`` (True if your I/Q are swapped: targets
    appear mirrored in range), ``doppler_sign`` (+1; -1 flips velocity only:
    the frame's whole chirp sequence is reversed in time, and the waveform's TX
    firing order with it, so range, angle and TDM motion compensation are
    unchanged), ``max_frames``.

    Each frame: ``raw`` of shape ``(n_rx, n_tx * n_loops, n_samples)`` (chirps in
    firing order, what TDMMIMO expects) and the waveform. Byte layout handled by
    :func:`radarbench.datasets.read_ti_dca1000`: complex 16-bit, 2 LVDS lanes
    (xWR16xx/18xx/68xx). xWR14xx (4 lanes) and real-ADC captures are not
    supported.

    hardware_verified = True for range and velocity with one transmitter (or several at once) on an IWR6843:
    docs/validation/25_a_real_ti_board.md. Angles have not been checked on real files.
    """

    name = "ti-dca1000"
    description = "TI mmWave DCA1000 raw ADC capture (adc_data.bin) + chirp .cfg"
    kind = "raw"
    file_patterns = ("adc_data*.bin", "*_raw_0.bin")
    vendor_docs = DOCS_CFG + ("https://github.com/PreSenseRadar/OpenRadar",)
    hardware_verified = True

    def open(
        self,
        path,
        cfg=None,
        geometry=None,
        azimuth_sign: int = 1,
        conjugate: bool = False,
        doppler_sign: int = 1,
        max_frames: int | None = None,
        design_freq: float | None = None,
    ):
        """Frames of ``(n_rx, n_tx * n_loops, n_samples)`` with the cfg's waveform.

        ``design_freq`` (Hz): frequency at which your board's antenna spacing is
        lambda/2 (default: ``fc``, the first ADC sample). Only angles depend on it.
        """
        from ..datasets import read_ti_dca1000

        path = Path(path)
        parts = [path]  # Studio starts a new file every 1 GB: ..._Raw_0.bin, ..._Raw_1.bin
        if path.stem.lower().endswith("_raw_0"):
            log = path.with_name(path.stem[: -len("_Raw_0")] + "_LogFile.txt")
            if cfg is None and log.is_file():
                cfg = log
            while (more := path.with_name(f"{path.stem[:-1]}{len(parts)}{path.suffix}")).is_file():
                parts.append(more)
        if cfg is None:
            raise ValueError(
                "ti-dca1000 needs cfg= (the .cfg file used for the capture, or mmWave Studio's _LogFile.txt)"
            )
        c = parse_cfg(cfg)
        if not c.profiles:
            raise ValueError(
                f"no chirp settings (profileCfg) in {str(cfg)[:80]!r}: is it the .cfg or _LogFile.txt of this capture?"
            )
        if not c.complex_adc:
            raise NotImplementedError("real-ADC DCA1000 captures use a different lane layout; not supported")
        _check_capture_size(parts, c)
        flip = doppler_sign < 0
        wf = c.waveform(geometry=geometry, azimuth_sign=azimuth_sign, reverse_chirps=flip, design_freq=design_freq)
        cal = c.channel_calibration()
        if flip and cal is not None and c.n_tx > 1:  # virtual channels are TX-slot major
            cal = cal[: c.n_tx * c.n_rx].reshape(c.n_tx, c.n_rx)[::-1].ravel()
        for k, raw in enumerate(
            read_ti_dca1000(parts, c.n_samples, c.n_loops, c.n_rx, c.n_tx, max_frames=max_frames, layout="physical")
        ):
            if conjugate:
                raw = np.conj(raw)
            if flip:  # phase(j) = const - 2 pi fd j over global chirp index j -> fd negated
                raw = raw[:, ::-1, :]
            yield Frame(
                t=k * (c.frame_period if math.isfinite(c.frame_period) else 0.0),
                raw=raw,
                waveform=wf,
                meta={
                    "frame_number": k,
                    "device_convention": DEVICE_CONVENTION_RAW,
                    "channel_calibration": cal,
                    "cfg": c,
                },
            )


def encode_dca1000(cube_physical: np.ndarray, n_tx: int) -> np.ndarray:
    """Physical cube ``(n_rx, n_tx*n_loops, n_samples)`` -> flat int16 words in DCA1000 order.

    The inverse of ``organize_ti_frame(..., layout='physical')`` (rounds to int16);
    handy for tests and for writing simulated captures.
    """
    n_rx, total, n = cube_physical.shape
    c = np.asarray(cube_physical).transpose(1, 0, 2).ravel()  # chirp, rx, sample
    g = np.empty((c.size // 2, 4), dtype=np.int16)
    g[:, 0], g[:, 1] = np.round(c[0::2].real), np.round(c[1::2].real)
    g[:, 2], g[:, 3] = np.round(c[0::2].imag), np.round(c[1::2].imag)
    return g.ravel()


__all__ = [
    "parse_cfg",
    "studio_log_to_cfg",
    "TIConfig",
    "ProfileCfg",
    "ChirpCfg",
    "FrameCfg",
    "GEOMETRY_PRESETS",
    "MAGIC",
    "TLVStreamParser",
    "TIFrame",
    "decode_packet",
    "iter_uart_frames",
    "to_pointcloud",
    "TIUart",
    "TIDCA1000",
    "encode_dca1000",
    "open_serial",
    "send_cfg",
]
