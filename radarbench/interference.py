"""Other radars as a simulator effect, and ways to clean up after them.

First principles
----------------
**Why two radars bother each other.** An FMCW radar's receiver is built to
hear its *own* echoes: it multiplies (mixes) what arrives with what it is
transmitting right now, so an echo delayed by ``tau`` becomes a steady *beat
tone* of frequency ``S tau`` (``S`` = chirp slope, Hz/s). Anything else that
arrives in the same band is mixed in exactly the same way. Another radar's
signal comes straight from that radar's antenna, travelling the distance
``d`` *once*, so it is attenuated by ``1/d^2`` (Friis' one-way equation)
instead of the ``1/R^4`` of an echo. That is why a car radar 50 m away can be
millions of times stronger than the echo of a pedestrian at the same distance
(Brooker 2007; Goppelt et al. 2010).

**What the victim records.** At the mixer output the frequency is the
difference between the two radars' instantaneous frequencies,

    f_beat(t) = f_victim(t) - f_other(t - d/c)

and the anti-alias (IF) filter in front of the ADC only lets through beat
frequencies inside its pass band: ``[0, fs)`` for a complex (I/Q) ADC whose
range axis covers beat frequencies 0..fs, ``(-fs/2, fs/2)`` for a real ADC
(cut-off fs/2; a real mixer cannot tell +f from -f). Both pass bands are
``fs`` wide.

* **Different slopes** (``S_v != S_i``): ``f_beat`` changes at the rate
  ``S_v - S_i`` and crosses the pass band in

      T_burst = (pass-band width) / |S_v - S_i| = fs / |S_v - S_i|

  so the victim hears a short *chirp-like burst*. A burst is short in time,
  hence wide in frequency: after the range FFT its energy spreads over every
  range bin and the noise floor rises (Toth et al. 2018; Kunert 2012).
* **Equal slopes** (``S_v == S_i``): ``f_beat`` is constant, a steady tone,
  indistinguishable from an echo: a **ghost target** at range
  ``c (Delta + (f_v - f_i)/S) / 2`` where ``Delta = d/c + t_offset`` (mod the
  chirp period), moving at ``(d d/dt)/2 + c (f_v - f_i) / (2 f_v)``
  (Goppelt et al. 2010). Note the 1/2: the path is one-way but the radar
  divides by two because it assumes a round trip.

Signal model used here (exact, sample by sample, every receive element):

* each radar's transmit phase is ``2 pi [f_ref t + psi(t)]``: a continuous
  carrier ``f_ref`` plus the modulation ``psi`` (for FMCW a ramp restarting at
  every chirp, ``S t'^2/2``; for a pulse its envelope phase, for CW nothing);
* the other radar is heard at the victim's element ``n`` with the one-way
  delay ``delta_n(t) = d(t)/c - (h_n u_x + v_n u_z)/c``;
* FMCW receivers output ``Tx conj(Rx)`` (phase victim - other), coherent
  pulsed/CW receivers output ``Rx conj(LO)`` (phase other - victim), the same
  conventions as the library's own echoes;
* the IF filter is applied to the *instantaneous* beat frequency: an ideal
  brick wall by default (exact for a quasi-stationary sweep; checked against an
  oversampled FFT filter in the tests), or a Butterworth magnitude;
* power: ``INR = Pt Gt Gr lambda^2 / ((4 pi)^2 d^2 L) / (k T0 F B_n)`` per
  sample (noise has unit power in the simulator, like targets' SNR).

Mitigation (each takes the raw cube and returns ``(clean_cube, mask)``):

* :func:`detect_interference` - flags corrupted samples with a robust
  threshold on ``|x|`` or on its fast-time derivative;
* :func:`zero_corrupted` - zeroing / windowed zeroing (Toth et al. 2019);
* :func:`interpolate_corrupted` - Burg AR extrapolation from both sides of each
  gap (Burg 1975; Kay 1988; Toth et al. 2019);
* :func:`adaptive_noise_cancel` - Widrow's adaptive noise canceller, Wiener
  (least-squares) solution, when a reference channel exists (Widrow 1975);
* :func:`spatial_null` / :func:`mvdr_beam` - spatial nulling with the array
  (Van Trees 2002), using :mod:`radarbench.beamforming` when available;
* :class:`HoppingFMCW` - per-chirp start-frequency hopping and phase coding,
  which leave your own echoes coherent but scramble another radar's
  (Bechter et al. 2016; Kunert 2012).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .budget import K_BOLTZMANN, T0, RadarHardware, from_db
from .waveforms.base import C
from .waveforms.fmcw import FMCW

__all__ = [
    "FMCWEmitter",
    "PulsedEmitter",
    "CWEmitter",
    "InterferingRadar",
    "HoppingFMCW",
    "if_passband",
    "burst_duration",
    "one_way_inr",
    "noise_floor_rise_db",
    "detect_interference",
    "zero_corrupted",
    "interpolate_corrupted",
    "burg",
    "adaptive_noise_cancel",
    "interference_subspace",
    "spatial_null",
    "mvdr_beam",
    "steering_raw",
    "reference_channel",
    "mitigate",
]


# --------------------------------------------------------------------------
# what the other radar transmits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FMCWEmitter:
    """Another FMCW radar's transmitter.

    ``start_frequency`` Hz, ``bandwidth`` Hz (negative = down-chirp),
    ``chirp_duration`` s, ``idle_time`` s (transmitter off between ramps).
    """

    start_frequency: float
    bandwidth: float
    chirp_duration: float
    idle_time: float = 0.0

    @classmethod
    def like(cls, wf: FMCW, **changes) -> "FMCWEmitter":
        """The transmitter of a radar built like ``wf`` (same chirp), with ``changes``."""
        kw = dict(
            start_frequency=wf.fc, bandwidth=wf.bandwidth, chirp_duration=wf.chirp_duration, idle_time=wf.idle_time
        )
        kw.update(changes)
        return cls(**kw)

    @property
    def slope(self) -> float:
        return self.bandwidth / self.chirp_duration

    @property
    def period(self) -> float:
        return self.chirp_duration + self.idle_time

    @property
    def carrier(self) -> float:
        return self.start_frequency

    @property
    def centre_frequency(self) -> float:
        return self.start_frequency + 0.5 * self.bandwidth

    def sweep(self, u):
        """``(psi_cycles, f_offset_hz, on)`` at emitter time ``u`` (its chirp 0 starts at u = 0)."""
        k = np.floor(u / self.period)
        up = u - k * self.period
        s = self.slope
        return 0.5 * s * up * up, s * up, up < self.chirp_duration


@dataclass(frozen=True)
class PulsedEmitter:
    """A pulsed radar: pulses of ``width`` s every ``pri`` s at ``frequency`` Hz,
    optionally a linear-FM pulse sweeping ``bandwidth`` Hz centred on ``frequency``."""

    frequency: float
    width: float
    pri: float
    bandwidth: float = 0.0

    @property
    def period(self) -> float:
        return self.pri

    @property
    def carrier(self) -> float:
        return self.frequency

    @property
    def centre_frequency(self) -> float:
        return self.frequency

    def sweep(self, u):
        up = u - np.floor(u / self.pri) * self.pri
        k = self.bandwidth / self.width
        return -0.5 * self.bandwidth * up + 0.5 * k * up * up, -0.5 * self.bandwidth + k * up, up < self.width


@dataclass(frozen=True)
class CWEmitter:
    """A continuous tone at ``frequency`` Hz (e.g. a CW Doppler sensor)."""

    frequency: float

    @property
    def period(self) -> float:
        return math.inf

    @property
    def carrier(self) -> float:
        return self.frequency

    @property
    def centre_frequency(self) -> float:
        return self.frequency

    def sweep(self, u):
        z = np.zeros(np.shape(u))
        return z, z, np.ones(np.shape(u), dtype=bool)


# --------------------------------------------------------------------------
# chirp randomization (a victim waveform option)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HoppingFMCW(FMCW):
    """FMCW whose chirps each get their own start-frequency offset and/or transmit phase.

    ``chirp_offsets`` : per-chirp start-frequency offsets, Hz (length ``n_chirps``), or None.
    ``chirp_phases`` : per-chirp transmit phase, rad (length ``n_chirps``), or None.

    First principles: your *own* echo is mixed with the very chirp that produced
    it, so a phase added to that chirp cancels exactly, and a start-frequency
    offset ``df`` only adds the tiny, known phase ``2 pi df tau``, which
    :meth:`range_compress` removes bin by bin. Another radar does not share your
    random choices, so in its contribution they stay: a random phase per chirp
    destroys the chirp-to-chirp coherence that the Doppler FFT relies on, so a
    ghost's energy spreads over all Doppler bins (its peak drops by the coherent
    gain, ``(sum w)^2 / sum w^2``, about ``N/1.5`` with a Hann window); a
    frequency offset moves the ghost's beat frequency by ``df`` each chirp, so
    it is smeared over range (and out of the IF band entirely when ``df > fs``).
    """

    chirp_offsets: tuple | None = None
    chirp_phases: tuple | None = None
    family = "FMCW"

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("chirp_offsets", "chirp_phases"):
            v = getattr(self, name)
            if v is not None:
                v = tuple(float(x) for x in np.asarray(v, dtype=float).ravel())
                if len(v) != self.n_chirps:
                    raise ValueError(f"{name} must have n_chirps={self.n_chirps} values")
                object.__setattr__(self, name, v)
        if self.chirps_reversed and (self.chirp_offsets or self.chirp_phases):
            raise ValueError("HoppingFMCW does not support chirps_reversed")

    @classmethod
    def randomized(
        cls, wf: FMCW, phases: bool = True, hop_span_hz: float = 0.0, hop_step_hz: float | None = None, seed=None
    ) -> "HoppingFMCW":
        """``wf`` with random per-chirp phases (uniform in [0, 2 pi)) and/or start-frequency
        hops drawn uniformly from ``0, step, 2 step, ...`` below ``hop_span_hz``."""
        rng = np.random.default_rng(seed)
        ph = tuple(rng.uniform(0, 2 * np.pi, wf.n_chirps)) if phases else None
        off = None
        if hop_span_hz > 0:
            step = hop_step_hz or hop_span_hz / 8
            n = max(1, int(round(hop_span_hz / step)))
            off = tuple(step * (rng.integers(0, n, wf.n_chirps) - n // 2))
        kw = {f: getattr(wf, f) for f in wf.__dataclass_fields__ if f in FMCW.__dataclass_fields__}
        return cls(**kw, chirp_offsets=off, chirp_phases=ph)

    def _offsets(self) -> np.ndarray:
        return np.zeros(self.n_chirps) if self.chirp_offsets is None else np.asarray(self.chirp_offsets)

    def _phases(self) -> np.ndarray:
        return np.zeros(self.n_chirps) if self.chirp_phases is None else np.asarray(self.chirp_phases)

    def echo(self, tau, t_fast, pulse_index):
        y = super().echo(tau, t_fast, pulse_index)
        if self.chirp_offsets is None:
            return y
        df = self._offsets()[np.asarray(pulse_index)]
        return y * np.exp(2j * np.pi * df[:, None] * tau)

    def range_compress(self, raw, window="hann", n_fft=None):
        spec = super().range_compress(raw, window, n_fft)
        if self.chirp_offsets is None:
            return spec
        tau = 2 * self.range_axis(n_fft) / C
        return spec * np.exp(2j * np.pi * self._offsets()[:, None] * tau[None, :])


# --------------------------------------------------------------------------
# the victim's receiver
# --------------------------------------------------------------------------


def _victim(wf):
    """Description of the victim receiver: rows, LO model, positions, pass band."""
    from .simulate import _kind, sample_times

    kind = _kind(wf)
    if kind == "pmcw":
        raise NotImplementedError("InterferingRadar does not model PMCW victims")
    base = wf.base if kind == "mimo" else wf
    t_rel, rows = sample_times(wf, 0.0)
    if getattr(base, "chirps_reversed", False):
        raise NotImplementedError("InterferingRadar: chirps_reversed victims are not supported")
    pos = base.positions
    if isinstance(base, FMCW):
        tf = base.fast_time()
        n = t_rel.shape[0]
        off = base._offsets()[rows] if isinstance(base, HoppingFMCW) else np.zeros(n)
        ph = base._phases()[rows] if isinstance(base, HoppingFMCW) else np.zeros(n)
        psi = 0.5 * base.slope * tf[None, :] ** 2 + off[:, None] * tf[None, :] + ph[:, None] / (2 * np.pi)
        f_off = base.slope * tf[None, :] + off[:, None]
        sign = 1.0
    else:
        psi = np.zeros(t_rel.shape)
        f_off = np.zeros(t_rel.shape)
        sign = -1.0
    return dict(
        t_rel=t_rel,
        f_ref=float(base.fc),
        psi=psi,
        f_off=f_off,
        sign=sign,
        positions=pos,
        band=if_passband(wf),
        noise_bw=float(wf.noise_bandwidth),
        complex_adc=bool(base.complex_adc),
    )


def if_passband(wf) -> tuple[float, float]:
    """Beat frequencies (Hz, in the receiver's native output) that reach the ADC.

    FMCW, complex ADC: ``[0, fs)`` (the range axis covers beat 0..fs). Real ADC:
    ``(-fs/2, fs/2)`` (low-pass at fs/2; a real mixer folds -f onto +f). Coherent
    pulsed/CW I/Q receivers: ``(-fs/2, fs/2)``. All are ``fs`` wide.
    """
    base = getattr(wf, "base", wf)
    fs = float(base.sample_rate)
    if isinstance(base, FMCW) and base.complex_adc:
        return 0.0, fs
    return -0.5 * fs, 0.5 * fs


def burst_duration(wf, emitter) -> float:
    """Time (s) the beat frequency spends inside the IF pass band: band width / |S_v - S_i|.

    Infinite for equal slopes (a steady tone: a ghost, not a burst).
    """
    lo, hi = if_passband(wf)
    base = getattr(wf, "base", wf)
    s_v = base.slope if isinstance(base, FMCW) else 0.0
    s_i = getattr(emitter, "slope", None)
    if s_i is None:
        s_i = emitter.bandwidth / emitter.width if isinstance(emitter, PulsedEmitter) else 0.0
    ds = abs(s_v - s_i)
    return math.inf if ds == 0 else (hi - lo) / ds


def one_way_inr(
    tx_power_w: float,
    tx_gain_db: float,
    rx_gain_db: float,
    wavelength: float,
    distance,
    noise_bandwidth: float,
    noise_figure_db: float,
    loss_db: float = 0.0,
    temperature_k: float = T0,
):
    """Interference-to-noise ratio per sample (linear) from Friis' one-way equation.

    ``Pr = Pt Gt Gr lambda^2 / ((4 pi d)^2 L)``; ``Pn = k T F B``. Compare the radar
    equation's ``(4 pi)^3 R^4``: one trip instead of two, and no RCS.
    """
    d = np.asarray(distance, dtype=float)
    pr = (
        tx_power_w
        * from_db(tx_gain_db)
        * from_db(rx_gain_db)
        * wavelength**2
        / ((4 * np.pi * d) ** 2 * from_db(loss_db))
    )
    pn = K_BOLTZMANN * temperature_k * from_db(noise_figure_db) * noise_bandwidth
    return pr / pn


def noise_floor_rise_db(inr, burst_weight_fraction) -> float:
    """Floor rise (dB) after the range FFT from bursts of per-sample power ``inr``.

    By Parseval, the mean power over all range bins is ``sum |w_n x_n|^2``; noise
    gives ``sum w_n^2``, a burst adds ``inr * sum_{burst} w_n^2``. So the floor rises
    by ``1 + inr * f`` with ``f = sum_burst w^2 / sum w^2`` (the burst's share of the
    window energy, averaged over chirps; ``f`` = duty cycle for a rectangular window).
    """
    return float(10 * np.log10(1 + np.asarray(inr) * np.asarray(burst_weight_fraction)))


# --------------------------------------------------------------------------
# the effect
# --------------------------------------------------------------------------


@dataclass
class InterferingRadar:
    """Another radar transmitting near the victim: a :class:`radarbench.simulate.Effect`.

    Geometry (victim antenna frame: ``x`` right, ``y`` boresight, ``z`` up, m):
    ``position`` at time 0 plus ``velocity`` (m/s) times t. Or give ``platform``
    (a :class:`radarbench.platform.Platform` carrying the other radar) and, if the
    victim moves too, ``victim_platform``; positions are then world coordinates
    turned into the victim's antenna frame at every sample. :meth:`riding` puts the
    radar on a moving :class:`~radarbench.simulate.CartesianTarget` (a car).

    Power: ``tx_power_w`` and ``tx_gain_db`` (the other radar's gain *toward the
    victim*), with the victim's ``hardware`` (rx gain, noise figure) given to
    :func:`simulate_frame`. Or set ``inr_db`` (per-sample interference-to-noise
    ratio at the reference distance ``inr_ref_m``; it then falls as 1/d^2).
    ``victim_rx_gain_db`` overrides ``hardware.rx_gain_db`` (e.g. a sidelobe).

    Timing: ``timing_offset`` s (when the other radar's chirp 0 starts, relative
    to the victim's time zero); None draws one uniformly over its period from
    ``seed`` (fixed for the life of the object, as a real offset would be).
    ``phase`` is its carrier phase, rad (None: random from ``seed``).

    ``if_filter``: "ideal" (brick wall on the instantaneous beat frequency) or
    "butterworth" (magnitude ``1/sqrt(1 + (f/f_c)^(2 order))`` around the band
    centre); ``if_band`` overrides :func:`if_passband`.
    """

    emitter: object
    position: tuple = (0.0, 50.0, 0.0)
    velocity: tuple = (0.0, 0.0, 0.0)
    tx_power_w: float = 0.01
    tx_gain_db: float = 10.0
    inr_db: float | None = None
    inr_ref_m: float | None = None
    victim_rx_gain_db: float | None = None
    loss_db: float = 0.0
    timing_offset: float | None = None
    phase: float | None = None
    platform: object = None
    victim_platform: object = None
    if_filter: str = "ideal"
    filter_order: int = 6
    if_band: tuple | None = None
    seed: int | None = None
    label: str = "interferer"
    _track: object = field(default=None, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        if self.timing_offset is None:
            p = self.emitter.period
            self.timing_offset = float(rng.uniform(0, p)) if math.isfinite(p) else 0.0
        if self.phase is None:
            self.phase = float(rng.uniform(0, 2 * np.pi))
        if self.if_filter not in ("ideal", "butterworth"):
            raise ValueError("if_filter must be 'ideal' or 'butterworth'")

    @classmethod
    def riding(cls, target, emitter, **kw) -> "InterferingRadar":
        """A radar mounted on a :class:`~radarbench.simulate.CartesianTarget` (follows its motion)."""
        obj = cls(emitter, position=(target.x, target.y, target.z), velocity=(target.vx, target.vy, target.vz), **kw)
        obj._track = target
        return obj

    # ---- geometry --------------------------------------------------------
    def relative_position(self, t) -> np.ndarray:
        """Other radar's position in the victim antenna frame at absolute times ``t``: ``t.shape + (3,)``."""
        t = np.asarray(t, dtype=float)
        if self.platform is not None:
            p = self.platform.antenna_position(t)
            if self.victim_platform is not None:
                return self.victim_platform.point_world_to_antenna(p, t)
            return p
        if self._track is not None:
            (x, y, z), _ = self._track._state(t)
            return np.stack([x, y, z], axis=-1)
        p0, v = np.asarray(self.position, float), np.asarray(self.velocity, float)
        return p0 + t[..., None] * v

    def distance(self, t) -> np.ndarray:
        return np.linalg.norm(self.relative_position(t), axis=-1)

    # ---- power -----------------------------------------------------------
    def inr(self, wf, hardware: RadarHardware | None, distance) -> np.ndarray:
        """Per-sample interference-to-noise ratio (linear) at ``distance``."""
        d = np.asarray(distance, dtype=float)
        if self.inr_db is not None:
            ref = self.inr_ref_m if self.inr_ref_m is not None else float(np.atleast_1d(d).ravel()[0])
            return from_db(self.inr_db) * (ref / d) ** 2
        if hardware is None:
            raise ValueError("InterferingRadar needs the victim's hardware (simulate_frame(hardware=...)) or inr_db")
        g_r = hardware.rx_gain_db if self.victim_rx_gain_db is None else self.victim_rx_gain_db
        return one_way_inr(
            self.tx_power_w,
            self.tx_gain_db,
            g_r,
            C / self.emitter.centre_frequency,
            d,
            wf.noise_bandwidth,
            hardware.noise_figure_db,
            self.loss_db,
            hardware.temperature_k,
        )

    # ---- the effect hook ---------------------------------------------------
    def _filter(self, f, band):
        lo, hi = band
        if self.if_filter == "ideal":
            return ((f >= lo) & (f < hi)).astype(float)
        fc, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
        return 1.0 / np.sqrt(1.0 + ((f - fc) / hw) ** (2 * self.filter_order))

    def echo(self, wf, t0, targets, hardware, rng):
        """Noiseless interference exactly as the victim's ADC records it, shape ``wf.raw_shape``."""
        v = _victim(wf)
        t = t0 + v["t_rel"]  # (rows, F) absolute sample times
        h = 1e-4
        r = self.relative_position(t)  # (rows, F, 3)
        d = np.linalg.norm(r, axis=-1)
        d_dot = (self.distance(t + h) - self.distance(t - h)) / (2 * h)
        ux, uz = r[..., 0] / d, r[..., 2] / d
        amp = np.sqrt(self.inr(wf, hardware, d) * (1.0 if v["complex_adc"] else 2.0))
        band = tuple(self.if_band) if self.if_band is not None else v["band"]
        em, s = self.emitter, v["sign"]
        fi, fv = em.carrier, v["f_ref"]
        # The IF filter and the other radar's on/off gating are evaluated once, at the
        # array's reference point: the elements' extra delays are picoseconds, far too
        # short to change a filter's response (a brick wall evaluated per element would
        # otherwise split a sample that sits exactly on the band edge). The carrier
        # phase, which those picoseconds *do* change, is exact per element below.
        u0 = t - d / C - self.timing_offset
        _, f_i_off, on = em.sweep(u0)
        f_beat = s * ((fv + v["f_off"]) - (fi + f_i_off) * (1.0 - d_dot / C))
        if not v["complex_adc"] and band[0] >= 0:  # real mixer: +f and -f are the same tone
            f_beat = np.abs(f_beat)
        gain = amp * self._filter(f_beat, band) * on
        out = np.zeros(wf.raw_shape, dtype=complex)
        pos = v["positions"]
        for n in range(len(pos)):
            delta = d / C - (pos[n, 0] * ux + pos[n, 1] * uz) / C
            psi_i, _, _ = em.sweep(t - delta - self.timing_offset)  # emitter's clock at transmit time
            # victim - other, in cycles; big terms grouped so float64 keeps the phase exact
            cyc = s * ((fv - fi) * t + fi * (delta + self.timing_offset) + v["psi"] - psi_i) - s * self.phase / (
                2 * np.pi
            )
            out[n] = gain * np.exp(2j * np.pi * np.mod(cyc, 1.0))
        return out

    # ---- theory -------------------------------------------------------------
    def ghost_truth(self, wf, t: float) -> tuple[float, float]:
        """Predicted ``(range, radial velocity)`` of the ghost an equal-slope FMCW radar makes, at time ``t``.

        ``Delta = (d/c + t_offset) mod T_chirp``: the other radar's chirp reaches the
        victim ``Delta`` after the victim's own chirp started, exactly like an echo
        with round-trip delay ``Delta``. Plus the carrier difference, which shifts the
        beat by ``f_v - f_i``. Range ``c (Delta + (f_v - f_i)/S) / 2``; velocity
        ``d'/2 + c (f_v - f_i) / (2 f_centre)`` (the phase per chirp also turns by
        ``2 pi (f_v - f_i) T_chirp``). Needs equal slopes and equal chirp periods.
        """
        base = getattr(wf, "base", wf)
        em = self.emitter
        if (
            not isinstance(em, FMCWEmitter)
            or not np.isclose(em.slope, base.slope)
            or not np.isclose(em.period, base.pri, rtol=1e-12, atol=0)
        ):
            raise ValueError("ghost_truth needs an FMCW emitter with the victim's slope and chirp period")
        d = float(self.distance(np.array(t)))
        dd = float((self.distance(np.array(t + 1e-4)) - self.distance(np.array(t - 1e-4))) / 2e-4)
        delta = (d / C + self.timing_offset) % base.pri
        dfc = base.fc - em.start_frequency
        rng_ = C * (delta + dfc / base.slope) / 2
        vel = dd / 2 + C * dfc / (2 * base.centre_frequency)
        vmax = wf.max_velocity  # the Doppler FFT wraps: report the alias the radar will show
        vel = (vel + vmax) % (2 * vmax) - vmax
        return rng_, vel


def reference_channel(
    effects, wf, t0: float = 0.0, coupling_db: float = 0.0, hardware=None, rng=None, noise: bool = True
) -> np.ndarray:
    """An auxiliary receive channel that hears only the interferers (no targets), shape ``(rows, F)``.

    Models a separate antenna (e.g. one looking toward the other radar, or a
    cross-polarised one) whose own targets are negligible: the interference of
    the first receive element scaled by ``coupling_db``, plus its own unit-power noise.
    """
    rng = np.random.default_rng(rng)
    x = sum(e.echo(wf, t0, [], hardware, rng)[0] for e in effects) * 10 ** (coupling_db / 20)
    base = getattr(wf, "base", wf)
    if not base.complex_adc:
        x = x.real
        return x + (rng.standard_normal(x.shape) if noise else 0)
    if noise:
        x = x + (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / math.sqrt(2)
    return x


# --------------------------------------------------------------------------
# mitigation 1: find the corrupted samples
# --------------------------------------------------------------------------


def _real_chi2_tail_inv(pfa: float) -> float:
    """T with P(x^2 > T) = pfa for x ~ N(0, 1): solve erfc(sqrt(T/2)) = pfa."""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.erfc(math.sqrt(mid / 2)) > pfa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _dilate(mask: np.ndarray, guard: int) -> np.ndarray:
    out = mask.copy()
    for k in range(1, guard + 1):
        out[..., k:] |= mask[..., :-k]
        out[..., :-k] |= mask[..., k:]
    return out


def detect_interference(
    raw, method: str = "magnitude", pfa: float = 1e-4, guard: int = 2, combine_channels: bool = True
) -> np.ndarray:
    """Boolean mask (same shape as ``raw``) of samples corrupted by interference.

    First principles: noise samples follow a known law (complex Gaussian:
    ``|x|^2`` exponential; real: ``x^2`` chi-square, 1 degree of freedom), and an
    echo is a steady tone, so a sample far above the *typical* level is suspect.
    The typical level is the **median** over the channel's whole frame (a
    median ignores the few huge burst samples, unlike the mean). The threshold
    is set for a per-sample false-flag probability ``pfa`` in pure noise.

    ``method="derivative"`` thresholds ``x[n] - x[n-1]`` instead: a difference
    is a high-pass filter, which shrinks slow beat tones (near targets, leakage)
    but not the burst, whose frequency sweeps the whole band. Flags are spread
    to ``guard`` samples each side (burst edges are weaker than its middle) and,
    with ``combine_channels``, OR-ed across channels (the burst hits every
    element at once).
    """
    x = np.asarray(raw)
    if x.ndim == 2:
        x = x[None]
    y = np.diff(x, axis=-1, prepend=x[..., :1]) if method == "derivative" else x
    if method not in ("magnitude", "derivative"):
        raise ValueError("method must be 'magnitude' or 'derivative'")
    p = np.abs(y) ** 2
    med = np.median(p.reshape(p.shape[0], -1), axis=1)[:, None, None]
    if np.iscomplexobj(x):
        thr = med / math.log(2) * math.log(1 / pfa)  # exponential: median = sigma^2 ln 2
    else:
        thr = med / 0.454936 * _real_chi2_tail_inv(pfa)  # chi2(1): median = 0.4549 sigma^2
    m = p > thr
    if method == "derivative":
        m = m | np.concatenate([m[..., 1:], np.zeros_like(m[..., :1])], axis=-1)
    if combine_channels:
        m = np.broadcast_to(m.any(axis=0, keepdims=True), m.shape).copy()
    m = _dilate(m, guard)
    return m.reshape(np.shape(raw))


# --------------------------------------------------------------------------
# mitigation 2: zeroing and windowed zeroing
# --------------------------------------------------------------------------


def zero_corrupted(raw, mask=None, taper: int = 0, **detect_kw):
    """Set corrupted samples to zero; ``taper > 0`` adds raised-cosine ramps of that many
    samples on each side of every gap ("windowed zeroing", Toth et al. 2019).

    First principles: a zeroed gap is a hole in the beat tone. A hole with hard
    edges is a rectangular "anti-window", whose spectrum has high sidelobes, so a
    strong target leaks into neighbouring range bins; smooth edges keep that
    leakage low at the price of discarding a few more good samples.
    Returns ``(clean, mask)``.
    """
    x = np.asarray(raw)
    m = detect_interference(x, **detect_kw) if mask is None else np.asarray(mask, bool)
    g = np.where(m, 0.0, 1.0)
    for k in range(taper, 0, -1):
        w = 0.5 * (1 - math.cos(math.pi * k / (taper + 1)))
        near = np.zeros_like(m)
        near[..., k:] |= m[..., :-k]
        near[..., :-k] |= m[..., k:]
        g = np.where(near & ~m, np.minimum(g, w), g)
    return x * g, m


# --------------------------------------------------------------------------
# mitigation 3: AR (Burg) interpolation
# --------------------------------------------------------------------------


def burg(segments, order: int) -> np.ndarray:
    """Autoregressive coefficients ``a`` (``a[0] = 1``) by Burg's method over one or more segments.

    Burg (1975): choose each reflection coefficient to minimise the sum of
    forward and backward prediction-error powers, which keeps the model stable.
    With several segments (the clean samples on each side of a gap) the sums
    simply run over all of them (Kay 1988, ch. 7). Prediction: ``x[n] = -sum_k a[k] x[n-k]``.
    """
    segs = [np.asarray(s) for s in segments if len(s) > order]
    a = np.ones(1, dtype=complex)
    if not segs:
        return a
    f = [s.astype(complex) for s in segs]
    b = [s.astype(complex) for s in segs]
    for m in range(order):
        num = sum(np.sum(fi[m + 1 :] * np.conj(bi[m:-1])) for fi, bi in zip(f, b))
        den = sum(np.sum(np.abs(fi[m + 1 :]) ** 2) + np.sum(np.abs(bi[m:-1]) ** 2) for fi, bi in zip(f, b))
        if den <= 0:
            break
        k = -2 * num / den
        a = np.concatenate([a, [0]]) + k * np.conj(np.concatenate([a, [0]])[::-1])
        nf, nb = [], []
        for fi, bi in zip(f, b):
            f_new, b_new = fi.copy(), bi.copy()
            f_new[m + 1 :] = fi[m + 1 :] + k * bi[m:-1]
            b_new[m + 1 :] = bi[m:-1] + np.conj(k) * fi[m + 1 :]
            nf.append(f_new)
            nb.append(b_new)
        f, b = nf, nb
    return a


def _runs(mask_row):
    m = np.concatenate([[False], mask_row, [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _fill_row(x, m, order):
    out = x.copy()
    runs = _runs(m)
    if not runs:
        return out
    edges = [0] + [e for _, e in runs]
    starts = [s for s, _ in runs] + [len(x)]
    for (s, e), left0, right1 in zip(runs, edges[:-1], starts[1:]):
        left = x[left0:s]
        right = x[e:right1]
        p = min(order, max(len(left), len(right)) // 3)
        if p < 1:
            out[s:e] = 0
            continue
        a = burg([left, right], p)
        p = len(a) - 1
        g = e - s
        fwd = bwd = None
        if len(left) > p:
            buf = list(left[-p:])
            fwd = np.empty(g, dtype=complex)
            for i in range(g):
                v = -np.dot(a[1:], np.array(buf[::-1][:p]))
                fwd[i] = v
                buf.append(v)
        if len(right) > p:
            buf = list(right[:p][::-1])
            bwd = np.empty(g, dtype=complex)
            for i in range(g):
                v = -np.dot(np.conj(a[1:]), np.array(buf[::-1][:p]))
                bwd[i] = v
                buf.append(v)
            bwd = bwd[::-1]
        if fwd is not None and bwd is not None:
            w = (np.arange(g) + 1) / (g + 1)
            fill = (1 - w) * fwd + w * bwd
        else:
            fill = fwd if fwd is not None else bwd
        out[s:e] = fill if np.iscomplexobj(out) else fill.real
    return out


def interpolate_corrupted(raw, mask=None, order: int = 12, **detect_kw):
    """Replace corrupted samples by AR (Burg) predictions from both sides of each gap.

    First principles: the beat signal between bursts is a handful of steady
    tones (one per target) plus noise. A sum of p/2 tones obeys an exact linear
    recursion of order p, so the samples just before a gap *predict* the next
    ones (forward), and the samples after it predict the previous ones
    (backward). The two predictions are cross-faded linearly across the gap.
    Unlike zeroing, the tones continue through the gap, so nothing leaks into
    other range bins (Toth et al. 2019). Returns ``(clean, mask)``.
    """
    x = np.asarray(raw)
    m = detect_interference(x, **detect_kw) if mask is None else np.asarray(mask, bool)
    out = x.copy()
    flat_x = out.reshape(-1, x.shape[-1])
    flat_m = m.reshape(-1, x.shape[-1])
    for i in np.flatnonzero(flat_m.any(axis=1)):
        flat_x[i] = _fill_row(flat_x[i], flat_m[i], order)
    return out, m


# --------------------------------------------------------------------------
# mitigation 4: adaptive noise cancellation with a reference channel
# --------------------------------------------------------------------------


def adaptive_noise_cancel(raw, reference, mask=None, taps: int = 3, **detect_kw):
    """Subtract the part of each channel that the reference channel predicts (Widrow et al. 1975).

    First principles: if a second channel hears the interference but not the
    targets, the interference in the main channel is (nearly) a filtered copy of
    it. A short FIR filter ``w`` (``taps`` taps, centred) is chosen to make
    ``primary - w * reference`` as small as possible *on the corrupted samples*;
    that least-squares (Wiener) filter is what Widrow's LMS canceller converges
    to. It is then applied on the corrupted samples only (elsewhere the
    reference holds only its own noise, which subtracting would add).
    ``reference``: ``(rows, F)`` or ``(n_ref, rows, F)``. Returns ``(clean, mask)``.
    """
    x = np.asarray(raw)
    ref = np.asarray(reference)
    if ref.ndim == 2:
        ref = ref[None]
    m = detect_interference(x, **detect_kw) if mask is None else np.asarray(mask, bool)
    half = taps // 2
    cols = []
    for r in ref:
        for k in range(-half, taps - half):
            cols.append(np.roll(r, k, axis=-1))
    A = np.stack(cols, axis=-1)  # (rows, F, n_ref * taps)
    out = x.astype(np.result_type(x, ref)).copy()
    for n in range(x.shape[0]):
        sel = m[n]
        if not sel.any():
            continue
        w, *_ = np.linalg.lstsq(A[sel], x[n][sel], rcond=None)
        out[n][sel] = x[n][sel] - A[sel] @ w
    if not np.iscomplexobj(x):
        out = out.real
    return out, m


# --------------------------------------------------------------------------
# mitigation 5: spatial nulling with the array
# --------------------------------------------------------------------------


def _corrupted_covariance(x, m, loading):
    sel = m.any(axis=0)
    X = x[:, sel]  # (N, K): one snapshot per corrupted sample
    if X.shape[1] < x.shape[0]:
        raise ValueError("too few corrupted samples to estimate the interference covariance")
    R = X @ X.conj().T / X.shape[1]
    return R + loading * np.real(np.trace(R)) / len(R) * np.eye(len(R))


def interference_subspace(raw, mask, n_null: int = 1) -> np.ndarray:
    """``(N, n_null)`` orthonormal basis of the strongest directions in the corrupted samples."""
    x = np.asarray(raw)
    _, vecs = np.linalg.eigh(_corrupted_covariance(x, np.asarray(mask, bool), 0.0))
    return vecs[:, -n_null:]


def spatial_null(raw, mask=None, n_null: int = 1, subspace=None, **detect_kw):
    """Project every snapshot away from the interference direction(s); keeps all channels.

    First principles: across the array, interference from one direction is the
    same vector ``a_i`` (its steering vector) times a changing number. The
    covariance of the corrupted samples is dominated by ``a_i a_i^H``, so its top
    eigenvector(s) span the interference. ``P = I - U U^H`` removes that
    direction from every snapshot (eigenspace projection, Van Trees 2002, ch. 6-7)
    while a target from another direction keeps ``|P a_t|^2 / |a_t|^2`` of its
    power (near 1 unless it sits within a beamwidth of the interferer). The
    output still has ``N`` channels, so angle finding can follow. ``subspace``
    reuses a basis from :func:`interference_subspace`.
    Needs I/Q (complex) data. Returns ``(clean, mask)``.
    """
    x = np.asarray(raw)
    if not np.iscomplexobj(x):
        raise ValueError("spatial_null needs complex (I/Q) data")
    m = detect_interference(x, **detect_kw) if mask is None else np.asarray(mask, bool)
    if subspace is None and m.any(axis=0).sum() < x.shape[0]:
        return x.copy(), m  # (almost) nothing corrupted: nothing to null
    U = interference_subspace(x, m, n_null) if subspace is None else np.asarray(subspace)
    P = np.eye(len(U)) - U @ U.conj().T
    return np.einsum("nk,k...->n...", P, x), m


def mvdr_beam(raw, steering, mask=None, loading: float = 1e-2, **detect_kw):
    """One MVDR beam ``w^H x`` toward ``steering`` (shape ``(N,)``), with the interference
    covariance estimated from the corrupted samples. Returns ``(beam (1, rows, F), mask)``.

    Uses :func:`radarbench.beamforming.mvdr_weights` / ``apply_beamformer`` when that
    module is present; otherwise the textbook ``w = R^-1 a / (a^H R^-1 a)`` (Capon 1969).
    ``loading`` is a fraction of the average channel power (``trace(R)/N``).
    ``steering`` follows the library's convention ``exp(+j 2 pi (h sin az) / lambda)``
    in canonical phase; FMCW raw data carries the conjugate phase, so it is conjugated here.
    """
    x = np.asarray(raw)
    m = detect_interference(x, **detect_kw) if mask is None else np.asarray(mask, bool)
    R = _corrupted_covariance(x, m, 0.0)
    a = np.asarray(steering, dtype=complex)
    try:
        from . import beamforming as bf

        w = bf.mvdr_weights(R, a, loading=loading)  # fraction of trace(R)/N, as in angle.diagonal_loading
        y = bf.apply_beamformer(x, w)
    except (ImportError, AttributeError):
        Rl = R + loading * np.real(np.trace(R)) / len(R) * np.eye(len(R))
        ri = np.linalg.solve(Rl, a)
        w = ri / (a.conj() @ ri)
        y = np.einsum("n,n...->...", w.conj(), x)
    return y[None], m


def steering_raw(wf, azimuth_deg: float, elevation_deg: float = 0.0) -> np.ndarray:
    """Steering vector of a plane wave from (az, el) *as it appears in the raw cube*.

    Raw FMCW data carry ``exp(+j 2 pi f tau)``, so an element that hears the wave
    earlier (shorter tau) has phase ``exp(-j 2 pi delta / lambda)``; pulsed/CW raw
    data carry the opposite sign.
    """
    from .simulate import _native_sign

    base = getattr(wf, "base", wf)
    pos = base.positions
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    d = pos[:, 0] * math.sin(az) * math.cos(el) + pos[:, 1] * math.sin(el)
    return np.exp(-1j * _native_sign(wf) * 2 * np.pi * d / base.wavelength)


# --------------------------------------------------------------------------
# convenience
# --------------------------------------------------------------------------


def mitigate(raw, method: str = "interpolate", reference=None, **kw):
    """Run one mitigation by name: ``"zero"``, ``"window"`` (windowed zeroing), ``"interpolate"``,
    ``"anc"`` (needs ``reference``) or ``"null"``. Returns ``(clean, mask)``."""
    if method == "zero":
        return zero_corrupted(raw, **kw)
    if method == "window":
        kw.setdefault("taper", 8)
        return zero_corrupted(raw, **kw)
    if method == "interpolate":
        return interpolate_corrupted(raw, **kw)
    if method == "anc":
        if reference is None:
            raise ValueError("method 'anc' needs a reference channel")
        return adaptive_noise_cancel(raw, reference, **kw)
    if method == "null":
        return spatial_null(raw, **kw)
    raise ValueError(f"unknown mitigation {method!r}")


# --------------------------------------------------------------------------
# pipeline stages (clutter-stage slot: mitigation first, then the zero-velocity notch)
# --------------------------------------------------------------------------


def _register_stages():
    from . import registry

    def make(method, label):
        def stage(cube, ctx):
            clean, _ = mitigate(cube, method)
            return registry.get("clutter", "notch")(clean, ctx)

        stage.__doc__ = f"{label}, then the zero-velocity notch."
        return stage

    for name, method, label in (
        ("mitigate_zero", "zero", "Interference: zero corrupted samples"),
        ("mitigate_window", "window", "Interference: windowed zeroing of corrupted samples"),
        ("mitigate_interp", "interpolate", "Interference: Burg AR interpolation of corrupted samples"),
        ("mitigate_null", "null", "Interference: spatial null toward the interferer (I/Q)"),
    ):
        registry.register(
            "clutter",
            name,
            make(method, label),
            description=label + ", then notch",
            notch_bins=registry._notch_bins_mean,
        )


_register_stages()


# --------------------------------------------------------------------------
# a Studio scenario: a street full of radars
# --------------------------------------------------------------------------


def radar_street_scenario():
    """77 GHz victim on a street where three other cars carry 77 GHz radars (see ``bench.SCENARIOS``)."""
    from .bench import _HW77, Scenario, _fmcw77
    from .simulate import CartesianTarget, Target

    wf = _fmcw77()
    oncoming = CartesianTarget(x=-3.5, y=45.0, vy=-12.0, rcs=10, label="oncoming car")
    ahead = CartesianTarget(x=0.5, y=22.0, vy=-1.5, rcs=10, label="car ahead")
    crossing = CartesianTarget(x=-20.0, y=30.0, vx=7.0, rcs=10, label="crossing car")
    targets = [
        oncoming,
        ahead,
        crossing,
        CartesianTarget(x=5.0, y=12.0, vx=-0.6, vy=1.0, rcs=1.0, label="pedestrian"),
        Target(range=28.0, velocity=4.0, angle_deg=18.0, rcs=2.0, label="cyclist"),
        Target(range=38.0, velocity=-1.4, angle_deg=-8.0, snr_db=-33.0, label="far walker"),
    ]
    effects = [
        # facing us, different chirp (33 MHz/us vs our 30): bursts -> raised floor
        InterferingRadar.riding(
            oncoming,
            FMCWEmitter(76.95e9, 1.0e9, 30e-6, 14e-6),
            tx_power_w=0.016,
            tx_gain_db=15,
            seed=21,
            label="oncoming car's radar",
        ),
        # same radar model, rear-facing (we see its weak back lobe): equal slope -> a ghost;
        # a 2 kHz crystal offset makes the ghost move
        InterferingRadar.riding(
            ahead,
            FMCWEmitter.like(wf, start_frequency=wf.fc + 2e3),
            tx_power_w=0.016,
            tx_gain_db=-12,
            timing_offset=30e-9,
            seed=22,
            label="car ahead's rear radar",
        ),
        # side radar sweeping down through our band: more bursts, seen in a sidelobe
        InterferingRadar.riding(
            crossing,
            FMCWEmitter(77.6e9, -0.8e9, 20e-6, 30e-6),
            tx_power_w=0.016,
            tx_gain_db=8,
            victim_rx_gain_db=0.0,
            seed=23,
            label="crossing car's radar",
        ),
    ]
    return Scenario(
        "radar_street_77ghz",
        "77 GHz FMCW sensor on a street where other cars carry radars too. The oncoming car's radar uses a "
        "steeper chirp: each time its frequency sweeps past ours we hear a short burst (about 3 us), which "
        "spreads over every range bin: the noise floor rises and dozens of false alarms appear. The car ahead carries the same "
        "radar model facing back at us: equal chirp slopes give a steady beat tone, i.e. a GHOST target about "
        "15 m away that is not there (moving at half the closing speed, plus a crystal-offset term). The crossing "
        "car's side radar sweeps down through our band: more bursts. "
        "Real targets: the three cars, a pedestrian, a cyclist and a faint far walker that the raised floor hides. "
        "Note that a spatial null toward the oncoming car's radar also removes the oncoming car itself (it "
        "sits in the same direction). Try the clutter stage 'mitigate_interp' "
        "(Burg interpolation) or 'mitigate_null' (spatial null) against 'notch'.",
        wf,
        targets,
        _HW77,
        n_frames=8,
        frame_period=0.1,
        seed=20,
        effects=effects,
    )
