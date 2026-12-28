"""Synthetic radar data for any waveform: point targets, clutter and noise.

First principles
----------------
Whatever the waveform, an echo is a delayed copy of what was transmitted. The
round-trip delay to receive element n is

    tau_n(t) = 2 R(t) / c  -  (h_n sin(az(t)) cos(el(t)) + v_n sin(el(t))) / c

The first term is the out-and-back path; the second is how much earlier the
wavefront reaches element n (at horizontal/vertical position h_n, v_n) when the
target sits at azimuth az and elevation el. Each waveform's
``echo(tau, ...)`` method turns those delays into received samples (a delayed
pulse, a dechirped beat tone, or a Doppler-shifted CW tone). Because ``tau``
is evaluated at every sample instant, target motion during a pulse or a dwell,
range migration and pulsed range folding all come out of the simulation
naturally rather than being bolted on.

Timing model: ``R(t)``, ``az(t)`` and ``el(t)`` follow the target's *true*
motion through the dwell. A :class:`Target` moves radially (optionally with a
constant radial ``acceleration``); a :class:`CartesianTarget` moves in a
straight line (optionally accelerating), so its range, radial velocity and
angles all change sample by sample, just as they would for a real car crossing
the beam. The Doppler a radar measures over a dwell is the average range rate
over that dwell, which (for smooth motion) is the range rate at the dwell's
middle: the same instant :func:`simulate_scene` reports as truth.

Extra echoes (clutter, multipath images, anything else) plug in through
``effects=[...]``: objects that return extra :class:`Scatterers` or a ready
echo cube; see :class:`Effect`. Noise is still added exactly once.

A radar on the move: pass ``platform=`` (a :class:`radarbench.platform.Platform`)
and give targets in *world* coordinates (East, North, Up; a ``CartesianTarget``'s
x, y, z are read that way, or use :class:`radarbench.platform.WorldTarget`). Each
target's range and direction are then computed from the platform's antenna
position and attitude at every sample of the dwell, so a stationary object shows
radial velocity ``-v_radar . u``. ``blockers=`` hides targets behind boxes,
cylinders or spheres (line of sight at mid-dwell), and targets with
``appear``/``disappear`` times come and go. Polar ``Target`` objects are already
relative to the radar and are used unchanged.

Units: noise has unit power per recorded sample, so a target's amplitude encodes
its per-sample SNR. Give each target ``snr_db`` directly, or a radar cross
section plus a :class:`~radarbench.budget.RadarHardware` so the radar equation sets
it.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import Iterator, Protocol, Sequence, runtime_checkable

import numpy as np

from .budget import RadarHardware, per_sample_snr
from .waveforms.base import C, Waveform


@dataclass
class Target:
    """Point target in radar (polar) coordinates.

    ``range`` is at time zero; ``velocity`` is radial (positive = moving away);
    ``angle_deg`` is azimuth and ``elevation_deg`` is elevation above boresight.
    ``acceleration`` is a constant radial acceleration, m/s^2 (0 = steady speed).
    """

    range: float
    velocity: float = 0.0
    angle_deg: float = 0.0
    rcs: float = 1.0
    snr_db: float | None = None
    label: str = ""
    elevation_deg: float = 0.0
    acceleration: float = 0.0

    def at(self, t: float) -> "Target":
        """State at time ``t`` (radial motion only, angles held constant)."""
        if self.acceleration == 0.0:
            return Target(
                self.range + self.velocity * t,
                self.velocity,
                self.angle_deg,
                self.rcs,
                self.snr_db,
                self.label,
                self.elevation_deg,
            )
        a = self.acceleration
        return Target(
            self.range + self.velocity * t + 0.5 * a * t * t,
            self.velocity + a * t,
            self.angle_deg,
            self.rcs,
            self.snr_db,
            self.label,
            self.elevation_deg,
            a,
        )

    def trajectory(self, t):
        """``(range, ux, uz)`` at the absolute times ``t`` (any array shape).

        ``ux = sin(az) cos(el)`` and ``uz = sin(el)`` are the horizontal and
        vertical parts of the unit vector pointing at the target (constant here).
        """
        t = np.asarray(t, dtype=float)
        r = self.range + self.velocity * t + 0.5 * self.acceleration * t * t
        az, el = math.radians(self.angle_deg), math.radians(self.elevation_deg)
        return r, math.sin(az) * math.cos(el), math.sin(el)


@dataclass
class CartesianTarget:
    """Point target moving in a straight line
    (``y`` along boresight, ``x`` to the side, ``z`` up).

    ``ax, ay, az`` are a constant acceleration in m/s^2 (``az`` is the *vertical
    acceleration*, not an azimuth); all zero = steady straight-line motion.
    """

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    rcs: float = 1.0
    snr_db: float | None = None
    label: str = ""
    z: float = 0.0
    vz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0

    def _state(self, t):
        h = 0.5 * t * t
        p = (self.x + self.vx * t + self.ax * h, self.y + self.vy * t + self.ay * h, self.z + self.vz * t + self.az * h)
        v = (self.vx + self.ax * t, self.vy + self.ay * t, self.vz + self.az * t)
        return p, v

    def at(self, t: float) -> Target:
        (x, y, z), (vx, vy, vz) = self._state(t)
        r = math.sqrt(x * x + y * y + z * z)
        vr = (x * vx + y * vy + z * vz) / r
        return Target(
            r,
            vr,
            math.degrees(math.atan2(x, y)),
            self.rcs,
            self.snr_db,
            self.label,
            math.degrees(math.atan2(z, math.hypot(x, y))),
        )

    def trajectory(self, t):
        """``(range, ux, uz)`` at the absolute times ``t``: ux = x/R, uz = z/R."""
        t = np.asarray(t, dtype=float)
        (x, y, z), _ = self._state(t)
        r = np.sqrt(x * x + y * y + z * z)
        return r, x / r, z / r


@dataclass
class Scatterers:
    """A batch of K point scatterers (clutter cells, multipath images, ...), as arrays.

    All fields are length-K arrays (scalars broadcast). The state is given at
    the **middle of the dwell** (``t0 + wf.dwell_time / 2``), the instant truth
    refers to; during the dwell each scatterer's range follows
    ``R(t) = range + velocity (t - t_mid) + acceleration (t - t_mid)^2 / 2``.

    range : half of the total propagation path, m (for a monostatic echo, the
        distance; for a bistatic multipath path, (out + back) / 2).
    velocity : rate of change of ``range``, m/s (positive = path lengthening).
    azimuth_deg, elevation_deg : direction the echo *arrives from* at the array.
    amplitude : complex voltage; ``|amplitude|^2`` is the per-sample SNR (linear,
        noise power = 1), its angle is the scatterer's phase. **Phase convention:
        canonical**, the one every waveform's ``range_compress`` delivers: a delay
        tau shows up as ``exp(-j 2 pi f tau)``, and a reflection coefficient goes in
        exactly as Fresnel's formula gives it. After range compression the peak
        carries ``amplitude * exp(-j 2 pi f tau)`` for every waveform family. (FMCW
        receivers record the conjugate phase, ``exp(+j 2 pi f tau)``; the renderer
        conjugates ``amplitude`` and ``pulse_gain`` for them, so you never need to.)
        Real-ADC radars get the same sqrt(2) as targets.
    pulse_gain : optional ``(K, raw.shape[1])`` complex multiplier (canonical phase) per recorded
        repetition (row), for amplitude fluctuation or internal-motion Doppler
        (wind-blown trees, waves). ``None`` = constant.
    acceleration : optional, m/s^2.
    narrowband : True renders each scatterer once at the array origin and gives
        every element the plane-wave phase (n_rx times faster; ignores only the
        tiny change of echo *envelope* across the array). Good for thousands of
        clutter cells; leave False for anything whose angle you will measure precisely.
    """

    range: np.ndarray
    velocity: np.ndarray = 0.0
    azimuth_deg: np.ndarray = 0.0
    elevation_deg: np.ndarray = 0.0
    amplitude: np.ndarray = 1.0
    pulse_gain: np.ndarray | None = None
    acceleration: np.ndarray = 0.0
    narrowband: bool = False

    def __post_init__(self):
        self.range = np.atleast_1d(np.asarray(self.range, dtype=float))
        k = self.range.shape[0]
        for name in ("velocity", "azimuth_deg", "elevation_deg", "acceleration"):
            setattr(self, name, np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (k,)).copy())
        self.amplitude = np.broadcast_to(np.asarray(self.amplitude, dtype=complex), (k,)).copy()
        if self.pulse_gain is not None:
            self.pulse_gain = np.asarray(self.pulse_gain, dtype=complex)
            if self.pulse_gain.ndim != 2 or self.pulse_gain.shape[0] != k:
                raise ValueError("pulse_gain must have shape (K, n_rows)")

    def __len__(self) -> int:
        return self.range.shape[0]

    @classmethod
    def from_snr_db(cls, range, snr_db, phase=0.0, **kw) -> "Scatterers":
        """Build from per-sample SNR in dB and a phase in radians."""
        amp = np.sqrt(10 ** (np.asarray(snr_db, dtype=float) / 10)) * np.exp(1j * np.asarray(phase, dtype=float))
        return cls(range, amplitude=amp, **kw)

    @classmethod
    def concat(cls, parts: Sequence["Scatterers"]) -> "Scatterers":
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return cls(np.zeros(0))
        gains = None
        if any(p.pulse_gain is not None for p in parts):
            n = next(p.pulse_gain.shape[1] for p in parts if p.pulse_gain is not None)
            gains = np.concatenate(
                [p.pulse_gain if p.pulse_gain is not None else np.ones((len(p), n), complex) for p in parts]
            )
        cat = lambda f: np.concatenate([getattr(p, f) for p in parts])  # noqa: E731
        if len({p.narrowband for p in parts}) > 1:
            raise ValueError("cannot concatenate narrowband and exact Scatterers; render them separately")
        return cls(
            cat("range"),
            cat("velocity"),
            cat("azimuth_deg"),
            cat("elevation_deg"),
            cat("amplitude"),
            gains,
            cat("acceleration"),
            parts[0].narrowband,
        )


@runtime_checkable
class Effect(Protocol):
    """Something that adds echoes to a simulated dwell (clutter, multipath, rain, ...).

    Implement either or both methods (a missing one is simply skipped):

    ``scatterers(wf, t0, targets, hardware, rng) -> Scatterers | None``
        Extra point scatterers; the simulator renders them for any waveform
        family, vectorised, with the same physics as targets.
    ``echo(wf, t0, targets, hardware, rng) -> ndarray``
        A ready noiseless complex echo of shape ``wf.raw_shape``, added before
        noise (for a real-ADC radar its real part is kept, so a tone of power P
        needs amplitude sqrt(2 P)).

    ``t0`` is the dwell start; ``targets`` are the scene's target objects
    (use ``tgt.at(t)`` or ``tgt.trajectory(t)``); ``rng`` is the frame's
    random generator (draw from it so a seed reproduces the data).
    """

    def scatterers(self, wf, t0, targets, hardware, rng):  # pragma: no cover - protocol
        ...


def _snr_linear(wf: Waveform, tgt: Target, hardware: RadarHardware | None) -> float:
    if tgt.snr_db is not None:
        return 10 ** (tgt.snr_db / 10)
    if hardware is None:
        raise ValueError("each target needs snr_db, or pass hardware= so SNR can be computed from rcs")
    return float(per_sample_snr(wf, hardware, tgt.rcs, tgt.range))


# --------------------------------------------------------------------------
# time grid and the generic renderer (all waveform families)
# --------------------------------------------------------------------------


def _kind(wf) -> str:
    from .waveforms.mimo import TDMMIMO
    from .waveforms.pmcw import PMCW

    if isinstance(wf, TDMMIMO):
        return "mimo"
    if isinstance(wf, PMCW):
        return "pmcw"
    return "std"


def sample_times(wf: Waveform, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``(t, row_index)``: the time of every recorded sample, shape ``wf.raw_shape[1:]``.

    ``t`` is absolute (``t0`` = dwell start) and follows the physical recording:
    every chirp of a TDM-MIMO radar, every code period of a PMCW radar, and the
    true recording order when chirps are stored backwards. Useful to effects that
    build per-row sequences (``Scatterers.pulse_gain``).
    """
    kind = _kind(wf)
    if kind == "mimo":
        b = wf.base
        m = np.arange(b.n_chirps)
        rec = m[::-1] if b.chirps_reversed else m
        t = (rec * b.pri)[:, None] + b.fast_time()[None, :]
    elif kind == "pmcw":
        m = np.arange(wf.n_periods)
        t = (m * wf.slot_period)[:, None] + wf.fast_time()[None, :]
    else:
        m = np.arange(wf.n_pulses)
        rec = m[::-1] if getattr(wf, "chirps_reversed", False) else m
        t = (rec * wf.pri)[:, None] + wf.fast_time()[None, :]
    return t0 + t, m


_FAST_FMCW = True  # False forces the generic per-sample renderer (the reference, used by tests)
_CHUNK = 1 << 21  # complex samples per vectorised block (about 32 MB)


def _carrier_sign(echo_one, tau, fc: float, family: str) -> float:
    """+1 if the waveform's native echo phase is exp(+j 2 pi f tau), -1 if exp(-j 2 pi f tau).

    Found by probing: delay the echo by an eighth of a carrier cycle and see
    which way its phase turns (FMCW dechirped data turns one way, a directly
    sampled carrier the other). Falls back to the family name.
    """
    eps = 1.0 / (8 * fc)
    a, b = echo_one(tau), echo_one(tau + eps)
    z = np.sum(b * np.conj(a))
    if abs(z) > 0:
        return 1.0 if np.angle(z) > 0 else -1.0
    return 1.0 if "FMCW" in family else -1.0


def _render(wf, track, k_total: int, gain=None, narrowband: bool = False, only=None) -> np.ndarray:
    """Noiseless complex echo of K scatterers, shape ``wf.raw_shape``.

    ``track(sl, t_rel)`` returns ``(R, ux, uz)`` for scatterers ``sl`` at times
    ``t_rel`` (relative to the dwell start, shape (rows, F)), each broadcastable
    to ``(k, rows, F)``. ``gain`` is ``(K, rows)`` complex (amplitude included).
    Scatterers are stacked along the row axis so each waveform's ``echo`` sees
    one tall ``(k*rows, F)`` delay array: one vectorised call per block.

    ``narrowband=True`` (needs ``ux, uz`` constant per scatterer) computes each
    echo once at the array origin and gives element n the plane-wave phase
    ``exp(-/+ j 2 pi delta_n / wavelength)``: n_rx times faster, exact except for
    the tiny change of the echo's *envelope/beat frequency* across the array
    (a range shift of at most half the array size).

    ``only`` renders just these recorded rows (chirps), returned in that order.
    """
    kind = _kind(wf)
    t_rel, rows = sample_times(wf, 0.0)
    if only is not None:
        t_rel, rows = t_rel[only], rows[only]
    n_rows, n_f = t_rel.shape
    out = np.zeros((wf.raw_shape[0], n_rows, wf.raw_shape[2]), dtype=complex)
    if k_total == 0:
        return out
    if kind == "mimo":
        b = wf.base
        rx, txp, tx_of = b.positions, wf.tx_pos, rows % wf.n_tx
        n_out = b.n_rx
        echo_fn = lambda tau, idx: b.echo(tau, b.fast_time(), idx)  # noqa: E731
    elif kind == "pmcw":
        rx, txp, h = wf.rx_pos_phys, wf.tx_pos, wf.outer_code
        n_out = wf.n_receivers
        echo_fn = None
    else:
        rx = wf.positions
        n_out = wf.n_rx
        echo_fn = lambda tau, idx: wf.echo(tau, wf.fast_time(), idx)  # noqa: E731
    if gain is None:
        gain = np.ones((k_total, n_rows), dtype=complex)
    k_wave = 2 * np.pi / wf.wavelength
    sign = None
    step = max(1, _CHUNK // (n_rows * n_f))
    for k0 in range(0, k_total, step):
        sl = slice(k0, min(k0 + step, k_total))
        k = sl.stop - sl.start
        r, ux, uz = track(sl, t_rel)
        tau_r = np.broadcast_to(2 * r / C, (k, n_rows, n_f))
        idx = np.tile(rows, k)
        g = gain[sl]
        if narrowband:
            ux1 = np.broadcast_to(ux, (k, 1, 1))[:, 0, 0]
            uz1 = np.broadcast_to(uz, (k, 1, 1))[:, 0, 0]
            flat = tau_r.reshape(k * n_rows, n_f)
            if kind == "pmcw":
                ys = [
                    wf._code_echo(flat, idx, (lambda qq, m=m: h[m, np.mod(qq, wf.n_tx)])).reshape(k, n_rows, n_f)
                    for m in range(wf.n_tx)
                ]
                if sign is None:
                    sign = _carrier_sign(
                        lambda tt: wf._code_echo(tt, rows, lambda qq: h[0, np.mod(qq, wf.n_tx)]),
                        tau_r[0],
                        wf.fc,
                        wf.family,
                    )
            else:
                y = echo_fn(flat, idx).reshape(k, n_rows, n_f)
                if sign is None:
                    sign = _carrier_sign(lambda tt: echo_fn(tt, rows), tau_r[0], C / wf.wavelength, wf.family)
            # element n hears the wave delta = (h ux + v uz) / c earlier:
            # echo(tau - delta) ~ echo(tau) exp(-sign j 2 pi delta c / wavelength)
            # weights W[p, n, k] = gain * steering; one batched matrix product per block
            d_rx = rx[:, 0][None, :] * ux1[:, None] + rx[:, 1][None, :] * uz1[:, None]  # (k, n)
            if kind == "pmcw":
                for m in range(wf.n_tx):
                    d = d_rx + (txp[m, 0] * ux1 + txp[m, 1] * uz1)[:, None]
                    w = g.T[:, None, :] * np.exp(-1j * sign * k_wave * d).T[None]
                    out += np.matmul(w, ys[m].transpose(1, 0, 2)).transpose(1, 0, 2)
            else:
                d = d_rx[:, None, :]  # (k, 1, n)
                if kind == "mimo":
                    d = d + (txp[tx_of, 0][None, :] * ux1[:, None] + txp[tx_of, 1][None, :] * uz1[:, None])[:, :, None]
                w = (g[:, :, None] * np.exp(-1j * sign * k_wave * d)).transpose(1, 2, 0)  # (p, n, k)
                out += np.matmul(w, y.transpose(1, 0, 2)).transpose(1, 0, 2)
            continue
        ux = np.broadcast_to(ux, (k, n_rows, n_f))
        uz = np.broadcast_to(uz, (k, n_rows, n_f))
        for n in range(n_out):
            if kind == "pmcw":
                y = 0
                for m in range(wf.n_tx):
                    tau = tau_r - ((txp[m, 0] + rx[n, 0]) * ux + (txp[m, 1] + rx[n, 1]) * uz) / C
                    signs = lambda qq, m=m: h[m, np.mod(qq, wf.n_tx)]
                    y = y + wf._code_echo(tau.reshape(k * n_rows, n_f), idx, signs)
            else:
                tau = tau_r - (rx[n, 0] * ux + rx[n, 1] * uz) / C
                if kind == "mimo":
                    tau = tau - (txp[tx_of, 0][None, :, None] * ux + txp[tx_of, 1][None, :, None] * uz) / C
                y = echo_fn(tau.reshape(k * n_rows, n_f), idx)
            y = y.reshape(k, n_rows, n_f)
            out[n] += np.einsum("kpf,kp->pf", y, g)
    return out


def _native_sign(wf) -> float:
    """+1 if the raw echo phase is exp(+j 2 pi f tau) (FMCW dechirp), -1 if exp(-j 2 pi f tau)."""
    if _fmcw_base(wf) is not None:
        return 1.0
    return 1.0 if "FMCW" in str(getattr(wf, "family", "")) else -1.0


def _fmcw_base(wf):
    """The FMCW waveform behind ``wf`` (itself, or a TDM-MIMO's base), else None."""
    from .waveforms.fmcw import FMCW

    kind = _kind(wf)
    base = wf.base if kind == "mimo" else wf
    return base if kind in ("std", "mimo") and isinstance(base, FMCW) else None


def _render_fmcw_separable(wf, sc: Scatterers, gain: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    """Fast FMCW rendering by matrix products (few per-sample exponentials).

    First principles: a dechirped FMCW echo is ``exp(j 2 pi phi)`` with
    ``phi = fc tau + s tau t_f - s tau^2 / 2`` (s = chirp slope, t_f = time in the
    chirp). For one receive element (and transmitter) and steady motion the delay
    is ``tau = a + b (T_p + t_f)`` (T_p = chirp start; a = 2 R(0) / c minus the
    element's head start delta; b = 2 v / c). Multiplying out gives

        phi = P(k, T_p) + Q(k, t_f) + g_k T_p t_f,     g = s b (1 - b)

    P is a per-chirp phase (the Doppler ramp), Q a per-sample tone (the beat
    frequency = range), and the last term the slow drift of the beat frequency as
    the scatterer moves (range migration). Around the centre of the dwell and of
    the chirp that last term is tiny and is expanded in a short Taylor series,
    each term again a product of a chirp factor and a sample factor. So each
    element's cube is a few ``(rows x K) @ (K x F)`` matrix products, which BLAS
    does quickly. Nothing is approximated except the Taylor remainder (``tol``),
    so this is exact whether or not ``narrowband`` is set.
    """
    b0 = _fmcw_base(wf)
    kind = _kind(wf)
    t_rel, rows = sample_times(wf, 0.0)
    t_f = b0.fast_time()
    T = t_rel[:, 0] - t_f[0]
    fc, sl = b0.fc, b0.slope
    t_mid = wf.dwell_time / 2
    a0 = 2 * (sc.range - sc.velocity * t_mid) / C
    b = 2 * sc.velocity / C
    g = sl * b * (1 - b)
    tc, Tc = 0.5 * (t_f[0] + t_f[-1]), 0.5 * (T[0] + T[-1])
    dt, dT = t_f - tc, T - Tc
    # per-chirp start-frequency offsets (chirp randomization, interference.HoppingFMCW): the echo
    # gains exp(j 2 pi df_m tau), tau = a + b (T + t_f): a per-chirp phase plus a tiny cross term
    # b df_m dt, which joins the Taylor series below (c = g dT + b df multiplies dt)
    offs = getattr(b0, "chirp_offsets", None)
    df = np.zeros(len(T)) if offs is None else np.asarray(offs, dtype=float)[rows]
    # Taylor terms each scatterer needs: |x| <= 2 pi max|c| max|dt|; slow ones need 1
    x = 2 * np.pi * (np.abs(g) * np.abs(dT).max() + np.abs(b) * np.abs(df).max()) * np.abs(dt).max()
    n_terms = np.ones(len(sc), dtype=int)
    while True:
        more = (x**n_terms / np.array([math.factorial(int(v)) for v in n_terms]) >= tol) & (n_terms < 60)
        if not more.any():
            break
        n_terms[more] += 1
    if len(np.unique(n_terms)) > 1:  # render each group with its own number of terms
        out = 0
        for nt in np.unique(n_terms):
            idx = np.flatnonzero(n_terms == nt)
            sub = Scatterers(
                sc.range[idx],
                sc.velocity[idx],
                sc.azimuth_deg[idx],
                sc.elevation_deg[idx],
                sc.amplitude[idx],
                None,
                sc.acceleration[idx],
                sc.narrowband,
            )
            out = out + _render_fmcw_separable(wf, sub, gain[idx], tol)
        return out
    n_terms = int(n_terms[0]) if len(sc) else 1
    az, el = np.radians(sc.azimuth_deg), np.radians(sc.elevation_deg)
    ux, uz = np.sin(az) * np.cos(el), np.sin(el)
    if kind == "mimo":
        rx, txp = b0.positions, wf.tx_pos
        groups = [(txp[m], np.flatnonzero(rows % wf.n_tx == m)) for m in range(wf.n_tx)]
    else:
        rx = wf.positions
        groups = [(np.zeros(2), np.arange(len(T)))]
    out = np.zeros((len(rx), len(T), len(t_f)), dtype=complex)
    q2 = (sl * b - 0.5 * sl * b * b)[:, None] * t_f[None, :] ** 2
    for txy, sel in groups:
        Ts, dTs, gs, dfs = T[sel], dT[sel], gain[:, sel], df[sel]
        for n in range(len(rx)):
            a = a0 - ((rx[n, 0] + txy[0]) * ux + (rx[n, 1] + txy[1]) * uz) / C
            ab = a[:, None] + b[:, None] * Ts[None, :]
            P = fc * ab - 0.5 * sl * ab**2 + g[:, None] * (Ts[None, :] * tc - Tc * tc)  # (K, rows)
            if offs is not None:
                P = P + dfs[None, :] * (ab + b[:, None] * tc)
            Q = (fc * b + sl * a - sl * a * b + g * Tc)[:, None] * t_f[None, :] + q2  # (K, F)
            H = np.exp(2j * np.pi * Q)
            B = (gs * np.exp(2j * np.pi * P)).T  # (rows, K)
            if n_terms == 1:
                out[n, sel] = B @ H
                continue
            if offs is None:
                # all Taylor terms in one matrix product: term m uses coef_m = (j 2 pi g)^m / m!
                coef = np.cumprod(
                    np.vstack(
                        [np.ones(len(sc)), np.tile(2j * np.pi * g, (n_terms - 1, 1)) / np.arange(1, n_terms)[:, None]]
                    ),
                    axis=0,
                )  # (N, K)
                terms = ((B[None] * coef[:, None, :]).reshape(n_terms * len(sel), -1) @ H).reshape(
                    n_terms, len(sel), -1
                )
                pw = np.arange(n_terms)[:, None, None]
                out[n, sel] = np.sum(terms * dTs[None, :, None] ** pw * dt[None, None, :] ** pw, axis=0)
                continue
            # with offsets the cross coefficient c = g dT + b df depends on (scatterer, chirp)
            cj = (2j * np.pi * (g[:, None] * dTs[None, :] + b[:, None] * dfs[None, :])).T  # (rows, K)
            acc, Bp = 0, B
            for p in range(n_terms):
                if p:
                    Bp = Bp * cj / p
                acc = acc + (Bp @ H) * dt[None, :] ** p
            out[n, sel] = acc
    return out


def _render_scatterers(wf, sc: Scatterers, only=None) -> np.ndarray:
    t_mid = wf.dwell_time / 2
    if sc.pulse_gain is not None and sc.pulse_gain.shape[1] != (wf.raw_shape[1] if only is None else len(only)):
        raise ValueError(f"pulse_gain has {sc.pulse_gain.shape[1]} rows; this radar records {wf.raw_shape[1]}")
    az, el = np.radians(sc.azimuth_deg), np.radians(sc.elevation_deg)
    ux_all, uz_all = np.sin(az) * np.cos(el), np.sin(el)
    amp = sc.amplitude * (1.0 if wf.complex_adc else math.sqrt(2))
    n_rows = wf.raw_shape[1] if only is None else len(only)
    gain = np.broadcast_to(amp[:, None], (len(sc), n_rows))
    if sc.pulse_gain is not None:
        gain = gain * sc.pulse_gain
    if _native_sign(wf) > 0:  # raw phase rises with delay (FMCW): canonical -> native is a conjugate
        gain = np.conj(gain)

    if only is None and _FAST_FMCW and _fmcw_base(wf) is not None and not np.any(sc.acceleration):
        out, step = 0, 8192  # in batches, to bound memory
        for k in range(0, max(len(sc), 1), step):
            i = slice(k, k + step)
            part = Scatterers(
                sc.range[i],
                sc.velocity[i],
                sc.azimuth_deg[i],
                sc.elevation_deg[i],
                sc.amplitude[i],
                narrowband=sc.narrowband,
            )
            out = out + _render_fmcw_separable(wf, part, np.ascontiguousarray(gain[i]))
        return out

    def track(sl, t_rel):
        dt = (t_rel - t_mid)[None]
        r = (
            sc.range[sl, None, None]
            + sc.velocity[sl, None, None] * dt
            + 0.5 * sc.acceleration[sl, None, None] * dt * dt
        )
        return r, ux_all[sl, None, None], uz_all[sl, None, None]

    return _render(wf, track, len(sc), gain, narrowband=sc.narrowband, only=only)


def _render_moving(wf, tgt, amp: float, t0: float) -> np.ndarray:
    """One target following its exact trajectory (range and angles per sample)."""

    def track(sl, t_rel):
        r, ux, uz = tgt.trajectory(t0 + t_rel)
        return r[None], np.asarray(ux)[None] if np.ndim(ux) else ux, np.asarray(uz)[None] if np.ndim(uz) else uz

    return _render(wf, track, 1, np.full((1, wf.raw_shape[1]), amp, dtype=complex))


def _needs_trajectory(tgt) -> bool:
    """Targets whose echo must follow a curved/accelerating path through the dwell.

    A steady polar Target is exactly linear in range with fixed angles, so the
    original (bit-identical) code path already follows its true geometry.
    """
    if isinstance(tgt, Target):
        return tgt.acceleration != 0.0
    return hasattr(tgt, "trajectory")


def _add_noise(out, wf, rng, complex_out: bool):
    shape = out.shape
    if complex_out:
        return out + (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    return out + rng.standard_normal(shape)


def _effects_echo(wf, effects, t0, targets, hardware, rng) -> np.ndarray | None:
    total = None
    parts = []
    for eff in effects:
        f = getattr(eff, "scatterers", None)
        if f is not None:
            sc = f(wf, t0, targets, hardware, rng)
            if sc is not None and len(sc):
                parts.append(sc)
        g = getattr(eff, "echo", None)
        if g is not None:
            e = np.asarray(g(wf, t0, targets, hardware, rng))
            if e.shape != tuple(wf.raw_shape):
                raise ValueError(
                    f"effect {type(eff).__name__}.echo returned shape {e.shape}, expected {tuple(wf.raw_shape)}"
                )
            total = e.astype(complex) if total is None else total + e
    for nb in (False, True):
        group = [p for p in parts if p.narrowband == nb]
        if group:
            s = _render_scatterers(wf, Scatterers.concat(group))
            total = s if total is None else total + s
    return total


@dataclass
class _Weighted:
    """An effect heard through an antenna: weighted by its gain toward where each echo comes from, out and back."""

    inner: object
    antenna: object

    def scatterers(self, wf, t0, targets, hardware, rng):
        f = getattr(self.inner, "scatterers", None)
        sc = None if f is None else f(wf, t0, targets, hardware, rng)
        if sc is not None and len(sc):
            az, el = sc.azimuth_deg, sc.elevation_deg
            sc.amplitude = sc.amplitude * 10 ** (
                (self.antenna.gain_db(az, el) + self.antenna.gain_db(az, el, True)) / 20
            )
        return sc

    def echo(self, wf, t0, targets, hardware, rng):
        f = getattr(self.inner, "echo", None)
        if f is not None:
            raise ValueError(f"{type(self.inner).__name__} hands over a finished echo, which antenna= cannot weight")
        return np.zeros(wf.raw_shape, dtype=complex)


def _through_antenna(antenna, targets, effects, t_mid):
    out = []
    for tg in targets:
        p = tg.at(t_mid)
        g = float(antenna.gain_db(p.angle_deg, p.elevation_deg) + antenna.gain_db(p.angle_deg, p.elevation_deg, True))
        out.append(replace(tg, rcs=tg.rcs * 10 ** (g / 10), snr_db=None if tg.snr_db is None else tg.snr_db + g))
    heard = [replace(e, antenna=antenna) if hasattr(e, "antenna") else _Weighted(e, antenna) for e in effects]
    return out, heard


def _warn_if_folded(wf: Waveform, tg: Target) -> None:
    """Say so when a target is too far or too fast for this radar, and will show up in the wrong place."""
    if wf.measures_range and tg.range > wf.max_range:
        warnings.warn(
            f"target at {tg.range:.1f} m is beyond the unambiguous range "
            f"{wf.max_range:.1f} m and will appear folded/aliased",
            UserWarning,
            stacklevel=3,
        )
    v_max = getattr(wf, "max_velocity", None)
    if (
        v_max is not None
        and math.isfinite(v_max)
        and v_max > 0
        and getattr(wf, "n_pulses", 2) > 1
        and abs(tg.velocity) > v_max
    ):
        v_wrap = tg.velocity - 2 * v_max * round(tg.velocity / (2 * v_max))
        warnings.warn(
            f"target velocity {tg.velocity:.2f} m/s exceeds the unambiguous limit +/-{v_max:.2f} m/s: "
            f"the inter-pulse phase shift passes half a cycle (pi rad), so Doppler aliases and "
            f"the speed will appear as {v_wrap:.2f} m/s",
            UserWarning,
            stacklevel=3,
        )


def _render_points(wf: Waveform, targets, hardware, t0: float) -> np.ndarray:
    """Echoes of targets that move in a straight line at constant speed, without noise."""
    t_fast = wf.fast_time()
    m = np.arange(wf.n_pulses)
    # stored row m was recorded at chirp m, or at chirp N-1-m if the reader stored them backwards
    rec = m[::-1] if getattr(wf, "chirps_reversed", False) else m
    t = (rec * wf.pri)[:, None] + t_fast[None, :]
    shape = wf.raw_shape
    sig = np.zeros(shape, dtype=np.complex128)
    pos = wf.positions

    for raw in targets:
        tgt = raw.at(t0)
        snr = _snr_linear(wf, tgt, hardware)
        amp = math.sqrt(snr) if wf.complex_adc else math.sqrt(2 * snr)
        tau0 = 2 * (tgt.range + tgt.velocity * t) / C
        az, el = math.radians(tgt.angle_deg), math.radians(tgt.elevation_deg)
        path = (pos[:, 0] * math.sin(az) * math.cos(el) + pos[:, 1] * math.sin(el)) / C
        for n in range(wf.n_rx):
            sig[n] += amp * wf.echo(tau0 - path[n], t_fast, m)
    return sig


def simulate_frame(
    wf: Waveform,
    targets: Sequence[Target | CartesianTarget],
    hardware: RadarHardware | None = None,
    t0: float = 0.0,
    noise: bool = True,
    rng=None,
    effects: Sequence[Effect] = (),
    platform=None,
    blockers: Sequence = (),
    scan=None,
    antenna=None,
    phase_noise=None,
) -> np.ndarray:
    """Simulate one coherent dwell of raw receiver data.

    Returns ``(n_rx, n_pulses, n_fast)``: complex, or real for an FMCW radar
    with ``complex_adc=False``. ``t0`` is when the dwell starts. ``effects``
    add extra echoes (clutter, multipath, ...) before the noise; see
    :class:`Effect`. ``platform``: the radar moves (targets then in world
    coordinates; those absent or hidden by ``blockers`` at mid-dwell are skipped).
    ``scan`` (a :class:`~radarbench.scanning.Scan`): the antenna scans, so every
    target and every scatterer an effect returns is weighted pulse by pulse by
    the beam's two-way gain toward it. ``antenna`` (an :class:`~radarbench.antenna.Antenna`) weights
    everything by a fixed antenna pattern. ``phase_noise`` (a :class:`~radarbench.phasenoise.PhaseNoise`)
    adds the oscillator's wander (FMCW and TDM-MIMO).
    """
    rng = np.random.default_rng(rng)
    for t in targets:
        r = getattr(t, "range", 0.0)  # targets in x, y, z have no distance of their own
        if not (math.isfinite(r) and r >= 0):
            name = f" ({t.label})" if t.label else ""
            raise ValueError(
                f"a target{name} is at a distance of {r:g} m: distances cannot be negative. For an object behind the radar "
                "use angle_deg=180; one that drives past it needs CartesianTarget"
            )
    from .waveforms.ddm import DDMMIMO

    if isinstance(wf, DDMMIMO):
        if phase_noise is not None:
            raise ValueError("phase noise is available for FMCW and TDM-MIMO radars")
        rest = dict(t0=t0, effects=effects, platform=platform, blockers=blockers, scan=scan, antenna=antenna)
        return wf.simulate_frame(targets, hardware, noise, rng, **rest)
    if phase_noise is not None:
        from .phasenoise import longer_twin

        if _fmcw_base(wf) is None:
            raise ValueError("phase noise is available for FMCW and TDM-MIMO radars")
        clean = simulate_frame(
            longer_twin(wf), targets, hardware, t0, False, rng, effects, platform, blockers, scan, antenna
        )
        out = phase_noise.apply(wf, clean, rng)
        if not wf.complex_adc:
            out = out.real * math.sqrt(2)
        return _add_noise(out, wf, rng, wf.complex_adc) if noise else out
    if antenna is not None:
        if platform is not None or scan is not None:
            raise ValueError("antenna= cannot be combined with platform= or scan=")
        targets, effects = _through_antenna(antenna, targets, effects, t0 + wf.dwell_time / 2)
    if platform is not None and any(getattr(e, "seen_from_radar", False) for e in effects):
        raise ValueError(
            "3-D shapes are placed as seen from the radar, so platform= would be ignored: leave it out "
            "and give each Shape its position and velocity relative to the radar"
        )
    if platform is not None:
        from .platform import relative_targets

        targets = relative_targets(targets, platform, t0 + wf.dwell_time / 2, blockers)
    for raw in targets:
        _warn_if_folded(wf, raw.at(t0))
    if scan is not None:  # scanning antenna: targets and effects rendered with the beam's per-pulse gain
        from .scanning import scan_effects

        effects = scan_effects(scan, targets, effects)
        targets = []
    simple = [raw for raw in targets if not _needs_trajectory(raw)]
    moving = [raw for raw in targets if _needs_trajectory(raw)]
    extra = None
    if moving:
        extra = np.zeros(wf.raw_shape, dtype=complex)
        for raw in moving:
            snr = _snr_linear(wf, raw.at(t0), hardware)
            extra += _render_moving(wf, raw, math.sqrt(snr) if wf.complex_adc else math.sqrt(2 * snr), t0)
    if effects:
        e = _effects_echo(wf, effects, t0, targets, hardware, rng)
        if e is not None:
            extra = e if extra is None else extra + e

    if hasattr(wf, "simulate"):  # e.g. TDM-MIMO: transmitters take turns
        moved = [raw.at(t0) for raw in simple]
        snrs = [_snr_linear(wf, tg, hardware) for tg in moved]
        if extra is None:
            return wf.simulate(moved, snrs, t0, noise, rng)
        out = wf.simulate(moved, snrs, t0, False, rng).astype(complex) + extra
        if not wf.complex_adc:
            out = out.real
        return _add_noise(out, wf, rng, wf.complex_adc) if noise else out

    sig = _render_points(wf, simple, hardware, t0)
    if extra is not None:
        sig += extra

    out = sig if wf.complex_adc else sig.real
    if noise:
        out = _add_noise(out, wf, rng, wf.complex_adc)
    mask = wf.receive_mask()
    if mask is not None:
        out = out * mask[None, None, :]
    return out


def simulate_scene(
    wf: Waveform,
    targets: Sequence[Target | CartesianTarget],
    n_frames: int,
    frame_period: float,
    hardware: RadarHardware | None = None,
    rng=None,
    effects: Sequence[Effect] = (),
    platform=None,
    blockers: Sequence = (),
    scan=None,
    antenna=None,
    phase_noise=None,
) -> Iterator[tuple[float, np.ndarray, list[Target]]]:
    """Yield ``(t_center, raw, truth)`` for consecutive dwells.

    ``truth`` holds each target's polar state at the centre of the dwell, the
    moment the range/Doppler estimate best represents. With ``platform=``,
    targets are in world coordinates and ``truth`` lists only the targets
    visible in that frame, as :class:`radarbench.platform.RelativeTruth`
    (range and radial velocity relative to the radar, plus
    ``ground_velocity``/``ground_radial_velocity`` in the world frame).
    The other options are those of :func:`simulate_frame`.
    """
    if frame_period < wf.dwell_time:
        raise ValueError("frame_period is shorter than one dwell")
    rng = np.random.default_rng(rng)
    if platform is not None:
        from .platform import relative_targets

        targets = relative_targets(targets, platform, None, blockers)
    for k in range(n_frames):
        t_start = k * frame_period
        t_center = t_start + wf.dwell_time / 2
        now = [tgt for tgt in targets if not hasattr(tgt, "visible") or bool(tgt.visible(t_center))]
        raw = simulate_frame(
            wf, now, hardware, t0=t_start, rng=rng, effects=effects, scan=scan, antenna=antenna, phase_noise=phase_noise
        )
        yield t_center, raw, [tgt.at(t_center) for tgt in now]
