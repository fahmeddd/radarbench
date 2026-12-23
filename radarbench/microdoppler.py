"""Micro-Doppler: simulate it, see it (spectrograms), measure it (features),
and classify targets with it (drone vs bird vs person vs vehicle).

First principles
----------------
A rigid object moving at velocity v produces one Doppler line. Real objects
also have parts that move *relative to the body*: rotor blades spin, wings
flap, arms and legs swing, engines vibrate. Each moving part adds its own
time-varying Doppler shift on top of the body's,

    v_part(t) = v_body + d/dt [ displacement of the part along the line of sight ]

which is the **micro-Doppler** signature. Its shape is a fingerprint:

=========  ===================================================================
Target     Signature
=========  ===================================================================
Drone      blades sweep +/- tip speed (tens of m/s) many times per second:
           wide, symmetric spread with fast periodic "blade flashes"
Bird       wings oscillate a few times per second: moderate, slow periodic
           spread around a fast body line
Person     arms/legs swing ~1-2 times per second: slow body (1-2 m/s), limbs
           sweeping up to a few m/s, asymmetric
Vehicle    rigid: one strong, narrow line (tiny vibration only)
=========  ===================================================================

**Seeing it.** A single long FFT averages all of this into one blurred
spectrum. A *spectrogram* (short-time Fourier transform, STFT) instead takes
FFTs of short, overlapping slices of the slow-time signal at the target's range
bin, giving velocity vs. time.

**Measuring it.** :func:`extract_features` reduces the spectrogram to a few
physically meaningful numbers: body speed, Doppler spread, how much energy sits
away from the body line, spectral entropy, and the *cadence* (the repetition
frequency of the micro-motion, found by an FFT over time of the micro-Doppler
energy).

**Classifying it.** Those features feed a small classifier
(:class:`SoftmaxClassifier` or :class:`GaussianNaiveBayes`), pure NumPy.

Important: the models here are deliberately simple point-scatterer models.
They reproduce the *structure* of each signature, which is enough to build and
test a pipeline, but a classifier meant for the field must be retrained on
labelled recordings from your own radar (``fit`` accepts any feature matrix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .processing import get_window, remove_static_clutter

CLASSES = ("drone", "bird", "human", "vehicle")

# --------------------------------------------------------------------------
# target models: line-of-sight range of every scatterer vs. time
# --------------------------------------------------------------------------


@dataclass
class MicroDopplerModel:
    """Base: a body plus moving parts.

    Parts come in two kinds:

    * **points** (:meth:`scatterers`): line-of-sight displacement relative to the
      body ``(n_points, n_t)`` in metres, and a complex amplitude per point.
    * **segments** (:meth:`segments`): a straight part (blade, wing, limb) from
      radius ``r0`` to ``r1`` whose points move along the line of sight by
      ``r * g(t)``. Each is given as ``(r0, r1, g, amplitude)``.

    Why segments: a rigid rod rotating or swinging about one end is a continuum
    of scatterers. Summing its echo over the rod has an exact closed form,

        integral_{r0}^{r1} exp(-j 4 pi r g / lambda) dr
            = W exp(-j 4 pi r_mid g / lambda) sinc(2 W g / lambda)

    (W = r1 - r0, r_mid its centre, sinc(x) = sin(pi x)/(pi x)). When the rod is
    perpendicular to the line of sight (g = 0) every part is in phase: that is
    the bright **blade flash**. Unlike a string of discrete points, this is
    correct at any wavelength, with no sampling artefacts.
    """

    range0: float = 300.0
    body_velocity: float = 0.0  # radial, m/s, positive = away
    body_amplitude: float = 1.0
    label: str = ""

    def scatterers(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((0, len(t))), np.zeros(0)

    def segments(self, t: np.ndarray) -> list:
        return []

    def slow_time(self, t: np.ndarray, wavelength: float) -> np.ndarray:
        """Received slow-time signal at the target's range bin (canonical phase).

        A scatterer at range R(t) contributes ``a exp(-j 4 pi R(t) / lambda)``.
        """
        k = 4 * np.pi / wavelength
        body = self.range0 + self.body_velocity * t
        body_phase = np.exp(-1j * k * body)
        sig = self.body_amplitude * body_phase
        disp, amp = self.scatterers(t)
        if len(amp):
            sig = sig + body_phase * (amp[:, None] * np.exp(-1j * k * disp)).sum(0)
        for r0, r1, g, a in self.segments(t):
            w, rm = r1 - r0, 0.5 * (r0 + r1)
            sig = sig + a * body_phase * np.exp(-1j * k * rm * g) * np.sinc(2 * w * g / wavelength)
        return sig


@dataclass
class DroneModel(MicroDopplerModel):
    """Multirotor: ``n_rotors`` rotors with ``n_blades`` blades each.

    A blade point at radius r and rotation angle phi moves along the line of
    sight by ``r cos(phi) cos(look)``, where ``look`` is the angle between the
    rotor plane and the radar line of sight (0 = radar sees the disc edge-on,
    giving the strongest micro-Doppler). Each blade is a segment from the hub
    (2 cm) to the tip; ``blade_amplitude`` is one blade's flash amplitude
    relative to the body.
    """

    n_rotors: int = 4
    n_blades: int = 2
    blade_length: float = 0.12  # m
    rotor_rate_hz: float = 80.0  # revolutions per second
    look_deg: float = 10.0
    blade_amplitude: float = 0.32  # ~ -10 dB vs body (measured; docs/references.md)
    rotor_phases: tuple = ()
    rate_spread: float = 0.05  # rotors spin at slightly different rates

    def segments(self, t):
        rng = np.random.default_rng(12345)
        phases = (
            tuple(self.rotor_phases[: self.n_rotors])
            if len(self.rotor_phases) >= self.n_rotors
            else tuple(rng.uniform(0, 2 * np.pi, self.n_rotors))
        )
        rates = self.rotor_rate_hz * (1 + self.rate_spread * rng.uniform(-1, 1, self.n_rotors))
        cos_look = math.cos(math.radians(self.look_deg))
        out = []
        for k in range(self.n_rotors):
            for b in range(self.n_blades):
                phi = 2 * np.pi * rates[k] * t + phases[k] + 2 * np.pi * b / self.n_blades
                out.append((0.02, self.blade_length, np.cos(phi) * cos_look, self.blade_amplitude))
        return out


@dataclass
class BirdModel(MicroDopplerModel):
    """Bird: body plus two flapping wings (wing angle ``A sin(2 pi f t)``).

    A wing point at distance r from the shoulder moves vertically by
    ``r sin(psi)`` and inward by ``r (1 - cos(psi))``; ``look`` sets how much of
    each the radar sees.
    """

    wing_length: float = 0.3  # m
    flap_rate_hz: float = 5.0
    flap_amplitude_deg: float = 40.0
    look_deg: float = 30.0
    wing_amplitude: float = 0.4  # one wing's coherent amplitude vs body

    def segments(self, t):
        psi = np.radians(self.flap_amplitude_deg) * np.sin(2 * np.pi * self.flap_rate_hz * t)
        s, c = math.sin(math.radians(self.look_deg)), math.cos(math.radians(self.look_deg))
        return [
            (0.03, self.wing_length, np.sin(psi) * s + side * (1 - np.cos(psi)) * c, self.wing_amplitude)
            for side in (1, -1)
        ]


@dataclass
class HumanModel(MicroDopplerModel):
    """Walking person: torso bob plus swinging arms and legs (pendulum model).

    A limb point at distance r from the hip or shoulder moves along the line
    of sight by ``r sin(swing angle)``.
    """

    gait_rate_hz: float = 0.9  # full stride cycles per second
    leg_length: float = 0.9
    arm_length: float = 0.65
    leg_swing_deg: float = 30.0
    arm_swing_deg: float = 25.0
    limb_amplitude: float = 0.3  # one limb's coherent amplitude vs body

    def scatterers(self, t):
        bob = 0.02 * np.sin(4 * np.pi * self.gait_rate_hz * t)  # torso bobs twice per stride
        return bob[None, :], np.array([0.3])

    def segments(self, t):
        w = 2 * np.pi * self.gait_rate_hz * t
        limbs = [
            (self.leg_length, self.leg_swing_deg, 0.0),
            (self.leg_length, self.leg_swing_deg, np.pi),
            (self.arm_length, self.arm_swing_deg, np.pi),
            (self.arm_length, self.arm_swing_deg, 0.0),
        ]
        return [
            (0.1, length, np.sin(np.radians(swing) * np.sin(w + ph)), self.limb_amplitude)
            for length, swing, ph in limbs
        ]


@dataclass
class VehicleModel(MicroDopplerModel):
    """Rigid vehicle: several body scatterers moving together, plus engine vibration."""

    length: float = 4.5
    n_scatterers: int = 5
    vibration_hz: float = 30.0
    vibration_m: float = 0.0005
    scatter_amplitude: float = 0.8

    def scatterers(self, t):
        rng = np.random.default_rng(7)
        offsets = rng.uniform(0, self.length, self.n_scatterers)
        vib = self.vibration_m * np.sin(2 * np.pi * self.vibration_hz * t)
        disp = offsets[:, None] + vib[None, :]
        return disp, np.full(self.n_scatterers, self.scatter_amplitude / self.n_scatterers) * np.exp(
            2j * np.pi * rng.uniform(size=self.n_scatterers)
        )


# --------------------------------------------------------------------------
# parameters grounded in published measurements (sources: docs/references.md)
# --------------------------------------------------------------------------

#: Measured multirotor parameters. Rotor rates and blade lengths for the
#: Phantom 4, FIMI X8 SE and Hercules 500 are from Barbosa et al. (2023,
#: J. Microw. Optoelectron. Electromagn. Appl.); the Phantom 4 blade radius is
#: its 9.4-inch propeller. ``rcs_dbsm`` is the mean measured RCS at 15 GHz (VV)
#: from Semkin et al. (compact-range measurements) where available.
DRONE_PRESETS = {
    "DJI Phantom 4": dict(n_rotors=4, n_blades=2, blade_length=0.12, rotor_rate_hz=70.0, rcs_dbsm=-15.0),
    "FIMI X8 SE": dict(n_rotors=4, n_blades=2, blade_length=0.105, rotor_rate_hz=80.0),
    "Hercules 500 (slow)": dict(n_rotors=4, n_blades=2, blade_length=0.25, rotor_rate_hz=70.0),
    "Hercules 500 (fast)": dict(n_rotors=4, n_blades=2, blade_length=0.25, rotor_rate_hz=140.0),
    "DJI Mavic Pro": dict(n_rotors=4, n_blades=2, blade_length=0.11, rotor_rate_hz=100.0, rcs_dbsm=-17.1),
}

#: Ranges used when drawing random targets, each tied to a measured value.
REAL_RANGES = {
    "drone_rotor_rate_hz": (70.0, 140.0),  # measured 70-140 rev/s (Barbosa et al.)
    "drone_blade_length_m": (0.10, 0.27),  # measured 10.5-26.6 cm (Barbosa et al.)
    "drone_blade_rel_db": (-16.0, -6.0),  # blade peaks ~10 dB below body (Ritchie et al., NetRAD)
    "drone_rcs_dbsm": (-17.3, -7.1),  # measured means, 15-25 GHz (Semkin et al.)
    "bird_mass_kg": (0.02, 5.0),  # range of the Pennycuick wingbeat fit
    "human_speed_mps": (0.8, 2.2),  # ~1.4 m/s typical walking (Otero, MITRE)
    "human_step_rate_hz": (1.6, 2.2),  # leg-swing cadence ~1.8-2 Hz (Otero, MITRE)
}


def pennycuick_wingbeat_hz(
    mass_kg: float, span_m: float, wing_area_m2: float, g: float = 9.81, air_density: float = 1.225
) -> float:
    """Wingbeat frequency of a bird in cruising flight (Pennycuick, 1996):

        f = 1.08 m^(1/3) g^(1/2) b^(-1) S^(-1/4) rho^(-1/3)

    fitted to field observations of 32 species weighing about 20 g to 5 kg.
    """
    return 1.08 * mass_kg ** (1 / 3) * g**0.5 / span_m * wing_area_m2**-0.25 * air_density ** (-1 / 3)


def bird_from_mass(mass_kg: float) -> tuple[float, float, float]:
    """(span m, wing area m^2, wingbeat Hz) for a bird of ``mass_kg``.

    Span and area use approximate textbook allometry (b ~ 1.17 m^0.39,
    S ~ 0.16 m^0.72; a 350 g pigeon gives b ~ 0.78 m, S ~ 0.075 m^2, f ~ 5.4 Hz).
    Replace with species data when you know what flies at your site.
    """
    span = 1.17 * mass_kg**0.39
    area = 0.16 * mass_kg**0.72
    return span, area, pennycuick_wingbeat_hz(mass_kg, span, area)


def drone_from_preset(name: str, range0: float = 300.0, body_velocity: float = 0.0, **overrides) -> "DroneModel":
    """A :class:`DroneModel` with measured parameters from ``DRONE_PRESETS``."""
    params = {k: v for k, v in DRONE_PRESETS[name].items() if k != "rcs_dbsm"}
    params.update(overrides)
    return DroneModel(range0, body_velocity, label="drone", **params)


def random_model(kind: str, rng=None, range0: float = 300.0) -> MicroDopplerModel:
    """Draw a model of class ``kind`` with parameters spread over measured ranges
    (``REAL_RANGES``, ``DRONE_PRESETS``, Pennycuick's wingbeat law)."""
    rng = np.random.default_rng(rng)
    sgn = rng.choice([-1, 1])
    if kind == "drone":
        lo, hi = REAL_RANGES["drone_blade_rel_db"]
        return DroneModel(
            range0,
            sgn * rng.uniform(0, 12),
            label="drone",
            n_rotors=int(rng.choice([4, 4, 6, 8])),
            n_blades=int(rng.choice([2, 2, 3])),
            blade_length=rng.uniform(*REAL_RANGES["drone_blade_length_m"]),
            rotor_rate_hz=rng.uniform(*REAL_RANGES["drone_rotor_rate_hz"]),
            look_deg=rng.uniform(0, 45),
            blade_amplitude=10 ** (rng.uniform(lo, hi) / 20),
            rotor_phases=tuple(rng.uniform(0, 2 * np.pi, 8)),
        )
    if kind == "bird":
        mass = float(np.exp(rng.uniform(*np.log(REAL_RANGES["bird_mass_kg"]))))
        span, _, f_wing = bird_from_mass(mass)
        return BirdModel(
            range0,
            sgn * rng.uniform(5, 18),
            label="bird",
            wing_length=0.4 * span,
            flap_rate_hz=f_wing * rng.uniform(0.9, 1.1),
            flap_amplitude_deg=rng.uniform(25, 60),
            look_deg=rng.uniform(0, 60),
            wing_amplitude=rng.uniform(0.2, 0.6),
        )
    if kind == "human":
        step = rng.uniform(*REAL_RANGES["human_step_rate_hz"])
        return HumanModel(
            range0,
            sgn * rng.uniform(*REAL_RANGES["human_speed_mps"]),
            label="human",
            gait_rate_hz=step / 2,
            leg_swing_deg=rng.uniform(20, 35),
            arm_swing_deg=rng.uniform(15, 35),
            limb_amplitude=rng.uniform(0.15, 0.4),
        )
    if kind == "vehicle":
        return VehicleModel(
            range0,
            sgn * rng.uniform(3, 25),
            label="vehicle",
            length=rng.uniform(3.5, 6),
            vibration_hz=rng.uniform(20, 60),
        )
    raise ValueError(f"kind must be one of {CLASSES}")


def simulate_micro_doppler(model: MicroDopplerModel, wf, duration: float, snr_db: float = 15.0, rng=None) -> np.ndarray:
    """Slow-time signal at the target's range bin for ``duration`` seconds.

    Samples at the waveform's repetition rate (1 / ``wf.pri``). ``snr_db`` is
    the body's SNR per slow-time sample *after* range compression; noise has
    unit power.
    """
    rng = np.random.default_rng(rng)
    n = int(round(duration / wf.pri))
    t = np.arange(n) * wf.pri
    sig = model.slow_time(t, wf.wavelength) * math.sqrt(10 ** (snr_db / 10)) / max(abs(model.body_amplitude), 1e-12)
    return sig + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)


def extract_slow_time(
    raw: np.ndarray,
    wf,
    range_m: float,
    steer_az_deg: float | None = None,
    steer_el_deg: float = 0.0,
    range_window="default",
) -> np.ndarray:
    """Slow-time signal at one range from real raw data ``(n_rx, n_pulses, n_fast)``.

    Range-compresses, takes the bin nearest ``range_m`` (ignored for CW), and
    beamforms all channels toward ``steer_az_deg`` / ``steer_el_deg`` (array
    gain n_rx). Without a steering angle, channel 0 alone is returned.
    Concatenate the outputs of consecutive dwells to get a longer signal.
    """
    from .angle import cfg_steering

    rw = wf.default_range_window if range_window == "default" else range_window
    rc = wf.range_compress(raw, rw)  # (n_rx, n_pulses, n_range)
    if wf.measures_range:
        idx = int(np.argmin(np.abs(wf.range_axis() - range_m)))
    else:
        idx = 0
    x = rc[:, :, idx]
    if steer_az_deg is None:
        return x[0]
    a = cfg_steering(wf, steer_az_deg, steer_el_deg)[0]
    return (a.conj() @ x) / wf.n_rx


# --------------------------------------------------------------------------
# spectrogram
# --------------------------------------------------------------------------


@dataclass
class Spectrogram:
    """Velocity-time power map. ``power`` is ``(n_times, n_velocities)``."""

    times: np.ndarray
    velocities: np.ndarray
    power: np.ndarray

    @property
    def db(self) -> np.ndarray:
        return 10 * np.log10(np.maximum(self.power, 1e-30))


def spectrogram(
    x: np.ndarray,
    pri: float,
    wavelength: float,
    window_len: int = 256,
    hop: int = 32,
    window="hann",
    n_fft: int | None = None,
    remove_dc: bool = False,
) -> Spectrogram:
    """Short-time Fourier transform of a slow-time signal, on a velocity axis.

    ``window_len`` sets the trade-off: longer = finer velocity resolution
    (``lambda / (2 window_len pri)``) but blurrier in time.

    **Sign.** ``x`` must follow RadarBench's phase convention, ``exp(-j 4 pi R / lambda)``: a target moving away
    makes the phase fall, and then positive velocity = moving away. Range profiles from ``range_compress`` do. Raw FMCW
    beat samples (``tx * conj(rx)``), or a range FFT of them, have the opposite phase: pass ``np.conj(x)``, or towards
    and away swap.
    """
    x = np.asarray(x)
    if remove_dc:
        x = remove_static_clutter(x, axis=0)
    n_fft = int(n_fft or window_len)
    w = get_window(window, window_len)
    starts = np.arange(0, len(x) - window_len + 1, hop)
    frames = np.stack([x[s : s + window_len] * w for s in starts])
    spec = np.fft.fftshift(np.fft.fft(frames, n_fft, axis=1), axes=1)[:, ::-1]
    fd = (np.arange(n_fft) - n_fft // 2) / (n_fft * pri)
    vel = (-fd * wavelength / 2)[::-1]
    times = (starts + window_len / 2) * pri
    return Spectrogram(times, vel, np.abs(spec) ** 2)


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

FEATURE_NAMES = (
    "body_speed",  # |median body velocity|, m/s
    "centroid_std",  # how much the power-weighted mean velocity wobbles, m/s
    "doppler_spread",  # log10(1 + mean width of the occupied Doppler band in m/s)
    "doppler_spread_p90",  # log10(1 + 90th percentile of that width in m/s)
    "micro_energy_ratio",  # energy away from the body line / total (log10)
    "spectral_entropy",  # 0 = single line, 1 = flat
    "cadence_hz",  # repetition rate of the micro-motion, Hz
    "cadence_strength",  # how periodic it is (log10 peak / mean of cadence spectrum)
    "sideband_symmetry",  # micro energy above vs below body (1 = symmetric)
    "energy_beyond_3mps",  # log10 fraction of energy > 3 m/s from the body line (limbs, wings, blades)
    "energy_beyond_10mps",  # log10 fraction of energy > 10 m/s from the body line (essentially only rotors)
)


def extract_features(spec: Spectrogram, occupancy_db: float = 10.0, body_guard_bins: int = 2) -> np.ndarray:
    """Physically interpretable micro-Doppler features (see ``FEATURE_NAMES``).

    The noise floor is estimated from the median of the spectrogram (noise power
    in a bin is exponential, whose mean is median / ln 2; valid while targets
    fill under half of the map). A bin counts as *occupied* when it is
    ``occupancy_db`` above that mean: at 10 dB, noise alone crosses it with
    probability e^-10 (about 5e-5), so the measured spread is the target's.
    """
    p = spec.power
    v = spec.velocities
    noise = np.median(p) / math.log(2)
    sig = np.maximum(p - noise, 0)
    body_idx = np.argmax(p, axis=1)
    body_v = v[body_idx]

    occ = p > noise * 10 ** (occupancy_db / 10)
    spread = np.array([(v[o].max() - v[o].min()) if o.any() else 0.0 for o in occ])

    w = sig.sum(axis=1) + 1e-30
    centroid = (sig * v[None, :]).sum(axis=1) / w

    idx = np.arange(p.shape[1])[None, :]
    near = np.abs(idx - body_idx[:, None]) <= body_guard_bins
    micro = np.where(near, 0, sig)
    micro_ratio = max(np.where(near, 0, p - noise).sum() / max((p - noise).sum(), 1e-30), 0.0)

    q = sig / (sig.sum(axis=1, keepdims=True) + 1e-30)
    ent = -(q * np.log(q + 1e-30)).sum(axis=1) / math.log(p.shape[1])

    # cadence: periodicity of the micro-Doppler energy over time
    e = micro.sum(axis=1)
    e = e - e.mean()
    cadence, strength = 0.0, 1.0
    if len(e) >= 8 and np.any(e):
        frame_rate = 1.0 / (spec.times[1] - spec.times[0])
        n_fft = 4 * len(e)
        ce = np.abs(np.fft.rfft(e * np.hanning(len(e)), n_fft)) ** 2
        fr = np.fft.rfftfreq(n_fft, 1 / frame_rate)
        ce[fr < 0.5] = 0  # ignore slow drifts
        k = int(np.argmax(ce))
        cadence, strength = float(fr[k]), float(ce[k] / (ce[ce > 0].mean() + 1e-30))

    # Energy fractions use the *unclipped* noise-subtracted power: summed over
    # many bins, noise averages to zero instead of adding a positive bias, so
    # weak rotor energy spread thinly across +/- tip speed still registers.
    unclipped = p - noise
    offset = np.abs(v[None, :] - body_v[:, None])
    total = max(unclipped.sum(), 1e-30)
    beyond3 = max(unclipped[offset > 3].sum() / total, 0.0)
    beyond10 = max(unclipped[offset > 10].sum() / total, 0.0)

    above = np.where(idx > body_idx[:, None] + body_guard_bins, sig, 0).sum()
    below = np.where(idx < body_idx[:, None] - body_guard_bins, sig, 0).sum()
    symmetry = float(min(above, below) / (max(above, below) + 1e-30))

    return np.array(
        [
            abs(float(np.median(body_v))),
            float(np.std(centroid)),
            math.log10(1 + float(spread.mean())),
            math.log10(1 + float(np.percentile(spread, 90))),
            math.log10(micro_ratio + 1e-6),
            float(ent.mean()),
            cadence,
            math.log10(strength + 1e-30),
            symmetry,
            math.log10(beyond3 + 1e-6),
            math.log10(beyond10 + 1e-6),
        ]
    )


def make_dataset(
    wf,
    n_per_class: int = 50,
    duration: float = 1.0,
    snr_db_range=(5.0, 25.0),
    classes: Sequence[str] = CLASSES,
    window_len: int = 256,
    hop: int = 32,
    rng=None,
):
    """Simulated labelled feature set: returns ``(X, y, class_names)``."""
    rng = np.random.default_rng(rng)
    X, y = [], []
    for ci, kind in enumerate(classes):
        for _ in range(n_per_class):
            model = random_model(kind, rng)
            x = simulate_micro_doppler(model, wf, duration, rng.uniform(*snr_db_range), rng)
            X.append(extract_features(spectrogram(x, wf.pri, wf.wavelength, window_len, hop)))
            y.append(ci)
    return np.array(X), np.array(y), tuple(classes)


# --------------------------------------------------------------------------
# classifiers (pure NumPy)
# --------------------------------------------------------------------------


@dataclass
class _Scaler:
    mean: np.ndarray = None
    std: np.ndarray = None

    def fit(self, X):
        self.mean, self.std = X.mean(0), X.std(0) + 1e-9
        return self

    def __call__(self, X):
        return (X - self.mean) / self.std


@dataclass
class SoftmaxClassifier:
    """Multinomial logistic regression with L2 regularisation.

    Learns one weight vector per class; the probability of class k is
    ``exp(w_k . x) / sum_j exp(w_j . x)``. Features are standardised first.
    """

    l2: float = 1e-3
    lr: float = 0.5
    n_iter: int = 3000
    class_names: tuple = ()
    W: np.ndarray = field(default=None, repr=False)
    scaler: _Scaler = field(default_factory=_Scaler, repr=False)

    def fit(self, X, y, class_names: Sequence[str] | None = None):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        k = int(y.max()) + 1
        self.class_names = tuple(class_names) if class_names else tuple(str(i) for i in range(k))
        Z = np.column_stack([self.scaler.fit(X)(X), np.ones(len(X))])
        Y = np.eye(k)[y]
        self.W = np.zeros((Z.shape[1], k))
        for _ in range(self.n_iter):
            P = self._softmax(Z @ self.W)
            grad = Z.T @ (P - Y) / len(Z) + self.l2 * np.vstack([self.W[:-1], np.zeros((1, k))])
            self.W -= self.lr * grad
        return self

    @staticmethod
    def _softmax(a):
        a = a - a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return self._softmax(np.column_stack([self.scaler(X), np.ones(len(X))]) @ self.W)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def save(self, path: str) -> None:
        np.savez(path, W=self.W, mean=self.scaler.mean, std=self.scaler.std, class_names=np.array(self.class_names))

    @classmethod
    def load(cls, path: str) -> "SoftmaxClassifier":
        d = np.load(path, allow_pickle=False)
        m = cls(class_names=tuple(d["class_names"].tolist()))
        m.W, m.scaler = d["W"], _Scaler(d["mean"], d["std"])
        return m


@dataclass
class GaussianNaiveBayes:
    """Each class is modelled as independent Gaussians per feature; pick the most
    likely class. Simple, fast, and a useful sanity baseline."""

    class_names: tuple = ()
    mu: np.ndarray = field(default=None, repr=False)
    var: np.ndarray = field(default=None, repr=False)
    prior: np.ndarray = field(default=None, repr=False)

    def fit(self, X, y, class_names: Sequence[str] | None = None):
        X, y = np.asarray(X, float), np.asarray(y, int)
        k = int(y.max()) + 1
        self.class_names = tuple(class_names) if class_names else tuple(str(i) for i in range(k))
        self.mu = np.array([X[y == c].mean(0) for c in range(k)])
        self.var = np.array([X[y == c].var(0) for c in range(k)]) + 1e-6 * X.var(0) + 1e-12
        self.prior = np.bincount(y, minlength=k) / len(y)
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        ll = -0.5 * (((X[:, None, :] - self.mu) ** 2) / self.var + np.log(2 * np.pi * self.var)).sum(-1)
        ll += np.log(self.prior)
        ll -= ll.max(axis=1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def train_test_split(X, y, test_fraction: float = 0.3, rng=None):
    """Shuffled split that keeps every class in both halves."""
    rng = np.random.default_rng(rng)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_te = max(1, int(round(test_fraction * len(idx))))
        te.extend(idx[:n_te])
        tr.extend(idx[n_te:])
    tr, te = np.array(tr), np.array(te)
    return X[tr], X[te], y[tr], y[te]


def confusion_matrix(y_true, y_pred, n_classes: int | None = None) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    n = n_classes or int(max(np.max(y_true), np.max(y_pred))) + 1
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def classification_report(y_true, y_pred, class_names: Sequence[str]) -> str:
    """Accuracy, per-class precision/recall, and the confusion matrix as text."""
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    acc = np.trace(cm) / cm.sum()
    w = max(8, max(len(c) for c in class_names) + 1)
    lines = [f"accuracy: {acc:.3f}", "", f"{'class':<{w}}{'precision':>10}{'recall':>8}{'n':>5}"]
    for i, c in enumerate(class_names):
        prec = cm[i, i] / max(cm[:, i].sum(), 1)
        rec = cm[i, i] / max(cm[i].sum(), 1)
        lines.append(f"{c:<{w}}{prec:>10.2f}{rec:>8.2f}{cm[i].sum():>5}")
    lines += ["", "confusion (rows = true, cols = predicted):", " " * w + "".join(f"{c[:7]:>8}" for c in class_names)]
    for i, c in enumerate(class_names):
        lines.append(f"{c:<{w}}" + "".join(f"{v:>8}" for v in cm[i]))
    return "\n".join(lines)
