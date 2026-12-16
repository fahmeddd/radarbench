# Multipath: when the ground or the sea acts as a mirror

!!! warning "Beta"
    Checked so far: Fade pattern matches the textbook two-ray model. Not yet proven: A real low-elevation target over water or ground showing the predicted fades. See [what's proven, and what's not yet](maturity.md).

This guide explains, from first principles, what happens when a radar looks at a
target low over a flat surface (sea, a lake, a field, a car park), and how
RadarBench simulates it with `radarbench.multipath`. No prior knowledge is assumed
beyond "a radar sends a wave and listens for the echo".

**In one sentence:** the echo can travel straight there and back, or bounce off the
surface on the way; these copies add up, sometimes helping and sometimes
cancelling, so a target fades in and out with range and appears at the wrong
elevation.

## 1. Why a calm sea is a mirror

A radio wave hitting a boundary between two materials is partly reflected and
partly sent into the new material. How much reflects depends on how different the
two materials are *electrically*. That difference is described by one complex
number per material, the **relative permittivity**

```
eps = eps' - j eps''
```

- `eps'` says how much the wave slows down inside the material. Air is 1; dry
  soil about 3; concrete about 5; sea water about 55 at 10 GHz. A big jump in
  `eps'` means a strong reflection.
- `eps''` says how much of the wave the material absorbs (it comes from electrical
  conductivity: salty water conducts well, so it has a large `eps''`).

The fraction of the wave's *voltage* that reflects off a smooth, flat surface is
the **Fresnel reflection coefficient** `Gamma`. It depends on the **grazing angle**
`psi` (the angle between the ray and the surface; 0 means skimming along it) and on
the wave's **polarisation** (which way its electric field points):

```
Gamma_H = (sin psi - sqrt(eps - cos^2 psi)) / (sin psi + sqrt(eps - cos^2 psi))     field parallel to the surface
Gamma_V = (eps sin psi - sqrt(eps - cos^2 psi)) / (eps sin psi + sqrt(eps - cos^2 psi))   field in the plane of incidence
```

Put `psi -> 0` into either formula: the `sin psi` terms vanish and `Gamma -> -1`.
**At a low grazing angle any surface is a near-perfect mirror that flips the
wave's sign.** A radar looking at a target near the horizon sees the surface at a
grazing angle of a degree or less, which is why a calm sea, or even a dry field,
reflects almost everything.

Vertical polarisation has one extra feature: `Gamma_V` dips towards zero at the
**Brewster angle**, where `sin psi_B = 1/sqrt(eps' + 1)` for a loss-free surface
(23.6 degrees for concrete at 10 GHz). For a lossy surface like sea water the dip
is shallower and sits at a smaller angle (7.0 degrees at 10 GHz).

The permittivity values RadarBench uses (`radarbench.multipath.permittivity`):

| material | model | eps at 10 GHz |
|---|---|---|
| `"sea"` | Debye relaxation, Klein & Swift (20 C, 35 psu) | 55.2 - j37.7 |
| `"fresh_water"` | Debye relaxation | 60.7 - j32.9 |
| `"wet_ground"` | ITU-R P.2040 table (1-10 GHz) | 11.9 - j5.4 |
| `"medium_ground"` | ITU-R P.2040 table (1-10 GHz) | 11.9 - j2.7 |
| `"dry_ground"` | ITU-R P.2040 table (1-10 GHz) | 3.0 - j0.09 |
| `"concrete"` | ITU-R P.2040 table (1-100 GHz) | 5.24 - j0.50 |

Outside a material's frequency range the formula is extrapolated; if you have a
measured value, pass it as `Surface(eps=...)`.

## 2. The image target

A flat mirror makes the reflected ray look as if it came in a straight line from
an **image** of the target: a copy at the same distance *below* the surface as the
real target is above it. For a radar at height `h_r`, a target at height `h_t`,
and ground distance `d`:

```
direct path      R_d = sqrt(d^2 + (h_t - h_r)^2)       arrives from elevation +atan((h_t - h_r)/d)
reflected path   R_r = sqrt(d^2 + (h_t + h_r)^2)       arrives from elevation -atan((h_t + h_r)/d)
```

The echo makes the trip twice, and each leg can go either way, so four echoes
come back:

| echo | out | back | total path | arrives from |
|---|---|---|---|---|
| `dd` | direct | direct | `2 R_d` | the target |
| `dr` | direct | reflected | `R_d + R_r` | the image |
| `rd` | reflected | direct | `R_d + R_r` | the target |
| `rr` | reflected | reflected | `2 R_r` | the image |

Each bounce multiplies the wave by `Gamma`. A radar measures *half* the total
path as "range", so `dr` and `rd` appear at `(R_d + R_r)/2` and `rr` at `R_r`. The
image also has its own **velocity**: when the target climbs, its image sinks, so
the reflected path changes length at a different rate from the direct one, and
each echo carries its own Doppler shift. RadarBench works this out from the
geometry at three nearby instants, so any motion (climbing, crossing,
accelerating) is handled.

## 3. Why targets fade at certain ranges

Usually the extra path `dR = R_r - R_d` is tiny (centimetres), much smaller than a
range bin, so the four echoes land in the same cell and add as waves. The extra
path delays the bounced wave by a phase `2 pi dR / lambda`. Compared with free
space, the wave reaching the target is multiplied by the **pattern propagation
factor**

```
F = | 1 + Gamma * exp(-j 2 pi dR / lambda) |
```

The radar sees this factor once going out and once coming back, and power is
voltage squared, so the received power is `F^4` times the free-space value.

For a low target, `dR` is approximately `2 h_r h_t / d` and `Gamma` is approximately -1, so

```
F = 2 |sin(2 pi h_r h_t / (lambda d))|
```

- When `2 h_r h_t / (lambda d)` is a whole number `n`, the bounced wave is a whole
  number of wavelengths late, the sign flip makes it cancel the direct wave, and
  `F = 0`: a **null**. The target vanishes at the ranges

  `d_n = 2 h_r h_t / (n lambda)`

- Half-way between, the two waves add: `F = 2` and the power is `2^4 = 16` times
  (+12 dB) the free-space value: a **peak**, at `d = 4 h_r h_t / ((2n+1) lambda)`.

Example: radar at 2 m, target at 3 m, 10 GHz (`lambda = 3 cm`): nulls at 403 m,
202 m, 134 m, 101 m. In `tests/test_multipath.py` the simulated power follows `F^4`
to within 0.25 dB over 128 ranges, peaks reach +11.95 dB, and the simulated fades
are 46 to 70 dB deep at the predicted ranges (exact-Fresnel null positions within 0.04 m of the formula).

Beyond the last null (`d > 2 h_r h_t / lambda`) there is no more lobing: `F` falls
as `4 pi h_r h_t / (lambda d)`, so the received power falls as `1/d^8` instead of
`1/d^4`. That is why low targets are detected much later than the radar equation
alone predicts.

### Rough surfaces

Waves on the sea, or bumps in a field, scatter part of the wave in other
directions, so less of it is mirrored. The random surface heights (RMS height
`sigma_h`) add a random phase of typical size

```
g = 2 pi sigma_h sin(psi) / lambda          (Rayleigh roughness parameter)
```

to the reflected wave. Waves with scattered phases partly cancel, so the mirrored
part shrinks by a **roughness factor** `rho_s`:

- Ament (Gaussian heights): `rho_s = exp(-2 g^2)`
- Miller-Brown (sinusoidal sea waves): `rho_s = exp(-2 g^2) I0(2 g^2)`, which keeps more at large `g`.

The effective reflection coefficient is `Gamma rho_s`, so the lobes become shallower:
the peak-to-null depth is `40 log10((1 + |Gamma rho_s|)/(1 - |Gamma rho_s|))` dB. In the
tests, an RMS height of 0.05/0.10/0.20 m at 10 GHz shrinks the depth from about
70 dB to 46.9/24.8/6.7 dB (Ament theory 46.4/24.4/6.5 dB).
Note that `g` grows with `sin psi`: a surface that is rough at steep angles still
looks smooth at grazing incidence.

### A round Earth

Over long distances the Earth curves away. Two things change (`earth="spherical"`):

1. Heights must be measured above the tangent plane at the reflection point, which
   makes them smaller, so `dR` shrinks and the nulls move. RadarBench finds the
   reflection point from the equal-grazing-angle condition and uses an Earth
   radius 4/3 times the real one, the standard way to include normal
   atmospheric bending.
2. A curved mirror is a convex mirror: it spreads the reflected beam. The
   **divergence factor** `D = [1 + 2 d1 d2 / (a_e d sin psi)]^(-1/2)` multiplies
   `Gamma`.

Targets beyond the radar horizon have no visible reflection point and are rejected.

## 4. Why low targets are hard to locate in elevation

A radar that measures elevation compares the wave's arrival phase across antennas
stacked vertically. It assumes **one** wave arrives. Under multipath, two arrive:
one from the target (just above the horizon) and one from its image (just below).
If they are closer together than the array's beamwidth, the array cannot separate
them. It sees one tilted wavefront and reports one angle somewhere between them,
or even outside them. The weight of the image wave is `Gamma exp(-j 2 pi dR / lambda)`. Its phase
changes with range, so the elevation error swings back and forth as the target
approaches. Near a fade the direct wave is cancelled and the error becomes very large.

In the tests (16-element 2 x 8 array, 12.7 degree beamwidth, radar 3 m, target 8 m
over the sea), the measured elevation matches the two-wave prediction to 0.13
degrees (RMS 0.03 degrees) at 17 ranges. The typical error vs truth is about
-1.5 to -3.7 degrees: the target is usually reported *below the horizon*. The
range and velocity of the detected target stay good (range within 0.27 m, about
0.05 of a 5 m bin, and velocity within 0.06 m/s), because the images add in the
same range-Doppler cell. Multipath mainly corrupts *elevation and strength*, not
range and speed.

When the paths *are* resolvable (a high target at short range with wide
bandwidth), you see three separate detections at `R_d`, `(R_d+R_r)/2` and `R_r`,
each with its own Doppler. The test for a climbing target finds all three within
2 mm and 0.014 m/s of the geometry.

## 5. Using it

```python
import radarbench as rb
from radarbench.multipath import Multipath, Surface

radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, sample_rate=5.12e6,
                n_samples=512, n_chirps=16, idle_time=10e-6)
sea = Multipath(radar_height=2.0, surface=Surface("sea", rms_height=0.05), polarization="H")
boat = rb.CartesianTarget(x=0.0, y=268.9, vy=-7.0, z=1.0, snr_db=-20)   # 3 m above the sea
raw = rb.simulate_frame(radar, [boat], effects=[sea], rng=1)
print(abs(sea.propagation_factor(boat, radar.dwell_time / 2, 10e9)) ** 4)  # power vs free space
```

| name | what it is |
|---|---|
| `Multipath(radar_height, surface, polarization="H", earth="flat", pattern=None, paths=("dr","rd","rr"))` | the effect; pass it in `effects=[...]` |
| `Surface(material="sea", rms_height=0.0, eps=None, roughness_model="ament")` | the reflecting surface |
| `permittivity(material, fc)`, `fresnel(psi, eps, pol)`, `brewster_angle(eps)` | surface physics |
| `roughness_factor(psi, rms_height, wavelength, model)`, `divergence_factor(d1, d2, psi)` | the two loss factors |
| `two_ray_geometry(radar_height, xyz, earth)` | path lengths, angles, grazing angle, reflection point |
| `propagation_factor(...)`, `lobe_ranges(h_r, h_t, lambda)` | `F`, and the null/peak ranges |
| `Multipath.echoes(target, t, fc)` | the four echoes with range, velocity, angles and gain |
| `apparent_elevation_bartlett(...)`, `apparent_elevation_two_element(...)` | predicted elevation under multipath |

Target heights come from the target's position: a target at elevation 0 is at
the radar's height. It works for every waveform family (FMCW with complex or real
ADC, pulsed, CW, stepped frequency, TDM-MIMO, PMCW); the tests check `F^4` on each
to within 0.5 dB. On TDM-MIMO and PMCW radars each echo's arrival direction is
also used for its transmit leg. That is exact for `dd` and `rr`, and for
transmitters mounted at one height.

The optional `pattern` is the antenna's one-way voltage pattern in elevation,
`g(el)` in radians. If the beam points up, the image is seen through a weaker part
of the beam and the lobing is shallower.

## References

- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, sec. 8.2 (multipath lobing, Fresnel coefficients).
- L. V. Blake, *Radar Range-Performance Analysis*, Munro, 1986, ch. 6 (pattern propagation factor, spherical-Earth reflection geometry, divergence factor).
- P. Beckmann and A. Spizzichino, *The Scattering of Electromagnetic Waves from Rough Surfaces*, Pergamon, 1963 (Rayleigh roughness, specular scattering).
- W. S. Ament, "Toward a theory of reflection by a rough surface", *Proc. IRE* 41(1), 142-146, 1953.
- A. R. Miller, R. M. Brown and E. Vegh, "New derivation for the rough-surface reflection coefficient and for the distribution of sea-wave elevations", *IEE Proc. H* 131(2), 114-116, 1984.
- ITU-R Recommendation P.2040, "Effects of building materials and structures on radiowave propagation above about 100 MHz" (Table 3: concrete and ground permittivity/conductivity vs frequency).
- L. A. Klein and C. T. Swift, "An improved model for the dielectric constant of sea water at microwave frequencies", *IEEE Trans. Antennas Propag.* 25(1), 104-111, 1977.
- D. K. Barton, *Radar System Analysis and Modeling*, Artech House, 2005 (low-angle tracking and multipath elevation error).
- M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964, 9.8.1-9.8.2 (scaled Bessel I0, used by the Miller-Brown factor without SciPy).
