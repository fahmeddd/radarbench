# Clutter: simulating the echoes you did not want

!!! warning "Beta"
    Checked so far: Strength and statistics match published models; realism against real clutter not checked. Not yet proven: Compare simulated clutter statistics with a real clutter recording. See [what's proven, and what's not yet](maturity.md).

`radarbench.clutter` adds realistic ground, sea and rain echoes to any simulated
dwell, so clutter filters, CFAR detectors and trackers have something real to
fight. Every model is a textbook one (references at the end) and every number it
produces is checked against a closed-form prediction in `tests/test_clutter.py`.
The hands-on version is [Tutorial 11](tutorials/11_clutter_multipath.md).

```python
import radarbench as rb
from radarbench import clutter as cl

radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                sample_rate=2.56e6, n_samples=256, n_chirps=128, n_rx=8)
hw = rb.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)

ground = cl.SurfaceClutter(radar_height=10, gamma_db="farmland", wind_mps=5,
                           azimuth_beamwidth_deg=25, seed=1)
raw = rb.simulate_frame(radar, [rb.Target(120, 7.0, rcs=0.01)], hw, effects=[ground], rng=0)
print(ground.predicted_cnr_db(radar, hw, [50.0, 100.0, 200.0]))   # clutter-to-noise per range bin, dB
```

---

## 1. What clutter is

A radar hears two kinds of unwanted signal:

- **Noise** is made inside the receiver (thermal motion of electrons). It is the
  same at every range and every Doppler, and it averages away.
- **Clutter** is *real echo* from things you are not looking for: the ground, the
  sea, trees, buildings, rain. It obeys the radar equation, so it is strongest
  close in. It is coherent over a chirp, exactly like a target, so the range FFT
  boosts it just as much as a target. You cannot average it away; you have to
  separate it from targets by *where* it is (range, angle), *how it moves*
  (Doppler) or *how it is distributed* (statistics).

## 2. How strong it is: sigma0 and the patch area

A surface has no single radar cross section (RCS): twice the area reflects twice
the power. So surfaces are described by `sigma0`, the RCS per square metre of
surface (dimensionless, usually in dB). A patch of area `A` acts like a target with
`sigma = sigma0 * A`.

**The patch.** The radar separates echoes by range (cells `dR` deep) and by
azimuth (the beam). Projected on the ground, one range cell is `dR / cos(psi)`
deep, and an azimuth slice `d_az` is `R * d_az` wide, so

```
A = R * d_az * dR / cos(psi)
```

**The grazing angle** `psi` is the angle between the ray and the surface. From an
antenna at height `h`, a ground point at slant range `R` is seen at
`sin(psi) = h / R` on a flat Earth. On the real, curved Earth (radius `a_e`, which
normal atmospheric refraction makes look 4/3 larger) the triangle radar / ground
point / Earth centre gives `sin(psi) = (h^2 + 2 a_e h - R^2) / (2 a_e R)`, a bit
shallower, and zero at the horizon `R = sqrt(2 a_e h)` (`earth="4/3"`).

**Land: constant gamma.** `sigma0 = gamma * sin(psi)`. Picture the patch as the radar
sees it: its area facing the radar is `A sin(psi)`, and `gamma` is the fraction of
that which comes back. Typical values (`LAND_GAMMA_DB`): desert -20 dB, farmland
and grass -15 dB, wooded hills -10 dB, built-up -5 dB. These are order-of-magnitude
textbook numbers: measured clutter varies by 10 dB or more from place to place.

**Sea: the NRL model.** The sea's reflectivity depends on sea state (wave height),
frequency, polarisation and grazing angle. Gregers-Hansen and Mital fitted one
formula to Nathanson's measured tables (0.1-60 degrees, 0.5-35 GHz, sea states
0-6, average error about 2 dB):

```
sigma0_dB = c1 + c2 log10(sin psi) + (27.5 + c3 psi) log10(f_GHz) / (1 + 0.95 psi)
            + c4 (SS + 1)^(1 / (2 + 0.085 psi + 0.033 SS)) + c5 psi^2      (psi in degrees)
```

with separate coefficients for horizontal (HH) and vertical (VV) polarisation
(`sigma0_nrl_sea`). For example at 10 GHz, sea state 3, 1 degree, HH: -43 dB.

**Clutter-to-noise ratio per range cell.** Put `sigma0 * A` through the radar
equation, sum over the beam (a Gaussian beam of 3 dB width `theta_3` has an
effective two-way width `theta_3 sqrt(pi / (8 ln 2))`, about 0.75 `theta_3`), and multiply
by the range-compression gain (`n_samples` for FMCW): `predicted_cnr_db`.
Simulated clutter matches it within 0.1-0.2 dB on average (tests).

*Why the window does not matter for clutter.* A Hann window costs a point target
1.76 dB, but it also makes each range bin 1.5 bins wide (its noise bandwidth).
Clutter spread evenly along range is like noise in that respect: the wider bin
collects 1.5 times more of it. The two effects cancel, so the clutter-to-noise
ratio does not depend on the range window.

Since `sigma0` falls as `sin(psi) ~ 1/R` while `A` grows as `R`, the clutter RCS
per cell is roughly constant and clutter power falls as `1/R^4`, like a target's.

**Rain** fills a volume. Raindrops are much smaller than the wavelength, so each
scatters like a tiny dipole, with an echo proportional to the drop diameter to the
sixth power. Summing `D^6` over the drops in a cubic metre gives the
**reflectivity factor** `Z` (mm^6/m^3), which weather radars measure and which rain
rate predicts (Marshall-Palmer: `Z = 200 R^1.6`, `R` in mm/h). The RCS per cubic
metre is

```
eta = pi^5 |K|^2 Z / lambda^4          (|K|^2 = 0.93 for water, Z in m^6/m^3)
```

and one range cell of a Gaussian beam holds a volume
`V = pi / (8 ln 2) R^2 theta_az theta_el dR` (`RainClutter`, `rain_eta`,
`resolution_volume`). The `lambda^4` is why rain matters at X band and above (and the
formula overestimates once drops are no longer small versus the wavelength, at
mm-wave; attenuation through rain is not modelled).

## 3. Why it fluctuates

Each patch contains many small scatterers. Their echoes add with random phases,
so by the central limit theorem the sum is a complex Gaussian: amplitude
**Rayleigh**, power **exponential**. This is *speckle*, and it is what CFAR
thresholds are designed for.

Real clutter is often **spikier** than that, especially sea clutter at low grazing
angles and urban clutter: the *average* power itself varies from cell to cell
(wave crests, buildings). Models (`sample_amplitude`):

| model | power / amplitude | shape parameter |
|---|---|---|
| Rayleigh | power exponential | none |
| Weibull | amplitude `a`: `P(a > x) = exp(-(x/s)^c)` | `c` (2 = Rayleigh; smaller = spikier) |
| log-normal | `ln a` Gaussian | `sigma` (larger = spikier) |
| K (compound) | power = gamma texture x exponential speckle | `nu` (infinity = Rayleigh; 0.5 = very spiky) |

The **compound K** model is the physical one: a slowly varying *texture* (the local
mean power, gamma distributed with mean 1 and variance `1/nu`) multiplies fast
speckle. The texture is correlated in range (`texture_range_corr`, default 3 range
cells) and from frame to frame (`texture_time_corr`, s); the speckle changes with
the internal motion below. Shape parameters are recovered from simulated range
cells within a few percent (`estimate_k_shape`, `estimate_weibull_shape`,
`estimate_lognormal_sigma`).

*Per cell, not per patch.* A detector sees range cells, so the statistics are
applied to each range cell: the patches of a cell share one texture (K), or one
amplitude transform (Weibull, log-normal: the cell's Rayleigh sum is mapped
sample by sample through `u = 1 - exp(-|z|^2)`, which is uniform, and the target
distribution's inverse CDF). A tapered range window makes each bin a weighted mix of
2-3 neighbouring cells, so texture that changes faster than that looks less spiky
in the processed bins (an uncorrelated `nu = 1` reads as about 2.3 with Hann); with
texture correlated over a few cells, as real sea texture is, the bins keep `nu`.
The same blending applies to Weibull and log-normal clutter, which are shaped cell
by cell: through a Hann window a Weibull shape of 1.2 reads about 1.6 in the
processed bins (closer to Rayleigh's 2), and a log-normal spread reads smaller. So
compare shape parameters measured on processed bins with each other, not with the
per-cell value you set.

## 4. Why heavy tails break CFAR

CA-CFAR sets its threshold at `alpha` times the average of `N` training cells, with
`alpha` chosen so exponential noise crosses it with probability `Pfa`. In K clutter
whose texture differs from cell to cell, the cell under test sometimes sits on a
bright texture spike that its neighbours do not share. Given the textures, each
power is its texture times an exponential, and for exponentials the chance that the
cell under test exceeds `(alpha/N) sum X_i` is a product. Averaging over gamma
textures gives

```
Pfa = E_tau0[ ( E_tau[ 1 / (1 + alpha tau / (N tau0)) ] )^N ]
```

a two-dimensional integral (`ca_cfar_pfa_k`). With `N = 32` and a design `Pfa` of
1e-3, the true false-alarm rate is 4.3e-3 at `nu = 5`, 1.7e-2 at `nu = 1` and 2.7e-2
at `nu = 0.5`; simulation agrees within 10 % (tests). Keeping 1e-3 needs a threshold
1.5, 4.3 or 6.2 dB higher, which costs exactly that much target sensitivity.

When the texture is the same across the whole CFAR window (slowly varying, e.g.
along Doppler at one range in a range-Doppler map), CA-CFAR adapts to the local
level and stays close to its design `Pfa`. Heavy tails hurt when neighbours
disagree.

## 5. Internal motion: the clutter Doppler spectrum

Leaves sway and waves move, so a clutter cell's echo changes slowly from pulse to
pulse. Its power spectrum versus radial velocity:

- **Gaussian** with standard deviation `sigma_v` (`spectrum="gaussian"`). Pulses `k`
  apart are then correlated by `rho_k = exp(-2 pi^2 sigma_f^2 (kT)^2)` with
  `sigma_f = 2 sigma_v / lambda`; the simulator uses this exact correlation.
  `sigma_v=None` takes it from the wind (`sigma_v_from_wind`): over land, the
  Gaussian with the same rms spread as Billingsley's measured spectrum
  (`sqrt(2)/beta`, about 0.2 m/s in a 5 m/s wind); over sea, roughly `0.1 x` the wind
  speed (a rule of thumb).
- **Billingsley's** windblown-vegetation model (`spectrum="billingsley"`): a steady
  spike at zero velocity (trunks, ground) plus an exponential skirt
  `(beta/2) exp(-beta |v|)` from moving leaves, with the steady-to-moving power
  ratio and `beta` fitted to measurements versus wind speed and carrier frequency.
- `mean_v` shifts the whole surface (sea drift); `platform_velocity` makes the radar
  move along boresight, so a patch at azimuth `az` approaches at `V cos(az) cos(el)`
  and the clutter spreads in Doppler across the beam.

`spectrum_width_pulse_pair` measures `sigma_v` back from data using
`sigma_f = sqrt(-2 ln rho_L) / (2 pi L T)` (tests: within 8 %).

Rain moves with the wind (`wind_radial`, mean Doppler) and spreads from turbulence
and from wind shear across the beam: with the wind changing by `k` m/s per metre of
height and the two-way beam spreading the echo over heights with standard deviation
`0.30 R theta_el`, the shear spread is `0.30 k R theta_el` (`rain_sigma_v`).

## 6. Why MTI helps, and where it fails

A **moving-target-indication (MTI) canceller** subtracts consecutive pulses
(`processing.mti_filter`): `x[m] - x[m-1]` (two-pulse) or `x[m] - 2x[m-1] + x[m-2]`
(three-pulse). Anything that did not change between pulses cancels. For clutter
with correlation `rho_k`:

- clutter power left: `2 (1 - rho_1)` (two-pulse), `6 - 8 rho_1 + 2 rho_2` (three-pulse);
- a target at a random Doppler keeps on average a gain of 2 or 6;
- the **improvement factor** `I` is the ratio (`mti_improvement_factor_db`).

At 10 GHz with 120 us between chirps: 39 / 76 dB for `sigma_v = 0.3` m/s, 29 / 55 dB for
1 m/s (simulated within 0.1 dB). Where it fails:

- **Wide spectra** (wind, sea, rain, a moving platform) leave far more residue.
- **Slow targets** are cancelled too: the three-pulse gain is `|2 sin(pi f_D T)|^4`,
  -52 dB at 1 m/s for that radar.
- **Blind speeds**: a target whose Doppler is a multiple of the PRF looks
  stationary and cancels.
- **Before a Doppler FFT**, MTI and the FFT are both Doppler filters: in the bins
  next to zero velocity MTI lowers clutter and noise alike, so those bins stay
  clutter-dominated. Its real job there is to stop strong clutter leaking through
  the Doppler window's sidelobes into the bins where moving targets live.

## 7. How the simulation works (and why it is fast)

`SurfaceClutter` tiles the ground with range rings (two per range bin, randomly
jittered so they do not line up with FFT bins) cut into azimuth patches (16 across
120 degrees by default), keeps the grid fixed (a clutter "map" set by `seed`), and per
frame:

1. computes each patch's power from the radar equation (`budget.per_sample_snr`
   with `sigma0 * A * G^2`);
2. draws each patch's pulse-to-pulse amplitude with the chosen spectrum, then the
   cell's statistics (texture or amplitude transform);
3. adds the steering phase of every receive (and, for TDM-MIMO, transmit) element
   and any platform/drift Doppler, with each waveform's own phase convention;
4. sums patches per ring, then forms the cube as one matrix product
   `C (n_rx x n_pulses, rings) @ E (rings, n_fast)`, where `E` is the waveform's own
   echo for each ring.

About 7900 patches on an 8-channel 128 x 256 FMCW cube take about 0.3 s. A single
patch equals a point target from `simulate_frame` for every waveform family (FMCW
real/complex, TDM-MIMO, pulsed, CW, stepped frequency, PMCW). Clutter is added
before the noise, which is still added once. Replaying a scenario is bit-identical:
the K texture restarts from `seed` whenever `t0` does not increase.

Limitations: no shadowing by terrain, no discrete strong scatterers (add
`Target`s for buildings and masts), no rain attenuation, a single sigma0 model per
effect, and the Gaussian beam is an approximation of a real antenna pattern.

## References

- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 3
  (MTI, improvement factor) and ch. 7 (land, sea and weather clutter).
- M. A. Richards, J. A. Scheer, W. A. Holm (eds.), *Principles of Modern Radar: Basic
  Principles*, SciTech, 2010, ch. 5 (clutter reflectivity, constant gamma,
  Billingsley spectra), ch. 16 (CFAR) and ch. 17 (MTI).
- F. E. Nathanson, *Radar Design Principles*, 2nd ed., McGraw-Hill, 1991 (sea and
  land reflectivity tables, clutter spectra, rain backscatter, shear spread).
- V. Gregers-Hansen and R. Mital, "An Improved Empirical Model for Radar Sea Clutter
  Reflectivity", *IEEE Trans. Aerospace and Electronic Systems*, 48(4), 2012,
  pp. 3512-3524; also NRL Memorandum Report NRL/MR/5310--14-9553 (2014)
  (<https://apps.dtic.mil/sti/pdfs/ADA610697.pdf>). Used for `sigma0_nrl_sea`.
- J. B. Billingsley, *Low-Angle Radar Land Clutter: Measurements and Empirical
  Models*, William Andrew / SciTech, 2002 (windblown clutter spectrum, dc/ac ratio
  and exponential shape factor vs wind and frequency).
- K. D. Ward, R. J. A. Tough, S. Watts, *Sea Clutter: Scattering, the K Distribution
  and Radar Performance*, 2nd ed., IET, 2013 (compound K model, CFAR in K clutter).
- E. Jakeman and P. N. Pusey, "A model for non-Rayleigh sea echo", *IEEE Trans.
  Antennas and Propagation*, 24(6), 1976, pp. 806-814 (the K distribution).
- R. J. Doviak and D. S. Zrnic, *Doppler Radar and Weather Observations*, 2nd ed.,
  Academic Press, 1993 (reflectivity factor, `eta = pi^5 |K|^2 Z / lambda^4`, Gaussian-beam
  resolution volume, shear and turbulence spectrum width, pulse-pair estimator).
- J. S. Marshall and W. McK. Palmer, "The distribution of raindrops with size",
  *Journal of Meteorology*, 5, 1948, pp. 165-166 (`Z = 200 R^1.6`).
- P. J. Acklam, algorithm for the inverse normal CDF (public domain), used for the
  log-normal amplitude transform.
