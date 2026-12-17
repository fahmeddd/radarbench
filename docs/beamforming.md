# Beamforming: shaping what an array hears

!!! warning "Beta"
    Checked so far: Nulls, gains and the Reed-Mallett-Brennan rule match theory in simulation. December 2026 search for a reference: doatools.py, Acoular and pyroomacoustics have no adaptive nulling to compare with on radar data (CLEAN-SC, now ported, is source mapping, not nulling), and no public array recording with a known interferer was found. Not yet proven: A real array recording with a known interferer or target directions, or a published reference implementation of the adaptive beamformers to compare against. See [what's proven, and what's not yet](maturity.md).

`radarbench.angle` answers *"where did this echo come from?"*. This page is about the
other half of array processing: *"how do I combine the receive channels so that I hear
one direction and not another?"*. That is **beamforming**. `radarbench.beamforming`
builds on `radarbench.angle` (steering vectors, covariance, diagonal loading) and on
the windows in `radarbench.processing`. Everything is generic textbook material,
derived from first principles below. Each section ends with the test that checks the
code against the formula.

New to arrays? Read [Tutorial 3](tutorials/03_angle_point_clouds.md) for steering
vectors first, then work through [Tutorial 12](tutorials/12_beamforming.md).

## 1. A beam is a weighted sum

A plane wave from azimuth `theta` reaches an element at horizontal position `x_n`
earlier than one at the origin by `x_n sin(theta) / c`. At wavelength `lambda` that is a
phase `2 pi x_n sin(theta) / lambda`. The list of these phases, one per element, is the
**steering vector** `a(theta)`. (2-D arrays add a vertical term; see
`angle.array_steering`.)

A **beamformer** is a list of complex weights `w`. It multiplies each channel by the
conjugate of its weight and adds them up:

    y = w^H x = sum_n conj(w_n) x_n

A unit wave from `theta` comes out as `w^H a(theta)`. Its power `|w^H a(theta)|^2`,
plotted against `theta`, is the **beam pattern** (`beam_pattern`, `pattern_db`).

* **Delay-and-sum** (`w = a(theta0)`) undoes exactly the phases of direction `theta0`,
  so those `N` channels add in phase: gain `N`. Other directions add with mixed phases
  and partly cancel.
* **Beamwidth.** For `N` elements spaced `d`, the half-power width is
  `0.8859 lambda / (N d cos theta0)` radians (`beamwidth_formula_deg`). The `cos theta0`
  appears because a steered array looks shorter from the side, so its beam is wider.
  `half_power_beamwidth_deg` measures the width on the real pattern.
* **Directivity** is the power sent toward the beam divided by the power averaged over
  all directions. For isotropic elements that average has a closed form: two elements a
  distance `d` apart contribute `sin(kd)/(kd)` to it, so
  `D = |w^H a0|^2 / (w^H B w)` with `B_mn = sinc(2 |r_m - r_n| / lambda)` (`directivity`).
  At half-wavelength spacing `B = I`. A uniform array then has `D = N`, and a tapered one
  `D = |sum w|^2 / sum |w|^2`.
* **Grating lobes.** The phase pattern repeats each time `sin(theta)` moves by
  `lambda / d`. Full-strength copies of the beam therefore sit at
  `sin(theta_k) = sin(theta0) + k lambda / d` wherever that lands within +-1
  (`grating_lobe_angles`). To scan out to `theta_max` with none, keep
  `d < lambda / (1 + sin theta_max)` (`max_spacing_no_grating`).

*Tests:* beamwidth at 0, 30 and 50 degrees within 1 % of the formula (N = 32). `D = N`
exactly. A taper gives `D = N` times its efficiency exactly. For a random 2-D array with
random weights, the sinc-matrix directivity agrees with brute-force integration of the
pattern over the sphere to within 1 %. The grating lobe predicted at -56.4 degrees
(0.75 lambda spacing, steered to 30 degrees) has a pattern of 0 dB there.

## 2. Shaping the pattern: tapers and nulls

**Tapers.** A uniform array's first sidelobe is only 13.26 dB below the peak, so strong
echoes off to the side leak in. Turning the edge elements down smooths the aperture's
"edge" and lowers the sidelobes, exactly as a window does for an FFT. The cost is a
wider beam and a little gain. `taper(positions, kind, sll_db, nbar)` works for any
layout:

| layout | what `taper` does |
|---|---|
| evenly spaced line | the 1-D window (`taylor`, `chebyshev` = Dolph-Chebyshev, `kaiser`, `hann`, ...) in element order |
| full rectangular grid | product of a horizontal and a vertical window; each principal cut then has exactly the 1-D sidelobe level (`sll_v_db` can differ) |
| any other layout | Taylor's continuous line-source distribution `g(p) = 1 + 2 sum F_m cos(m pi p)` sampled at each element (`taylor_distribution`) |

Dolph-Chebyshev gives every sidelobe exactly the requested level, with the narrowest
main beam possible for that level. Taylor holds the nearest `nbar - 1` sidelobes at the
level and lets the rest fall off, which wastes less energy.

**Nulls.** To silence known directions while changing the pattern as little as possible,
choose the weights closest to the quiescent `w0` that meet the constraints `C^H w = f`
exactly:

    w = w0 + C (C^H C)^-1 (f - C^H w0)       (constrained_least_change)

`null_weights` puts the look direction in `C` (its gain is held exactly) along with
each null direction. The response at each null is 0, or `depth_db` relative to the look
gain if you ask for a partial null.

*Tests:* uniform PSL -13.23 dB (N = 32, exact from the closed form). Chebyshev 25, 30
and 50 dB give -25.00, -30.00 and -50.00 dB (+-0.01). Taylor 30, 35 and 40 dB come within
0.5 dB. A 16 x 8 grid with 25 dB horizontal and 35 dB vertical tapers gives exactly those
levels in each cut. Nulls are below -250 dB (numerically perfect). Requested depths of
-45, -60 and -75 dB are met to 0.01 dB. A 2-D null at (30, 20) degrees works too.

## 3. Adaptive beamformers: MVDR, LCMV, GSC

Fixed nulls need someone to say where the interference is. Adaptive beamformers learn
it from the **covariance** `R = E[x x^H]`, which holds how much power arrives and how
channels are correlated. An interferer from direction `v` adds `J v v^H` to it.

* **MVDR / Capon** (`mvdr_weights(R, a)`): keep gain exactly 1 toward `a` (*distortionless*)
  and minimise the total output power (*minimum variance*). A Lagrange multiplier gives
  `w = R^-1 a / (a^H R^-1 a)`. When `R` holds interference and noise only, this
  maximises the output SINR, and the maximum is `a^H R^-1 a` per unit signal power
  (`optimum_sinr`).
* **LCMV** (`lcmv_weights(R, C, f)`): several linear constraints at once, `C^H w = f`. For
  example, 1 at three nearby angles to widen the main beam against pointing errors, and 0
  at a known emitter. The answer is `w = R^-1 C (C^H R^-1 C)^-1 f`.
* **GSC** (`gsc_weights`): the same optimum, split into a fixed part and a free part. The
  quiescent beam `w_q = C (C^H C)^-1 f` meets the constraints by itself. The **blocking
  matrix** `B` (`C^H B = 0`) produces channels that contain *no* look-direction signal.
  The adaptive weights `w_a = (B^H R B)^-1 B^H R w_q` subtract from the quiescent output
  whatever the blocked channels can predict, which is only interference. The total
  `w = w_q - B w_a` equals LCMV. Because the constraint is now part of the structure,
  `w_a` could be adapted by any unconstrained method (LMS, RLS).

*Tests:* LCMV meets `C^H w = f` to 1e-12, and 20 random other feasible weight vectors all
have higher output power. LCMV with one constraint equals MVDR. GSC equals MVDR and
LCMV to 1e-12, `B^H a = 0`, and `B` is orthonormal.

## 4. When the covariance is poor: diagonal loading

Real `R` is estimated from `K` snapshots: `R_hat = (1/K) sum x_k x_k^H` (**sample
matrix inversion**, SMI, `smi_weights`).

**Reed-Mallett-Brennan.** With `K` independent snapshots that do not contain the
signal, the ratio `rho = SINR(SMI) / SINR(optimum)` follows a Beta(K - N + 2, N - 1)
distribution, whatever the interference. Its mean is `(K + 2 - N) / (K + 1)`
(`rmb_mean_loss`, `rmb_cdf`). Hence the famous rule: `K = 2N - 3` snapshots for 3 dB
(`snapshots_for_loss`).

**Diagonal loading** (`R + delta I`, see `angle.diagonal_loading`) has three effects you
can predict:

1. **Fast convergence.** With `L` strong interferers and loading a little above the noise,
   only the `L` interference directions have to be learned. The mean loss becomes about
   `(K - L + 1) / (K + 1)` (`lsmi_mean_loss`), so `K = 2L` snapshots cost about 3 dB,
   however many elements there are. Loading also makes `R_hat` invertible when `K < N`.
2. **Shallower nulls.** By the matrix inversion lemma, the loaded response toward a
   single interferer is the quiescent response times
   `(sigma^2 + delta) / (sigma^2 + delta + N J)` (`loaded_null_depth_db`). A null is only
   as deep as the interferer stands above *noise plus loading*.
3. **Robustness** against steering errors (next section). Too much loading turns MVDR
   back into delay-and-sum.

*Tests (N = 8, two interferers at 30 dB, 3000 trials per K):*

| K | measured mean loss | RMB `(K+2-N)/(K+1)` | Kolmogorov-Smirnov distance to Beta |
|---|---|---|---|
| 8 | -6.46 dB | -6.53 dB | 0.021 |
| 13 | -3.00 dB | -3.01 dB | 0.014 |
| 32 | -1.03 dB | -1.04 dB | 0.012 |
| 64 | -0.50 dB | -0.49 dB | 0.014 |

The 1 % KS critical value is 0.030. With loading (N = 16, two interferers at 40 dB,
loading 10 sigma^2), the mean loss for K = 4, 8, 16 and 32 is within 0.03 of
`(K - L + 1)/(K + 1)` (0.59 / 0.77 / 0.88 / 0.94 measured). The null depth matches the
loading formula to 1e-6 dB for loading = 0, 1, 30 and 1000.

## 5. When the steering vector is wrong: robust beamformers

If the wanted signal is in the training data and the steering vector is slightly off
(calibration, pointing), MVDR sees the real signal as "power not in the look direction"
and nulls it. Cox (1973) gives the result exactly (`cox_mismatch_sinr`):

    SINR = SINR0 cos^2 / (1 + (2 SINR0 + SINR0^2) sin^2)

Here `cos^2` measures how parallel the true and assumed steering vectors are, weighted by
`Q^-1`. A strong signal (large `SINR0`) is wiped out by even a tiny `sin^2`.

* **Robust Capon** (`robust_capon_weights(R, a, epsilon)`, Li, Stoica & Wang 2003): assume
  the truth lies within `||a - a_assumed||^2 <= epsilon`. Pick the vector in that ball
  that explains the most power, then steer MVDR at it. The solution is
  `a_hat = a - (I + lambda R)^-1 a`, with `lambda` from a one-dimensional equation. Its
  weights are exactly `(R + I/lambda)^-1 a`: diagonal loading with a level *chosen* by the
  uncertainty. (The worst-case beamformer of Vorobyov, Gershman & Luo gives the same
  weights up to scale.)
* **Eigenspace** (`eigenspace_weights`, Feldman & Griffiths 1994): the true steering vector
  lies in the span of the largest eigenvectors of `R`. Projecting the MVDR weights onto
  that subspace removes the part a steering error leaves in the noise subspace.

*Test (N = 12, two interferers at 30 dB, signal 10 dB at 2 degrees, assumed 0 degrees):*
MVDR SINR equals Cox's formula to 1e-9. Optimum 20.7 dB, MVDR -12.6 dB (cancelled),
robust Capon 19.7 dB, eigenspace 20.7 dB. In robust Capon the constraint is active
(`||a_hat - a||^2 = epsilon` to 1e-8), and its weights are parallel to the loaded MVDR
weights to 1e-10.

## 6. The sidelobe canceller

The oldest adaptive array (Howells & Applebaum): a high-gain **main** channel plus a few
low-gain **auxiliary** elements. An interferer entering a main-beam sidelobe also reaches
the auxiliaries, but the wanted target (in the main beam) barely does. The weights that
best *predict* the main channel from the auxiliaries, `w = R_aa^-1 r_am` (`slc_weights`),
therefore predict the interference, and `e = main - w^H aux` (`slc_output`) cancels it.

Theory for one interferer (`slc_cancellation_ratio`): main = `G J + sigma_m^2`, and each of
`M` auxiliaries = `J + sigma^2`. The optimum residual is
`sigma_m^2 + G J sigma^2 / (sigma^2 + M J)`. For general cases, `slc_residual_power(R_full)`
gives `P_main - r^H R_aa^-1 r`. Weights trained on `K` snapshots leave
`K / (K - M)` times the optimum residual on average (`slc_mean_residual_factor`).

*Test (16-element main beam, interferer at 33 degrees, 30 dB, 3 auxiliaries):* measured
cancellation 19.41 dB vs theory 19.42 dB. The joint-covariance formula equals the closed
form to 1e-10. The residual for K = 6, 12 and 48 is within 6 % of `K/(K - M)`.

## 7. Array geometry: sparse and MIMO arrays

Covariance-based methods only see **differences** of positions: `R_mn` depends on
`x_m - x_n`. A sparse array whose differences fill a long range (the **difference
coarray**, `difference_coarray`, `contiguous_lag_extent`) acts like a much longer filled
array.

| layout | function | elements | gap-free lags (+-) |
|---|---|---|---|
| nested (Pal & Vaidyanathan 2010) | `nested_array(N1, N2)` | `N1 + N2` | `N2 (N1 + 1) - 1` |
| coprime, extended (2011) | `coprime_array(M, N)` | `2M + N - 1` | `MN + M - 1` |
| minimum redundancy (Moffet 1968) | `minimum_redundancy_array(n)` | 2..10 | full aperture, e.g. 36 for 10 |
| uniform line, grid, circle | `ula_positions`, `ura_positions`, `uca_positions` | | |

**MIMO virtual arrays.** The echo's phase depends on the path out plus the path back, so
the transmitter-receiver pair (t, r) acts like one element at `x_t + x_r` (the **sum
coarray**, `mimo_virtual_positions`). With receivers `d` apart and transmitters `N_rx d`
apart, the virtual elements form a gap-free `N_tx N_rx` line. This is the layout
`TDMMIMO` uses.

*Tests:* the coarray extents above are checked for 3 nested, 4 coprime and 9 MRA layouts.
`mimo_virtual_positions` equals `TDMMIMO.positions`, and 3 TX x 4 RX gives a gap-free
12-element line. Two vertically stacked transmitters give two rows.

## 8. The `beamform` pipeline stage

Interference from a noise-like or sweeping source (another radar, see the interference
guide) lands in almost every range-Doppler cell. It raises the floor, and because it is
the *same* signal on every channel, it breaks CFAR's assumption that channels are
independent. That causes a flood of false alarms. Spatial processing must therefore
happen **before** the power map:

    raw -> range FFT -> Doppler FFT -> [beamform] -> power map -> CFAR -> detections -> [angle]

`beamform_stage(method)` builds the stage `f(rd_cube, ctx) -> BeamformResult`:

* `"whiten"`: estimate the interference-plus-noise covariance from the range-Doppler
  cells (`estimate_interference_covariance`, which leaves out the strongest 2 % of cells
  and the notched rows so targets do not train their own null), then multiply by
  `R^-1/2` (`whiten`). The interference plus noise becomes white again with `N` channels,
  so CFAR's Gamma(N) threshold holds. A target `s a` gives summed power
  `|s|^2 a^H R^-1 a`, the MVDR output SINR for its own direction, for every direction at
  once.
* `"project"`: remove the `L` interference eigen-directions (`interference_projector`).
  This keeps `N - L` channels of white noise.
* `"none"`: pass-through, for A/B tests.

The `"adaptive"` **angle** stage (`adaptive_angle`) then scans
`|a^H R^-1 x|^2 / (a^H R^-1 a)`, an MVDR beam per direction, using the same covariance.
Plain Bartlett would point at the interferer.

```python
settings = rb.PipelineSettings(beamform="whiten", angle_method="adaptive")
result = rb.RadarPipeline(radar, settings).process(raw)
```

(The `beamform` setting needs the pipeline integration to be merged. Until then, run
the stage by hand as Tutorial 12 does.) `beamform_stage` works on any
`(N, n_doppler, n_range)` cube, and `apply_beamformer(cube, w)` applies any weights
(`(N,)` gives one beam, `(B, N)` gives `B` beams).

**A test interferer.** `DirectionalNoise(inr_db, azimuth_deg)` is a simulator effect
(`simulate_frame(..., effects=[...])`): complex noise `inr_db` above the receiver noise,
reaching every element with one plane-wave phase. It is rank one in the channel
covariance. It is one-way, so on a TDM-MIMO radar it reaches the *physical* receivers
only, not the virtual array.

*Tests (8-channel 10 GHz FMCW, target -12 dB per sample at 60 m, interferer 30 dB at
-35 degrees, 6-8 seeds):*

| processing | missed | false alarms | range RMSE | velocity RMSE | angle RMSE |
|---|---|---|---|---|---|
| none (plain channel sum) | 6 / 6 | 384 | - | - | - |
| whiten (by hand, v = +8 m/s) | 0 | 0 | 3.5 cm (0.035 bin) | 0.027 m/s (0.014 bin) | 0.12 deg |
| project (by hand, v = +8 m/s) | 0 | 0 | 3.5 cm | 0.028 m/s | 0.12 deg |
| pipeline whiten + adaptive (v = +3 m/s) | 0 | 0 | 1.1 cm | 0.021 m/s | 0.08 deg |
| pipeline project + adaptive (v = +3 m/s) | 0 | 0 | 1.1 cm | 0.021 m/s | 0.08 deg |

For reference, the same target *without* interference, through the plain pipeline, has a
velocity RMSE of about 0.02 m/s. Beamforming gives that accuracy back. The pipeline keeps
its near-zero-velocity notch refinement, applied to the beamformed channels.

## 9. Wideband: beam squint

Phase shifters apply a fixed phase per element, set for one frequency `f0`. A wave at
frequency `f` needs the gradient `k d sin(theta)`, so a beam set for `theta0` peaks where
`f sin(theta) = f0 sin(theta0)`:

    sin(theta_f) = (f0 / f) sin(theta0)       (squint_angle_deg)

An FMCW chirp sweeps its frequency, so a phase-steered beam swings *within every chirp*,
by about `(B / f0) tan(theta0)` radians (`max_squint_deg`). **True time delay** delays each
element by its extra path. A delay is a phase proportional to frequency, so every
frequency lines up: no squint. `steering_weights(positions, steer, f0, f, mode="phase" |
"ttd")` gives the weights each one really applies at frequency `f`.

In dechirped FMCW data, the inter-element phase of a sample at time `t` belongs to the
frequency the echo *left* with, `f(t - tau)`.

*Tests:* pattern peaks at 0.9 f0 and 1.1 f0 match the formula to 1e-3 degrees, and TTD
stays on the steered angle. On simulated raw FMCW data (9-12 GHz chirp, target at 50
degrees), the angle measured per sample with phase-shift steering swings from 41.04 to
60.99 degrees and follows `sin(theta_app) = (f/f0) sin(theta)` to 7e-5 degrees. With
TTD it stays at 50 degrees to 6e-5 degrees. A 77 GHz radar with a 4 GHz chirp, beam at
45 degrees: 2.98 degrees of swing.

## 10. Calibration errors and mutual coupling

Random channel errors `g_n = (1 + da_n) exp(j dphi_n)` add a flat floor to the *average*
pattern:

    mean pattern = |E g|^2 |AF|^2 + (E|g|^2 - |E g|^2) sum |w|^2

Relative to the peak, the floor is `((1 + s_a^2) e^{s_phi^2} - 1) sum|w|^2 / |sum w|^2`
(`expected_sidelobe_floor_db`, with `channel_errors` to draw them). A low-sidelobe taper
is only as good as the channel matching.

**Mutual coupling**: neighbouring elements leak into each other, so the array measures
`M a(theta)` (`mutual_coupling_matrix`, banded Toeplitz). Weights `M^-H w` undo it
exactly: `(M^-H w)^H M a = w^H a`.

*Tests (64 elements, -50 dB Chebyshev, 400 trials):* the measured mean far-sidelobe level
vs the prediction is -39.16 / -39.18 dB (5 %, 3 degrees), -46.85 / -46.89 dB
(2 %, 1 degree) and -33.26 / -33.27 dB (10 %, 6 degrees). Coupling of
`0.3 e^{-j}` and `0.1` raises a -40 dB Chebyshev design to -37.86 dB. Compensation
restores -40.00 dB.

## API summary

| group | functions |
|---|---|
| patterns | `steering_weights`, `beam_pattern`, `pattern_db`, `peak_sidelobe_db`, `half_power_beamwidth_deg`, `beamwidth_formula_deg`, `directivity`, `directivity_db` |
| tapers, nulls | `taper`, `taylor_distribution`, `constrained_least_change`, `null_weights` |
| adaptive | `mvdr_weights`, `lcmv_weights`, `blocking_matrix`, `gsc_weights` (`GSC`), `smi_weights`, `sinr`, `optimum_sinr` |
| theory | `rmb_mean_loss`, `rmb_cdf`, `snapshots_for_loss`, `lsmi_mean_loss`, `loaded_null_depth_db`, `cox_mismatch_sinr` |
| robust | `robust_capon_weights`, `eigenspace_weights` |
| sidelobe canceller | `slc_weights`, `slc_output`, `slc_residual_power`, `slc_cancellation_ratio`, `slc_mean_residual_factor` |
| geometry | `ula_positions`, `ura_positions`, `uca_positions`, `nested_array`, `coprime_array`, `minimum_redundancy_array`, `difference_coarray`, `contiguous_lag_extent`, `mimo_virtual_positions`, `grating_lobe_angles`, `max_spacing_no_grating` |
| wideband | `squint_angle_deg`, `max_squint_deg` |
| errors | `channel_errors`, `expected_sidelobe_floor_db`, `mutual_coupling_matrix` |
| radar data | `apply_beamformer`, `estimate_interference_covariance`, `whiten`, `interference_projector`, `adaptive_angle`, `beamform_stage` (`BeamformResult`), `DirectionalNoise` |

## References

* H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002 (patterns, MVDR, LCMV, GSC, loading).
* R. A. Monzingo, R. L. Haupt, T. W. Miller, *Introduction to Adaptive Arrays*, 2nd ed., SciTech, 2011 (sidelobe canceller, SMI).
* R. J. Mailloux, *Phased Array Antenna Handbook*, 3rd ed., Artech House, 2017 (tapers, grating lobes, squint, errors).
* J. Li, P. Stoica (eds.), *Robust Adaptive Beamforming*, Wiley, 2006; J. Li, P. Stoica, Z. Wang, "On robust Capon beamforming and diagonal loading", IEEE Trans. SP 51(7), 2003.
* I. S. Reed, J. D. Mallett, L. E. Brennan, "Rapid convergence rate in adaptive arrays", IEEE Trans. AES 10(6), 1974.
* H. Cox, "Resolving power and sensitivity to mismatch of optimum array processors", JASA 54(3), 1973.
* B. D. Carlson, "Covariance matrix estimation errors and diagonal loading in adaptive arrays", IEEE Trans. AES 24(4), 1988.
* L. J. Griffiths, C. W. Jim, "An alternative approach to linearly constrained adaptive beamforming", IEEE Trans. AP 30(1), 1982.
* D. D. Feldman, L. J. Griffiths, "A projection approach for robust adaptive beamforming", IEEE Trans. SP 42(4), 1994.
* S. A. Vorobyov, A. B. Gershman, Z.-Q. Luo, "Robust adaptive beamforming using worst-case performance optimization", IEEE Trans. SP 51(2), 2003.
* C. L. Dolph, 1946; T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes", IRE Trans. AP, 1955.
* P. Pal, P. P. Vaidyanathan, "Nested arrays", IEEE Trans. SP 58(8), 2010; "Coprime sampling and the MUSIC algorithm", IEEE DSP Workshop, 2011.
* A. T. Moffet, "Minimum-redundancy linear arrays", IEEE Trans. AP 16(2), 1968.
