# RadarBench theory notes

Each section derives what a module does, starting from what the radar
physically does. Module names are in brackets. New to radar? Start with the
[tutorials](tutorials/01_first_frame.md), which build the same ideas step by step.

---

## 1. The common structure of coherent radars (`waveforms.base`)

All coherent radars repeat a transmission every interval `T` (the PRI, chirp
period, or — for CW — one sample). An echo from range R arrives after
`τ = 2R/c`. The received signal for repetition m therefore depends on two
times: *fast time* within the repetition (how long after transmission) and
*slow time* `mT` (which repetition).

Range comes from fast time. Velocity comes from slow time: the carrier phase of
an echo is `−2π fc τ`, and as the target moves `τ` changes by `2vT/c` per
repetition, so the phase steps by

```
Δφ = −4π v T / λ
```

A constant phase step is a tone in slow time at `f_D = −2v/λ` (negative for a
receding target in this convention). An FFT across repetitions measures it:

```
Δv = λ / (2 M T)        v_max = λ / (4 T)
```

### One phase convention for every receiver

A pulsed receiver outputs the echo itself, `s(t−τ)·exp(−j2π fc τ)`. An FMCW
mixer outputs `Tx · conj(Rx)`, whose phase has the opposite sign. Each
waveform's `range_compress` returns data with the pulsed sign (FMCW conjugates
its FFT output, which does not move any range bin). After that, steering
vectors, Doppler ordering and velocity signs are identical for every radar, and
`doppler_process` flips the Doppler axis so velocity ascends with bin index.

---

## 2. Pulsed radar and pulse compression (`waveforms.pulsed`)

A plain pulse of length T resolves `c·T/2` and carries energy `P·T`. Short
pulses resolve well but carry little energy. Pulse compression gets both:
modulate a long pulse so it has bandwidth B, then correlate the echo with the
transmitted pulse — the **matched filter**

```
y(t) = ∫ r(u) s*(u − t) du
```

The output peaks at the echo delay with width about `1/B`, so resolution is
`c/2B`. Signal adds coherently across the pulse's N samples (amplitude × N)
while noise adds in power (× N), so SNR improves by N ≈ T·fs.

- **LFM** pulse: phase `π k t²`, sweeping B = kT. Doppler only slides the peak
  slightly (range–Doppler coupling). Sidelobes about −13 dB; tapering the
  reference with a Hann window lowers them at ~1–2 dB SNR cost.
- **Phase-coded** pulse: N chips of length t_c, each with a phase from a code.
  B ≈ 1/t_c. Barker codes have peak sidelobes of exactly 1/N (−22.3 dB for 13).

**Blind range.** The receiver is off while transmitting, so echoes that start
before the pulse ends are partly lost: at range R < c·T/2 only a fraction
`1 − 2R/(cT)` of the pulse is received ("eclipsing").

**Range ambiguity.** An echo from pulse j arrives at `jT + τ`. If τ > T it lands
in a later listening window and looks like range `c(τ − kT)/2`: it folds back
by `c·T/2`. High PRF → unambiguous velocity, ambiguous range; low PRF → the
reverse.

The simulator places each pulse at its exact fractional delay with a
band-limited (FFT) shift — as a DAC-generated pulse looks after the receiver's
anti-alias filter — so the matched-filter peak falls at the true range rather
than snapping to a sample.

---

## 3. FMCW (`waveforms.fmcw`)

Transmit phase `φ(t) = 2π(fc t + S t²/2)`. The mixer output is

```
φ(t) − φ(t − τ) = 2π (fc τ + S τ t − S τ²/2)
```

The term `S τ t` is a tone at the beat frequency `f_b = 2SR/c`, so an FFT of a
chirp's samples is a range profile. An FFT over N samples at rate fs resolves
`fs/N` in frequency, i.e. `c/(2 B_sampled)` in range. The maximum range is the
beat frequency the ADC can hold: fs (I/Q) or fs/2 (real).

Velocity and angle use the wavelength at the **centre of the sampled sweep**,
`FMCW.centre_frequency = fc + B_sampled/2`, not the start frequency `fc`
(section 19 explains why).

---

## 4. CW Doppler (`waveforms.cw`)

A steady tone has nothing to time, so there is no range. The baseband echo is
`exp(−j2π fc τ(t))`, a tone at the Doppler frequency. Treating every ADC sample
as one repetition (`T = 1/fs`) makes the data cube `(n_rx, n_samples, 1)`, and
the shared Doppler, CFAR and angle code runs unchanged:
`Δv = λ/(2 T_dwell)`, `v_max = λ fs / 4`.

---

## 5. Static clutter removal (`processing`)

Stationary returns are identical in every repetition, so subtracting the mean
repetition removes them. A plain mean also contains a sliver of every *moving*
target (its rectangular-window spectrum at zero Doppler); subtracting it plants
a ghost of that target at v = 0. Subtracting the **window-weighted** mean
`Σ w_m x_m / Σ w_m` makes the windowed Doppler FFT exactly zero at v = 0 while
moving targets are essentially untouched. For a bin-centred tone at bin k, the
response at its own bin is `(1 − |W(k)|²/W(0)²)²`, where W is the window's DFT;
`clutter_notch_bins` uses this to list the suppressed bins so CFAR can leave
them out of its noise estimate.

---

## 6. CFAR detection (`cfar`)

Noise power in one FFT bin is exponential; summing over K receivers gives a
Gamma(K) distribution. CFAR sets the threshold `α·s` from a local noise
estimate s. Since s is random, the false-alarm rate is an average:

```
Pfa(α) = E_s[ Q(K, α s) ],     Q(K, z) = e^(−z) Σ_{i<K} zⁱ/i!
```

For cell averaging this has a closed form (with β = α/N, M = NK):
`Pfa = Σ_{i<K} C(M+i−1, i) βⁱ/(1+β)^(M+i)`, reducing to `(1+α/N)^(−N)` for
K = 1. For ordered-statistic, greatest-of and smallest-of, the expectation is
evaluated by averaging over simulated values of s, which stays accurate at very
small Pfa because the rare event itself is never sampled. Windowed FFT bins are
slightly correlated, which raises the real Pfa by ~10–40 % in tests.

---

## 7. Angle of arrival with any array (`angle`)

An element at horizontal/vertical position `(h, v)` receives a plane wave from
azimuth az, elevation el earlier by `h sin(az) cos(el) + v sin(el)`, a phase of
`2π/λ` times that. The steering vector collects those phases.

- Bartlett: `P = |aᴴx|²/N`, resolution ≈ λ/aperture.
- MVDR: `P = 1/(aᴴR⁻¹a)`, sharper but needs a covariance from several
  snapshots and diagonal loading.
- A horizontal line of elements measures only azimuth; vertical extent adds
  elevation. `estimate_az_el` searches a coarse 2-D grid, then refines each
  angle with a parabolic fit.
- Spacing above λ/2 creates grating lobes (`unambiguous_angle_deg`).

---

## 8. Point clouds (`pointcloud`)

Range, azimuth and elevation give a position:
`x = R cos(el) sin(az)`, `y = R cos(el) cos(az)`, `z = R sin(el)`; each point
also carries radial velocity and SNR.

**DBSCAN** groups points: a point is *core* if at least `min_samples` points lie
within `eps` of it; clusters grow outward through core points; the rest is
noise. Distance includes velocity (`velocity_weight` m per m/s), so two objects
side by side but moving differently stay separate. Cluster centroids are
SNR-weighted and can be fed to the tracker as single detections.

`ti_style.ti_style_points` is a second, opt-in chain that detects points the way TI documents for its own radars;
[section 15 of the real-data page](validation.md) compares the two step by step.

`points3d.points_3d` is for a radar that itself moves past a static scene. It removes nothing for standing still, and
splits each range-Doppler cell into up to two reflectors, re-fitting each with the other removed (RELAX). A reflector is kept if its power
stands out from the noise and from what the fit leaves unexplained. Sections 17, 19 and 21 of the same page test it against a lidar.

---

## 9. Micro-Doppler (`microdoppler`)

A part moving relative to the body adds its own Doppler:
`v_part(t) = v_body + d/dt[line-of-sight displacement]`.

- **Rotor blade** point at radius r: displacement `r cos(2π f_r t + φ) cos(look)`,
  so velocity sweeps ±`2π f_r r` (the tip speed). The coherent sum over a blade
  is strongest when the blade is perpendicular to the line of sight, producing
  **blade flashes** at `n_blades × f_r` per rotor (`2 × n_blades × f_r` for an odd number of blades).
- **Blades, wings and limbs as segments.** Each is a straight part whose points
  move by `r·g(t)`. Integrating the echo over the part gives the exact result
  `W·exp(−j4π r_mid g/λ)·sinc(2Wg/λ)`, so no string of discrete points (and no
  wavelength-dependent sampling error) is needed.
- **Wings** flap at the wingbeat frequency (Pennycuick's law, see
  references.md). Wing energy peaks twice per beat, so the measured cadence is
  about twice the wingbeat.
- **Legs and arms** swing like pendulums at the gait rate; leg-swing cadence is
  about twice the stride rate.

A **spectrogram** (short-time FFT over slow time at the target's range bin)
shows velocity vs. time. Window length trades velocity resolution
`λ/(2 L T)` against time resolution: ~20 ms shows the averaged rotor band;
~1 ms is needed to separate individual blade flashes.

**Features** summarise the spectrogram physically: body speed, centroid wobble,
occupied Doppler spread (bins 10 dB above the noise mean, which noise crosses
with probability e⁻¹⁰), fraction of energy beyond 3 and 10 m/s from the body
(computed from unclipped noise-subtracted power so thin rotor energy is not
buried by noise bias), spectral entropy, cadence (dominant frequency of
micro-Doppler energy over time) and sideband symmetry.

**Classifiers**: multinomial logistic regression (softmax with L2) and Gaussian
naive Bayes, both on standardised features. Train them on labelled real
recordings (`datasets.FeatureSet`) before relying on them.

---

## 10. Radar equation and processing gain (`budget`)

```
Pr = Pt Gt Gr λ² σ / ((4π)³ R⁴ L)        Pn = k T0 F B_n
```

`Pt` is peak power (for pulsed radar, average power = peak × duty cycle). Total
processing gain = range-compression gain (FFT length for FMCW, pulse samples
for pulsed, 1 for CW) × repetitions × receivers, minus window losses.
Albersheim's equation gives the SNR needed for a given Pd and Pfa.

---

## 11. Tracking (`tracking`)

Extended Kalman filter, state `[x, y, vx, vy]`, constant velocity with white
acceleration noise. Measurements are range, azimuth and radial velocity
`(x vx + y vy)/r`; the radial-velocity Jacobian also couples to position, which
is how the filter learns cross-range velocity as the bearing changes. Gating
uses the Mahalanobis distance (11.34 ≈ 99 % for 3 dimensions); the covariance
update uses the Joseph form.


---

## 12. MTI cancellers (`processing.mti_filter`)

Subtracting consecutive echoes cancels anything that did not move. A two-pulse
canceller `y[m] = x[m] − x[m−1]` has power gain `|2 sin(π f_D T)|²`: zero at
v = 0 and at every multiple of `λ/(2T)` (**blind speeds**), largest halfway.
Cascading n of them (binomial weights) deepens and widens the notch.

## 13. Subspace direction finding (`angle`)

With K sources and N elements, the covariance has K large eigenvalues; the
eigenvectors of the N − K small ones (the noise subspace) are orthogonal to
every source steering vector. **MUSIC** plots `1/‖E_nᴴ a(θ)‖²`, which peaks
sharply at the sources regardless of beamwidth. **ESPRIT** uses the shift
between two overlapping sub-arrays: their signal subspaces differ by a rotation
with eigenvalues `exp(j2π d sin θ/λ)`, giving angles without a search. **MDL**
picks K by trading how noise-like the smallest eigenvalues are against model
size. Forward–backward averaging `(R + J R* J)/2` helps with coherent sources.

## 14. TDM-MIMO (`waveforms.mimo`)

Path length is transmitter → target → receiver, so a (TX at p_t, RX at p_r)
pair acts like one receiver at `p_t + p_r`. Transmitters spaced by one receive
aperture produce a gap-free virtual array of N_tx·N_rx elements. Taking turns
costs a factor N_tx in maximum velocity, and TX t fires `t·T_c` later than TX 0,
adding phase `−4π v t T_c/λ` that is removed per Doppler bin after the Doppler
FFT.

## 15. Ambiguities (`ambiguity`)

Velocity is measured modulo `λ/(2T)` and pulsed range modulo `cT/2`. With two
or more different T the true value is the one consistent with all folded
readings (Chinese remainder idea); `unwrap` searches the candidates directly.
The **ambiguity function** `|χ(τ, f_D)| = |∫ s(t) s*(t−τ) e^{j2π f_D t} dt|` is the
matched filter's response to a delay and Doppler mismatch; its width along τ is
the range resolution (≈1/B).

## 16. Channel calibration (`calibration`)

Hardware adds a gain and phase per channel that mimics an angle shift. A
reference target at a known angle should produce the steering vector a; the
ratio `c = a/x` (normalised) corrects each channel. Apply it to processed data,
because some receivers (FMCW) conjugate during range compression.

## 17. SAR backprojection (`sar`)

Moving the radar along a rail and recording at positions x_p, a point at (x, y)
appears at range `R_p = √((x − x_p)² + y²)` with phase `−4πR_p/λ`. For each pixel,
read every range profile at R_p, undo that phase and sum: real scatterers add
in phase only at their own pixel. Cross-range resolution is `λR/(2L)` for a rail
of length L; positions should be ≤ λ/4 apart to avoid grating lobes. For FMCW,
the small residual video phase `π S τ²` is also removed.

## 18. The MIT coffee-can radar (`coffeecan`)

A 2.4 GHz radar recorded through a sound card: left channel = sync (high during
each 20 ms up-ramp), right channel = video. Doppler mode is CW: an FFT of each
block gives speed `f λ/2` (no direction, one real channel). Ranging mode cuts
the video at each rising sync edge into dechirped ramps, subtracts the previous
ramp (2-pulse canceller, blind near 1.56 m/s at a 40 ms ramp period) and FFTs:
range `R = f_b c/(2S)`. A receding target also shifts its beat by `2v/λ`
(range–Doppler coupling, ≈0.5 m per m/s here). SAR mode averages the ramps at
each rail stop (stops are separated by blanked sync) and backprojects.

## 19. Which frequency sets the velocity in FMCW?

Velocity comes from the phase step of an echo between consecutive chirps,
`Δφ = 4π v T_c / λ`. But an FMCW chirp has no single wavelength: during the
part the ADC samples, its frequency runs from `fc` (first sample) to
`fc + B_s`, where `B_s = S·N/fs` is the sampled bandwidth. Which `λ` belongs
in the formula?

**Derivation.** The mixer output for chirp m, sample n (time `t_n` within the
chirp) has phase `2π f(t_n) τ_m` to first order, where `f(t_n) = fc + S t_n`
is the instantaneous transmitted frequency and `τ_m = 2(R + v m T_c)/c` the
delay. From one chirp to the next, `τ` grows by `2 v T_c / c`, so the phase of
*sample n* steps by

```
Δφ_n = 2π f(t_n) · 2 v T_c / c = 4π v T_c f(t_n) / c
```

Every sample steps at its own frequency. The range FFT is a weighted sum over
the samples; near the target's range bin, all samples add almost in phase, so
the peak's phase is (for a symmetric window, to first order in the small
spread) the average of the per-sample phases. Its step from chirp to chirp is
therefore `Δφ_n` averaged over n, i.e. evaluated at the **mean** frequency of
the sampled sweep:

```
Δφ_peak = 4π v T_c f_centre / c,     f_centre = fc + B_s / 2
```

So velocity must use `λ = c / f_centre`. Using `c / fc` instead overestimates
every speed by the factor `f_centre / fc = 1 + B_s / (2 fc)`:

| radar | fc | sampled B | error using fc |
|---|---|---|---|
| 77 GHz automotive (tutorial 1) | 77 GHz | 0.77 GHz | +0.5 % |
| 60 GHz wide sweep | 60 GHz | 4 GHz | +3.3 % |
| 2.4 GHz coffee-can radar | 2.402 GHz | 0.093 GHz | +1.9 % |

The error is a fixed scale factor, so it never averages away and it grows with
speed: at 30 m/s, 3.3 % is 1 m/s, several Doppler bins for a long dwell.
Tutorial 1 (section 6) measures it on a simulated 60 GHz radar.

**Angle** uses the same centre wavelength, for the same reason: the phase
difference between antennas, `2π d sin θ · f / c`, is also averaged over the
sweep by the range FFT. The **physical** antenna spacing `d` is fixed when the
board is made, usually λ/2 at a design frequency; RadarBench keeps the spacing
you give it and only changes the wavelength used to interpret phases.

**What stays at `fc`:** the waveform's `fc` parameter is still the frequency at
the first ADC sample (for a TI board the adapter computes it from `profileCfg` as
start frequency + slope × ADC start time), and range is unaffected: it depends
only on the slope `S`.

