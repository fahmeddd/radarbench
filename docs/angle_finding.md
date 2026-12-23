# Angle finding, from first principles

This guide explains how a radar with several receive antennas works out *where*
an echo came from. It starts from the phase of a wave and builds up to the
methods in `radarbench.angle`. It then shows what limits their accuracy (the
Cramér–Rao bound) and where each method breaks. Every code block runs: the
test suite executes this page, including its checks of angle, range and
velocity against the simulated truth.

## 1. Phase across antennas

A far-away target sends back a wave whose crests are straight lines (a *plane
wave*). Line up `N` antennas along a horizontal line, `d` metres apart. If the
wave arrives from azimuth `θ` (0 = straight ahead), it reaches each antenna a
little earlier than the antenna to its left. The extra path between
neighbours is `d sin θ`. One wavelength `λ` of path is one full turn
(2π radians) of phase, so neighbouring antennas differ in phase by

    ψ = 2π d sin(θ) / λ

Antenna `n` sees phase `n ψ`. The list of phases `[1, e^{jψ}, e^{j2ψ}, …]` is
the **steering vector** `a(θ)`. Every angle has its own steering vector, so
finding the angle means finding the steering vector that best matches what
the antennas measured. (Elevation works the same way with antennas stacked
vertically; `angle.array_steering` handles any layout.)

Two consequences follow directly:

* **Spacing.** With `d > λ/2`, two different angles can give the same `ψ`
  modulo 2π, so the array cannot tell them apart. These copies are *grating
  lobes*. `wf.unambiguous_angle_deg` is the limit.
* **Endfire is poor.** Near ±90°, `sin θ` hardly changes with `θ`, so a given
  phase error becomes a large angle error. The accuracy formulas below divide
  by `cos θ`.

```python
import numpy as np
import radarbench as orad
from radarbench import angle

# A 77 GHz automotive-style FMCW radar with 8 receive antennas lambda/2 apart.
wf = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
               sample_rate=10e6, n_samples=256, n_chirps=64, n_rx=8)
a = angle.cfg_steering(wf, 30.0)[0]
psi = np.angle(a[1] / a[0])                      # phase step between neighbours
assert np.isclose(psi, 2 * np.pi * wf.element_spacing * np.sin(np.radians(30)) / wf.wavelength)
print(f"phase step at 30 deg: {np.degrees(psi):.1f} deg per antenna")
print(f"beamwidth lambda/aperture: {wf.angle_resolution_deg:.1f} deg")
```

```text
phase step at 30 deg: 90.0 deg per antenna
beamwidth lambda/aperture: 14.3 deg
```

## 2. Beamscan, and why the aperture limits resolution

The direct approach is to undo each candidate angle's phases and add up the
antennas: `y(θ) = a(θ)^H x`. When `θ` is the true angle, every term lines up
and the sum is large. This is **delay-and-sum beamforming**. Scanning `θ` and
plotting the output power is the **beamscan** (or conventional, Bartlett)
spectrum (`angle.beamscan_spectrum`, method `"beamscan"`; `"bartlett"` is the
same thing applied to one snapshot).

The beamscan output for one source has the shape of the array's beam
pattern: a main lobe whose width is about `λ / (N d)` radians (λ divided by the
aperture). The reason is the same as for an FFT. With `N` samples of a
sinusoid you cannot tell apart two frequencies closer than 1/N cycles per
sample, because over the record their phases separate by less than one turn.
Two targets closer than about one beamwidth make one merged hump. More SNR
does not help, because the hump is the shape of the array, not noise.

```python
g = np.arange(-60, 60.01, 0.25)
rng = np.random.default_rng(0)
def snapshots(th, snr_db, m):
    """m snapshots of uncorrelated sources at angles th, unit noise per antenna."""
    s = (rng.standard_normal((m, len(th))) + 1j * rng.standard_normal((m, len(th)))) / np.sqrt(2)
    n = (rng.standard_normal((m, wf.n_rx)) + 1j * rng.standard_normal((m, wf.n_rx))) / np.sqrt(2)
    return np.sqrt(10 ** (snr_db / 10)) * s @ angle.cfg_steering(wf, th) + n

x = snapshots([-3.5, 3.5], 30, 100)              # 7 deg apart: half a beamwidth
bs = angle.estimate_angles(x, wf, 2, "beamscan", grid_deg=g)
print("beamscan peaks:", np.round(bs, 2))
assert len(bs) == 1                              # unresolved: the two sources merge
```

```text
beamscan peaks: [0.11]
```

## 3. Capon / MVDR, and diagonal loading

Capon's beamformer (MVDR, minimum variance distortionless response) designs a
different set of weights for every look direction. The weights keep a gain of
one toward `θ` and make the total output power as small as possible. Anything
not arriving from `θ` gets suppressed, including a nearby source.
The answer is `w = R⁻¹a / (aᴴR⁻¹a)` and the spectrum is `1 / (aᴴR⁻¹a)`, where
`R` is the covariance of the antenna signals averaged over snapshots.

The weakness is the inverse. With few snapshots, the small (noise) eigenvalues
of the estimated `R` come out too small and random, and `R⁻¹` amplifies them.
With fewer snapshots than antennas, `R` cannot be inverted at all. **Diagonal
loading** adds a constant `δ` to the diagonal. A small `δ` keeps Capon's
sharpness. As `δ → ∞`, Capon turns back into beamscan.
`angle.diagonal_loading` accepts a fraction of the channel power (the
default, `1e-2`), `"auto"` (ten times the noise power, which it estimates
from the eigenvalues) or `("noise", factor)`.

```python
x4 = snapshots([15.0], 20, 4)                    # only 4 snapshots for 8 antennas
r4 = angle.covariance(x4)
print("rank of R with 4 snapshots:", np.linalg.matrix_rank(r4), "of", wf.n_rx)
spec = angle.mvdr_spectrum(r4, angle.cfg_steering(wf, g), loading="auto", n_snapshots=4)
print(f"MVDR (auto loading) peak: {angle.peak_angle(g, spec):.2f} deg (truth 15)")
assert abs(angle.peak_angle(g, spec) - 15) < 0.5
```

```text
rank of R with 4 snapshots: 4 of 8
MVDR (auto loading) peak: 15.08 deg (truth 15)
```

## 4. Subspace methods: beating the beamwidth

Look at the covariance `R` of `K` sources plus white noise on `N > K`
antennas:

    R = A S Aᴴ + σ² I

Here `A` holds the sources' steering vectors as columns. `A S Aᴴ` has rank `K`,
so `R` has `K` large eigenvalues (signal plus noise) and `N − K` equal to `σ²`.
The eigenvectors of those small ones span the **noise subspace**, and it is
exactly perpendicular to every source's steering vector. That is a statement
about geometry, not about the beamwidth. Given enough SNR to estimate the
subspace, it pins the angles down far more finely than `λ / aperture`.

* **MUSIC** (Schmidt 1986): scan `θ` and plot `1 / ‖E_nᴴ a(θ)‖²`. It peaks
  where `a(θ)` is perpendicular to the noise subspace (`"music"`).
* **Root-MUSIC** (Barabell 1983, `angle.root_music`): for a uniform line,
  `a(θ) = [1, z, z², …]` with `z = e^{jψ}`. So `aᴴ E_n E_nᴴ a = 0` is a
  *polynomial* equation in `z`, and its roots near the unit circle give `ψ`
  directly. There is no grid, so there is no grid error.
* **ESPRIT** (Roy & Kailath 1989): the array without its last antenna and the
  array without its first antenna see each source differ only by the phase
  step `e^{jψ}`. Their signal subspaces are therefore rotated copies of each
  other, and the eigenvalues of that rotation are the `e^{jψ}`.
  **Unitary ESPRIT** (Haardt & Nossek 1995, `angle.unitary_esprit`) does the
  same in real arithmetic after forward–backward averaging. It has a 2-D form
  for rectangular grids that pairs each azimuth with its elevation
  (`angle.unitary_esprit_2d`).

```python
for m in ("music", "root_music", "esprit", "unitary_esprit"):
    est = angle.estimate_angles(x, wf, 2, m, grid_deg=g)
    print(f"{m:15s} {np.round(est, 2)}")
    assert np.allclose(est, [-3.5, 3.5], atol=0.5)
```

```text
music           [-3.5  3.5]
root_music      [-3.5  3.5]
esprit          [-3.5   3.51]
unitary_esprit  [-3.51  3.51]
```

### When subspace methods fail

1. **Low SNR or few snapshots (the threshold effect).** Below a threshold SNR,
   noise eigenvectors swap places with signal ones and the estimates jump to
   random angles. The test suite measures this: at a separation of 0.3
   beamwidths, root-MUSIC resolves the pair in about half the trials at 0 dB
   and in every trial at 10 dB.
2. **Wrong source count.** MUSIC and ESPRIT need `K`, and `angle.estimate_n_sources`
   (MDL) estimates it. Too small merges sources; too large adds spurious ones.
3. **Coherent sources.** Two scatterers lit by the same pulse, or a target and
   its ground bounce, have a fixed phase relationship. Together they look like
   *one* source with a strange steering vector, `R` keeps only one signal
   eigenvalue, and MUSIC returns a wrong angle. **Spatial smoothing** (Shan,
   Wax & Kailath 1985; `angle.spatial_smoothing`, `smoothing=True`) averages
   the covariances of overlapping sub-arrays. Each shift gives each source a
   *different* phase ramp, which decorrelates them, at the cost of a smaller
   effective aperture.
4. **Calibration errors.** Every method assumes the steering vectors are
   exactly right. Unequal channel gains or phases (see
   `radarbench.calibration`) hurt the high-resolution methods most. Real
   example: on a TI AWR1843 board two of the four receivers sit about 18° off
   in phase. All nine methods still put a walking person within 2–3° of the
   camera, but ESPRIT, which uses only the phase step between neighbouring
   antennas, lands about 1° further off than the rest. A phase calibration fitted
   on one recording (`estimate_calibration` with the camera's angle for each
   snapshot) and applied to another closes that gap from 0.73° to 0.10°. See
   [RadarBench on real data](validation.md).

```python
s = (rng.standard_normal((100, 1)) + 1j * rng.standard_normal((100, 1))) * 10
xc = s * np.array([1, np.exp(1j * 1.1)]) @ angle.cfg_steering(wf, [-4.0, 3.0])
xc = xc + (rng.standard_normal((100, 8)) + 1j * rng.standard_normal((100, 8))) / np.sqrt(2)
plain = angle.estimate_angles(xc, wf, 2, "root_music")
smooth = angle.estimate_angles(xc, wf, 2, "root_music", smoothing=True)
print("coherent pair, no smoothing:", np.round(plain, 2), " with smoothing:", np.round(smooth, 2))
assert np.allclose(smooth, [-4, 3], atol=0.5)
```

```text
coherent pair, no smoothing: [-9.62  7.82]  with smoothing: [-4.03  2.94]
```

## 5. IAA: super-resolution from one snapshot

Covariance methods need many snapshots. A radar often has only **one**: the
channel vector at a detected range-Doppler cell. The **iterative adaptive
approach** (Yardibi et al. 2010, `angle.iaa_spectrum`, method `"iaa"`) builds
the covariance from its own estimate of the scene instead,
`R = Σ_k P_k a_k a_kᴴ` summed over a full grid of directions. It then
re-estimates each direction's power with a Capon-like fit and repeats. Each
pass removes some of the strong sources' sidelobes that smeared over weak
ones. IAA needs no source count and copes with coherent sources.

IAA's peaks for sources closer than a beamwidth are pulled slightly toward each
other. `refine=True` follows it with a joint maximum-likelihood search
(`angle.ml_refine`, alternating projection then Newton steps), which removes
that bias.

```python
a2 = angle.cfg_steering(wf, [-3.5, 3.5])
x1 = 30 * np.array([1, np.exp(1j * 2.0)]) @ a2     # ONE snapshot, ~30 dB per antenna
x1 = x1 + (rng.standard_normal(8) + 1j * rng.standard_normal(8)) / np.sqrt(2)
g_full = np.arange(-90, 90.01, 0.25)               # IAA must see the whole field of view
print("beamscan:", np.round(angle.estimate_angles(x1, wf, 2, "beamscan", grid_deg=g_full), 2))  # biased, if split at all
iaa = angle.estimate_angles(x1, wf, 2, "iaa", grid_deg=g_full, refine=True)
print("IAA + ML:", np.round(iaa, 2))
assert np.allclose(iaa, [-3.5, 3.5], atol=0.5)
```

```text
beamscan: [-9.63  9.62]
IAA + ML: [-3.38  3.23]
```

### When two close objects come out as one peak: split starts

On real data a pair closer than a beamwidth often shows up in IAA or MUSIC as **one** peak in the
middle of the two, plus a second, spurious peak somewhere else (noise or a sidelobe). The ML
search only looks near where it starts (it is a *local* search: it walks downhill from its
starting guess), so started from that answer it keeps the spurious angle and never finds the
pair.

So `refine=True` also tries **split starts**: for each peak, it guesses that the peak might be a
merged pair and starts from two angles a quarter beamwidth either side of it (dropping the answer
that explains the least). Every start is refined, and the winner is the one whose angles leave
the least received power unexplained (`angle.ml_residual`, the maximum-likelihood cost). That is
a fair contest: when the second source really is far away, its start explains more and still
wins.

On real recordings of two people or cyclists closer than a beamwidth (TI AWR1843, camera truth),
split starts took IAA + ML from 11 % to 64 % of pairs with both angles within 3°. That needs a
channel phase calibration and snapshots from 27 range-Doppler cells around the detection; with the
pipeline's default 3 × 3 cells it reaches 35 %. This part is still beta: see
[RadarBench on real data](validation/09_two_objects_closer_than_a_beamwidth.md#9-two-objects-closer-than-a-beamwidth-ti-awr1843-camera-truth).

## 6. The Cramér–Rao bound: the best anyone can do

Noise moves the measured phases, and a phase error becomes an angle error.
The **Cramér–Rao bound** (CRB) is the smallest variance that *any* unbiased
estimator can reach. For one source on a uniform line, with `M` snapshots and
per-antenna SNR `S`:

    var(θ) ≥ 6 / ( M · S · N(N² − 1) · (2π d cos θ / λ)² )

It falls with SNR and snapshots, and as `N³` with the number of antennas
(more antennas, spread wider). `angle.crb_angle_deg` evaluates the general
multi-source matrix form (Stoica & Nehorai 1989, 1990). Its *deterministic*
model treats the source waveforms as fixed unknowns; the *stochastic* model
treats them as Gaussian random. A second source close by "explains away"
part of the phase slope, which is why the bound grows as sources approach.

Here **SNR** always means per antenna, per snapshot (source power over noise
power). `angle.rmse_vs_crb` runs a Monte Carlo of an estimator and returns its
RMSE beside the bound.

```python
est = lambda X: angle.estimate_angles(X, wf, 1, "root_music")
for snr in (-10, 0, 20):
    rmse, crb, _ = angle.rmse_vs_crb(est, wf, [20.0], snr, 16, 100, rng=1)
    print(f"SNR {snr:4d} dB: RMSE {rmse[0]:.3f} deg, CRB {crb[0]:.3f} deg, ratio {rmse[0] / crb[0]:.2f}")
assert rmse[0] / crb[0] < 1.15          # at high SNR root-MUSIC sits on the bound
```

```text
SNR  -10 dB: RMSE 27.469 deg, CRB 1.756 deg, ratio 15.64
SNR    0 dB: RMSE 0.645 deg, CRB 0.555 deg, ratio 1.16
SNR   20 dB: RMSE 0.058 deg, CRB 0.056 deg, ratio 1.05
```

Measured efficiencies (8 antennas, one source, 16 snapshots, 20 dB): root-MUSIC,
MUSIC + ML and IAA + ML come within 3 % of the CRB. LS-ESPRIT and unitary
ESPRIT plateau near 1.3× the CRB, a known cost of using only the one-element
shift. Their advantage is speed: no search at all.

## 7. In the pipeline: angle, range and velocity together

Every method is a named angle stage of `RadarPipeline`: `"bartlett"`,
`"beamscan"`, `"mvdr"`, `"music"`, `"fft"`, `"iaa"`, `"root_music"`,
`"esprit"` and `"unitary_esprit"`. The stage gets the detected cell plus its
3×3 range-Doppler neighbours as snapshots. `angle.angle_stage(method, ...)`
builds a stage with your own options, for example Capon with automatic
loading. On a 2-D array the stage returns azimuth and elevation (gridless
methods use 2-D unitary ESPRIT on a full grid, MUSIC otherwise).

```python
targets = [orad.Target(12.0, 4.0, 17.0, snr_db=0), orad.Target(25.0, -6.0, -31.0, snr_db=-3)]
raw = orad.simulate_frame(wf, targets, rng=5)
truth = [t.at(wf.dwell_time / 2) for t in targets]          # truth at mid-dwell
for method in ("iaa", "root_music", angle.angle_stage("mvdr", loading="auto")):
    res = orad.RadarPipeline(wf, orad.PipelineSettings(angle_method=method)).process(raw)
    for m in orad.match_detections(res.detections, truth, wf.range_resolution, wf.velocity_resolution):
        name = method if isinstance(method, str) else "mvdr(auto)"
        print(f"{name:10s} range err {m.range_error:+.3f} m, velocity err {m.velocity_error:+.3f} m/s, "
              f"angle err {m.angle_error_deg:+.2f} deg")
        assert abs(m.range_error) < 0.1 * wf.range_resolution
        assert abs(m.velocity_error) < 0.1 * wf.velocity_resolution    # Doppler vs truth
        assert abs(m.angle_error_deg) < 0.5
```

```text
iaa        range err -0.004 m, velocity err -0.007 m/s, angle err -0.03 deg
iaa        range err +0.002 m, velocity err +0.006 m/s, angle err +0.05 deg
root_music range err -0.004 m, velocity err -0.007 m/s, angle err -0.03 deg
root_music range err +0.002 m, velocity err +0.006 m/s, angle err +0.05 deg
mvdr(auto) range err -0.004 m, velocity err -0.007 m/s, angle err +0.02 deg
mvdr(auto) range err +0.002 m, velocity err +0.006 m/s, angle err +0.08 deg
```

## 8. Methods ported from other libraries

RadarBench also carries faithful ports of published open-source direction-finding code, each
checked against its library's own output (to 1e-9 on spectra and 1e-6° on angles; see
[section 11 of the real-data page](validation.md)). They are opt-in through
`estimate_angles(..., method=...)` and work on uniform linear arrays:

| `method=` | from | what it does |
|---|---|---|
| `"doatools_bartlett"`, `"doatools_mvdr"`, `"doatools_music"` | doatools.py (MIT) | the same spectra as above, with doatools' peak picking |
| `"min_norm"` | doatools.py | MUSIC using one special noise vector (first element 1, smallest length): fewer false peaks |
| `"doatools_root_music"` | doatools.py | root-MUSIC (agrees with RadarBench's `"root_music"` to the last bit on the TI data) |
| `"doatools_esprit"`, `"esprit_tls"` | doatools.py | ESPRIT with row weights, least squares or total least squares |
| `"cml"`, `"aml"`, `"wsf"` | doatools.py | maximum likelihood (deterministic, stochastic) and weighted subspace fitting: search the angles directly, started from root-MUSIC |
| `"clean_sc"` | Acoular (BSD-3) | CLEAN-SC: peel off the strongest source and everything coherent with it, repeat |
| `"srp_phat"` | pyroomacoustics (MIT) | beamscan after keeping only each antenna's phase |

**Two of them lean on one end of the array.** `"min_norm"` fixes the weight of the *first* antenna to 1, and least-squares ESPRIT (`"doatools_esprit"`, `"esprit"`)
puts all the error on one of its two halves. So with two or more objects their answers can change when the same antennas are listed from the other end.
Neither order is better on average, but on one board, with unequal channel strengths, the difference for Min-Norm can be large
([section 18 of the real-data page](validation/18_left_and_right.md#why-reading-a-line-of-antennas-from-the-other-end-changes-some-methods)).

`radarbench.angle_doatools` also holds doatools' Cramér–Rao bounds; RadarBench's own
`crb_angle_deg` (an independent derivation) agrees with them to 1e-9.

**A weak object next to a strong one.** A uniform array's first sidelobe is 13 dB below its main
beam, so an object 18 dB weaker, 22° away, sits among the strong one's sidelobes. Beamscan still
finds two peaks, but the weak one is pulled about a degree off; the subspace and
maximum-likelihood methods place it correctly.

```python
rng = np.random.default_rng(4)
a = angle.cfg_steering(wf, [0.0, 22.0])
s = (rng.standard_normal((64, 2)) + 1j * rng.standard_normal((64, 2))) / np.sqrt(2)
s *= np.sqrt(10 ** (np.array([30.0, 12.0]) / 10))            # 30 dB and 12 dB per antenna
x = s @ a + (rng.standard_normal((64, 8)) + 1j * rng.standard_normal((64, 8))) / np.sqrt(2)
for m in ("beamscan", "wsf", "min_norm", "doatools_esprit"):
    est = angle.estimate_angles(x, wf, 2, m)
    print(f"{m:16s} {np.round(est, 2)}")
assert abs(angle.estimate_angles(x, wf, 2, "wsf")[1] - 22.0) < 0.3
assert abs(angle.estimate_angles(x, wf, 2, "beamscan")[1] - 22.0) > 0.5
```

```text
beamscan         [-0.   21.13]
wsf              [ 0.   22.07]
min_norm         [-0.  22.2]
doatools_esprit  [ 0.   22.06]
```

**One fix to doatools.** doatools' default ESPRIT (row weights on) multiplies two in-place views
of the same matrix, so each row ends up weighted by a product of neighbouring weights; the two
sub-arrays no longer differ by a pure phase shift, and the angles come out wrong even at high SNR. The port weights copies; without row weights it matches doatools bit for
bit. (`tests/test_angle_ports.py::test_doatools_esprit_row_weight_fix` shows both.)

**On real data** (TI AWR1843, camera truth, section 11): none of the ports beat RadarBench's
default, root-MUSIC, on single objects or on two people closer than a beamwidth, so the default
did not change.

## Which method when?

| situation | method |
|---|---|
| robust default, one target per cell | `bartlett` / `beamscan` / `fft` |
| interference to null, many snapshots | `mvdr` (loading `"auto"` with few snapshots) |
| close sources, many snapshots, uniform line | `root_music` (most accurate), `unitary_esprit` (fastest) |
| coherent sources (multipath) | any subspace method with `smoothing=True`; `unitary_esprit` handles a pair as-is |
| one snapshot, close sources, any geometry | `iaa` (with `refine=True` for accuracy and to split a merged pair) |
| 2-D rectangular array | `unitary_esprit` (paired az/el), `iaa`, `music` |
| a weak object near a strong one, many snapshots | `wsf`, `aml`, `cml` (ported from doatools), `root_music` |

References: H. L. Van Trees, *Optimum Array Processing*, Wiley 2002;
A. J. Barabell 1983; M. Haardt & J. A. Nossek 1995; M. D. Zoltowski, M. Haardt
& C. P. Mathews 1996; T. Yardibi et al. 2010; T.-J. Shan, M. Wax & T. Kailath
1985; P. Stoica & A. Nehorai 1989, 1990; I. Ziskind & M. Wax 1988; B. D.
Carlson 1988. The full citations are on the [references](references.md) page.
