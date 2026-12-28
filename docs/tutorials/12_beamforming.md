# Tutorial 12: beamforming, and how to hear past another radar

!!! warning "Beta"
    Checked so far: Nulls, gains and the Reed-Mallett-Brennan rule match theory in simulation. December 2026 search for a reference: doatools.py, Acoular and pyroomacoustics have no adaptive nulling to compare with on radar data (CLEAN-SC, now ported, is source mapping, not nulling), and no public array recording with a known interferer was found. Not yet proven: A real array recording with a known interferer or target directions, or a published reference implementation of the adaptive beamformers to compare against. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/12_beamforming.ipynb)

**What you will learn:** what a beam really is (a weighted sum of the receive
channels); how wide it is and why widely spaced elements make false copies of it
(grating lobes); how a taper buys low sidelobes; how to put a null on a known
direction; how an *adaptive* beamformer finds and nulls an interferer it was never
told about, and how many snapshots it needs; and finally a target hidden under a
strong interfering source, recovered by adaptive beamforming *before* detection,
with its **range and velocity** checked against the truth. Last, why a beam
steered by phase shifters drifts across a wide chirp (beam squint).

**Before you start:** [Tutorial 2](02_range_doppler_cfar.md) (range-Doppler maps
and CFAR) and [Tutorial 3](03_angle_point_clouds.md) (steering vectors and angle
finding). Background: the [beamforming guide](../beamforming.md).

---

## 1. A beam is a weighted sum

Every receive element hears the same echo, but a wave arriving from angle `theta`
reaches element `n` a little earlier or later, so each element sees it with a
different phase. The list of those phases is the **steering vector** `a(theta)`.

A **beamformer** multiplies each channel by a complex weight `w_n` and adds them:
`y = sum conj(w_n) x_n = w^H x`. Choose `w = a(theta0)` and every phase from
`theta0` is undone before the sum, so that direction adds up perfectly (gain `N`,
the number of elements) while other directions partly cancel. Plotting the output
power for a unit wave from every angle gives the **beam pattern**.

How wide is the beam? Half power is reached about `0.886 lambda / (N d cos theta0)`
radians apart: a longer array (`N d`) makes a narrower beam, and a beam steered
away from straight ahead (`theta0`) is wider, because the array looks shorter from
the side.

```python
import numpy as np
import radarbench as rb
from radarbench import beamforming as bf
from radarbench.angle import array_steering

lam = 0.03                                   # 10 GHz: wavelength 3 cm
p = bf.ula_positions(16, lam / 2)            # 16 elements, half a wavelength apart
for steer in (0.0, 30.0, 50.0):
    w = array_steering(p, lam, steer)[0]     # delay-and-sum weights: w = a(theta0)
    meas = bf.half_power_beamwidth_deg(w, p, lam, steer)
    form = bf.beamwidth_formula_deg(16, lam / 2, lam, steer)
    print(f"steered to {steer:4.0f} deg: beamwidth {meas:5.2f} deg measured, {form:5.2f} deg formula")
    assert abs(meas / form - 1) < 0.02
print(f"directivity of the uniform array: {bf.directivity_db(np.ones(16), p, lam):.2f} dBi "
      f"(= 10 log10(16) = {10 * np.log10(16):.2f})")

# Spacing wider than half a wavelength: copies of the beam (grating lobes) appear
for d in (0.5, 0.75, 1.0):
    print(f"spacing {d:.2f} lambda, steered to 30 deg: grating lobes at",
          np.round(bf.grating_lobe_angles(d * lam, lam, 30.0), 1), "deg")
```

```text
steered to    0 deg: beamwidth  6.36 deg measured,  6.34 deg formula
steered to   30 deg: beamwidth  7.35 deg measured,  7.33 deg formula
steered to   50 deg: beamwidth  9.95 deg measured,  9.87 deg formula
directivity of the uniform array: 12.04 dBi (= 10 log10(16) = 12.04)
spacing 0.50 lambda, steered to 30 deg: grating lobes at [] deg
spacing 0.75 lambda, steered to 30 deg: grating lobes at [-56.4] deg
spacing 1.00 lambda, steered to 30 deg: grating lobes at [-30.] deg
```

A grating lobe is a full-strength copy of the main beam: an echo from -30 degrees
is indistinguishable from one at +30 degrees when the elements are a whole
wavelength apart. Half a wavelength is the widest spacing that never has one.

## 2. Tapers: trading a little width for low sidelobes

A uniform array's strongest **sidelobe** is only 13.3 dB below the main beam, so
a big echo off to the side leaks in as if it were in front. A **taper** turns the
edge elements down, exactly like an FFT window (Tutorial 2). Dolph-Chebyshev puts
every sidelobe at exactly the level you ask for; Taylor holds the nearest few there.

```python
for kind, sll in (("uniform", 0), ("chebyshev", 30), ("taylor", 35)):
    t = bf.taper(p, kind, sll, nbar=5)
    psl = bf.peak_sidelobe_db(t, p, lam)
    bw = bf.half_power_beamwidth_deg(t * array_steering(p, lam, 0.0)[0], p, lam)
    print(f"{kind:9s}: highest sidelobe {psl:6.2f} dB, beamwidth {bw:4.2f} deg")
assert abs(bf.peak_sidelobe_db(bf.taper(p, "chebyshev", 30), p, lam) + 30) < 0.01
```

```text
uniform  : highest sidelobe -13.15 dB, beamwidth 6.36 deg
chebyshev: highest sidelobe -30.00 dB, beamwidth 7.98 deg
taylor   : highest sidelobe -34.78 dB, beamwidth 8.52 deg
```

!!! tip blip "Blip's rule of thumb"
    Ping! A taper is a window for space: sidelobes drop from -13 to -30 dB, and the
    beam gets about 25 % wider in return. Scope agrees: nothing is free, but this
    one is cheap.

## 3. Putting a null where you want it

Suppose you *know* something loud sits at 40 degrees. Change the weights as
little as possible so that the pattern is zero there, while the gain straight
ahead stays exactly the same: `w = w0 + C (C^H C)^-1 (f - C^H w0)`, where the
columns of `C` are the steering vectors of the look direction and the null
directions, and `f` lists the responses wanted there.

```python
t = bf.taper(p, "taylor", 30)
a0 = array_steering(p, lam, 0.0)[0]
look = abs(np.vdot(t * a0, a0)) ** 2                     # gain straight ahead, before nulling
w = bf.null_weights(p, lam, 0.0, [40.0, -25.0], taper_w=t, depth_db=[-60.0, -80.0])
for ang in (0.0, 40.0, -25.0):
    print(f"pattern at {ang:5.1f} deg: {bf.pattern_db(w, p, lam, ang, reference=look)[0]:7.2f} dB")
assert np.allclose(bf.pattern_db(w, p, lam, [40.0, -25.0], reference=look), [-60.0, -80.0], atol=0.01)
```

```text
pattern at   0.0 deg:    0.00 dB
pattern at  40.0 deg:  -60.00 dB
pattern at -25.0 deg:  -80.00 dB
```

<!-- notebook-code
# Picture it: the tapered beam with its two nulls (dashed lines mark the null directions)
import matplotlib.pyplot as plt
grid = np.linspace(-90, 90, 1441)
plt.figure(figsize=(8, 3.5))
plt.plot(grid, bf.pattern_db(w, p, lam, grid, reference=look))
for ang in (40.0, -25.0):
    plt.axvline(ang, ls="--", color="orange")
plt.ylim(-90, 5); plt.xlabel("angle (deg)"); plt.ylabel("gain (dB)"); plt.title("Taylor beam with two nulls")
plt.show()
-->

![Beam pattern: one main beam, low sidelobes and two deep nulls at the dashed lines](../img/tutorials/12_1.png)

## 4. Adaptive beamforming: nulls placed by the data

Usually nobody tells you where the interference is. **MVDR** (minimum variance,
distortionless response) works it out from the **covariance** `R`, the average of
`x x^H` over many snapshots. It asks for the weights with gain exactly 1 toward the
look direction and the *least total output power*. The answer is

    w = R^-1 a / (a^H R^-1 a)

Power from any other direction is something to remove, so a strong interferer
gets a deep null automatically, as deep as it stands above the noise.

Here the interferer is another emitter, simulated with the `DirectionalNoise`
effect: noise 30 dB above the receiver noise, arriving from -35 degrees.

```python
radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                sample_rate=2.56e6, n_samples=256, n_chirps=64, n_rx=8)
noise_source = bf.DirectionalNoise(inr_db=30.0, azimuth_deg=-35.0)
raw = rb.simulate_frame(radar, [], effects=[noise_source], rng=1)   # interference + noise only
rd = rb.range_doppler(raw, radar)
R = bf.estimate_interference_covariance(rd)                 # every range-Doppler cell is a snapshot
pos, wl = radar.positions, radar.wavelength
a10 = array_steering(pos, wl, 10.0)[0]                      # we want to listen at +10 deg
w_mvdr = bf.mvdr_weights(R, a10)
for name, w in (("delay-and-sum", a10 / 8), ("MVDR", w_mvdr)):
    print(f"{name:14s}: gain at +10 deg {bf.pattern_db(w, pos, wl, 10.0, reference=1.0)[0]:6.2f} dB, "
          f"at the interferer (-35 deg) {bf.pattern_db(w, pos, wl, -35.0, reference=1.0)[0]:7.2f} dB")
assert bf.pattern_db(w_mvdr, pos, wl, -35.0, reference=1.0)[0] < -50
```

```text
delay-and-sum : gain at +10 deg   0.00 dB, at the interferer (-35 deg)  -46.51 dB
MVDR          : gain at +10 deg   0.00 dB, at the interferer (-35 deg)  -88.25 dB
```

The interferer at -35 degrees happens to sit near a delay-and-sum null (-46.5 dB),
which is luck: move it a few degrees and it lands on a -13 dB sidelobe. MVDR, which
was never told where it is, puts it about 42 dB further down,
while the gain toward +10 degrees stays exactly 1. How deep can a null get? About as
far as the interferer stands above the noise, times the number of elements: the
noise left in each channel limits how precisely `R` can be "undone".

**How many snapshots?** With `K` snapshots the covariance is only an estimate.
Reed, Mallett and Brennan showed that the SINR you get, divided by the best
possible, averages `(K + 2 - N) / (K + 1)` whatever the interference is: about
`K = 2N` snapshots cost 3 dB.

```python
rng = np.random.default_rng(0)
n = 8
p8 = bf.ula_positions(n, 0.5)
j = array_steering(p8, 1.0, [-35.0, 20.0])
R_true = np.eye(n) + 1000 * j.T @ j.conj()                  # two interferers 30 dB above noise
L = np.linalg.cholesky(R_true)
a = array_steering(p8, 1.0, 0.0)[0]
best = bf.optimum_sinr(a, R_true)
for K in (8, 13, 32, 128):
    loss = []
    for _ in range(500):
        x = ((rng.standard_normal((K, n)) + 1j * rng.standard_normal((K, n))) / np.sqrt(2)) @ L.T
        loss.append(bf.sinr(bf.smi_weights(x, a), a, R_true) / best)
    print(f"K = {K:3d} snapshots: mean SINR loss {10 * np.log10(np.mean(loss)):6.2f} dB, "
          f"RMB theory {10 * np.log10(bf.rmb_mean_loss(K, n)):6.2f} dB")
    assert abs(np.mean(loss) - bf.rmb_mean_loss(K, n)) < 0.03
```

```text
K =   8 snapshots: mean SINR loss  -6.46 dB, RMB theory  -6.53 dB
K =  13 snapshots: mean SINR loss  -2.97 dB, RMB theory  -3.01 dB
K =  32 snapshots: mean SINR loss  -1.02 dB, RMB theory  -1.04 dB
K = 128 snapshots: mean SINR loss  -0.24 dB, RMB theory  -0.24 dB
```

A range-Doppler map has thousands of cells, so a radar frame has plenty of
snapshots. With few snapshots, add **diagonal loading** (a little extra on the
diagonal of `R`): then about `2 L` snapshots are enough for `L` interferers, however
many elements there are (see the [guide](../beamforming.md#4-when-the-covariance-is-poor-diagonal-loading)).

!!! tip blip "Blip's warning"
    *whirr* MVDR nulls everything that is not exactly where you told it to look,
    your own target included. Train the covariance on cells without the target (the
    strongest cells are left out here), or use a robust version that allows for a
    slightly wrong steering vector.

## 5. End to end: a target under another radar's interference

Now a real test. A small target (per-sample SNR -12 dB) at 60 m, +8 m/s, +10
degrees, plus the 30 dB interferer at -35 degrees. The interference fills every
range-Doppler cell, so the ordinary power map (the channels' powers summed) has its
floor 30 dB higher. Worse, the interference is *the same signal on every channel*,
so the summed power fluctuates far more than CFAR assumes and false alarms pour out.

Adaptive beamforming before detection fixes both: estimate `R` from the
range-Doppler cells (leaving out the strongest, which may be targets), then
**whiten** the channels, `x -> R^-1/2 x`. After that the interference plus noise is
white again, and the summed power of the whitened channels is exactly the output of
an MVDR beam aimed at the target, whatever its direction.

```python
from radarbench.cfar import ca_cfar_2d
from radarbench.detection import extract_detections, local_maxima
from radarbench.processing import clutter_notch_bins, noncoherent_power
from radarbench.registry import StageContext

truth = rb.Target(range=60.0, velocity=8.0, angle_deg=10.0, snr_db=-12.0)
raw = rb.simulate_frame(radar, [truth], effects=[noise_source], rng=3)
rd = rb.range_doppler(raw, radar)
notch = np.repeat(clutter_notch_bins("hann", radar.n_pulses)[:, None], rd.shape[2], axis=1)
ctx = StageContext(radar, rb.PipelineSettings(), radar.range_axis(), radar.velocity_axis(), exclude=notch)
coupling = radar.centre_frequency / radar.slope     # FMCW range-Doppler coupling (Tutorial 2)

found = {}
for method in ("none", "whiten"):
    out = bf.beamform_stage(method)(rd, ctx)        # the pipeline's `beamform` stage
    power = noncoherent_power(out.cube)
    cf = ca_cfar_2d(power, (2, 2), (4, 8), 1e-6, out.cube.shape[0], exclude=notch)
    dets = extract_detections(rd, power, local_maxima(power, cf.mask), cf.noise, radar,
                              radar.range_axis(), radar.velocity_axis())
    hits = [d for d in dets if abs(d.range - 60) < 2 and abs(d.velocity - 8) < 2]
    print(f"beamform={method:6s}: {len(dets):3d} detections, target found: {bool(hits)}")
    found[method] = (hits, out, len(dets))

hit, out = found["whiten"][0][0], found["whiten"][1]
rng_est = hit.range - hit.velocity * coupling
az = bf.adaptive_angle(rd[:, hit.doppler_bin, hit.range_bin], radar.positions, radar.wavelength,
                       out.covariance)
range_err, velocity_err = rng_est - truth.range, hit.velocity - truth.velocity
print(f"range {rng_est:.3f} m (error {range_err * 100:+.1f} cm = {range_err / radar.range_resolution:+.3f} bin)")
print(f"velocity {hit.velocity:.3f} m/s (error {velocity_err:+.3f} m/s = "
      f"{velocity_err / radar.velocity_resolution:+.3f} bin)")
print(f"azimuth {az:.2f} deg (truth {truth.angle_deg})")
assert not found["none"][0] or found["none"][2] > 20   # plain sum: target lost or buried in false alarms
assert found["whiten"][2] <= 2
assert abs(range_err) < 0.1 * radar.range_resolution
assert abs(velocity_err) < 0.1 * radar.velocity_resolution
assert abs(az - truth.angle_deg) < 1.0
```

```text
beamform=none  :  64 detections, target found: False
beamform=whiten:   1 detections, target found: True
range 60.036 m (error +3.6 cm = +0.036 bin)
velocity 8.011 m/s (error +0.011 m/s = +0.006 bin)
azimuth 10.11 deg (truth 10.0)
```

!!! tip blip "Blip's verdict"
    Ping! Without beamforming: a flood of false alarms and no target. With it: one
    detection, 0.04 bin off in range and 0.006 bin off in velocity (practically a
    hug), so range and velocity both agree with the truth. ...echo received.

In a full pipeline the same thing is one setting,
`PipelineSettings(beamform="whiten", angle_method="adaptive")`
([guide](../beamforming.md#8-the-beamform-pipeline-stage)).

## 6. Wide chirps and beam squint

Electronically steered arrays usually steer with **phase shifters**: a fixed phase
per element, set for one design frequency `f0`. But the phase a wave needs to line
up grows with frequency. At another frequency `f` the beam swings to
`sin(theta) = (f0 / f) sin(theta0)`: **beam squint**. An FMCW chirp sweeps its
frequency, so a phase-steered beam wanders *during every chirp*. **True time delay**
(a real delay per element) lines up every frequency at once: no squint.

```python
for fc, bw in ((10e9, 150e6), (77e9, 4e9), (9e9, 3e9)):
    sq = bf.max_squint_deg(45.0, fc + bw / 2, bw)
    print(f"{fc / 1e9:4.0f} GHz carrier, {bw / 1e9:5.2f} GHz chirp, beam at 45 deg: "
          f"swings {sq:5.2f} deg across the chirp")
f0 = 10.5e9
for f in (9e9, 10.5e9, 12e9):
    print(f"at {f / 1e9:4.1f} GHz a phase-shift beam set for 45 deg points at "
          f"{bf.squint_angle_deg(45.0, f0, f):5.2f} deg; true time delay: 45.00 deg")
```

```text
  10 GHz carrier,  0.15 GHz chirp, beam at 45 deg: swings  0.85 deg across the chirp
  77 GHz carrier,  4.00 GHz chirp, beam at 45 deg: swings  2.91 deg across the chirp
   9 GHz carrier,  3.00 GHz chirp, beam at 45 deg: swings 17.36 deg across the chirp
at  9.0 GHz a phase-shift beam set for 45 deg points at 55.58 deg; true time delay: 45.00 deg
at 10.5 GHz a phase-shift beam set for 45 deg points at 45.00 deg; true time delay: 45.00 deg
at 12.0 GHz a phase-shift beam set for 45 deg points at 38.22 deg; true time delay: 45.00 deg
```

The rule: squint matters when the fractional bandwidth `B / f0` times `tan(theta0)`
is not small next to the beamwidth.

!!! tip blip "Blip's try-this"
    Scope suggests: rerun section 5 with `DirectionalNoise(inr_db=50.0, azimuth_deg=12.0)`,
    an interferer only 2 degrees from the target. The null now bites into the target's
    beam too: watch the SNR drop, then check range and velocity against truth again.

## What next

* Many radars on one road (sweeping-chirp interference, ghosts): see the
  interference guide when it lands, and plug its effects into section 5 unchanged.
* Sparse and MIMO arrays (nested, coprime, minimum redundancy), LCMV, GSC, robust
  Capon and the sidelobe canceller are in the [beamforming guide](../beamforming.md).
