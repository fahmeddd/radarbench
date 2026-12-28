# Tutorial 11: clutter and multipath

!!! warning "Beta"
    Checked so far: Strength and statistics match published models; realism against real clutter not checked. Not yet proven: Compare simulated clutter statistics with a real clutter recording. See [what's proven, and what's not yet](../maturity.md).
<!-- BEGIN clutter sections (clutter-engineer) -->

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/11_clutter_multipath.ipynb)

**What you will learn:** what clutter is and how strong it is (the radar equation
for a patch of ground); why it fluctuates, and why *spiky* clutter makes a CFAR
detector raise false alarms; how clutter's Doppler spread decides how well an MTI
canceller removes it; how to find a moving target buried in clutter, checking its
**range and velocity** against the truth. Then (sections 6-9) why a target low over
the sea fades in and out with range, why its elevation comes out wrong, and how to
see the surface-bounced "image" echoes with their own range and Doppler.

**Before you start:** [Tutorial 2](02_range_doppler_cfar.md) (range-Doppler maps and CFAR) and
[Tutorial 3](03_angle_point_clouds.md) (angle finding). Background: the
[clutter guide](../clutter.md) and the [multipath guide](../multipath.md).

---

## 1. Clutter is real echo: the radar equation for a patch of ground

Noise is made inside the receiver. **Clutter** is real echo from things you do
not care about: ground, sea, rain, buildings. A surface has no single radar cross
section (RCS), because a bigger patch reflects more. So we describe it by
`sigma0`, the RCS *per square metre of ground*. A patch of area `A` behaves like a
target of RCS `sigma0 * A`, and the ordinary radar equation gives its power.

How much a surface reflects depends on the **grazing angle** `psi`: the angle
between the radar ray and the ground. From an antenna at height `h`, a ground
point at slant range `R` is seen at `sin(psi) = h / R` (flat Earth). The simple
**constant-gamma** land model says `sigma0 = gamma * sin(psi)`: a patch reflects in
proportion to the area it *shows* the radar. The patch that one range bin `dR` and
an azimuth slice `d_az` cut out of the ground has area `A = R * d_az * dR / cos(psi)`.

Far away `sigma0` falls (as `1/R`) while the patch grows (as `R`): their product,
the clutter RCS per cell, stays about constant, so clutter power falls as `1/R^4`,
just like a target.

```python
import numpy as np
import radarbench as rb
from radarbench import clutter as cl

radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                sample_rate=2.56e6, n_samples=256, n_chirps=128, n_rx=2)
hw = rb.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)

h = 10.0                                            # antenna 10 m above flat farmland
for r in (20.0, 50.0, 200.0):
    psi = cl.grazing_angle(r, h)                    # sin(psi) = h / R on a flat Earth
    s0 = cl.sigma0_constant_gamma(psi, "farmland")  # gamma = -15 dB
    area = cl.patch_area(r, radar.range_resolution, np.radians(1.0), psi)
    print(f"R = {r:5.0f} m: grazing {np.degrees(psi):4.1f} deg, sigma0 {10 * np.log10(s0):6.1f} dB, "
          f"a 1-deg x 1-bin patch = {area:5.2f} m^2 -> RCS {s0 * area:.4f} m^2")

ground = cl.SurfaceClutter(radar_height=h, gamma_db="farmland", azimuth_beamwidth_deg=25,
                           sigma_v=0.2, r_min=40, r_max=240, seed=1)
w = rb.get_window("hann", radar.n_samples)
power = 0.0
for k in range(12):                                  # clutter only, no targets, no noise
    raw = rb.simulate_frame(radar, [], hw, noise=False, effects=[ground], rng=k)
    power = power + (np.abs(radar.range_compress(raw, "hann")) ** 2).mean(axis=(0, 1))
cnr_measured = 10 * np.log10(power / 12 / np.sum(w**2))   # noise power per bin = sum(w^2)
cnr_predicted = ground.predicted_cnr_db(radar, hw)
r_axis = radar.range_axis()
for i in (60, 120, 220):
    print(f"bin at {r_axis[i]:5.1f} m: clutter-to-noise {cnr_measured[i]:5.1f} dB measured, "
          f"{cnr_predicted[i]:5.1f} dB radar equation")
diff = cnr_measured[50:230] - cnr_predicted[50:230]
print(f"mean difference over 180 bins: {diff.mean():+.2f} dB")
assert abs(diff.mean()) < 0.5
```

```text
R =    20 m: grazing 30.0 deg, sigma0  -18.0 dB, a 1-deg x 1-bin patch =  0.40 m^2 -> RCS 0.0064 m^2
R =    50 m: grazing 11.5 deg, sigma0  -22.0 dB, a 1-deg x 1-bin patch =  0.89 m^2 -> RCS 0.0056 m^2
R =   200 m: grazing  2.9 deg, sigma0  -28.0 dB, a 1-deg x 1-bin patch =  3.49 m^2 -> RCS 0.0055 m^2
bin at  60.0 m: clutter-to-noise  37.8 dB measured,  39.6 dB radar equation
bin at 119.9 m: clutter-to-noise  25.9 dB measured,  27.5 dB radar equation
bin at 219.8 m: clutter-to-noise  18.5 dB measured,  17.0 dB radar equation
mean difference over 180 bins: -0.15 dB
```


The simulator tiles the ground with rings (two per range bin) cut into 16
azimuth patches, gives each patch `sigma0 * A` times the two-way beam pattern, and
adds their echoes. Averaged over 180 bins it lands within 0.2 dB of the radar
equation. Single bins wander by a dB or two: clutter is random, and with a narrow
Doppler spread one 15 ms frame holds only a few independent looks.

!!! tip blip "Blip's warning"
    Clutter: my nemesis. It is not noise you can average away: it is real echo, so
    it is *coherent* over a chirp exactly like a target and gains just as much from
    the range FFT. A 0.01 m² target at 120 m here sits about 20 dB **below** the
    ground in its own range cell.

## 2. Why clutter fluctuates (and why some clutter is spiky)

Each patch holds many tiny scatterers (grass blades, wave facets). Their echoes
add with random phases, so the sum is complex Gaussian: amplitude Rayleigh,
power exponential (Tutorial 2). That is **speckle**.

Real clutter is often **spikier**: the *average* power itself changes from place
to place (a wave crest, a car, a wall). The **compound K model** writes the power as
`texture x speckle`, where the texture is a gamma-distributed random level with
mean 1 and *shape* `nu` (variance `1/nu`). Small `nu` = spiky; `nu -> infinity` = no
texture = Rayleigh. Sea clutter at low grazing angle often has `nu` between 0.5 and 5.

```python
import numpy as np
from radarbench import clutter as cl

n = 1_000_000
for name, nu in (("Rayleigh", None), ("K, nu = 5", 5.0), ("K, nu = 1", 1.0), ("K, nu = 0.5", 0.5)):
    z = cl.sample_amplitude("rayleigh" if nu is None else "k", n, nu, rng=1)
    p = np.abs(z) ** 2                                  # power, mean 1
    tail = np.mean(p > 10)                              # how often a cell is 10x the average
    est = "" if nu is None else f", nu recovered {cl.estimate_k_shape(p):.2f}"
    print(f"{name:12s}: P(power > 10 x mean) = {tail:.1e}{est}")
    if nu is None:
        assert abs(tail / np.exp(-10) - 1) < 0.2       # exponential power: exp(-10) = 4.5e-5
    else:
        assert abs(cl.estimate_k_shape(p) / nu - 1) < 0.05
```

```text
Rayleigh    : P(power > 10 x mean) = 4.6e-05
K, nu = 5   : P(power > 10 x mean) = 8.2e-04, nu recovered 5.03
K, nu = 1   : P(power > 10 x mean) = 6.0e-03, nu recovered 1.00
K, nu = 0.5 : P(power > 10 x mean) = 1.1e-02, nu recovered 0.50
```


At `nu = 0.5`, a cell 10 times brighter than average is 240 times more common than
Rayleigh statistics predict. `estimate_k_shape` recovers `nu` from the data via the
log-moment `E[ln P] - ln E[P] = psi(nu) - ln(nu) - gamma_E` (digamma `psi`, Euler's `gamma_E`).

## 3. Heavy tails break CFAR

A cell-averaging CFAR (Tutorial 2) sets its threshold at `alpha` times the mean of
its training cells, with `alpha` chosen for exponential (Rayleigh) power. When each
cell has its own texture, the cell under test sometimes sits on a bright spike its
neighbours do not share, and crosses the threshold. Given the textures, the
false-alarm probability of one cell is a product over the `N` training cells; averaging
over gamma textures gives an exact integral (`clutter.ca_cfar_pfa_k`):

```
Pfa = E_tau0[ ( E_tau[ 1 / (1 + alpha tau / (N tau0)) ] )^N ]
```

```python
import numpy as np
from radarbench import cfar
from radarbench import clutter as cl

n, design = 2_000_000, 1e-3
for nu in (np.inf, 5.0, 1.0, 0.5):
    z = cl.sample_amplitude("rayleigh" if np.isinf(nu) else "k", n, nu, rng=2)
    res = cfar.cfar_1d(np.abs(z) ** 2, guard=1, train=16, pfa=design)  # 32 training cells
    measured = res.mask[100:-100].mean()
    theory = cl.ca_cfar_pfa_k(res.alpha, 32, nu)
    print(f"nu = {nu:>4}: false alarms {measured:.1e} measured, {theory:.1e} theory "
          f"({measured / design:4.1f}x the design value)")
    assert abs(measured / theory - 1) < 0.15

# The cure: raise the threshold until the K-clutter false-alarm rate is back to 1e-3
alpha_rayleigh = cfar.alpha_ca(32, design)
for nu in (5.0, 1.0, 0.5):
    lo, hi = alpha_rayleigh, 1e4 * alpha_rayleigh
    for _ in range(60):                                # bisection: Pfa falls as alpha grows
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if cl.ca_cfar_pfa_k(mid, 32, nu) > design else (lo, mid)
    print(f"nu = {nu}: threshold must rise by {10 * np.log10(hi / alpha_rayleigh):4.1f} dB")
```

```text
nu =  inf: false alarms 9.8e-04 measured, 1.0e-03 theory ( 1.0x the design value)
nu =  5.0: false alarms 4.3e-03 measured, 4.3e-03 theory ( 4.3x the design value)
nu =  1.0: false alarms 1.7e-02 measured, 1.7e-02 theory (16.8x the design value)
nu =  0.5: false alarms 2.7e-02 measured, 2.7e-02 theory (27.2x the design value)
nu = 5.0: threshold must rise by  1.5 dB
nu = 1.0: threshold must rise by  4.3 dB
nu = 0.5: threshold must rise by  6.2 dB
```


Theory and simulation agree, and the damage is large: designed for 1 false alarm
in 1000 cells, CA-CFAR gives 27 in 1000 at `nu = 0.5`. The cure is a higher
threshold (6 dB here, which costs sensitivity), an order-statistic CFAR, or a
model of the clutter. When the texture changes slowly (correlated over the whole
CFAR window), CA-CFAR adapts and stays honest: the tail only hurts when neighbours
disagree.

## 4. Clutter's Doppler spread and the MTI canceller

Leaves sway and waves move, so a clutter cell's echo changes a little from chirp to
chirp. Its power spectrum versus radial velocity is roughly Gaussian with a spread
`sigma_v` of a few cm/s (still trees) up to a metre per second (rough sea, rain).
In pulse-to-pulse terms, two samples `k` chirps apart are correlated by

```
rho_k = exp(-2 pi^2 sigma_f^2 (k T)^2),     sigma_f = 2 sigma_v / lambda
```

A **two-pulse canceller** outputs `x[m] - x[m-1]`: it removes whatever did not
change. What is left of the clutter is `2 (1 - rho_1)` of its power; a target at a
random Doppler keeps on average a gain of 2. The ratio is the **improvement factor**
`I = 1 / (1 - rho_1)`. The **three-pulse canceller** (`1, -2, 1`) leaves
`6 - 8 rho_1 + 2 rho_2` and keeps a target gain of 6. Each extra stage multiplies
`I` by roughly the same large factor, which is why the 3-pulse canceller is so much better.

```python
import math
import numpy as np
from radarbench import clutter as cl
from radarbench.processing import mti_filter

wavelength, pri = 0.0298, 120e-6                         # the 10 GHz radar above
for sigma_v in (0.3, 1.0):                               # calm trees, rough sea
    x = cl.slow_time_process(4000, 128, pri, wavelength, sigma_v, rng=3)   # 4000 clutter cells
    print(f"sigma_v = {sigma_v} m/s: measured width {cl.spectrum_width_pulse_pair(x, pri, wavelength):.2f} m/s")
    for order, name in ((1, "2-pulse"), (2, "3-pulse")):
        c_out = np.mean(np.abs(mti_filter(x, order, axis=-1)) ** 2)        # clutter left over
        target_gain = math.comb(2 * order, order)        # average target gain: 2 or 6
        measured = 10 * np.log10(target_gain * np.mean(np.abs(x) ** 2) / c_out)
        theory = cl.mti_improvement_factor_db(order, sigma_v, wavelength, pri)
        ok = abs(measured - theory) < 0.5
        print(f"   {name} canceller: theory {theory:5.1f} dB, measured within 0.5 dB of it: {ok}")
        assert ok
```

```text
sigma_v = 0.3 m/s: measured width 0.30 m/s
   2-pulse canceller: theory  39.4 dB, measured within 0.5 dB of it: True
   3-pulse canceller: theory  75.8 dB, measured within 0.5 dB of it: True
sigma_v = 1.0 m/s: measured width 1.00 m/s
   2-pulse canceller: theory  28.9 dB, measured within 0.5 dB of it: True
   3-pulse canceller: theory  54.9 dB, measured within 0.5 dB of it: True
```


Wider spectra (wind, sea) are much harder to cancel: 1 m/s of spread costs 21 dB
of improvement with the 3-pulse canceller compared with 0.3 m/s.

## 5. A moving target in clutter: MTI, then range AND velocity vs truth

Now the full chain: an X-band radar 10 m above rough ground (`gamma = -5 dB`), and a
small object (0.01 m²) at 120 m moving away at 7 m/s. Its range cell holds 20 dB
more clutter than target. We apply the 3-pulse canceller along slow time, then the
Doppler FFT (zero-padded back to 128 bins), CA-CFAR, and compare range and velocity
with the truth at mid-dwell.

```python
import numpy as np
import radarbench as rb
from radarbench import cfar
from radarbench import clutter as cl
from radarbench.detection import parabolic_offset
from radarbench.processing import mti_filter, mti_response_db

radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                sample_rate=2.56e6, n_samples=256, n_chirps=128, n_rx=8)
hw = rb.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)
ground = cl.SurfaceClutter(radar_height=10, gamma_db=-5, sigma_v=0.15, azimuth_beamwidth_deg=25,
                           r_min=20, r_max=250, seed=8)
target = rb.Target(120.0, 7.0, 0.0, rcs=0.01)            # small object, 120 m, 7 m/s away
raw = rb.simulate_frame(radar, [target], hw, effects=[ground], rng=12)
truth = target.at(radar.dwell_time / 2)                  # truth at mid-dwell
snr = 10 * np.log10(rb.budget.per_sample_snr(radar, hw, 0.01, 120.0) * radar.compression_gain(None))
print(f"per range cell: clutter {ground.predicted_cnr_db(radar, hw, [120.0])[0]:.1f} dB, "
      f"target {snr:.1f} dB above noise")

def detect(order):
    rc = radar.range_compress(raw, "hann")
    y = mti_filter(rc, order, axis=-2) if order else rc     # 3-pulse canceller: x[m] - 2x[m-1] + x[m-2]
    p = rb.noncoherent_power(rb.doppler_process(y, "hann", n_fft=radar.n_pulses))
    return p, cfar.ca_cfar_2d(p, pfa=1e-6, n_integrated=radar.n_rx).mask

r_ax, v_ax = radar.range_axis(), radar.velocity_axis()
slow = np.abs(v_ax) < 2 * radar.velocity_resolution
n_slow = {}
for order in (0, 2):
    p, mask = detect(order)
    near = np.zeros_like(mask)
    i_r = np.argmin(np.abs(r_ax - truth.range))
    near[:, i_r - 3:i_r + 4] = True
    hits = np.argwhere(mask & near & ~slow[:, None])
    label = "no MTI " if order == 0 else "3-pulse"
    n_slow[order] = int(mask[slow].sum())   # clutter detections near zero velocity
    if order == 2:
        di, rj = max(hits, key=lambda h: p[h[0], h[1]])
        rng_m = r_ax[rj] + parabolic_offset(p[di, rj - 1], p[di, rj], p[di, rj + 1]) * (r_ax[1] - r_ax[0])
        vel = v_ax[di] + parabolic_offset(p[di - 1, rj], p[di, rj], p[di + 1, rj]) * (v_ax[1] - v_ax[0])
        print(f"target: range {rng_m:.3f} m (truth {truth.range:.3f}), error {rng_m - truth.range:+.3f} m; "
              f"velocity {vel:.3f} m/s (truth {truth.velocity:.3f}), error {vel - truth.velocity:+.3f} m/s")
        assert abs(rng_m - truth.range) < 0.5 * radar.range_resolution
        assert abs(vel - truth.velocity) < 0.5 * radar.velocity_resolution

print(f"MTI removes more than half of the clutter detections near zero velocity: {n_slow[2] < n_slow[0] / 2}")

# where MTI fails: a slow target is cancelled along with the clutter
for v in (0.3, 1.0, 7.0):
    print(f"3-pulse canceller gain at {v:3.1f} m/s: {mti_response_db(2, v, radar):6.1f} dB")
```

```text
per range cell: clutter 37.5 dB, target 17.3 dB above noise
target: range 120.015 m (truth 120.054), error -0.039 m; velocity 6.909 m/s (truth 7.000), error -0.091 m/s
MTI removes more than half of the clutter detections near zero velocity: True
3-pulse canceller gain at 0.3 m/s:  -72.7 dB
3-pulse canceller gain at 1.0 m/s:  -51.8 dB
3-pulse canceller gain at 7.0 m/s:  -18.1 dB
```


The target is found 3.9 cm from its true range (0.04 of a bin) and 9 cm/s from its
true velocity (0.09 of a bin). Two lessons about **where MTI fails**:

- **Slow targets are cancelled too.** The canceller's gain is `|2 sin(pi f_D T)|^4`:
  -52 dB at 1 m/s. A person walking slowly toward a radar from the side, or a
  hovering object, disappears along with the clutter. Even the 7 m/s target lost
  18 dB here; it survived because the clutter lost about 88 dB.
- **It cannot clean the clutter's own Doppler bins.** MTI and the Doppler FFT are
  both filters in Doppler. In the bins next to zero velocity the canceller lowers
  clutter and noise by the same amount, so those bins stay clutter-dominated (the
  90 remaining detections near 0 m/s). MTI's real job before a Doppler FFT is to
  stop strong clutter leaking through the Doppler window's sidelobes into the bins
  where moving targets live. Detectors therefore also skip the zero-velocity bins
  or keep a clutter map.

!!! tip blip "Blip's recap"
    Ping! Clutter is echo, so the radar equation predicts it; its spikiness sets how
    many false alarms CFAR makes; its Doppler spread sets how well MTI cancels it.
    And after all that, Scope checked both halves of the story: 0.04 bin in range and
    0.09 bin in velocity. ...echo received.

<!-- END clutter sections -->

<!-- BEGIN multipath sections (multipath-engineer) -->

## 6. A calm sea is a mirror: two-ray lobing

Clutter is the surface echoing back at you. Multipath is the surface acting as a
**mirror**: the echo from a target can go straight there and back, or bounce off
the surface on the way out, on the way back, or both. At a low grazing angle
(the ray skimming the surface) any surface reflects almost everything and flips
the wave's sign (Fresnel reflection coefficient close to -1).

The bounced wave travels a little further, `dR = 2 h_r h_t / d` for a radar at
height `h_r`, a target at height `h_t` and ground distance `d`. When `dR` is a whole
number of wavelengths, the sign flip makes the bounce cancel the direct wave. The
wave reaching the target is multiplied by the **propagation factor**
`F = |1 + Gamma exp(-j 2 pi dR / lambda)|`. The radar sees it twice (out and back), so the
received power is `F^4` times the free-space value: up to 16x (+12 dB) on a peak,
and zero at the **nulls** `d_n = 2 h_r h_t / (n lambda)`.

```python
import numpy as np
import radarbench as rb
from radarbench.multipath import Multipath, Surface, lobe_ranges

radar = rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, sample_rate=5.12e6,
                n_samples=512, n_chirps=16, idle_time=10e-6)
h_r, h_t = 2.0, 3.0                       # radar 2 m above a calm sea, target 3 m above it
sea = Multipath(radar_height=h_r, surface=Surface("sea"), polarization="H")
lobes = lobe_ranges(h_r, h_t, radar.wavelength, n_max=3)
print("nulls (m):", np.round(lobes["nulls"], 1), " peaks (m):", np.round(lobes["peaks"], 1))

pipe = rb.RadarPipeline(radar, rb.PipelineSettings(static_clutter_removal=False))
def gain_db(d):
    """Simulated power with the sea / without it, at ground distance d (no noise)."""
    tgt = rb.CartesianTarget(0.0, d, z=h_t - h_r, snr_db=0)
    p0 = pipe.process(rb.simulate_frame(radar, [tgt], noise=False)).power.max()
    p1 = pipe.process(rb.simulate_frame(radar, [tgt], noise=False, effects=[sea])).power.max()
    return 10 * np.log10(p1 / p0)

g_peak, g_null = gain_db(lobes["peaks"][1]), gain_db(lobes["nulls"][1])
print(f"on the peak at {lobes['peaks'][1]:.1f} m: {g_peak:+.1f} dB;  "
      f"on the null at {lobes['nulls'][1]:.1f} m: {g_null:+.1f} dB")
assert g_peak > 11.5 and g_null < -40

# a moving target on the peak, with noise: detected range AND velocity vs truth
tgt = rb.CartesianTarget(0.0, 268.9, vy=-7.0, z=h_t - h_r, snr_db=-20)
det = max(pipe.process(rb.simulate_frame(radar, [tgt], effects=[sea], rng=11)).detections,
          key=lambda d: d.snr_db)
truth = tgt.at(radar.dwell_time / 2)
print(f"range error {det.range - truth.range:+.3f} m, velocity error {det.velocity - truth.velocity:+.3f} m/s")
assert abs(det.range - truth.range) < 0.25 * radar.range_resolution
assert abs(det.velocity - truth.velocity) < 0.1 * radar.velocity_resolution
```

```text
nulls (m): [403.3 201.6 134.4]  peaks (m): [806.6 268.9 161.3]
on the peak at 268.9 m: +12.0 dB;  on the null at 201.6 m: -58.7 dB
range error -0.001 m, velocity error +0.100 m/s
```

The same target is 16 times brighter than in free space at 269 m and almost
gone at 202 m. If you track a boat coming in over a calm sea, it fades in and
out at exactly these ranges.

<!-- notebook-code
# Picture it: received power vs range (theory |F|^4) with simulated points and the predicted nulls
import matplotlib.pyplot as plt
from radarbench.multipath import propagation_factor
d_axis = np.linspace(90, 450, 2000)
f4_db = 40 * np.log10(np.abs(propagation_factor(h_r, h_t, d_axis, 10e9, Surface("sea"))) + 1e-6)
d_sim = np.arange(100, 450, 25.0)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(d_axis, f4_db, label="theory |F|^4")
ax.plot(d_sim, [gain_db(d) for d in d_sim], "o", label="simulated")
for dn in lobes["nulls"]:
    ax.axvline(dn, color="orange", ls=":", lw=1)
ax.set(xlabel="ground range (m)", ylabel="power vs free space (dB)", ylim=(-40, 15)); ax.legend(); plt.show()
-->

![Received power against range: the simulated points follow the theory through its deep nulls](../img/tutorials/11_1.png)

!!! tip blip "Blip's key idea"
    Ping! A calm sea is a mirror, so every echo comes home twice: once direct and
    once via the bounce. Where the bounce is a whole wavelength late they cancel,
    which is why a target can vanish at 202 m and be 16x brighter at 269 m.

## 7. Why low targets are hard to place in elevation

An array measures elevation by comparing the wave's phase across antennas stacked
vertically, and it assumes **one** wave arrives. Under multipath, a second wave
arrives from the image, just below the horizon. If the target and its image are
closer together than one beamwidth, the array sees one tilted wavefront and reports
an angle in between (or even outside both). The image wave's weight
`Gamma exp(-j 2 pi dR / lambda)` sets where: `apparent_elevation_bartlett` predicts it.

```python
import math
import numpy as np
import radarbench as rb
from radarbench.multipath import (Multipath, Surface, two_ray_geometry, reflection_coefficient,
                                  apparent_elevation_bartlett)
from radarbench.waveforms.base import C, ura

lam = C / 10e9
radar = rb.FMCW(fc=10e9, bandwidth=30e6, chirp_duration=100e-6, sample_rate=2.56e6, n_samples=256,
                n_chirps=32, idle_time=10e-6, n_rx=16, rx_positions=ura(2, 8, lam / 2))  # 8 rows high
h_r, h_t = 3.0, 8.0
sea = Multipath(radar_height=h_r, surface=Surface("sea"))
tgt = rb.CartesianTarget(0.0, 140.0, vy=-5.0, z=h_t - h_r, snr_db=0)
t_mid = radar.dwell_time / 2

g = two_ray_geometry(h_r, (0.0, 140.0 - 5.0 * t_mid, h_t - h_r))   # geometry at mid-dwell
weight = reflection_coefficient(g, sea.surface, C / radar.wavelength) * g.r_direct / g.r_reflected
predicted = math.degrees(apparent_elevation_bartlett(g.el_direct, g.el_reflected, weight,
                                                     g.path_difference, radar.positions[:, 1],
                                                     radar.wavelength))
pipe = rb.RadarPipeline(radar, rb.PipelineSettings(static_clutter_removal=False))
det = max(pipe.process(rb.simulate_frame(radar, [tgt], effects=[sea], rng=5)).detections,
          key=lambda d: d.snr_db)
truth = tgt.at(t_mid)
print(f"true elevation {truth.elevation_deg:+.2f} deg, image {math.degrees(g.el_reflected):+.2f} deg")
print(f"measured {det.elevation_deg:+.2f} deg, two-wave prediction {predicted:+.2f} deg")
print(f"range error {det.range - truth.range:+.3f} m, velocity error {det.velocity - truth.velocity:+.3f} m/s")
assert abs(det.elevation_deg - predicted) < 0.3
assert det.elevation_deg < 0 < truth.elevation_deg             # reported below the horizon!
assert abs(det.range - truth.range) < 0.1 * radar.range_resolution
assert abs(det.velocity - truth.velocity) < 0.03 * radar.velocity_resolution
```

```text
true elevation +2.05 deg, image -4.49 deg
measured -1.15 deg, two-wave prediction -1.17 deg
range error +0.193 m, velocity error -0.047 m/s
```

The target is 2 degrees *above* the horizon, yet the radar says about 1.2 degrees
*below* it. This is not noise: the error is predictable, and it swings with range
as `dR` changes. Range and velocity are still fine (the bounces land in the
same range-Doppler cell), so multipath mainly corrupts **elevation and strength**.

!!! tip blip "Blip's warning"
    *whirr* Target at +2 degrees, radar says -1.2: the image below the horizon
    blends in when both sit inside one beamwidth. Range and velocity still agree
    with truth here, so trust those and treat low-angle elevation with suspicion.

## 8. Seeing the bounce: range and Doppler of the image

With a high target, a short range and a wide bandwidth, the bounced paths are long
enough to land in different range bins, and you can see them separately: the
`direct-reflected` and `reflected-direct` echoes together at `(R_d + R_r)/2`, and the
twice-bounced echo at `R_r`. A **climbing** target's image is *sinking*, so each path
changes length at its own rate: each echo has its own Doppler.

```python
import numpy as np
import radarbench as rb
from radarbench.multipath import Multipath, Surface
from radarbench.waveforms.base import C

radar = rb.FMCW(fc=10e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=20.48e6, n_samples=1024,
                n_chirps=256, idle_time=10e-6)
sea = Multipath(radar_height=10.0, surface=Surface("sea"))
climber = rb.CartesianTarget(0.0, 120.0, vy=-10.0, z=30.0, vz=20.0, snr_db=-5)   # 40 m up, climbing
t_mid = radar.dwell_time / 2
result = rb.RadarPipeline(radar, rb.PipelineSettings(static_clutter_removal=False)).process(
    rb.simulate_frame(radar, [climber], effects=[sea], rng=3))

for e in sea.echoes(climber, t_mid, C / radar.wavelength):
    if e.path == "rd":
        continue                       # same range and Doppler as "dr": they add in one cell
    det = min(result.detections, key=lambda d: abs(d.range - e.range) + abs(d.velocity - e.velocity))
    print(f"{e.path}: expected {e.range:7.3f} m {e.velocity:+6.3f} m/s | detected "
          f"{det.range:7.3f} m {det.velocity:+6.3f} m/s")
    assert abs(det.range - e.range) < 0.1 * radar.range_resolution
    assert abs(det.velocity - e.velocity) < 0.05 * radar.velocity_resolution
```

```text
dd: expected 123.656 m -4.821 m/s | detected 123.654 m -4.826 m/s
dr: expected 126.822 m -3.165 m/s | detected 126.823 m -3.169 m/s
rr: expected 129.988 m -1.509 m/s | detected 129.990 m -1.495 m/s
```

Three detections from one target! A tracker that does not know about multipath
would start two extra "ghost" tracks just behind the real one, each moving at its
own (wrong) speed.

## 9. Rough seas and the Brewster dip

Two things weaken the mirror. **Roughness:** waves of RMS height `sigma_h` scatter
the reflected wave with a random phase of about `g = 2 pi sigma_h sin(psi) / lambda`,
and only `rho_s = exp(-2 g^2)` (Ament) of it stays mirror-like. The lobes get
shallower. **Polarisation:** for vertical polarisation the reflection dips at the
**Brewster angle** (`sin psi_B = 1/sqrt(eps' + 1)` on a loss-free surface).

```python
import math
import numpy as np
from radarbench.multipath import (Surface, propagation_factor, lobe_ranges, permittivity,
                                  brewster_angle, fresnel)

lam, h_r, h_t, fc = 0.03, 2.0, 3.0, 10e9
lobes = lobe_ranges(h_r, h_t, lam, 2)
for sigma_h in (0.05, 0.1, 0.2):
    s = Surface("sea", rms_height=sigma_h)
    depth = 40 * np.log10(abs(propagation_factor(h_r, h_t, lobes["peaks"][1], fc, s))
                          / abs(propagation_factor(h_r, h_t, lobes["nulls"][1], fc, s)))
    print(f"sea with {sigma_h:.2f} m RMS waves: peak-to-null depth {depth:5.1f} dB")

eps = permittivity("concrete", fc)
psi_b = brewster_angle(eps)
print(f"concrete eps = {eps:.2f}: Brewster angle {math.degrees(psi_b):.1f} deg, "
      f"|Gamma_V| = {abs(fresnel(psi_b, eps, 'V')):.3f}, |Gamma_H| = {abs(fresnel(psi_b, eps, 'H')):.3f}")
assert abs(math.degrees(psi_b) - math.degrees(math.asin(1 / math.sqrt(eps.real + 1)))) < 0.2
assert abs(fresnel(psi_b, eps, "V")) < 0.05 < 0.4 < abs(fresnel(psi_b, eps, "H"))
```

```text
sea with 0.05 m RMS waves: peak-to-null depth  46.3 dB
sea with 0.10 m RMS waves: peak-to-null depth  24.4 dB
sea with 0.20 m RMS waves: peak-to-null depth   6.5 dB
concrete eps = 5.24-0.50j: Brewster angle 23.6 deg, |Gamma_V| = 0.019, |Gamma_H| = 0.681
```

`tests/test_multipath.py` checks these numbers against full simulations: simulated
depths within 0.5 dB of theory, and the Brewster dip measured from the strength of
the resolved twice-bounced echo, within 1 degree of the prediction.

!!! tip blip "Blip's try-this"
    Scope suggests: rerun section 6 with `Surface("sea", rms_height=0.1)` and watch
    the null at 202 m fill in (only about 24 dB deep now). Then check the
    detection's range *and* velocity against truth again: the bounce changes how
    strong the echo is, not where it is.

The full physics, with references, is in the [multipath guide](../multipath.md).

<!-- END multipath sections -->

## Recap

- **Clutter** is real echo: `sigma0` (per square metre) times the patch area goes
  into the ordinary radar equation, and the simulated clutter-to-noise ratio
  matched it within 0.2 dB.
- **Spiky clutter** (K distribution, small `nu`) multiplies CA-CFAR's false alarms
  (27x at `nu = 0.5`), exactly as the integral predicts; a higher threshold or a
  smarter CFAR is the price.
- **MTI** cancels clutter by its Doppler spread (closed-form improvement factor),
  but also cancels slow targets and cannot clean the clutter's own Doppler bins.
- **Multipath**: a smooth surface acts as a mirror, so the direct and bounced echoes
  interfere: lobes and nulls at predictable ranges, elevation errors near the
  horizon, and image echoes with their own range and Doppler (sections 6-9).
- Every detection was checked against truth for **range and velocity**.
