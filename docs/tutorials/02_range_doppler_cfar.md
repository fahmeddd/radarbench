# Tutorial 2: range-Doppler maps and CFAR detection, from first principles

!!! warning "Beta"
    Checked so far: Recommended for stable (re-audit pending, box 1 open) by the independent review of 16 Dec 2026; not promoted yet, because the registry lets only parts that were stable before the ten-box ladder show as 're-audit pending', and an exception needs the owner's approval. On one radar, with a bar set after the results: on 16 Dec 2026, after the exams, the owner moved the bar to 1e-3, 1e-4 and 1e-5 (1e-6 reported only) and dropped the second radar (box 1 open until a new untouched exam is scored against this bar). All of this evidence comes from one radar, the TI AWR1843 (77 GHz, Gao et al. recordings). Under it the TI AWR1843 second exam (scored once, 32.3 million cells) passes: CA / OS / log 1.05-1.07x at 1e-3, 1.18-1.19x at 1e-4 and 1.23 / 1.28 / 1.24x at 1e-5 (upper limits at most 1.41x), but only with the radar's own mover checks: from the labels alone it reads 3.43 / 5.01 / 4.86x at 1e-5. The third exam (neighbours=2) agrees at 1e-3 and 1e-4 and is undecided at 1e-5 (1.56x, 0.72-2.97x). At 1e-6: reported, not validated (second exam 2.10x). False-alarm rates match exact theory (CA, OS, GO/SO, log-CFAR) in simulation, also through the full TI AWR1843 chain (white noise, 18.4 million cells: 0.89-0.98x at 1e-4 and 1e-5, 0.60-0.82x at 1e-6 from 11-15 alarms where 18.4 were expected; slightly conservative). On real raw AWR1843 noise (8 looks from the channel count, equalise=True) with the channels balanced in the columns that have too few looks (cfar.effective_looks, cfar.balance_channels, looks=; the cause there is one channel carrying extra noise) and a noise-only rule that keeps every cell a labelled or radar-seen mover could reach (December 2026, round 2): eight tuning recordings (34.7 million cells, the same for every method) read 1.05-1.07x at 1e-4 and 1.53-1.56x at 1e-6 (8 looks everywhere: 1.17-1.19x and 2.05-2.14x); the second, untouched final exam (12 recordings chosen from labels only, scored once: 33.1 million cells) reads CA / OS / log 1.18 / 1.19 / 1.18x at 1e-4, upper 95 % limits 1.21-1.23x, and 2.12 / 2.15 / 2.12x at 1e-6, upper limits 2.63-2.71x; re-analysed with one fixed detector for the movers (32.3 million cells) 1.18x and 2.10x, and from the labels alone (40.8 million cells, unlabelled movers kept in) 1.42x and 22x. Round 3 traced the excess at 1e-6 to two places: a few cells at a fixed range and speed that hold a steady signal from one direction (not noise; 41 % of the excess) and the columns next to the strong reflectors (38 %); balancing those neighbours too (balance_channels(neighbours=2)) brings the tuning data to CA 1.41x, OS and log 1.33x at 1e-6 (upper limits 1.77-1.87x, the larger of the two intervals' limits) with the same detections; the third exam (the last 2 unused recordings, 0.58 million cells, scored once) reads 1.06-1.11x at 1e-4 (upper limits 1.48-1.56x) and is too small to test 1e-6 (1 alarm, 0.6 expected). The radar's own mover checks remove cells that hold many alarms, so they are not independent of the count. Measured looks are a second-moment approximation (balance the channels too) and can hide a target inside a coherent echo's column (signal_gate is the opt-in guard). The first exam (round 1) failed on a car that the old noise-only rule let in. No second radar qualifies: Glasgow 5.8 GHz and Rad-R (cascaded 77 GHz) carry persistent Doppler lines, KTH/SAAB has too few cells (CA 1.53x and log 0.83x at 1e-4), RaDICaL and ColoRadar are unreachable, RADIal (moving, Doppler-multiplexed) has no rule-defined noise cells; of a dozen more checked in round 3, RT-Pose measures too slow a speed range to leave noise-only cells and RaDelft, K-Radar and HuPR need an access request. On CARRADA maps CA, OS and log land at 0.82-1.06x at 1e-2 and find 99-100 % of labelled objects (chance 44-54 %). Not yet proven: Box 1: a new untouched exam (this radar or another), scored once against the bar as changed on 16 Dec 2026. Wider scope: another radar's raw noise (multi-channel, still platform, no persistent spurs, 10-30 million noise-only cells) would extend the scope; RaDelft, K-Radar and HuPR need an access request. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/02_range_doppler_cfar.ipynb)

**What you will learn:** what radar noise looks like statistically; why a
fixed detection threshold fails; how a **CFAR** detector (Constant False Alarm
Rate) sets its threshold from the noise around each cell; how to remove echoes
from things that do not move; and why a strong target can hide a weak one
next to it. Every target found is checked against the truth for **range and
velocity**.

**Before this:** [Tutorial 1](01_first_frame.md) (range and Doppler FFTs).

---

## 1. The detection problem

After the two FFTs, the range-Doppler map holds one power value per
(velocity, range) cell: 128 × 256 = 32 768 cells. A handful contain an echo;
the rest contain only receiver noise. The detector must say "target" or "no
target" for every cell. It can make two kinds of mistake:

- a **miss** — a real target below the threshold;
- a **false alarm** — noise above the threshold.

Lowering the threshold trades misses for false alarms. Radar engineers fix the
false-alarm probability `Pfa` (say one in a million cells) and then detect as
much as possible. To do that, you need to know how noise behaves.

## 2. What noise power looks like

Receiver noise is random in amplitude and phase: each complex sample is
Gaussian in its real and imaginary parts. The *power* `|x|²` of such a sample
follows an **exponential distribution**: if its average is `m`, the chance
that one noise cell exceeds `a·m` is

```
P(noise > a·m) = exp(−a)
```

Let's check that on simulated noise (no targets at all):

```python
import numpy as np
import radarbench as orad
from radarbench import cfar

radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=4)

noise_only = orad.simulate_frame(radar, [], rng=1)
rd = orad.range_doppler(noise_only, radar, static_clutter_removal=False)
p1 = np.abs(rd[0]) ** 2                     # power in one receiver's map
m = p1.mean()
for a in (1, 3, 6):
    print(f"P(power > {a} x mean): measured {np.mean(p1 > a * m):.4f}, exp(-{a}) = {np.exp(-a):.4f}")
```

```text
P(power > 1 x mean): measured 0.3645, exp(-1) = 0.3679
P(power > 3 x mean): measured 0.0503, exp(-3) = 0.0498
P(power > 6 x mean): measured 0.0024, exp(-6) = 0.0025
```

So if we knew the mean noise `m` exactly, the threshold for `Pfa = 10⁻⁶` would
be `a·m` with `a = −ln(10⁻⁶) = 13.8`.

**Why not just measure `m` once and use a fixed threshold?** Because the noise
floor is not the same everywhere. Clutter (rain, ground, sea), leakage close
to the radar and the sidelobes of strong targets all raise the local floor. A
fixed threshold that is right in a quiet area makes a burst of false alarms in
a noisy one, and one set for the noisy area misses weak targets elsewhere.

!!! tip blip "Blip's key idea"
    Ping! CFAR does not ask "is this cell bright?" but "is this cell bright
    *compared with the noise around it*?". Measure the local noise, multiply by `α`,
    and the false-alarm rate stays the one you asked for, in quiet places and noisy
    ones.

## 3. Cell-averaging CFAR

CFAR estimates the noise **locally**, separately for each "cell under test":

```
 [train train train] [guard] [CELL] [guard] [train train train]
```

- **Training cells** around the cell are averaged to estimate the local mean
  noise `s`.
- **Guard cells** right next to it are skipped, because a target's own energy
  spreads into its neighbours and would inflate the estimate.
- The cell is a detection if `power > α·s`.

Because `s` is an average of only `N` noisy cells, it is itself random, so the
factor `α` has to be a bit larger than 13.8 to keep the same false-alarm rate.
For exponential noise the exact answer is (theory notes, section 6)

```
Pfa = (1 + α/N)^(−N)      →      α = N · (Pfa^(−1/N) − 1)
```

When several receivers are added together (here 4) the noise follows a Gamma
distribution instead and the library solves the equivalent equation
numerically; you just tell it `n_integrated`.

```python
N = 16
print(f"alpha for N={N}, Pfa=1e-3: formula {N * (1e-3 ** (-1 / N) - 1):.3f}, "
      f"library {cfar.alpha_ca(N, 1e-3):.3f}")

# The promise of CFAR: the false-alarm rate is what you asked for.
rng = np.random.default_rng(0)
false_alarms = cells = 0
for _ in range(20):
    rd = orad.range_doppler(orad.simulate_frame(radar, [], rng=rng), radar, static_clutter_removal=False)
    hits = orad.ca_cfar_2d(orad.noncoherent_power(rd), pfa=1e-3, n_integrated=radar.n_rx)
    false_alarms += hits.mask.sum()
    cells += hits.mask.size
print(f"asked for Pfa = 1e-3, measured {false_alarms / cells:.2e} over {cells} noise cells")
```

```text
alpha for N=16, Pfa=1e-3: formula 8.639, library 8.639
asked for Pfa = 1e-3, measured 1.13e-03 over 655360 noise cells
```

The measured rate is close to the requested one (a little higher because the
Hann window makes neighbouring FFT bins slightly correlated, which the formula
assumes they are not).

## 4. A scene: cyclist, car, child and a wall

```python
targets = [
    orad.Target(range=12, velocity=-4.0, snr_db=-10, label="cyclist"),   # approaching
    orad.Target(range=25, velocity=6.0, snr_db=-5, label="car"),
    orad.Target(range=26, velocity=6.6, snr_db=-26, label="child"),      # weak, right next to the car
    orad.Target(range=35, velocity=0.0, snr_db=15, label="wall"),        # strong, does not move
]
raw = orad.simulate_frame(radar, targets, rng=2)
truth = [t.at(radar.dwell_time / 2) for t in targets]   # states at mid-frame
movers = [t for t in truth if t.velocity != 0]
```

### Step 1: remove what does not move

The wall reflects the same echo in every chirp. Subtracting the average chirp
removes everything that is identical from chirp to chirp — a notch at zero
velocity. (The library subtracts a *window-weighted* average, so a moving
target leaves no ghost at v = 0; see theory section 5.) The price: anything
truly at zero radial velocity disappears too, such as a person crossing
exactly sideways.

!!! tip blip "Blip's warning"
    Clutter: my nemesis. Subtracting the average chirp deletes everything that does
    not change from chirp to chirp, walls included, but also anything at exactly
    zero radial velocity, such as a person crossing sideways. It is a notch at 0
    m/s, not a magic wand.

```python
def detect(raw, clutter_removal, cfar_fn):
    rd = orad.range_doppler(raw, radar, static_clutter_removal=clutter_removal)
    power = orad.noncoherent_power(rd)
    hits = cfar_fn(power, pfa=1e-6, n_integrated=radar.n_rx)
    peaks = orad.local_maxima(power, hits.mask)    # one cell per target, not a blob
    return orad.extract_detections(rd, power, peaks, hits.noise, radar,
                                   radar.range_axis(), radar.velocity_axis())

for removal in (False, True):
    dets = detect(raw, removal, orad.ca_cfar_2d)
    print(f"clutter removal {removal!s:5}: {len(dets)} detections at",
          sorted((round(d.range, 1), round(d.velocity, 1)) for d in dets))
```

```text
clutter removal False: 3 detections at [(12.0, -4.0), (25.0, 6.0), (35.0, -0.0)]
clutter removal True : 2 detections at [(12.0, -4.0), (25.0, 6.0)]
```

Without clutter removal the wall is detected as a target at 0 m/s. With it,
the wall is gone. But the child at 26 m is missing either way.

### Step 2: why the child is missed — masking

The child is only 1 m and 0.6 m/s from the car, and 21 dB weaker. The car sits
in the child's *training cells*, so the noise estimate `s` (an average) is
dragged far above the real noise, and the threshold with it. This is called
**masking**.

```python
rd = orad.range_doppler(raw, radar)
power = orad.noncoherent_power(rd)
ca = orad.ca_cfar_2d(power, pfa=1e-6, n_integrated=radar.n_rx)
d = np.argmin(abs(radar.velocity_axis() - 6.6))
r = np.argmin(abs(radar.range_axis() - 26.0))
true_noise = np.median(power) / 0.92      # median of Gamma(4) noise is 0.92 x its mean
print(f"child cell: power {orad.to_db(power[d, r] / true_noise):.1f} dB above the true noise")
print(f"CA-CFAR noise estimate there: {orad.to_db(ca.noise[d, r] / true_noise):.1f} dB above the true noise")
print(f"CA-CFAR threshold:            {orad.to_db(ca.threshold[d, r] / true_noise):.1f} dB")
```

```text
child cell: power 14.8 dB above the true noise
CA-CFAR noise estimate there: 16.5 dB above the true noise
CA-CFAR threshold:            23.8 dB
```

The child's echo is about 15 dB above the real noise: easily detectable in
a quiet place. But the car's energy in the training cells pushed the CA-CFAR
noise estimate 16 dB *above* the real noise, so the threshold (estimate × α)
ends up near 24 dB, above the child. The fix is a noise estimator that is not
fooled by a few strong training cells.

!!! tip blip "Blip's warning"
    When a weak target vanishes next to a strong one, suspect masking before you
    suspect the radar. Here the car lifted CA-CFAR's threshold to about 24 dB above
    the noise, over the child's 15 dB echo.

### Step 3: ordered-statistic CFAR

**OS-CFAR** sorts the training cells and uses the `k`-th smallest (by default
the one 75 % of the way up) as the noise estimate. A few very strong cells —
the car — end up at the top of the sorted list and are simply ignored. The
factor `α` is recalculated for this estimator so `Pfa` stays as requested.
There is no neat formula for it, so the library computes it once by averaging
over simulated noise; that is why the first OS-CFAR call takes a few seconds.

```python
dets = detect(raw, True, orad.os_cfar_2d)
print(f"OS-CFAR: {len(dets)} detections at", sorted((round(d.range, 2), round(d.velocity, 2)) for d in dets))
```

```text
OS-CFAR: 3 detections at [(11.98, -4.0), (25.04, 6.0), (26.04, 6.56)]
```

All three movers are found, and nothing else.

A third option is **log-CFAR** (`cfar_method="log"`). It averages the *logarithm* of the
training cells, which is the same as taking their **geometric** mean. A logarithm squashes
big numbers, so one loud neighbour 1000 times stronger than the noise only nudges the
threshold up, instead of dragging it far above a nearby weak target. The price is small:
in plain noise it needs roughly 0.3–0.5 dB more signal than cell averaging for the same
detection probability.

<!-- notebook-code
# Picture the masking: power along range at the child's velocity, with both thresholds
import matplotlib.pyplot as plt
os_ = orad.os_cfar_2d(power, pfa=1e-6, n_integrated=radar.n_rx)
ra = radar.range_axis()
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ra, orad.to_db(power[d] / true_noise), color="0.3", lw=1, label="power")
ax.plot(ra, orad.to_db(ca.threshold[d] / true_noise), "--", label="CA-CFAR threshold")
ax.plot(ra, orad.to_db(os_.threshold[d] / true_noise), "--", label="OS-CFAR threshold")
for t in truth[1:3]:
    ax.axvline(t.range, color="r", alpha=0.3)
ax.set(xlim=(15, 35), xlabel="range (m)", ylabel="dB above true noise",
       title=f"Cut at {radar.velocity_axis()[d]:.2f} m/s (red lines: car and child)")
ax.legend(); plt.show()
-->

## 5. Check against the truth: range and velocity

```python
scores = orad.match_detections(dets, movers, max_range_error=1.0)
print(orad.report([scores]))
for s in scores:
    assert s.matched, s.truth.label
    assert abs(s.range_error) < 0.5 * radar.range_resolution
    assert abs(s.velocity_error) < 0.5 * radar.velocity_resolution     # Doppler vs truth
```

```text
target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
cyclist         1.00           -0.01           0.01           -0.00           0.00           0.08
car             1.00            0.02           0.02           -0.00           0.00           0.01
child           1.00            0.02           0.02           -0.04           0.04           0.01
Pd   = detection rate (fraction of frames in which the target was found)
bias = mean error (measured minus truth: systematic offset)
rms  = root-mean-square error (typical error size, including scatter)
```

Every target is within a fraction of a bin in both range and velocity. The
child's velocity error (4 cm/s, an eighth of a bin) is the largest because its
peak sits on the skirt of the much stronger car.

## 6. The same in one line

`RadarPipeline` does all of this (clutter notch, FFTs, CFAR, peak picking,
interpolation, angle). Choose the detector with a setting. (The pipeline
leaves the clutter-notch cells out of OS-CFAR's training, which changes the
number of training cells near zero velocity, so it calibrates a few more
thresholds on first use: expect 10–30 s once, then ~0.1 s per frame.)

```python
settings = orad.PipelineSettings(cfar_method="os")
result = orad.RadarPipeline(radar, settings).process(raw)
print(orad.report([orad.match_detections(result.detections, movers, max_range_error=1.0)]))
```

```text
target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
cyclist         1.00            0.00           0.00           -0.00           0.00           0.08
car             1.00            0.00           0.00           -0.00           0.00           0.01
child           1.00           -0.00           0.00           -0.04           0.04           0.01
Pd   = detection rate (fraction of frames in which the target was found)
bias = mean error (measured minus truth: systematic offset)
rms  = root-mean-square error (typical error size, including scatter)
```

### When you don't know how much was averaged

`n_integrated` matters. Averaging K independent looks makes noise smoother:
with K = 1 a noise cell tops 4.6x its mean 1 % of the time, with K = 24 almost
never. Tell CFAR a K that is too small and it guards against spikes that are
not there: it false-alarms far less than you asked *and* misses weak targets.

For raw data you know K (the channels you added). For a map someone else made,
like a public dataset's range-Doppler images, you often don't. RadarBench can
measure it from the map: it divides each cell by its neighbourhood's average
(removing slow level changes), measures how spread out the log of that ratio
is, and finds the Gamma(K) with the same spread. Strong targets are set aside
first, so they don't distort the answer.

```python
rng = np.random.default_rng(0)
smooth = rng.gamma(24, 1 / 24, (5, 128, 256))        # noise that averaged 24 looks
print("measured K:", orad.cfar.estimate_n_integrated(smooth))
for k in (4, orad.cfar.estimate_n_integrated(smooth)):
    rate = np.mean([orad.ca_cfar_2d(m, pfa=1e-2, n_integrated=k).mask.mean() for m in smooth])
    print(f"told K = {k:2d}: false-alarm rate {rate:.4f} (asked for 0.0100)")
```

On real 77 GHz maps from the CARRADA dataset this measures 23–24 looks (not
the radar's 8 channels), and with that K the CFAR false-alarms at 0.82–1.06x
its design rate of 1e-2 (stricter settings could not be tested there). See [RadarBench on real data](../validation.md#7-cfar-false-alarms-and-false-tracks-carrada-77-ghz-maps).

### When the noise floor is not flat across range

CFAR guesses the noise under the cell it is testing from the cells around it. That only works
if the noise level is the same (or changes slowly) across those neighbours. On real radars it
often is not, *along range*:

- the receiver's **anti-alias filter** (a filter that removes frequencies above what the ADC can
  sample) rolls the noise floor off by several dB over the last few range bins;
- **leakage** (transmitted signal reaching the receiver directly) lifts the floor near zero range;
- a strong still object's **phase noise** (tiny random jitter in its echo's phase) smears its
  energy over every velocity in its range column, painting a vertical stripe on the map.

The training window spans many range columns, so beside such an edge or stripe it averages
quiet and loud columns together, gets the wrong noise level, and false-alarms more than asked.

`equalise=True` fixes this with one observation: inside one range column the noise is the same at
every velocity, and real targets fill only a few velocity cells. So the **median over Doppler** of
each column is a good measure of that column's floor (a median ignores a few strong values).
CFAR divides the map by it, which makes the floor flat, and then runs as usual. That median is
itself a little noisy, and at very strict settings a few per cent of threshold error matters, so
CFAR also measures how noisy it is (`orad.cfar.gain_log_variance`) and raises its threshold by
exactly the amount that noise needs.

```python
rng = np.random.default_rng(1)
floor = np.ones(256)
floor[200:] = 10 ** (-np.linspace(0, 6, 56) / 10)   # filter roll-off: -6 dB over the last 56 bins
floor[3] = 4.0                                      # a leakage stripe near zero range
maps = rng.gamma(8, 1 / 8, (6, 128, 256)) * floor   # 8 channels summed, uneven floor
for eq in (False, True):
    rate = np.mean([orad.ca_cfar_2d(m, pfa=1e-3, n_integrated=8, equalise=eq).mask.mean() for m in maps])
    print(f"equalise={eq!s:5}: false-alarm rate {rate:.5f} (asked for 0.00100)")
assert rate < 1.3e-3
```

```text
equalise=False: false-alarm rate 0.00391 (asked for 0.00100)
equalise=True : false-alarm rate 0.00104 (asked for 0.00100)
```

On real raw noise from a TI AWR1843 car radar (26.3 million cells with no object in them, from
three recordings), plain CA-CFAR reads 6.9x its design rate at 1e-4 and 34x at the library's
default 1e-6; with `equalise=True` CA, OS and log-CFAR read 1.13–1.15x and 1.82–2.01x. That is
not within 2x at 1e-6, and 1e-6 was reachable on one radar only, so CFAR stays beta. Detection
of real targets with `equalise=True` has not been checked on real data yet (only on synthetic
data). In `RadarPipeline`, turn it on with `PipelineSettings(cfar_equalise=True)`. See
[RadarBench on real data](../validation.md#8-cfar-on-real-receiver-noise-ti-awr1843-and-kthsaab).
Use `equalise=True` on real data whose Doppler axis has 16 rows or more; when you measure
`n_integrated` from such maps, use `estimate_n_integrated(maps, equalise=True)` so both see the
same flattened map.

!!! tip blip "Blip's challenge"
    A false alarm! The horror. Try `pfa=1e-3` instead of `1e-6` on the noise-only
    frame: with 128 × 256 = 32,768 cells, about 33 noise cells per map should cross
    the threshold. CFAR keeps exactly the promise you ask it to keep.

## What you did

- Noise power is exponential, so a threshold `α × local noise` fixes the
  false-alarm rate; CA-CFAR computes `α` exactly from the number of training
  cells.
- Static clutter removal deletes non-moving echoes (and anything at exactly
  zero radial speed).
- A strong neighbour in the training cells **masks** weak targets with
  CA-CFAR; OS-CFAR ignores the strongest training cells and finds them.
- You checked range **and** velocity of every target against the truth.

**Try it:** set the child's `snr_db` to −30 and see which detector still finds
it; change `pfa` to `1e-3` and count the false alarms. In
[Tutorial 8](08_studio_plugin.md) you will write your own CFAR and score it
against these two.

!!! tip blip "Blip's recap"
    Noise power is exponential, so `α × local noise` fixes the false-alarm rate, and
    OS-CFAR shrugs off a strong neighbour. Every mover landed within a fraction of a
    bin in range *and* velocity; the child's 4 cm/s error is about an eighth of a
    velocity bin. ...echo received.

**Next:** [Tutorial 3](03_angle_point_clouds.md) — direction finding with
several antennas, and 3-D point clouds.
