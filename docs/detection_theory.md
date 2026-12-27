# Detection theory: will the radar see it?

This guide builds up, from first principles, how a radar decides "target or
no target", why real targets are harder to see than a steel sphere, and how
adding up pulses helps. Every number below comes from
`radarbench.detection_theory` and every code block runs as written (the test
suite executes them). The output printed under each block is what it gave
when this page was written.

**SNR convention used everywhere on this page:** `snr_db` is the average
signal-to-noise ratio of **one pulse** (one sample going into the
integrator). Where pulses are added coherently, the integrated SNR is that
value plus `10 log10(N)`.

---

## 1. A detection is a threshold test on noisy numbers

After the range and Doppler FFTs, each cell of the map holds one complex
number. Its **power** (magnitude squared) is what the detector looks at.

* With **noise only**, the receiver's thermal noise is complex Gaussian (its
  real and imaginary parts are independent bell curves). The power of such a
  number follows an *exponential* distribution: usually small, occasionally
  large. If we scale everything so the average noise power is 1, the chance
  that noise alone exceeds a level `T` is exactly `exp(-T)`.
* With **an echo plus noise**, the power is usually larger, but noise can push
  it down too.

The detector says "target" whenever the power crosses a threshold `T`. Two
probabilities describe it:

* **Pfa**, the probability of a *false alarm*: noise alone crosses `T`.
* **Pd**, the probability of *detection*: echo plus noise crosses `T`.

You pick Pfa first (a radar with a million cells per second and Pfa = 1e-6
raises one false alarm per second), which fixes `T`. Then Pd depends only on
the SNR.

```python
import math
from radarbench import detection_theory as dt

t = dt.threshold_from_pfa(1e-6)
print(f"threshold = {t:.2f} x noise power ({10 * math.log10(t):.1f} dB)")
for snr in (10, 13.2, 16):
    print(f"SNR {snr:4.1f} dB -> Pd = {dt.probability_of_detection(snr, 1e-6):.3f}")
```

```text
threshold = 13.82 x noise power (11.4 dB)
SNR 10.0 dB -> Pd = 0.248
SNR 13.2 dB -> Pd = 0.902
SNR 16.0 dB -> Pd = 1.000
```

Notice how steep this is: 3 dB more SNR turns "seen one time in four" into
"seen nine times in ten". The 13.2 dB figure for Pd = 0.9, Pfa = 1e-6 is the
classic textbook number for a steady target (Richards; Skolnik).

**How it is computed (exactly).** The echo-plus-noise power follows a
non-central distribution whose tail is Marcum's Q function. RadarBench
evaluates it as a series: the echo can be thought of as adding a random
(Poisson) number `k` of extra "noise-like" units, and each `k` gives an ordinary
Gamma-distribution tail. That series is exact; it stops only once further
terms change nothing at machine precision.

### The ROC curve

Lowering the threshold catches more targets **and** more noise. Plotting Pd
against Pfa for all thresholds, at one SNR, gives the *receiver operating
characteristic* (ROC):

```python
pfa, pd = dt.roc_curve(10.0, pfa=[1e-8, 1e-6, 1e-4, 1e-2])
for f, d in zip(pfa, pd):
    print(f"Pfa {f:.0e} -> Pd {d:.3f}")
```

```text
Pfa 1e-08 -> Pd 0.067
Pfa 1e-06 -> Pd 0.248
Pfa 1e-04 -> Pd 0.616
Pfa 1e-02 -> Pd 0.942
```

---

## 2. Why a target's echo fluctuates

A real target is not one reflecting point. A drone has arms, motors, a
battery box and spinning blades; a car has panels, wheels and mirrors. Each
part reflects a little wave, and the radar receives the **sum** of all of
them. Each little wave's phase depends on its distance to the radar measured
in wavelengths, and at 10 GHz a wavelength is 3 cm. Turn the target by a
fraction of a degree and some path lengths change by a centimetre: waves that
were adding now cancel, or the other way round. So the echo power (the radar
cross section, RCS) jumps around even though the target hardly moved.

Swerling (1960) described this with two questions:

1. **What does the spread of echo powers look like?**
    * *Many similar scatterers, none dominant* (most aircraft, a drone seen
      from the side): the sum of many random phasors is complex Gaussian, so the
      power is **exponential**: deep fades are common. Chi-square with 2 degrees
      of freedom.
    * *One big scatterer plus many small ones* (a ship's superstructure, a
      car's flat panel, a drone with a large flat battery face toward you): the
      big one keeps the echo from fading out completely. Chi-square with 4
      degrees of freedom; fades are rarer.
2. **How fast does it change?**
    * *Scan to scan*: constant during the few milliseconds the radar looks at
      it, different on the next look (slow aspect changes: an aircraft flying
      straight, a ship rolling slowly).
    * *Pulse to pulse*: different on every pulse (a tumbling or vibrating
      target, or a radar that changes frequency every pulse: a new frequency
      reshuffles all the phases).

| case | spread | changes | physical example |
|---|---|---|---|
| 0 (steady) | none | never | sphere, corner reflector |
| 1 | exponential | scan to scan | aircraft or quadcopter seen at a slowly changing angle |
| 2 | exponential | pulse to pulse | tumbling drone, or case 1 with frequency agility |
| 3 | 4-DOF | scan to scan | ship, car, drone with one dominant face |
| 4 | 4-DOF | pulse to pulse | case 3 target with frequency agility, vibrating ship |

### What fluctuation costs

At the same **average** SNR a fluctuating target is detected less often when
you need high Pd, because sometimes it is in a fade:

```python
names = {0: "steady (sphere)", 1: "Swerling 1", 2: "Swerling 2", 3: "Swerling 3", 4: "Swerling 4"}
for case, name in names.items():
    pd = dt.probability_of_detection(13.2, 1e-6, swerling=case)
    need = dt.required_snr_db(0.9, 1e-6, swerling=case)
    print(f"{name:16s} Pd at 13.2 dB = {pd:.3f}   needs {need:5.2f} dB for Pd = 0.9")
```

```text
steady (sphere)  Pd at 13.2 dB = 0.902   needs 13.18 dB for Pd = 0.9
Swerling 1       Pd at 13.2 dB = 0.532   needs 21.14 dB for Pd = 0.9
Swerling 2       Pd at 13.2 dB = 0.532   needs 21.14 dB for Pd = 0.9
Swerling 3       Pd at 13.2 dB = 0.629   needs 17.30 dB for Pd = 0.9
Swerling 4       Pd at 13.2 dB = 0.629   needs 17.30 dB for Pd = 0.9
```

With one pulse, "scan to scan" and "pulse to pulse" are the same thing, so
cases 1 = 2 and 3 = 4. The extra SNR a fluctuating target needs (8 dB for case
1, 4 dB for case 3 here) is the **fluctuation loss**
(`dt.fluctuation_loss_db`). For case 1 with one pulse it has a closed form you
can check by hand: `Pd = Pfa^(1/(1+SNR))`.

You do not have to trust the formulas: simulate the target and the noise, and
count.

```python
mc = dt.monte_carlo_pd(13.2, 1e-6, swerling=1, n_trials=200_000, seed=1)
print(f"exact {dt.probability_of_detection(13.2, 1e-6, swerling=1):.4f}   Monte Carlo {mc:.4f}")
```

```text
exact 0.5320   Monte Carlo 0.5310
```

(The Monte Carlo standard error here is `sqrt(0.53 x 0.47 / 200000)` = 0.0011.)

---

## 3. Why integrating pulses helps

One pulse rarely has enough SNR. Radars send many and add them up.

* **Coherent integration** adds the complex samples (this is what the Doppler
  FFT does). The echo is the same arrow every time, so the arrows line up:
  amplitude grows by N, power by N². Noise arrows point in random directions,
  so noise power grows only by N. SNR gain: exactly **N** (`10 log10 N` dB).
* **Non-coherent integration** first takes the power of each sample, then
  adds. Phase is thrown away, so noise no longer partly cancels; the gain is
  less than N. The shortfall is the **integration loss**.

```python
for n in (1, 10, 100):
    print(f"N = {n:3d}: coherent gain {dt.coherent_integration_gain_db(n):5.2f} dB, "
          f"non-coherent gain {dt.noncoherent_integration_gain_db(0.9, 1e-6, n):5.2f} dB, "
          f"loss {dt.integration_loss_db(0.9, 1e-6, n):4.2f} dB")
```

```text
N =   1: coherent gain  0.00 dB, non-coherent gain  0.00 dB, loss 0.00 dB
N =  10: coherent gain 10.00 dB, non-coherent gain  7.92 dB, loss 2.08 dB
N = 100: coherent gain 20.00 dB, non-coherent gain 14.44 dB, loss 5.56 dB
```

Why use non-coherent integration at all? Because coherent addition only works
while the echo's phase is predictable. A target whose phase is random from
pulse to pulse (cases 2 and 4, or a frequency-agile radar) gets **no**
coherent gain: its echoes add like noise. But for those targets non-coherent
integration does something extra: it averages the fades away. Look at the
per-pulse SNR needed with 10 pulses summed non-coherently:

```python
for case in range(5):
    print(f"case {case}: per-pulse SNR for Pd 0.9 with 10 pulses summed = "
          f"{dt.required_snr_db(0.9, 1e-6, 10, case):5.2f} dB")
```

```text
case 0: per-pulse SNR for Pd 0.9 with 10 pulses summed =  5.27 dB
case 1: per-pulse SNR for Pd 0.9 with 10 pulses summed = 13.50 dB
case 2: per-pulse SNR for Pd 0.9 with 10 pulses summed =  6.29 dB
case 3: per-pulse SNR for Pd 0.9 with 10 pulses summed =  9.60 dB
case 4: per-pulse SNR for Pd 0.9 with 10 pulses summed =  5.81 dB
```

Case 2 now needs only 1 dB more than a steady target (it was 8 dB with one
pulse): ten independent looks almost never all land in a fade. Case 1 still
needs 8 dB more, because its ten pulses all share the same fade. This is why
frequency agility helps against fluctuating targets.

**How the fluctuating cases are computed.** If the target's total energy over
the N pulses is Gamma-distributed (shape 1 for case 1, 2 for case 3, N for case
2, 2N for case 4), averaging the steady-target series over it turns the
Poisson weights into negative-binomial weights. One exact formula then covers
all five cases. The classic closed forms (Swerling; DiFranco & Rubin; Meyer &
Mayer) are also in `dt.pd_closed_form`; the tests check they agree to 1e-11.

### Approximations, and how wrong they are

Two well-known shortcut formulas give the required SNR without any series:
Albersheim's (steady target only) and Shnidman's (all cases).

```python
from radarbench import budget

print(f"exact      {dt.required_snr_db(0.9, 1e-6, 10):.2f} dB")
print(f"Albersheim {budget.albersheim_snr_db(0.9, 1e-6, 10):.2f} dB")
print(f"Shnidman   {dt.shnidman_snr_db(0.9, 1e-6, 10):.2f} dB")
print(f"Swerling 1: exact {dt.required_snr_db(0.9, 1e-6, 10, 1):.2f} dB, "
      f"Shnidman {dt.shnidman_snr_db(0.9, 1e-6, 10, 1):.2f} dB")
```

```text
exact      5.27 dB
Albersheim 4.99 dB
Shnidman   5.33 dB
Swerling 1: exact 13.50 dB, Shnidman 13.58 dB
```

Measured against the exact values over each formula's stated range:

* **Albersheim** (1e-7 ≤ Pfa ≤ 1e-3, N up to 8096): within ±0.35 dB for
  0.3 ≤ Pd ≤ 0.9, but optimistic at low Pd: −0.9 dB at Pd = 0.2 and up to
  −4.1 dB at Pd = 0.1, Pfa = 1e-3.
* **Shnidman** (1e-9 ≤ Pfa ≤ 1e-3, N ≤ 100): steady target within 0.3 dB;
  fluctuating cases within 0.5 dB for 0.3 ≤ Pd ≤ 0.9, up to about 1 dB at the
  edges (Pd = 0.1, 0.95, 0.99).

Use them for quick hand estimates; use `required_snr_db` when it matters.

---

## 4. M-of-N (binary) integration

Another way to combine pulses: threshold **each** pulse, then declare a target
if at least M of the N pulses crossed. It needs no memory of the powers, only
a count, and one strong interfering spike can contribute at most one "hit".

The probability that at least M of N independent trials succeed is a binomial
tail: `sum over k = M..N of C(N, k) p^k (1-p)^(N-k)`. It is applied twice:
once to the single-pulse false-alarm probability (we choose the per-pulse
threshold so the *overall* Pfa is what you asked for) and once to the
single-pulse Pd. For scan-to-scan targets (cases 1 and 3) the pulses share one
fade, so they are only independent *given* the target power; the binomial
result is then averaged over the power distribution.

Which M? M = 1 fires on any noise spike, so its threshold must be very high.
M = N fails if any single pulse fades. The best is in between:

```python
for m in (1, 3, 6, 10):
    print(f"{m:2d}-of-10: {dt.m_of_n_required_snr_db(0.9, 1e-6, m, 10):5.2f} dB per pulse")
print("best:", dt.optimal_m(10, 0.9, 1e-6))
```

```text
 1-of-10: 10.54 dB per pulse
 3-of-10:  7.21 dB per pulse
 6-of-10:  6.39 dB per pulse
10-of-10:  8.52 dB per pulse
best: (6, 6.388561956632657)
```

Compare with summing the powers (5.27 dB, section 3): the binary rule costs
about 1.1 dB here, the price of keeping only one bit per pulse. The optimum
M = 6 matches Shnidman's fit `M ≈ 10^-0.02 N^0.8` = 6.0.

---

## 5. From detection to range: the detectability factor

The radar equation tells you the SNR at each range (it falls as `1/R^4`).
Detection theory tells you the SNR you *need*: this required SNR is the
**detectability factor** `D`. The maximum range is where the two meet.
Using a single steady-target number (13 dB, say) for every target overstates
the range of anything that fluctuates. `budget.max_detection_range_target`
uses the exact `D` for the Swerling case you choose:

```python
from radarbench import FMCW

wf = FMCW(fc=77e9, bandwidth=300e6, chirp_duration=40e-6, idle_time=10e-6,
          sample_rate=10e6, n_samples=256, n_chirps=64, n_rx=4)       # a 77 GHz automotive-style radar
hw = budget.RadarHardware(tx_power_w=0.01, tx_gain_db=12, rx_gain_db=12, noise_figure_db=12)
for case, what in [(0, "corner reflector"), (1, "tumbling drone"), (3, "ship / car")]:
    r = budget.max_detection_range_target(wf, hw, rcs=0.01, pd=0.9, pfa=1e-6, swerling=case)
    print(f"{what:17s} (case {case}): {r:6.1f} m")
```

```text
corner reflector  (case 0):   23.8 m
tumbling drone    (case 1):   14.9 m
ship / car        (case 3):   18.7 m
```

The same 0.01 m² average RCS, and the drone is seen only 63 % as far: 8 dB of
fluctuation loss divided by 40 dB per decade of range (the R⁴ law). Here the
Doppler FFT already added the 64 chirps coherently, and the powers of the four
receivers are added, as `RadarPipeline` does: four "looks" per dwell. If one beam
points at the target instead, pass `coherent_rx=True` (one look, a little further,
but only in that direction). `budget.link_budget(..., swerling=k)` reports the exact
Pd at a given range next to the Albersheim estimate; the CFAR's own loss, about 1 dB,
comes on top.

Detection probability says whether a target is *seen*; how accurately its
range and velocity are measured once seen is a separate question (see the
range/velocity error metrics in `radarbench.metrics` and `radarbench.bench`).

---

## 6. Plots

`dt.plot_roc` and `dt.plot_pd_vs_snr` draw the two classic families of curves
(matplotlib is optional: `pip install radarbench[plot]`):

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
dt.plot_roc((5, 8, 10, 13, 16), n_pulses=1, swerling=0, ax=axes[0])
dt.plot_pd_vs_snr(pfa=1e-6, n_pulses=1, ax=axes[1])
fig.tight_layout()
fig.savefig("detection_curves.png", dpi=120)
```

The left panel shows each extra 3 dB of SNR pushing the ROC curve toward the
top-left corner (high Pd at low Pfa). The right panel shows the steady
target's steep S-curve and the much flatter curves of the fluctuating cases:
they rise earlier (a fluctuating target sometimes flares up) but reach Pd = 0.9
much later.

---

## API summary

| function | what it gives |
|---|---|
| `threshold_from_pfa`, `pfa_from_threshold` | exact threshold for N summed noise powers |
| `probability_of_detection` | exact Pd, Swerling 0–4, coherent or non-coherent |
| `pd_closed_form` | textbook closed forms, cases 1–4 (cross-check) |
| `monte_carlo_pd` | simulated Pd (the generative model written out) |
| `roc_curve` | Pd vs Pfa at fixed SNR |
| `required_snr_db`, `detectability_factor_db` | exact per-pulse SNR for a Pd/Pfa/N/case |
| `shnidman_snr_db` (and `budget.albersheim_snr_db`) | closed-form approximations |
| `coherent_integration_gain_db`, `noncoherent_integration_gain_db`, `integration_loss_db` | integration |
| `fluctuation_loss_db` | extra SNR a fluctuating target needs |
| `binary_integration_probability`, `m_of_n_pd`, `m_of_n_required_snr_db`, `optimal_m` | M-of-N |
| `plot_roc`, `plot_pd_vs_snr` | matplotlib figures |
| `budget.max_detection_range_target`, `budget.detectability_factor_db` | range for a target type |

Sources: see [References](references.md) (section "Detection theory").
