# Interference: when other radars share your street

!!! warning "Beta"
    Checked so far: Burst timing and ghost positions match theory; removal measured in simulation. Not yet proven: A real recording with a second radar nearby. See [what's proven, and what's not yet](maturity.md).

`radarbench.interference` simulates *other* radars transmitting near yours and
gives you the standard tools to clean up afterwards. Every number it produces is
checked against a closed-form prediction in `tests/test_interference.py`, and
every accuracy result reports velocity next to range.

```python
import math
import radarbench as rb
from radarbench.interference import FMCWEmitter, InterferingRadar, interpolate_corrupted

radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
hw = rb.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14)

# another car's radar 40 m away, 35 deg to the right, with a steeper chirp (0.8 GHz in 40 us
# vs our 1.2 GHz in 40 us: 20 vs 30 MHz/us)
other = InterferingRadar(FMCWEmitter.like(radar, bandwidth=0.8e9),
                         position=(40 * math.sin(math.radians(35)), 40 * math.cos(math.radians(35)), 0),
                         tx_power_w=0.016, tx_gain_db=10, seed=3)
truth = rb.Target(25.0, -6.0, -10.0, rcs=1.0)
raw = rb.simulate_frame(radar, [truth], hw, effects=[other], rng=5)
clean, mask = interpolate_corrupted(raw)            # find the bursts, fill them in
mid = truth.at(radar.dwell_time / 2)                # truth at the middle of the dwell
for d in rb.RadarPipeline(radar).process(clean).detections:
    print(f"range {d.range:.3f} m (truth {mid.range:.3f}), velocity {d.velocity:.3f} m/s (truth {mid.velocity})")
```

---

## 1. Why two radars bother each other

An FMCW radar transmits a *chirp*: a tone whose frequency rises at a steady rate,
the **slope** `S` (Hz per second). Its receiver multiplies (*mixes*) whatever
arrives with the chirp it is transmitting at that instant. An echo from a target
at range `R` left the radar `tau = 2R/c` seconds ago, when the chirp was
`S tau` lower in frequency, so the mixer outputs a steady tone at the difference,
the **beat frequency** `f_b = S tau`. An FFT of that tone is the range profile.

The mixer does not know where a signal came from. Any other transmitter in the
same band is mixed in exactly the same way: its frequency is subtracted from
ours, and the difference comes out as if it were an echo.

**Why it is so strong.** An echo travels out *and* back and only a tiny part of
the energy is scattered back by the target, so its power falls as `1/R^4`
(the radar equation). The other radar's signal travels *once*, straight from its
antenna into ours:

```
P_received = P_t G_t G_r lambda^2 / ((4 pi d)^2 L)        (Friis, one way)
```

so it falls only as `1/d^2`. Doubling the distance costs 6 dB, not 12 dB. A
16 mW car radar 60 m away arrives about 16 dB above our noise *in every single
sample*, while the echo of a person at that distance arrives about 30 dB *below*
the noise (the radar's processing gain has to dig it out). `one_way_inr(...)` computes this interference-to-noise ratio (INR); the test
`test_interference_power_follows_one_way_equation` checks the simulator against it
to 2 % (measured 41.694 vs predicted 41.694 per sample).

## 2. Why it usually looks like a burst

At the mixer output the frequency is the *difference* of the two radars'
instantaneous frequencies:

```
f_b(t) = f_ours(t) - f_theirs(t - d/c)
```

If their slope `S_i` differs from ours `S_v`, that difference changes with time at
the rate `S_v - S_i`. But the receiver only records beat frequencies inside its
**IF (anti-alias) filter**: `0 .. fs` for a complex (I/Q) ADC, `-fs/2 .. +fs/2` for
a real ADC (a real mixer cannot tell `+f` from `-f`). Both pass bands are `fs`
wide, so the difference sweeps across the pass band in

```
T_burst = fs / |S_v - S_i|
```

For our 10 MHz ADC and 30 vs 20 MHz/us slopes that is `10e6 / 10e12 = 1 us`,
10 samples of a 256-sample chirp. Outside that short window the filter blocks
it. Measured: exactly 10 samples per chirp for the complex and real ADC and
for a down-chirping interferer (`test_burst_duration_matches_band_over_slope_difference`).

**Why a short burst raises the noise floor.** Something short in time is wide in
frequency (an FFT turns a click into a flat spectrum), and on top of that the burst
*sweeps* through every beat frequency in the band. After the range FFT its energy
lands in every range bin. By Parseval's theorem (energy is the same before and
after an FFT) the average floor rises by exactly

```
rise = 1 + INR * f,      f = share of the window's energy that the bursts occupy
```

(`f` is simply the duty cycle for a rectangular window). Measured within 0.15 dB
of this for INR 10 and 25 dB (`test_noise_floor_rise_matches_inr_times_duty`). A
weak target that was a few dB above the noise disappears under the new floor;
strong spikes of the smeared burst become false alarms.

**How exact is the filter model?** The simulator applies the filter to the
*instantaneous* beat frequency (a brick wall, or `if_filter="butterworth"`).
That is accurate when the burst's time-bandwidth product `fs^2/|S_v - S_i|` is
well above 1. We checked it against an 8x oversampled mixer output filtered by an
ideal FFT filter: same burst length (within one sample at each edge) and the same
energy (within 10 %); individual samples differ by the filter's ripple (~1/sqrt(TB)).

## 3. Why equal slopes make ghosts

If the other radar is the same model (`S_i = S_v`), the difference frequency
does **not** change: it is a steady tone, exactly what an echo looks like. Their
chirp reaches us `Delta = d/c + t_offset` after ours started (`t_offset`: how much
later their chirp started), so our receiver sees an echo "delayed" by `Delta` and
reports a **ghost** at

```
R_ghost = c (Delta + (f_ours - f_theirs) / S) / 2
v_ghost = (dd/dt) / 2 + c (f_ours - f_theirs) / (2 f_centre)     (wrapped into +-v_max)
```

Two things to notice. The radar divides by 2 because it assumes a round trip,
but the path was one way, so a car closing at 12 m/s makes a ghost closing at
6 m/s. And a tiny difference between the two radars' carrier frequencies (their
crystals are never identical: 1 kHz is 13 parts per billion at 77 GHz) turns the
ghost's phase a little every chirp, which the Doppler FFT reads as speed:
1 kHz moves the ghost by 1.94 m/s. `InterferingRadar.ghost_truth(radar, t)`
returns the prediction; the pipeline finds the ghost within a quarter of a range
bin and a quarter of a velocity bin of it, while the real car in the same frame
stays within a quarter bin of its own truth
(`test_equal_slope_ghost_range_and_velocity`, four cases).

A ghost cannot be removed by looking for bursts: there is no burst. It needs the
array (it comes from one direction) or randomization (section 4.5).

## 4. How each fix works

All mitigation functions take the raw cube `(n_rx, n_chirps, n_samples)` and
return `(clean_cube, mask)`. They also exist as pipeline clutter stages
(`"mitigate_zero"`, `"mitigate_window"`, `"mitigate_interp"`, `"mitigate_null"`),
each followed by the usual zero-velocity notch:
`PipelineSettings(clutter="mitigate_interp")`.

Numbers below are from the test scene: a target 30 dB below noise per sample at
25 m, -6 m/s, an interferer 35 dB above noise 40 m away at 35 deg, bursts of
10 samples in every chirp (the floor rises about 21 dB and the target vanishes).
SINR is measured in the target's range-Doppler cell, relative to the same scene
without interference.

### 4.1 Finding the corrupted samples: `detect_interference`

Pure noise follows a known law: for I/Q data, `|x|^2` is exponential, so a sample
more than `ln(1/pfa)` times the average happens with probability `pfa`. The
"average" is estimated with the **median** over the whole frame, which the few
huge burst samples cannot drag up (a mean would be). Flags are widened by
`guard` samples each side (burst edges are weaker than the middle) and combined
across channels (a burst hits every element at once). `method="derivative"`
thresholds `x[n] - x[n-1]` instead: a difference is a high-pass filter, so slow
beat tones from strong close targets shrink but the burst, which sweeps the whole
band, does not. In the test every corrupted sample is found, with under 2.5 % of
clean samples flagged (the guard samples).

### 4.2 Zeroing and windowed zeroing: `zero_corrupted`

Set the flagged samples to zero. Cheap and effective: the floor returns to the
noise. The cost: the target's tone has a hole in it. Its amplitude drops with the
fraction of the window removed, and a hole with hard edges acts like a
rectangular "anti-window", leaking a strong target into other range bins.
**Windowed zeroing** (`taper=8`) ramps smoothly down to and up from the hole
(raised cosine), which lowers that leakage by more than 6 dB in the test, at the
price of a few more samples. Predicted SINR loss for the test burst (removed from
the middle of a Hann window, where the weights are largest) matches the
measurement within 0.7 dB.

### 4.3 Interpolation: `interpolate_corrupted`

Between bursts the beat signal is a few steady tones plus noise. A sum of `p/2`
tones obeys an exact recursion: each sample is a fixed weighted sum of the `p`
before it (an *autoregressive* model). Burg's method fits those weights to the
clean samples on both sides of the gap; the samples before the gap then predict
forward into it and the samples after predict backward, and the two predictions
are cross-faded. The tones continue through the gap, so nothing leaks and almost
no signal is lost: SINR within 0.7 dB of the interference-free scene, range and
velocity errors of the target within a quarter bin of truth.

### 4.4 Adaptive noise cancellation: `adaptive_noise_cancel`

If a second channel hears the interference but not your targets (an extra
antenna pointed at the road, or a cross-polarised one), the interference in your
channel is a filtered copy of it. A short filter `w` is fitted by least squares
on the corrupted samples (the Wiener solution that Widrow's LMS canceller
converges to) and `w * reference` is subtracted there. What is left is the
reference's own noise times `|w|^2`: a reference 6 dB weaker leaves 6 dB of
extra noise in the bursts. Measured residual vs prediction for references
-6, 0, +6 dB: within 0.6 dB (`reference_channel(...)` builds such a channel).

### 4.5 Chirp randomization: `HoppingFMCW`

Your own echo is mixed with the very chirp that produced it, so if you give each
chirp a random **phase**, that phase cancels in your echoes. The other radar does
not know your random choices, so in its contribution they stay, and the
chirp-to-chirp coherence the Doppler FFT relies on is gone: a ghost's energy
spreads evenly over all Doppler bins instead of piling into one. Predicted peak
drop = the Doppler FFT's coherent gain `(sum w)^2 / sum w^2` = 19.3 dB for 128
chirps with a Hann window; measured within 0.5 dB, total ghost energy
unchanged, real targets' range and velocity unchanged.

Random **start-frequency hops** (`hop_span_hz`) instead move the ghost's beat
frequency by the hop, so the ghost splits into one smaller ghost per hop value
(each made only of the chirps that used it), and a hop larger than `fs` throws
it out of the IF band altogether. `range_compress` removes the hop's small
effect on your own echoes (`2 pi df tau`, per range bin).

```python
from radarbench.interference import HoppingFMCW
radar_r = HoppingFMCW.randomized(radar, phases=True, seed=1)   # use radar_r everywhere instead of radar
```

### 4.6 Spatial nulling: `spatial_null`, `mvdr_beam`

Across the array, interference from one direction is always the same pattern of
phases (its steering vector `a_i`), just multiplied by a changing number. The
covariance of the corrupted samples is therefore dominated by `a_i a_i^H`; its top
eigenvector is `a_i`. `spatial_null` removes that direction from every
sample with the projection `P = I - a_i a_i^H` and keeps all channels for angle
finding. A target elsewhere keeps nearly all its power, while noise loses one of
`N` dimensions, so SINR changes by `N/(N-1)` (+0.58 dB for 8 channels: measured
within 0.5 dB), range, velocity and angle within a quarter bin. `mvdr_beam` forms
one MVDR beam toward a chosen direction with the same covariance (it uses
`radarbench.beamforming.mvdr_weights` when that module is present). Unlike the
time-domain fixes it also removes equal-slope ghosts. **Catch:** the null also
removes anything in that direction, including the car that carries the radar.

## 5. The Studio scene: `radar_street_77ghz`

Three cars carry 77 GHz radars: an oncoming car (steeper chirp: 3 us bursts), a
car ahead whose rear radar is our own model (a ghost about 15 m away), and a
crossing car whose side radar sweeps down through our band. Real targets: the
three cars, a pedestrian, a cyclist and a faint walker at 38 m. Over 8 frames:

| clutter stage | Pd | far walker | oncoming car | false alarms / frame | range RMSE | velocity RMSE |
|---|---|---|---|---|---|---|
| no interference, `notch` | 1.00 | found | found | 0 | 6.1 mm | 5.7 mm/s |
| `notch` | 0.83 | missed | found | 54.9 | 3.1 mm | 4.5 mm/s |
| `mitigate_zero` | 1.00 | found | found | 1.75 | 5.9 mm | 5.8 mm/s |
| `mitigate_window` | 1.00 | found | found | 3.0 | 5.8 mm | 5.8 mm/s |
| `mitigate_interp` | 1.00 | found | found | 1.0 (the ghost) | 5.9 mm | 5.7 mm/s |
| `mitigate_null` | 0.67 | missed | missed | 1.0 | 2.9 mm | 5.1 mm/s |

(The RMSE without the far walker is lower simply because the faintest target is
missing from the average.) The null removes the oncoming car (it carries the
radar) and the far walker 4 degrees from it: a null is about a beamwidth wide.

## References

- G. M. Brooker, "Mutual interference of millimeter-wave radar systems," *IEEE
  Trans. Electromagnetic Compatibility*, 49(1), 170-181, 2007.
- M. Kunert, "The EU project MOSARIM: a general overview of project objectives
  and conducted work," *European Radar Conference (EuRAD)*, 2012.
- M. Goppelt, H.-L. Blöcher and W. Menzel, "Automotive radar - investigation of
  mutual interference mechanisms," *Advances in Radio Science*, 8, 55-60, 2010.
- M. Toth, P. Meissner, A. Melzer and K. Witrisal, "Analytical investigation of
  non-coherent mutual FMCW radar interference," *EuRAD*, 2018.
- M. Toth, P. Meissner, A. Melzer and K. Witrisal, "Performance comparison of mutual
  automotive radar interference mitigation algorithms," *IEEE Radar Conference*, 2019.
- J. Bechter, C. Sippel and C. Waldschmidt, "Bats-inspired frequency hopping for
  mitigation of interference between automotive radars," *ICMIM*, 2016.
- J. P. Burg, *Maximum Entropy Spectral Analysis*, PhD thesis, Stanford, 1975;
  S. M. Kay, *Modern Spectral Estimation*, Prentice Hall, 1988, ch. 7.
- B. Widrow et al., "Adaptive noise cancelling: principles and applications,"
  *Proc. IEEE*, 63(12), 1692-1716, 1975.
- H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002, ch. 6-7;
  J. Capon, "High-resolution frequency-wavenumber spectrum analysis," *Proc. IEEE*,
  57(8), 1969.
- H. T. Friis, "A note on a simple transmission formula," *Proc. IRE*, 34(5), 1946.
