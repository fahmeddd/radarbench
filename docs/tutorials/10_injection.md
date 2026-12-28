# Tutorial 10: injecting synthetic targets into a recording

!!! warning "Beta"
    Checked so far: Injected targets come out at the injected range and velocity in simulation. Not yet proven: Inject into a real recording and compare with a real target of the same kind. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/10_injection.ipynb)

**What you will learn:** why you can add a pretend target to a real recording and
get exactly what the radar would have recorded; how to set its strength; how to
check that your processing finds it with the right range AND velocity; how
detection rate depends on SNR; and how to stay clear of ADC clipping.

**Before you start:** [Tutorial 2](02_range_doppler_cfar.md) (range-Doppler maps and
CFAR) and [Tutorial 7](07_real_recordings.md) (real recordings). The
[injection guide](../injection.md) explains every idea here in more depth.

## 1. The idea in one line

A radar receiver is *linear*: echoes simply add up. So

```
recording of (real scene + extra target) = real recording + echo of the extra target alone
```

The extra echo is simulated **without noise**, because the real recording already
holds all the noise there is. Because you chose the extra target, you know its
truth exactly, even in a recording where nothing else is known.

!!! tip blip "Blip's key idea"
    Ping! A receiver is linear, so echoes simply add: real recording plus one
    simulated echo is what the radar would have recorded with that target there. You
    chose the target, so you know its truth exactly, range *and* velocity.

## 2. A recording to work with

With your own radar you would load a frame from a file (Tutorial 7). Here a
simulated frame stands in for it: two objects plus noise, scaled to ADC counts
(about 200 counts of noise). The injector first measures the recording's noise
from the data itself: it takes the *median* cell of the range-Doppler map, which
the few bright target cells barely move.

```python
import numpy as np
import radarbench as rb
from radarbench.inject import inject_targets, estimate_noise_power, score, score_table

radar = rb.FMCW(fc=77e9, bandwidth=300e6, chirp_duration=40e-6, sample_rate=6.4e6,
                n_samples=256, n_chirps=64, idle_time=10e-6, n_rx=4)

# Stand-in for a real recording: two real objects plus noise, stored as int16 ADC counts
# (noise about 200 counts rms). With your radar, load a frame from your file instead.
real_scene = [rb.Target(12.0, 3.0, 10.0, snr_db=-15), rb.Target(45.0, -6.0, -15.0, snr_db=-18)]
iq = 200 * rb.simulate_frame(radar, real_scene, rng=1)
recording = np.rint(iq.real).astype(np.int16) + 1j * np.rint(iq.imag).astype(np.int16)

noise = estimate_noise_power(recording, radar)
print(f"noise power per sample: {noise:.0f} counts^2  ({np.sqrt(noise):.1f} counts rms)")
```

```text
noise power per sample: 39956 counts^2  (199.9 counts rms)
```

The true value is 200 counts rms: the estimate is within 0.1 %.

## 3. Inject one target and score it

The target is given in SNR mode: `snr_db=15` means its cell in a range-Doppler map
is 15 dB above *this recording's* noise. You pass the **same `radar` object** used
for the recording; a different chirp or sample rate would put the target at the
wrong range or speed. `adc_limits=32767` says the samples came from a 16-bit ADC,
so the injector refuses anything that would have clipped (section 6).

```python
extra = rb.Target(range=27.3, velocity=-2.2, angle_deg=5.0, snr_db=15.0, label="injected")
new_recording, record = inject_targets(recording, radar, [extra], adc_limits=32767)

pipeline = rb.RadarPipeline(radar)
result = pipeline.process(new_recording)
scores = score(result, record)
print(score_table(scores))

s = scores[0]
assert s.detected
assert abs(s.range_error_bins) < 0.3       # range within 0.3 of a range bin
assert abs(s.velocity_error_bins) < 0.3    # velocity within 0.3 of a velocity bin
```

```text
target         found   range err  (bins)     vel err  (bins)  SNR in  SNR out
injected         yes    -0.073 m   -0.15  -0.032 m/s   -0.05   15.0     12.6
```

Range is off by 0.15 of a range bin and velocity by 0.05 of a velocity bin: the
pipeline's sub-bin interpolation works on a 15 dB target. "SNR out" is lower than
"SNR in" because this target sits between bin centres, which costs up to about
1.4 dB per axis with a Hann window ("straddle loss"); a target placed on a bin
centre reads back within 0.2 dB of what was asked for.

!!! tip blip "Blip's warning"
    Do not add noise to the injected echo: the recording already holds all the noise
    there is. Extra noise would make the target weaker than the SNR you asked for.

The "truth" used for scoring is the target's state at the **centre** of the frame
(the frame lasts 3.2 ms, during which the target moves): that is what a range-Doppler
estimate measures.

<!-- notebook-code
# Picture it: the range-Doppler map after injection, with the injected truth marked
from radarbench.plotting import plot_range_doppler
import matplotlib.pyplot as plt
ax = plot_range_doppler(result)
ax.plot([extra.velocity], [extra.range], "o", mfc="none", mec="orange", ms=18, label="injected (truth)")
ax.legend(); plt.show()
-->

![Range-Doppler map with the two real objects and the injected one, which appears exactly where it was put](../img/tutorials/10_1.png)

## 4. The real objects did not move

Adding the echo must leave everything else alone. Compare the detections of the
two real objects before and after:

```python
before = rb.RadarPipeline(radar).process(recording)
for truth in real_scene:
    b = rb.match_detections(before.detections, [truth])[0]
    a = rb.match_detections(result.detections, [truth])[0]
    print(f"real object at {truth.range:4.1f} m: range moved {a.range_error - b.range_error:+.1e} m, "
          f"velocity moved {a.velocity_error - b.velocity_error:+.1e} m/s")
    assert abs(a.velocity_error - b.velocity_error) < 1e-3
```

```text
real object at 12.0 m: range moved +3.1e-10 m, velocity moved -5.9e-10 m/s
real object at 45.0 m: range moved -1.1e-10 m, velocity moved +4.8e-10 m/s
```

Changes of 1e-10 are floating-point round-off.

## 5. Detection rate vs SNR: does it match theory?

Detection is a threshold test on noisy data, so even a real target is sometimes
missed. For a steady target and a single-cell detector, detection theory predicts
the probability of detection (Pd) for each SNR and false-alarm probability (Pfa).
If injection sets the SNR correctly, the measured rate must follow that curve.
Here each trial is a fresh noise-only recording with one target injected exactly on
a bin; the threshold is set from the noise the injector measured.

```python
from radarbench.detection_theory import probability_of_detection

small = rb.FMCW(fc=24e9, bandwidth=250e6, chirp_duration=50e-6, sample_rate=2e6,
                n_samples=64, n_chirps=32, idle_time=10e-6)
k = j = 20                                     # inject exactly on bin (velocity k, range j)
v = small.velocity_axis()[k]
r = small.range_axis()[j] - v * small.dwell_time / 2
w = np.sum(rb.get_window("hann", 64) ** 2) * np.sum(rb.get_window("hann", 32) ** 2)
pfa, trials = 1e-3, 200
for snr in (6.0, 9.0, 12.0):
    hits = 0
    for t in range(trials):
        noise_only = rb.simulate_frame(small, [], rng=1000 * int(snr) + t)
        new, rec = inject_targets(noise_only, small, [rb.Target(r, v, snr_db=snr)])
        power = np.abs(rb.range_doppler(new, small, static_clutter_removal=False)[0]) ** 2
        hits += power[k, j] > rec.noise_power * w * -np.log(pfa)
    theory = probability_of_detection(snr, pfa)
    print(f"SNR {snr:4.1f} dB: detected {hits / trials:.2f}, theory {theory:.2f}")
    assert abs(hits / trials - theory) < 4 * np.sqrt(theory * (1 - theory) / trials) + 0.02
```

```text
SNR  6.0 dB: detected 0.20, theory 0.23
SNR  9.0 dB: detected 0.60, theory 0.66
SNR 12.0 dB: detected 0.97, theory 0.98
```

With 200 trials the rate scatters by a few percent, so these agree with theory.
This is the experiment to run on *your* recordings, with your full pipeline, to find
the weakest target it reliably sees.

!!! tip blip "Blip's challenge"
    Try `pfa = 1e-6` in the detection-rate experiment: the threshold rises, so every
    SNR is detected less often and both the measured rates and the theory move
    together. Scope agrees in advance.

## 6. Keep a record, and do not clip

Everything about the injection is stored in an `InjectionRecord`, which saves to
JSON. Later you can re-score a new algorithm against the same truth.

```python
from radarbench.inject import InjectionRecord

record.save("injection.json")
again = InjectionRecord.load("injection.json")
t = again.targets[0]
print(f"{t.label}: range {t.range:.3f} m (at dwell centre), velocity {t.velocity:+.2f} m/s, "
      f"angle {t.angle_deg:+.1f} deg, SNR {t.snr_db_range_doppler:.1f} dB")
assert again == record and t.velocity == -2.2
```

```text
injected: range 27.296 m (at dwell centre), velocity -2.20 m/s, angle +5.0 deg, SNR 15.0 dB
```

An ADC can only output numbers within its range (-32768..32767 for 16 bits). A real
target strong enough to exceed it would have **clipped**, and a clipped signal is no
longer a sum, so injection would no longer be faithful. Integer recordings are
checked automatically; by default the injection is refused (`on_clip="warn"` clips
like the ADC would, with a warning):

!!! tip blip "Blip's warning"
    A clipped signal is no longer a sum, so injection stops being faithful. That is
    why the injector refuses by default: it would rather tell you than quietly make
    up data.

```python
from radarbench.inject import InjectionClippingError

adc = np.rint(200 * rb.simulate_frame(rb.FMCW(77e9, 300e6, 40e-6, 6.4e6, 256, 64, complex_adc=False),
                                      [], rng=2)).astype(np.int16)
real_radar = rb.FMCW(77e9, 300e6, 40e-6, 6.4e6, 256, 64, complex_adc=False)
try:
    inject_targets(adc, real_radar, [rb.Target(20.0, 1.0, snr_db=90.0)])
except InjectionClippingError as err:
    print("refused:", str(err)[:60], "...")
```

```text
refused: injection pushes 13194 samples beyond the ADC range [-32768, ...
```

!!! tip blip "Blip's recap"
    Inject a target you know, score range *and* velocity against it, check Pd
    against theory, and never clip. Now you can test your own processing on your own
    recordings. ...echo received.

## What next

* Use `scale=calibrate_adc_scale(...)` with a corner-reflector recording to inject
  targets by radar cross section instead of SNR (see the [guide](../injection.md#rcs-mode-physically-calibrated)).
* Echoes from another simulator can be injected as data with `from_external_cube`
  and `inject_echo` (see the [guide](../injection.md#8-echoes-from-another-simulator-eg-radarsimpy)).
