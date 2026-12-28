# Tutorial 1: your first radar frame


[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/01_first_frame.ipynb)

**What you will learn:** how a radar measures distance and speed, from the
physics up; how to simulate one frame of raw data from a 77 GHz car radar; how
to turn it into a range-Doppler map with two FFTs; and how to check the answer
against the truth, for **range and velocity**.

**What you need:** Python 3.10+ and RadarBench (`pip install radarbench`,
or `pip install -e .` in a source checkout), which brings NumPy with it.
No radar background. Each code
block below follows on from the one before, so run them in order (in one
Python session or one notebook). The grey boxes under the code are the real
output.

**Four words you will meet at once:**

| Word | In plain terms |
|---|---|
| **decibel (dB)** | a way to write ratios: +10 dB is 10 times the power, +20 dB is 100 times, −10 dB is a tenth. Echoes differ so much in strength that plain numbers would not fit on a page |
| **frame** | one measurement: a burst of chirps, a few thousandths of a second long, that becomes one picture |
| **bin** | one step of the ruler: distances and speeds are measured in small steps, like the marks on a tape measure |
| **boresight** | straight ahead of the antenna |

More in the [glossary](../glossary.md).

---

## 1. What a radar actually does

A radar sends out a radio wave and listens for the echo. Two facts do all the
work:

1. **Radio waves travel at the speed of light**, `c = 299 792 458 m/s`. An
   object at distance `R` sends the echo back after the round trip
   `τ = 2R / c`. At 15 m that is 100 nanoseconds — far too short to time with
   a stopwatch, which is why radars use clever waveforms (below).
2. **A wave is a rotating phase.** A radio wave at frequency `f` repeats every
   wavelength `λ = c / f` (3.9 mm at 77 GHz). If the object moves away by
   half a wavelength, the round trip gets one whole wavelength longer and the
   echo's phase turns one full circle. So a tiny movement makes a big, easily
   measured phase change. That is how a radar measures **speed**.

### Range with an FMCW "chirp"

A car radar is usually **FMCW** (frequency-modulated continuous wave). Instead
of a short pulse it transmits a *chirp*: a tone whose frequency rises steadily
at a slope `S` (Hz per second). The echo is the same chirp, delayed by `τ`.
At any instant the echo is therefore `S·τ` lower in frequency than what is
being transmitted right now. The receiver multiplies ("mixes") the two, which
leaves just the difference, a steady **beat tone**:

```
f_beat = S · τ = 2 S R / c        so        R = f_beat · c / (2 S)
```

Distance has become a frequency. A Fourier transform (FFT) of the samples of
one chirp splits the signal into frequencies, and each frequency bin is a
distance bin: the **range profile**.

!!! tip blip "Blip's key idea"
    Ping! The chirp turns a delay far too short to time (100 ns at 15 m) into a
    steady beat tone, `f_beat = 2SR/c`. Distance has become a frequency, and
    frequencies are what an FFT (and my oscilloscope, Scope) are best at.

How finely can it tell two objects apart? An FFT over a time `T` separates
frequencies `1/T` apart. During `T` the chirp sweeps a bandwidth `B = S·T`, so
the range resolution is

```
ΔR = c / (2 B)
```

Only the part of the sweep that the analogue-to-digital converter (ADC)
actually samples counts — the "sampled bandwidth".

### Speed with many chirps

The radar sends many chirps in a row, one every `T_c` seconds (the chirp
period). Between two chirps an object moving at radial speed `v` changes its
distance by `v·T_c`, so the round trip changes by `2·v·T_c` and the echo's
phase steps by

```
Δφ = 4π · v · T_c / λ
```

A phase that steps by the same amount every chirp is a tone across chirps (the
**Doppler** frequency `f_D = 2v/λ`). A second FFT, across chirps, measures it.
With `M` chirps it resolves `Δv = λ / (2 M T_c)`, and it can only tell speeds
apart up to `±λ / (4 T_c)`: beyond that the phase step passes half a circle
and is mistaken for a smaller step the other way ("aliasing").

!!! tip blip "Blip's warning"
    Speeds beyond `±λ/(4·T_c)` (19.4 m/s for this radar) do not vanish, they *fold*:
    a target moving away at 25 m/s would read 25 − 38.7 = −13.7 m/s, as if it were
    approaching. Doppler shifting moods, quite literally.

**Conventions in RadarBench:** positive velocity means the object is moving
**away** from the radar. The coordinate frame is right-handed: `x` to the
right, `y` straight out of the radar (boresight), `z` up.

---

## 2. Describe the radar

```python
import numpy as np
import radarbench as rb   # RadarBench's Python package

radar = rb.FMCW(
    fc=77e9,              # frequency at the first ADC sample of each chirp, Hz
    bandwidth=1.2e9,      # how far the chirp sweeps in chirp_duration, Hz
    chirp_duration=40e-6, # length of the ramp, s
    idle_time=10e-6,      # gap before the next chirp, s
    sample_rate=10e6,     # ADC samples per second (complex I/Q)
    n_samples=256,        # samples per chirp
    n_chirps=128,         # chirps per frame
    n_rx=1,               # one receive antenna for now
)
print(radar.summary())
```

```text
Radar type          : FMCW
Wavelength          : 3.87 mm
Chirp slope         : 30.000 MHz/us
Sampled bandwidth   : 768.0 MHz
Range resolution    : 0.195 m
Unambiguous range   : 50.0 m
Velocity resolution : 0.303 m/s
Max |velocity|      : 19.37 m/s
Dwell time          : 6.40 ms
Rx channels         : 1
Unambiguous FOV     : +/-90.0 deg
Angle resolution    : nan deg (boresight)
```

Check the summary against the formulas above:

- The ADC samples for 256 / 10 MHz = 25.6 µs of the 40 µs chirp, so the
  sampled bandwidth is 30 MHz/µs × 25.6 µs = 768 MHz and
  `ΔR = c / (2 × 768 MHz) = 0.195 m`.
- The chirp period is 50 µs, so `Δv = λ / (2 × 128 × 50 µs) = 0.30 m/s` and
  the largest speed is `λ / (4 × 50 µs) = 19.4 m/s`.
- "Angle resolution" is `nan` because one antenna cannot measure direction
  (tutorial 3).

```python
# The same numbers by hand, from first principles:
c = rb.C
sampled_bw = radar.slope * radar.n_samples / radar.sample_rate
print(f"range resolution    {c / (2 * sampled_bw):.3f} m")
print(f"velocity resolution {radar.wavelength / (2 * radar.n_chirps * radar.pri):.3f} m/s")
print(f"max velocity        {radar.wavelength / (4 * radar.pri):.2f} m/s")
```

```text
range resolution    0.195 m
velocity resolution 0.303 m/s
max velocity        19.37 m/s
```

---

## 3. Simulate one frame

A `Target` is a point that reflects. We place a pedestrian 20 m away walking
away from the radar at 3 m/s. `snr_db` is the signal-to-noise ratio of the echo
in a single ADC sample; −5 dB means the echo is *weaker than the noise* in
every sample — the FFTs will dig it out.

```python
person = rb.Target(range=20.0, velocity=3.0, snr_db=-5, label="pedestrian")
raw = rb.simulate_frame(radar, [person], rng=0)     # rng=0: repeatable noise
print(raw.shape, raw.dtype)
```

```text
(1, 128, 256) complex128
```

The raw data is a cube: (receive antennas, chirps, samples per chirp). This is
exactly the shape a real radar's ADC delivers, so everything that follows works
on recordings too (tutorial 7).

---

## 4. Range FFT, then Doppler FFT

```python
rd = rb.range_doppler(raw, radar, static_clutter_removal=False)  # two FFTs
power = rb.noncoherent_power(rd)          # |value|^2, summed over antennas
print(power.shape, "= (Doppler bins, range bins)")

d, r = np.unravel_index(np.argmax(power), power.shape)   # brightest cell
r_axis, v_axis = radar.range_axis(), radar.velocity_axis()
print(f"peak at range bin {r} = {r_axis[r]:.2f} m, Doppler bin {d} = {v_axis[d]:.2f} m/s")
print(f"peak is {rb.to_db(power.max() / np.median(power)):.1f} dB above the median (noise)")
```

```text
(128, 256) = (Doppler bins, range bins)
peak at range bin 103 = 20.10 m, Doppler bin 73 = 3.03 m/s
peak is 37.1 dB above the median (noise)
```

`range_doppler` applies a Hann window before each FFT. A window tapers the
ends of the data so a strong echo does not leak into far-away bins
("sidelobes"), at the cost of slightly wider peaks.

Why did a −5 dB echo end up 37 dB above the noise? Each FFT adds the echo's
samples *in phase* (amplitude × N, power × N²) while noise adds randomly
(power × N). So the SNR gains a factor N = 256 in range (24 dB) and M = 128 in
Doppler (21 dB): −5 + 24 + 21 = 40 dB, minus about 3 dB lost to the two windows.

The brightest cell is within one bin of the truth, but bins are coarse
(0.195 m, 0.30 m/s). The pipeline refines the position between bins.

---

<!-- notebook-code
# Picture it: the range-Doppler map, with the truth marked
import matplotlib.pyplot as plt
img = rb.to_db(power / np.median(power))               # dB above the typical noise
fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(img.T, origin="lower", aspect="auto", cmap="viridis", vmin=0,
               extent=[v_axis[0], v_axis[-1], r_axis[0], r_axis[-1]])
mid = person.at(radar.dwell_time / 2)
ax.plot(mid.velocity, mid.range, "o", mfc="none", mec="r", ms=16, mew=1.5, label="truth (circled)")
ax.set(xlim=(-6, 12), ylim=(10, 30),           # zoom in: each cell is 0.3 m/s x 0.2 m
       xlabel="radial velocity (m/s, + = moving away)", ylabel="range (m)",
       title="Range-Doppler map (zoomed): the bright spot is the pedestrian")
fig.colorbar(im, label="dB above noise"); ax.legend(); plt.show()
-->

![Range-Doppler map: one bright cell at 20 m and +3 m/s, the pedestrian, on a dark background of noise](../img/tutorials/01_1.png)

## 5. The whole chain in one call, and the check against truth

`RadarPipeline` runs clutter removal, both FFTs, a CFAR detector (tutorial 2),
peak interpolation and angle estimation (tutorial 3).

```python
result = rb.RadarPipeline(radar).process(raw)
for det in result.detections:
    print(f"detected: range {det.range:.3f} m, velocity {det.velocity:.3f} m/s, SNR {det.snr_db:.1f} dB")

# The target moves during the 6.4 ms frame. The FFTs measure an average, which
# equals its state at the middle of the frame, so compare against that.
truth = person.at(radar.dwell_time / 2)
print(f"truth:    range {truth.range:.3f} m, velocity {truth.velocity:.3f} m/s")

det = result.detections[0]
range_error = det.range - truth.range
velocity_error = det.velocity - truth.velocity
print(f"error:    range {range_error * 100:+.1f} cm, velocity {velocity_error * 100:+.2f} cm/s")
assert abs(range_error) < 0.3 * radar.range_resolution          # well inside one bin
assert abs(velocity_error) < 0.25 * radar.velocity_resolution   # Doppler vs truth
```

```text
detected: range 20.009 m, velocity 3.002 m/s, SNR 35.4 dB
truth:    range 20.010 m, velocity 3.000 m/s
error:    range -0.1 cm, velocity +0.20 cm/s
```

!!! tip blip "Blip's challenge"
    Try `n_chirps=256` in section 2 and run everything again. The velocity bin
    halves to 0.15 m/s, because `Δv = λ/(2·M·T_c)`, while the range bin stays 0.195
    m: velocity resolution is bought with observation time.

The range error is about a millimetre (bins are 19.5 cm) and the velocity
error is 2 mm/s (bins are 30 cm/s). Interpolating between bins is what makes
the estimate so much finer than the bin size, as long as the SNR is high.

That millimetre needs one more piece of physics. A moving target's echo is
also shifted in frequency by its Doppler shift `f_D = 2v/λ` (about 1.5 kHz
here), and the range FFT cannot tell that shift from extra delay: the beat
tone sits at `S·τ + f_D`. Read as range, the extra `f_D` is
`f_D·c/(2S) = v·f_c/S = 3 m/s × 77.4 GHz / (30 MHz/µs) ≈ 7.7 mm` too far
(`S` is the chirp slope, `f_c` the centre of the sampled sweep). This is
called *range-Doppler coupling*. The pipeline already knows `v` from the
Doppler FFT, so it subtracts the 7.7 mm. Without that correction this frame
would show a range error of +0.7 cm.

The library has a helper that matches detections to truth and tabulates the
errors. It always reports velocity next to range:

```python
print(rb.report([rb.match_detections(result.detections, [truth])]))
```

```text
target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
pedestrian      1.00           -0.00           0.00            0.00           0.00           0.00
Pd   = detection rate (fraction of frames in which the target was found)
bias = mean error (measured minus truth: systematic offset)
rms  = root-mean-square error (typical error size, including scatter)
```

---

## 6. One subtle point: which frequency sets the velocity?

The velocity formula `v = f_D · λ / 2` needs a wavelength, but a chirp has no
single frequency: it sweeps 768 MHz while the ADC samples. RadarBench uses the
**centre of the sampled sweep** (`radar.centre_frequency`), not the start `fc`.
The reason (derived in [theory, section 19](../theory.md#19-which-frequency-sets-the-velocity-in-fmcw)):
the phase step between chirps is `4π·v·T_c·f/c` at *every* frequency `f`
in the sweep, and the range FFT averages over all the samples, so the peak's
phase steps at the average frequency — the middle of the sweep.

Here is the effect on a wide sweep: a 60 GHz radar sweeping 4 GHz.

```python
wide = rb.FMCW(fc=60e9, bandwidth=4e9, chirp_duration=64e-6, idle_time=36e-6,
               sample_rate=4e6, n_samples=256, n_chirps=64)
print(f"start {wide.fc / 1e9:.1f} GHz, centre of sampled sweep {wide.centre_frequency / 1e9:.1f} GHz")

walker = rb.Target(range=3.0, velocity=1.5, snr_db=10)
det = rb.RadarPipeline(wide).process(rb.simulate_frame(wide, [walker], rng=1)).detections[0]
v_true = walker.velocity
v_start = det.velocity * wide.centre_frequency / wide.fc   # what lambda = c/fc would give
print(f"truth {v_true:.3f} m/s | centre wavelength {det.velocity:.3f} m/s | "
      f"start wavelength {v_start:.3f} m/s ({(v_start / v_true - 1) * 100:+.1f} %)")
assert abs(det.velocity - v_true) < 0.25 * wide.velocity_resolution
```

```text
start 60.0 GHz, centre of sampled sweep 62.0 GHz
truth 1.500 m/s | centre wavelength 1.499 m/s | start wavelength 1.548 m/s (+3.2 %)
```

Using the start frequency would make every speed read about 3 % fast
(62/60 = 1.033; the simulated measurement shows 3.2 %). At 77 GHz
with a 768 MHz sampled sweep the error would be 0.5 %: small, but a bias that
never averages away.

---

!!! tip blip "Blip's recap"
    Range came from the beat frequency (one FFT per chirp) and velocity from the
    phase step between chirps (one FFT across chirps). Both matched the truth: about
    1 mm in range and 2 mm/s in velocity, under 1 % of a 0.195 m × 0.30 m/s bin,
    practically a hug. ...echo received.

## 6.5 Try it yourself

From the formulas in section 1, **range resolution** is `ΔR = c / (2 · B)` and
**velocity resolution** is `Δv = λ / (2 · M · T_c)`. When two targets sit closer
than one resolution cell, their echoes blend into a single peak; widening the
sampled bandwidth `B` shrinks `ΔR`, and adding more chirps `M` shrinks `Δv`.
Zero-padding the FFTs (`range_fft_size`, `doppler_fft_size`) draws extra bins
between the points without changing `B` or `M`, so you can see where the peaks
sit as they split.

One thing to watch: padding draws each echo wider, so the detector's **guard cells** (the gap it leaves around a peak
when it measures the noise, `cfar_guard`, in Doppler and range cells) must grow too. Otherwise a strong target counts as its own
noise and hides itself. [Tutorial 2](02_range_doppler_cfar.md) explains why.

First, put two walkers `0.2 m` apart in range and double the chirp
bandwidth (which doubles the sampled bandwidth `B` from `768 MHz` to `1536 MHz`):

```python
peds_r = [
    rb.Target(range=10.0, velocity=2.0, snr_db=20, label="walker A"),
    rb.Target(range=10.2, velocity=2.0, snr_db=20, label="walker B"),
]
zpad_r = rb.PipelineSettings(range_fft_size=1024, cfar_guard=(2, 8))
merged_r = rb.RadarPipeline(radar, zpad_r).process(rb.simulate_frame(radar, peds_r, rng=0)).detections
print(f"dR = {radar.range_resolution:.3f} m -> {len(merged_r)} detection: {merged_r[0].range:.3f} m")
assert len(merged_r) == 1

radar_2bw = rb.FMCW(
    fc=77e9, bandwidth=2.4e9, chirp_duration=40e-6, idle_time=10e-6,
    sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=1,
)
sep_r = rb.RadarPipeline(radar_2bw, zpad_r).process(rb.simulate_frame(radar_2bw, peds_r, rng=0)).detections
print(f"dR = {radar_2bw.range_resolution:.3f} m -> {len(sep_r)} detections: "
      + ", ".join(f"{d.range:.3f} m" for d in sorted(sep_r, key=lambda d: d.range)))
assert len(sep_r) == 2
for m in rb.match_detections(sep_r, [p.at(radar_2bw.dwell_time / 2) for p in peds_r],
                             max_range_error=0.5, max_velocity_error=0.5):
    assert m.matched
    assert abs(m.range_error) < 0.3 * radar_2bw.range_resolution
    assert abs(m.velocity_error) < 0.25 * radar_2bw.velocity_resolution
```

```text
dR = 0.195 m -> 1 detection: 10.106 m
dR = 0.098 m -> 2 detections: 10.007 m, 10.206 m
```

With the original `ΔR = 0.195 m`, the two walkers are only one bin apart, so
they merge near `10.11 m`; doubling `bandwidth` halves `ΔR = c / (2 · B)`
to `0.098 m` and separates the two peaks cleanly.

Next, put two targets `0.2 m/s` apart in velocity and double the number of
chirps `M` from `128` to `256`:

```python
peds_v = [
    rb.Target(range=10.0, velocity=3.0, snr_db=20, label="walker A"),
    rb.Target(range=10.0, velocity=3.2, snr_db=20, label="walker B"),
]
zpad_v = rb.PipelineSettings(doppler_fft_size=512)
merged_v = rb.RadarPipeline(radar, zpad_v).process(rb.simulate_frame(radar, peds_v, rng=0)).detections
print(f"dv = {radar.velocity_resolution:.3f} m/s -> {len(merged_v)} detection: {merged_v[0].velocity:.3f} m/s")
assert len(merged_v) == 1

radar_2m = rb.FMCW(
    fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
    sample_rate=10e6, n_samples=256, n_chirps=256, n_rx=1,
)
sep_v = rb.RadarPipeline(radar_2m, zpad_v).process(rb.simulate_frame(radar_2m, peds_v, rng=0)).detections
print(f"dv = {radar_2m.velocity_resolution:.3f} m/s -> {len(sep_v)} detections: "
      + ", ".join(f"{d.velocity:.3f} m/s" for d in sorted(sep_v, key=lambda d: d.velocity)))
assert len(sep_v) == 2
for m in rb.match_detections(sep_v, [p.at(radar_2m.dwell_time / 2) for p in peds_v],
                             max_range_error=0.5, max_velocity_error=0.5):
    assert m.matched
    assert abs(m.range_error) < 0.3 * radar_2m.range_resolution
    assert abs(m.velocity_error) < 0.25 * radar_2m.velocity_resolution
```

```text
dv = 0.303 m/s -> 1 detection: 3.098 m/s
dv = 0.151 m/s -> 2 detections: 2.976 m/s, 3.224 m/s
```

With `M = 128` chirps (`Δv = 0.303 m/s`), the `0.2 m/s` difference is smaller
than one velocity cell and merges near `3.10 m/s`; doubling `M` to `256` halves
`Δv = λ / (2 · M · T_c)` to `0.151 m/s`, separating both targets.

## What you did

- Range comes from **time delay**, turned into a **beat frequency** by the
  chirp; one FFT per chirp gives it.
- Velocity comes from the **phase step between chirps**; an FFT across chirps
  gives it.
- You checked both against the truth: range to < 1 cm, velocity to < 1 cm/s.

**Next:** [Tutorial 2](02_range_doppler_cfar.md) — how the radar decides
*automatically* which cells hold targets (CFAR), with several targets and
clutter.
