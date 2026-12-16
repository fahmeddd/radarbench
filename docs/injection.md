# Synthetic target injection

!!! warning "Beta"
    Checked so far: Injected targets come out at the injected range and velocity in simulation. Not yet proven: Inject into a real recording and compare with a real target of the same kind. See [what's proven, and what's not yet](maturity.md).

**In one sentence:** take a real recording from your radar, add the echo of a
pretend target whose range, speed, angle and strength you chose, and see whether
your processing finds it, and how far off its range and velocity come out.

This page explains why that works, how to do it with `radarbench.inject`, and
where it can mislead you. [Tutorial 10](tutorials/10_injection.md) walks through
it step by step with code.

---

## 1. Why would you want this?

To test a detector you need *truth*: you must know where the targets really are.
In a simulation you know everything, but the noise and clutter are idealised. In a
real recording the noise and clutter are real, but you rarely know exactly where
every object was or how fast it moved.

Injection gives you both at once: real noise and clutter from your radar, plus a
target whose truth is known exactly because you put it there. Typical uses:

* How weak a target can my radar + processing still find (detection rate vs SNR)?
* How accurate are range AND velocity estimates for a weak target in *my* noise?
* Does a new CFAR or clutter filter find more injected targets without more false alarms?

## 2. Why it works: linearity

A radar receiver (antenna, low-noise amplifier, mixer, filters, ADC) is **linear**
while nothing saturates. Linear means: if echo A alone produces the samples `a`,
and echo B alone produces `b`, then A and B together produce exactly `a + b`.
Electric fields add; the receiver just passes the sum along.

Noise is one more thing that gets added. So

```
recording of (real scene + extra target) = real recording + echo of the extra target alone
```

where "echo of the extra target alone" must be **noise-free**: the real recording
already contains all the noise there is. Adding noise again would double it.

`radarbench` simulates that echo with its own simulator
(`simulate_frame(..., noise=False)`) and adds it. The test suite checks this
linearity is exact (to about 1e-16) for every waveform family: complex and
real-ADC FMCW, pulsed, CW, stepped frequency, TDM-MIMO and PMCW.

## 3. The settings must match the recording exactly

The echo is only right if it is computed for **the same radar settings** as the
recording: carrier frequency, chirp slope and length, sample rate, samples per
chirp, chirps per frame, idle time, real or I/Q ADC, antenna positions, the order
transmitters take turns in (TDM-MIMO), and the chirp order (`chirps_reversed`).
So you pass the very same `Waveform` object you use to process the recording.
`inject_targets` checks the array shape; it cannot check the rest, so a wrong
setting gives a target at the wrong range or speed without complaint. Always run
the "known target first" check from [Tutorial 7](tutorials/07_real_recordings.md)
on your waveform before trusting injection results.

## 4. How strong is the injected target?

Two ways to say it.

### SNR mode (the easiest)

```python
Target(range=30.0, velocity=-2.0, angle_deg=5.0, snr_db=15.0)
```

SNR (signal-to-noise ratio) compares the target's power with the noise power of
**this recording**. The noise power is measured from the data itself by
`estimate_noise_power`:

1. Turn the recording into a range-Doppler map (power in each range/velocity cell).
2. Most cells hold only noise; a few hold targets. Take the **median** cell: unlike
   the average, a few bright cells barely move it.
3. Push unit-power noise through the very same steps; its median tells what noise
   power 1 would give. The ratio is the recording's noise power per sample.
4. The zero-velocity rows are skipped: static clutter, DC offset and transmitter
   leakage live there.

`snr_reference="range_doppler"` (the default) means the SNR of the target's cell in
one channel's range-Doppler map, the number a detector actually sees and the number
`Detection.snr_db` reports. `snr_reference="sample"` means the SNR of a single raw
ADC sample, before any FFT. The two differ by the processing gain (number of
samples x number of chirps, minus window losses), often 30-40 dB.

Measured: averaged over 8 recordings, a bin-centred injected target reads back
within 0.2 dB of the requested range-Doppler SNR (15, 20 and 25 dB requested).

### RCS mode (physically calibrated)

```python
Target(range=30.0, velocity=-2.0, rcs=0.01)       # snr_db left as None
inject_targets(raw, radar, targets, hardware, scale=adc_scale)
```

The radar equation (see `radarbench.budget`) turns transmit power, antenna gains,
wavelength, RCS (radar cross section, the target's effective reflecting area) and
range into received power, in units of the receiver's thermal noise `k T0 F B`
(Boltzmann's constant x 290 K x noise figure x bandwidth). Your recording is in ADC
counts, so one more number is needed: the **ADC scale**, how many counts of
amplitude correspond to one unit of `sqrt(k T0 F B)`.

Measure it once with a **corner reflector** of known RCS at a known range:

```python
scale = calibrate_adc_scale(raw_with_reflector, radar, reflector_range=20.0,
                            reflector_rcs=10.0, hardware=hw, background=raw_empty_scene)
```

It compares the energy the reflector puts into its range bins (summed over all
Doppler bins and channels, minus the noise in those cells) with the energy the
radar equation predicts. Energy rather than the peak is used because the peak drops
when the reflector sits between two bins, while the energy does not. Pass
`background` (the same scene without the reflector, same settings) when you can: a
static reflector shares the zero-velocity bin with every wall and pole. The
function warns when the reflector is too weak for a scale better than about 2 %.
Measured on a simulated recording with a known scale of 37 and non-thermal noise:
recovered within 0.9 % (bin-centred and between-bin reflectors).

With the default `scale="noise"` no calibration is used: the recording's measured
noise floor is *assumed* to equal `k T0 F B`. That is only true if nothing else adds
noise (phase noise, interference, ADC noise); say so when you report results.

## 5. What "truth" means here

`InjectionRecord` stores exactly what was put in, per target:

| field | meaning |
|---|---|
| `range`, `velocity` | at the **centre of the dwell** (the frame's time span): what a range-Doppler estimate measures |
| `range_at_start` | at the start of the dwell (`t0`), as you gave it |
| `angle_deg`, `elevation_deg` | direction |
| `snr_db_range_doppler`, `snr_db_sample` | strength against this recording's noise |
| `rcs`, `mode`, `scale`, `amplitude` | how the strength was set, and the factor used |

plus the waveform, noise power, ADC scale and clipping report. It is plain JSON
(`record.save("inj.json")`, `InjectionRecord.load(...)`), so results can be
re-scored or audited later.

"Truth" is the truth **of the injected echo model**: a point target with constant
radial speed and constant RCS. A real car or person is many reflecting points that
fade and flicker; injection does not model that. It also knows nothing about the
real targets in the recording (their truth is still unknown).

`score(result, record)` matches detections to the injected truth (with
`match_detections`, within 3 bins by default) and reports, per target: detected or
not, **range error and velocity error** (metres and bins), angle error, and
injected vs measured SNR. `score_table` prints it.

## 6. Clipping: when linearity breaks

An ADC has a range, e.g. -32768..32767 for 16-bit samples. A target too strong for
that range would have **clipped** in reality, and a clipped signal is no longer a
sum: linearity, and so injection, fails. So:

* Integer data (int16 ...) is checked against its type's limits automatically.
  Float data that came from a limited ADC: pass `adc_limits` (e.g. `1.0`).
* `on_clip="raise"` (default) refuses; `"warn"` clips like the ADC would and warns;
  `"ignore"` clips integer data silently.
* If the *recording itself* already touches the limits, you get a warning: the
  receiver was not linear there.
* Integer output is rounded to whole counts: tiny, and what a real ADC would do anyway.

## 7. Pitfalls

* **Wrong settings** (section 3): the commonest mistake. Check with a known target first.
* **Injecting on top of a real target**: CFAR estimates the noise from cells around
  each cell; a strong real target nearby raises that estimate and can hide the
  injected one ("masking"). That is real behaviour, but if you want to measure
  sensitivity, inject away from strong targets. Scoring can also match a real
  detection to an injected target that sits within the tolerances.
* **Beyond the unambiguous range or speed**: the injected target folds or aliases,
  just as a real one would; you get a warning.
* **Too many injected targets**: the noise estimate assumes targets fill a small part
  of the map. Inject a few per frame, many frames.
* **Non-radar effects not modelled**: antenna pattern (gain vs angle), near-field,
  multipath, the target's own fluctuation, interference. Include the antenna pattern
  yourself through `rcs` or `snr_db` if it matters.
* **The noise estimate needs noise**: a cleaned, thresholded or noise-free recording
  has no measurable noise; pass `noise_power=` yourself.

## 8. Echoes from another simulator (e.g. RadarSimPy)

You may already simulate targets in another tool. RadarSimPy, for example, models
antenna patterns and moving meshes, and its `sim_radar` result contains a raw
**baseband** array. RadarBench does **not** import, link to or contain any code
from RadarSimPy (it is GPL-licensed; RadarBench is MIT). It only reads a NumPy
array, so the two run as separate programs that exchange a data file.

**In your RadarSimPy environment:**

1. Set up the radar with exactly the settings of your real recording (section 3).
2. Turn the simulator's noise **off** (the real recording supplies the noise).
3. Simulate your target(s) and save the baseband array and the truth:

```text
# in the other simulator's own environment
np.save("echo.npy", result["baseband"])          # check your version's key and axis order
# write down each target's range, velocity and angle at the frame centre
```

Check its axis order in that tool's documentation for your version: commonly
channels x pulses x samples, sometimes with a frame axis first.

**In RadarBench:**

```text
from radarbench.inject import from_external_cube, inject_echo, suggest_convention, score

echo = np.load("echo.npy")
raw_echo, radar2 = from_external_cube(echo, radar, axes="rx,chirp,sample")
new, record = inject_echo(real_raw, radar2, raw_echo, truth=[Target(25.0, 3.0, 12.0)], snr_db=15.0)
print(score_table(score(RadarPipeline(radar2).process(new), record)))
```

`from_external_cube` only reorders axes (`axes=` names them: `rx`/`channel`,
`chirp`/`pulse`, `sample`/`fast`, `frame`), and fixes two sign conventions:

* `conjugate=True` if the other tool's baseband phase is the complex conjugate of
  RadarBench's. RadarBench's FMCW raw data is the mixer output `Tx x conj(Rx)`: a
  target gives a *positive* beat frequency. With the opposite convention, a target
  shows up at the mirror range `max_range - R` and its angle flips sign.
* `doppler_sign=-1` if ranges are right but **every velocity has the wrong sign**
  (in RadarBench positive velocity = moving away). This reverses the chirp order,
  exactly like the device readers' `doppler_sign=-1`, and for FMCW returns a
  waveform with `chirps_reversed` toggled so range-Doppler coupling is still removed
  correctly. Always use the returned waveform.

Not sure? Simulate ONE target with a known range and velocity and call
`suggest_convention(echo, radar, that_target)`. Choose the target so the four
possible conventions look different: a clearly non-zero speed, a range away from
half the maximum range (there the mirror range lands in the same bin), and, with
several receivers, a clearly non-zero angle. If two conventions still fit, the
result says `ambiguous=True` and warns.

The external echo's amplitude is in that tool's own units, so `inject_echo` either
multiplies it by `gain` or, with `snr_db=`, scales it so its strongest
range-Doppler cell has that SNR against the recording's noise.

## 9. API summary

| function | does |
|---|---|
| `inject_targets(raw, radar, targets, hardware=None, *, scale="noise", snr_reference="range_doppler", adc_limits=None, on_clip="raise", ...)` | add noise-free simulated targets; returns `(new_raw, InjectionRecord)` |
| `estimate_noise_power(raw, radar)` | the recording's noise power per sample, robust to targets |
| `calibrate_adc_scale(raw, radar, reflector_range, reflector_rcs, hardware, *, background=None)` | ADC scale from a corner reflector |
| `score(result_or_detections, record)` / `score_table(...)` | detected?, range AND velocity error vs injected truth |
| `from_external_cube(cube, radar, *, axes, doppler_sign, conjugate)` | another simulator's array -> RadarBench layout; returns `(raw, radar)` |
| `suggest_convention(cube, radar, known_target)` | which `conjugate` / `doppler_sign` fits one known target |
| `inject_echo(raw, radar, echo, truth, *, gain=1.0, snr_db=None)` | add a ready-made echo cube |
