# The MIT coffee-can radar in RadarBench

This guide is for anyone who has built (or wants to understand) the 2.4 GHz
"coffee-can radar" from MIT Lincoln Laboratory's short course *Build a Small
Radar System Capable of Sensing Range, Doppler, and Synthetic Aperture Radar
Imaging* (MIT OpenCourseWare RES.LL-003, IAP 2011; see
[references](references.md#mit-coffee-can-radar)). It starts from the physics,
then covers how to record, how to measure your own unit, how to run all three
modes in RadarBench, how well each mode works, and what RadarBench finds in
MIT's own example recordings.

The code below uses the module `radarbench.coffeecan` (imported as `cc`).

---

## 1. How a coffee can turns distance into a sound

**The parts.** A voltage-controlled oscillator (VCO, a Mini-Circuits
ZX95-2536C+) makes a microwave signal at about 2.4 GHz, roughly 10 mW. One
coffee can is the transmit antenna, the other the receive antenna. A mixer
multiplies what comes back by a copy of what is being sent. An op-amp stage
(any quad op-amp, e.g. an LM324) amplifies the mixer output and low-pass
filters it at 15 kHz with a 4th-order filter. That output is called the
**video**. It goes into a laptop's **sound card**: the radar's whole
"digitiser" is the audio input.

**Why the mixer output is audio.** Multiplying two sine waves gives a sine wave
at their *difference* frequency. If the transmitter sent one steady frequency,
an echo from a still object would come back at that same frequency: the
difference is zero, and the mixer output is a constant (DC) voltage.

**FMCW: making time delay into a frequency.** In ranging mode a ramp voltage
on the VCO's tuning pin sweeps the frequency upwards by a bandwidth `B` in
`T = 20 ms` (a 2–3.2 V ramp keeps it inside the 2.4 GHz ISM band). The sweep
rate is the **slope** `S = B / T`. An echo from distance `R` arrives
`tau = 2R/c` seconds late, so it is an old copy of the sweep: it lags the
transmitter by `S * tau` in frequency. The mixer output is a steady tone at

    f_b = S * tau = 2 * S * R / c        (the "beat" frequency)

With the ISM sweep (93 MHz in 20 ms, `S` = 4.65 GHz/s), an object at 10 m makes
a 310 Hz tone, and one at 100 m makes 3.1 kHz. **Distance has become pitch.**
A Fourier transform (FFT) of each 20 ms ramp turns the tones into a *range
profile*. The 15 kHz filter limits range to `15 kHz * c / (2S)`, about 480 m
here (anything farther would alias in the sound card). Two objects can be told
apart if they are at least `c / (2B)` apart, about 1.6 m.

**Doppler: making speed into a frequency.** In Doppler mode the ramp is
switched off and the VCO sits at one frequency `fc`. An object moving at
radial speed `v` returns the tone shifted by `f_D = 2 v / lambda`
(`lambda = c / fc`, 12 cm). At 2.495 GHz that is 16.6 Hz per m/s, so a car at
20 m/s makes a 330 Hz tone. One audio channel is a *real* signal, and a real
signal cannot tell `+f_D` from `-f_D`: **Doppler mode measures speed, not
direction**.

**The sync channel.** The ramp generator also outputs a square wave, high
during the up-ramp. It goes into the *other* audio channel, so the recording
says exactly when each ramp starts. Course wiring: **left = sync, right =
video**. In Doppler mode the sync is switched off.

**SAR.** For imaging, the radar is moved along a rail in small steps. The sync
is blanked while it moves, so the gaps in the sync mark each new position.

```python
import numpy as np
import radarbench as rb
from radarbench import coffeecan as cc, sar

radar = cc.coffee_can_fmcw()                     # course ISM sweep: 2402-2495 MHz in 20 ms
print(f"slope {radar.slope / 1e9:.2f} GHz/s; 10 m -> {2 * radar.slope * 10 / rb.C:.0f} Hz beat")
print(f"range resolution {rb.C / (2 * radar.bandwidth):.2f} m; "
      f"15 kHz filter limit {cc.video_bandwidth_max_range(radar):.0f} m")
cw = cc.coffee_can_doppler()                     # Doppler mode at 2.495 GHz
print(f"Doppler: {2 / cw.wavelength:.1f} Hz per m/s")
```

```text
slope 4.65 GHz/s; 10 m -> 310 Hz beat
range resolution 1.61 m; 15 kHz filter limit 484 m
Doppler: 16.6 Hz per m/s
```

## 2. How to record

* **Input.** Use the sound card's stereo **line input**, not a microphone
  input. Mic inputs are often mono, add a bias voltage for electret mics, and
  have a lot of gain that clips easily.
* **Format.** Record **uncompressed WAV** (PCM, 16 or 24-bit; 32-bit float is
  also fine) at 44.1 kHz or 48 kHz. 96 kHz works too but adds nothing, because
  the video filter stops at 15 kHz. Never use MP3/AAC/M4A: compression throws
  away the quiet tones that are your targets. RadarBench refuses compressed
  WAVs with an explanation.
* **Turn off all "enhancements"**: automatic gain control, noise suppression,
  echo cancellation. They change the signal in time-varying ways that look
  like fake targets.
* **Which channel.** Course wiring is left = sync, right = video. If yours is
  swapped, RadarBench notices (the sync is the channel that looks like a
  square wave) and tells you.
* **Levels.** Set the video gain to the *maximum that does not clip*, as the
  course says: on the loudest moment of the recording (something close and
  moving), the video should peak around half of full scale. Clipping flattens
  the tops of the tones, which creates harmonics: ghost targets at 2x and 3x
  the true range or speed. RadarBench warns when it sees clipping. The sync
  only needs to be a clean square wave of any reasonable size.
* **Polarity.** Some builds (MIT's own example among them) record the sync
  upside down: low during the up-ramp. RadarBench can measure which way round
  it is when something is moving in the scene (section 4).

## 3. How to measure your own unit

The course sets the sweep with a tuning knob, and every VCO's tuning curve is
a little different, so **your `f_start`, `f_stop` (ranging) and `fc`
(Doppler) are your own**. The *bandwidth* `B = f_stop - f_start` sets the
range scale: a 10 % error in `B` is a 10 % error in every range. The
Doppler-mode `fc` sets the speed scale (1 % error in `fc` is a 1 % error in
speed), and the centre frequency of the sweep does the same for velocities in
ranging mode.

**Measure B with a corner reflector at a known distance.** A corner reflector
(three metal plates at right angles) makes a strong, point-like echo.

1. Measure a distance `D` from the cans with a tape measure (10–20 m in an open
   space works well) and put the reflector there, facing the radar.
2. Record 5–10 s in ranging mode. Then remove the reflector and record the same
   scene again. The difference between the two removes the walls and the
   leakage straight from one can to the other.
3. The reflector's beat is `f_b = 2 S D / c` with `S = B / T`, so
   `B = f_b * c * T / (2 D)`. `cc.calibrate_sweep` does the arithmetic:

```python
# simulated: a unit whose real sweep is 2405-2487 MHz (82 MHz), reflector at 12.0 m, a wall at 25 m
wall, reflector = rb.Target(25, 0, snr_db=20), rb.Target(12.0, 0, snr_db=5)
cc.synthesize_recording("ranging", "with.wav", duration=3, targets=[wall, reflector],
                        f_start=2.405e9, f_stop=2.487e9, rng=1)
cc.synthesize_recording("ranging", "without.wav", duration=3, targets=[wall],
                        f_start=2.405e9, f_stop=2.487e9, rng=2)
with_r, without_r = cc.open_wav("with.wav"), cc.open_wav("without.wav")
cal = cc.calibrate_sweep(with_r.ranging()[1], distance_m=12.0, empty_profiles=without_r.ranging()[1])
print(f"beat {cal['beat_hz']:.1f} Hz -> bandwidth {cal['bandwidth_hz'] / 1e6:.2f} MHz (truth 82.00 MHz), "
      f"reflector {cal['peak_above_background_db']:.0f} dB above the empty scene")
assert abs(cal["bandwidth_hz"] - 82e6) < 0.5e6
```

```text
beat 327.8 Hz -> bandwidth 81.90 MHz (truth 82.00 MHz), reflector 30 dB above the empty scene
```

Then pass your numbers everywhere: `cc.open_wav(path, f_start=..., f_stop=...)`.
Only the *difference* matters for range; `f_start` itself only shifts the
wavelength used for velocity slightly (2.4 vs 2.5 GHz is a 4 % change).
**The Doppler `fc`** cannot be found from a reflector. Read it off the VCO's
tuning curve at your tuning voltage (the course scripts use 2495 MHz at 3.2 V),
measure it with a spectrum analyser or SDR, or check against an object of
known speed (a car driven past at a steady GPS speed, straight towards the
radar).

## 4. Running the three modes

`cc.open_wav` reads the file, works out which channel is which and what mode
the radar was in, and collects plain-words notes. `describe()` prints them.

### Doppler (speed)

```python
car = rb.Target(range=30, velocity=-13.4, snr_db=0)            # approaching at 13.4 m/s (30 mph)
cc.synthesize_recording("doppler", "doppler.wav", duration=3, targets=[car], rng=2)
rec = cc.open_wav("doppler.wav")
print(rec.describe())
t, speed, snr = rec.speed_track(min_speed=0.5)                   # strongest speed in each 0.1 s block
print(f"{len(t)} blocks: speed {speed.mean():.2f} m/s (truth |velocity| = {abs(car.velocity)})")
assert abs(speed.mean() - abs(car.velocity)) < 0.1
```

```text
doppler.wav: 3.0 s at 44100 Hz, 16-bit pcm, 2 channel(s)
mode: doppler; video = right, sync = left
sweep 2402-2495 MHz in 20 ms; Doppler carrier 2495 MHz
note: No sync square wave found (left channel is nearly silent): Doppler mode, video on the right channel.
30 blocks: speed 13.41 m/s (truth |velocity| = 13.4)
```

`rec.doppler()` returns the whole speed–time image `(times, speeds, dB)` if
you want to plot it.

### Ranging (distance over time)

Each up-ramp is cut out of the video at its sync edge, the previous ramp is
subtracted (the **2-pulse canceller**: anything that did not move cancels),
and an FFT of each difference gives one row of the **range–time–intensity**
(RTI) image. `rec.follow()` then follows one mover through the image and
measures three things: its range, its **range rate** (how fast the range
changes) and its **Doppler velocity** from the triangle's down-ramp (see
section 6).

```python
walker = rb.Target(range=8, velocity=1.2, snr_db=0)            # walking away at 1.2 m/s
wall = rb.Target(range=40, velocity=0.0, snr_db=15)            # a wall, much stronger
cc.synthesize_recording("ranging", "ranging.wav", duration=12, targets=[walker, wall], rng=4)
rec = cc.open_wav("ranging.wav")
t, ranges, rti = rec.rti()                                        # rows: time; columns: range; dB
print(f"{len(t)} ramp pairs; brightest range overall {ranges[np.argmax(rti.max(0))]:.1f} m "
      "(the 40 m wall was cancelled)")
track = rec.follow(t_start=0.0, r_start=8.0)
mid = len(track["t"]) // 2
true_mid = walker.range + walker.velocity * track["t"][mid]
print(f"at t = {track['t'][mid]:.1f} s: range {track['range'][mid]:.2f} m (truth {true_mid:.2f}), "
      f"range rate {track['range_rate'][mid]:+.2f} m/s, Doppler velocity {track['v_doppler'][mid]:+.2f} m/s "
      f"(truth {walker.velocity:+.2f})")
assert abs(track["range"][mid] - true_mid) < 0.2
assert abs(track["range_rate"][mid] - walker.velocity) < 0.1
assert abs(track["v_doppler"][mid] - walker.velocity) < 0.15
```

```text
299 ramp pairs; brightest range overall 17.3 m (the 40 m wall was cancelled)
at t = 6.5 s: range 15.80 m (truth 15.84), range rate +1.20 m/s, Doppler velocity +1.22 m/s (truth +1.20)
```

### SAR (an image)

```python
rail = np.arange(0, 2.44, 0.0508) - 1.22                         # 8 ft rail, 2-inch steps, centred on x = 0
scene = [(-3, 25, 5), (4, 40, 5), (5.5, 40, 5)]                  # (x, y, SNR dB): two targets 1.5 m apart at 40 m
cc.synthesize_recording("sar", "sar.wav", scatterers=scene, rail_positions=rail, ramps_per_position=4, rng=3)
rec = cc.open_wav("sar.wav")
stops = rec.sar_stops()                                          # one averaged ramp per rail position
x_grid, y_grid = np.arange(-10, 10, 0.05), np.arange(15, 50, 0.1)
image = np.abs(sar.backproject(stops, rec.fmcw(), rail, x_grid, y_grid))
print(f"mode {rec.mode}: {len(stops)} rail positions found from the sync gaps (truth {len(rail)})")
```

```text
mode sar: 49 rail positions found from the sync gaps (truth 49)
```

SAR scenes do not move, so there is no velocity to check in this mode; the
accuracy table in section 6 gives the positions.

## 5. Real recordings are messy: what RadarBench handles

Every case below has a test in `tests/test_coffeecan.py` that synthesises the
problem, saves a WAV, and checks range and speed against the truth (or checks
that the error message says what is wrong).

| Problem in the recording | What happens |
|---|---|
| Sync on the right channel instead of the left | Detected automatically: the sync is the channel whose changes happen in a few big jumps (a square wave). A note says the channels were swapped. |
| Sync upside down (low during the up-ramp) | Measured from a moving target (see below) and corrected. With nothing moving it cannot be measured, and it barely matters: still targets are at the same range on both ramps. The course convention is then assumed and a note says so. Force it with `polarity="inverted"`. |
| Recording starts in the middle of a ramp | The partial first ramp is dropped: a ramp counts only if the sync was seen rising into it. |
| Partial last ramp | Dropped (a ramp is used only if all 20 ms of it are in the file). |
| DC offset on the video | Removed from every ramp (and every Doppler block) before the FFT. A note reports its size. |
| Clipping on the video | A warning explains that clipping makes ghost targets at 2x and 3x the range. The true peaks are still found. |
| 48 kHz, 96 kHz (any rate) | Everything follows the file's sample rate: 20 ms is 882, 960 or 1920 samples. |
| 8, 16, 24-bit PCM, 32-bit float, extensible headers | All read. 8-bit gets a note about its 48 dB dynamic range. Compressed formats (ADPCM, MP3, ...) are refused with an explanation. |
| Mono file | Treated as Doppler only. Asking for ranging gives an error explaining that ranging needs the sync. |
| Jitter in the ramp start, ramp period not a whole number of samples | Every ramp is cut at its own measured sync edge, timed to a small fraction of a sample (below). |
| Keeping the triangle's down-ramp | `ramp="down"` processes down-ramps; `rec.follow()` and `cc.triangle_range_velocity` use both ramps to measure Doppler velocity. |
| Sound card AC coupling (the sync square wave droops) | The sync levels come from the data, with hysteresis, so droop does not matter. |
| A ranging file opened as Doppler, or the reverse | An error says which mode the file is in and what to use instead. |

**How the sync is read.** RadarBench takes the sync's high and low levels from
the recording (its 2nd and 98th percentiles) and switches state only after the
sync has passed 25 % of the swing beyond half-way (a *Schmitt trigger*, so
noise cannot make extra edges). A stretch held near the middle level is
recognised as a blanked sync (SAR moves). The edge time is where the waveform
crosses half-way, interpolated between samples. Then each ramp is cut out
starting exactly at that time by band-limited (windowed-sinc) interpolation of
the video.

**Why sub-sample timing matters.** The ramp generator's clock and the sound
card's clock are independent, so ramp edges drift across the sample grid. If
a ramp is cut half a sample late, a beat tone at `f_b` is shifted in phase by
`pi * f_b / fs`. Two successive ramps then no longer cancel for a still
object, and walls leak through the 2-pulse canceller. The course's rule (cut at
the first sample above 0 V) has this problem. The test
`test_subsample_alignment_cancels_clutter_better` measures the
improvement on a recording whose period is 40.013 ms.

**How polarity is measured.** One real channel cannot tell an up-sweep from a
down-sweep for a still object: both give the same tone. A *moving* object can.
Its Doppler shift adds to the beat on the up-ramp and subtracts on the
down-ramp (*range–Doppler coupling*, section 6). So for an object moving away
(its beat rising over time), the up-ramp tone is the higher one. RadarBench
compares the tones after rising and falling sync edges with the trend of the
tone, many times over, and decides only when the evidence clearly agrees.

## 6. Accuracy against the truth (synthesised recordings)

All numbers below come from recordings synthesised in the course's exact
format (stereo 16-bit 44.1 kHz WAV, left = sync, right = video, 15 kHz
4th-order video filter, triangle ramp with echoes on both slopes, receiver
noise), then read back with the same functions you would use on a real file.
The code is in `tests/test_coffeecan.py` (`test_accuracy_tables_in_guide`),
which checks these numbers.

### Doppler mode: speed vs truth

Each recording is 2 s long, one object at 0 dB per-sample SNR, 0.1 s blocks.
The table gives the mean over the 20 blocks.

| object | true velocity (m/s) | measured speed (m/s) | error (m/s) | one FFT bin (m/s) |
|---|---|---|---|---|
| walker | +1.4 | 1.42 | +0.025 | 0.60 |
| jogger | -3.0 | 3.00 | -0.003 | 0.60 |
| cyclist | +6.0 | 6.00 | -0.001 | 0.60 |
| car, town | -13.4 | 13.41 | +0.010 | 0.60 |
| car, highway | +29.0 | 29.01 | +0.010 | 0.60 |

With a walker (1.4 m/s) and a car (13.4 m/s, approaching) in the same
recording, the strongest peak below 5 m/s reads 1.42 m/s and the strongest
above 5 m/s reads 13.41 m/s.

**Why the sign is lost.** Positive velocity means moving away (RadarBench's
convention). The jogger and the town car are approaching (negative velocity),
yet they read as positive *speeds*. One audio channel records `cos(2 pi f_D t)`, and
`cos` is the same for `+f_D` and `-f_D`, so the spectrum is mirror-symmetric
and only `|f_D|` can be measured. A radar needs two channels in quadrature
(I and Q) to see the sign; the coffee can has one. The errors are far below
one FFT bin (`lambda / (2 * 0.1 s)` = 0.6 m/s) because the peak is
interpolated between bins, which works well for a single clean tone.

### Ranging mode: range and radial velocity vs time (walker)

A walker starts at 8 m and walks away at 1.2 m/s for 12 s, with a wall 15 dB
stronger at 40 m (cancelled by the 2-pulse canceller). One row per 2 s:

| time (s) | true range (m) | up-ramp range (m) | up+down range (m) | true velocity (m/s) | range rate (m/s) | triangle Doppler (m/s) |
|---|---|---|---|---|---|---|
| 0.6 | 8.66 | 9.28 | 8.66 | +1.20 | +1.18 | +1.22 ± 0.01 |
| 2.5 | 11.04 | 11.69 | 11.04 | +1.20 | +1.19 | +1.17 ± 0.01 |
| 4.5 | 13.44 | 14.01 | 13.38 | +1.20 | +1.20 | +1.20 ± 0.01 |
| 6.5 | 15.84 | 16.39 | 15.80 | +1.20 | +1.20 | +1.22 ± 0.01 |
| 8.5 | 18.24 | 18.88 | 18.22 | +1.20 | +1.20 | +1.21 ± 0.01 |
| 10.5 | 20.64 | 21.31 | 20.64 | +1.20 | +1.22 | +1.21 ± 0.01 |

**Range–Doppler coupling** explains the up-ramp column. A moving object's echo
is Doppler-shifted by `2v/lambda`, and on an up-ramp that adds to the beat
tone. The FFT cannot tell the two apart, so the walker looks farther away by

    Delta R = (2 v / lambda) * c / (2 S)        = 0.53 m per m/s here

that is +0.63 m at 1.2 m/s, exactly the offset in the table. On the
down-ramp the shift has the opposite sign. So the **average of up and down**
has no coupling error (the "up+down" column, within a few centimetres), and
**half their difference** measures the Doppler velocity directly, with its
sign (the "triangle Doppler" column). This is the classic triangle-FMCW
method. It uses the down-ramp that the course discards, and it gives *signed*
velocity from a single real channel because the ramp direction supplies the
sign. The **range rate** comes from how the up-ramp range changes over time
(an alpha-beta tracker), and coupling does not affect it.

**When the triangle is not symmetric.** Real ramp generators often sweep
down a little faster or slower than up, so a still object appears at a
slightly different range on the down-ramp. RadarBench measures the ratio of
the two slopes from the still objects in the scene (`cc.estimate_slope_ratio`:
complex averaging over ramps so movers cancel, and only bins the 2-pulse
canceller shows to be still), corrects for it, and adds the ratio's
uncertainty to the velocity error bar. If nothing in the scene is still, it
assumes a symmetric triangle and says so in `track["note"]`. A walker at
15 m moving away at 2.000 m/s, with 1, 3 or 10 walls:

| still objects | down/up slope ratio, true | found | triangle Doppler (m/s) | error bar (m/s) |
|---|---|---|---|---|
| 1 | 1.000 | 1.0000 ± 0.0003 | 2.001 | 0.006 |
| 3 | 1.000 | 1.0001 ± 0.0001 | 2.005 | 0.003 |
| 10 | 1.000 | 1.0000 ± 0.0001 | 2.000 | 0.003 |
| 1 | 1.020 | 1.0200 ± 0.0005 | 1.995 | 0.010 |
| 3 | 1.020 | 1.0200 ± 0.0001 | 1.998 | 0.004 |
| 10 | 1.020 | 1.0200 ± 0.0001 | 1.999 | 0.003 |

**Why not Doppler across ramps, as in a car radar?** Ramps are 40 ms apart. A
walker at 1.2 m/s moves 4.8 cm between ramps, which is 0.8 of a half
wavelength (6 cm), so the phase step between ramps wraps around: the largest
unambiguous speed is `lambda / (4 * 40 ms)` = 0.75 m/s.

**Blind speeds of the 2-pulse canceller.** Between ramps (T = 40 ms) an object
at speed `v` changes its echo phase by `4 pi v T / lambda`. Subtracting the
previous ramp leaves an amplitude of `|2 sin(2 pi v T / lambda)|`, which is
zero at v = 0 (that is the point: walls vanish) **and at every multiple of
`lambda / (2T)` = 1.53 m/s**, which is right around walking pace. Measured on
synthesised walkers at 15 m (signal power after vs. before the canceller):

| speed (m/s) | predicted gain (dB) | measured gain (dB) |
|---|---|---|
| 0.50 | +4.7 | +4.7 |
| 1.00 | +5.0 | +5.0 |
| 1.53 (blind) | -53.9 | -17.3 |
| 2.00 | +4.3 | +4.3 |
| 3.06 (2nd blind) | -47.9 | -16.7 |
| 3.50 | +3.9 | +3.9 |

The real notch is not as deep as the formula says, because each frequency in
the 93 MHz sweep has its own blind speed (a ±1.9 % spread) and the walker
moves 6 cm between ramps. A walker at exactly a blind speed still loses about
17 dB and can vanish from the RTI. A little faster or slower is fine.

### SAR mode: scatterer positions vs truth

An 8 ft (2.44 m) rail in 2-inch steps, 4 ramps averaged per stop,
backprojection on a 5 cm x 10 cm grid. The strongest pixel near each scatterer:

| true x, y (m) | image peak x, y (m) | cross-range resolution `lambda R / 2L` (m) |
|---|---|---|
| (-3.0, 25.0) | (-3.00, 25.1) | 0.63 |
| (4.0, 40.0) | (3.95, 39.9) | 1.00 |
| (5.5, 40.0) | (5.55, 40.1) | 1.00 |
| (0.0, 60.0) | (0.00, 60.0) | 1.51 |

The two scatterers 1.5 m apart at 40 m appear as separate peaks, as the 1.0 m
resolution predicts. Range resolution is `c / 2B` = 1.6 m; the peaks are
placed to about 0.1 m because each one is a single clean point.

## 7. MIT's own example recordings

MIT's course includes three example WAV files recorded with a coffee-can
radar: a ranging recording of people running outdoors, a Doppler recording of
traffic off a highway exit, and a SAR recording. They are © MIT / Gregory L.
Charvat, licensed **CC BY-NC-SA**, and are **not included** with RadarBench.
Download them from the course page if you want to repeat this. The settings
below (sweep, Doppler carrier, block length, inverted inputs) are taken from
the parameters in MIT's processing scripts; no MIT code is copied.

To run the checks yourself, point the environment variable
`RADARBENCH_MIT_COFFEECAN_DIR` at the folder holding `ranging_files/`,
`doppler_files/` and `sar_files/`. The real-data tests in
`tests/test_coffeecan.py` are skipped when it is not set.

```python
# needs MIT's example files (see above)
import os
D = os.environ["RADARBENCH_MIT_COFFEECAN_DIR"]
rec = cc.open_wav(os.path.join(D, "ranging_files", "running_outside_20ms.wav"),
                  preset="mit_example", polarity="auto")      # measure the polarity, don't assume it
t, profiles, info = rec.ranging(return_info=True)
print(rec.describe())
print(info["polarity_test"])
```

```text
.../running_outside_20ms.wav: 81.0 s at 44100 Hz, 16-bit pcm, 2 channel(s)
mode: ranging; video = right, sync = left
sweep 2260-2590 MHz in 20 ms; Doppler carrier 2590 MHz
note: Sync high 21.3 ms, low 21.2 ms (triangle period 42.5 ms).
PolarityResult(polarity='inverted', agreement=-0.57..., n_pairs=476, explanation='sync is LOW during the up-ramp: ...')
```

**Ranging (`running_outside_20ms.wav`).**

* **Polarity.** Without being told, RadarBench measured the sync as
  **inverted** (low during the up-ramp) from the runners' range–Doppler
  coupling: 476 clean comparisons, net agreement -0.57. MIT's scripts reach
  the same conclusion ("the input appears to be inverted") and multiply both
  channels by -1.
* **The ramp is longer than 20 ms.** The sync is high for 21.3 ms and low for
  21.2 ms (period 42.5 ms, not 40). Like MIT's script, RadarBench uses the
  first 20 ms of each ramp.
* **The RTI** (2-pulse canceller, 2260–2590 MHz sweep, 0.45 m resolution)
  shows the same picture as MIT's reference image `ranging_example.tif`. Two
  people start next to the radar (at about 3 s and 15 s), run out to about
  68 m and back, and their tracks cross near 45 m at about 42 s. MIT's image
  shows vertical streaks (clutter leaking through the canceller); they are
  fainter in RadarBench's, as expected from the sub-sample ramp alignment and
  the window.
* **Runners' range and speed**, from `rec.follow()` started near each runner
  (medians over 2 s; signs: + = moving away):

| runner, leg | time (s) | range (m) | range rate (m/s) | triangle Doppler (m/s) |
|---|---|---|---|---|
| first, out | 7.0 | 7.9 | +1.94 | +2.11 ± 0.22 |
| first, out | 9.0 | 12.3 | +2.86 | +2.96 ± 0.33 |
| first, out | 11.0 | 21.2 | +4.80 | +4.46 ± 0.49 |
| second, out | 17.0 | 5.6 | +1.80 | +1.97 ± 0.19 |
| second, out | 21.0 | 12.0 | +1.57 | +1.80 ± 0.30 |
| second, out | 27.0 | 21.4 | +1.58 | +1.38 ± 0.49 |
| second, out | 31.0 | 26.8 | +1.16 | +0.72 ± 0.59 |
| first, back | 49.0 | 28.3 | -2.48 | -2.20 ± 0.65 |
| first, back | 53.0 | 21.3 | -1.64 | -1.37 ± 0.48 |
| first, back | 57.0 | 14.9 | -2.63 | -2.59 ± 0.38 |
| second, back | 66.0 | 30.9 | -3.77 | -3.61 ± 0.71 |
| second, back | 70.0 | 17.8 | -2.85 | -2.38 ± 0.42 |
| second, back | 74.0 | 9.1 | -1.92 | -1.77 ± 0.27 |

  There is no truth for a real recording, so these are plausibility checks.
  Speeds of 1.5–4.8 m/s are jogging to running pace. The two independent
  velocity measurements, range rate and triangle Doppler, agree in sign
  everywhere and agree within their error bars. The triangle Doppler's
  error bars grow with range, because they include the uncertainty of the
  slope-ratio correction described next (it scales the down-ramp range). Why the triangle Doppler is harder
  on this recording: with MIT's wide 330 MHz sweep the coupling is only
  0.15 m per m/s, so 0.1 m of range error is 0.35 m/s of Doppler error. Also,
  MIT's triangle is **not symmetric**. RadarBench measured the down-ramp's
  range scale to be **2.6 % ± 0.6 % larger** than the up-ramp's, by lining up
  the *still* clutter on both ramps (`cc.estimate_slope_ratio`: it averages
  the ramps' complex spectra in 1.3 s blocks, so movers average away, and
  leaves out any frequency bin the 2-pulse canceller shows to be moving; the
  ± comes from fitting the four quarters of the recording separately), and it
  corrects for that. Without this correction the down-ramp is 0.8 m off at
  30 m, and the Doppler velocities come out with the wrong sign.

**Doppler (`Off of Newton Exit 17.wav`).** RadarBench found no sync square
wave (the left channel is silent) and chose Doppler mode on the right
channel by itself. With MIT's settings (2590 MHz carrier, 0.25 s blocks),
the speed–time image shows a series of vehicles, each one a curve that drops
as the vehicle passes the radar: its *radial* speed falls as the angle to it
grows. Of the 236 blocks with a peak more than 30 dB above the background
(between 2 and 40 m/s), the median speed is **9.1 m/s**, 10 % to 90 % between
**5.2 and 12.0 m/s**, and the fastest is **12.7 m/s (46 km/h, 28 mph)**. Those
are plausible speeds for traffic on a highway exit ramp, especially since a
radar beside the road sees only part of each car's speed (radial speed =
speed x cos(angle)). The sign is unknown (one channel), so approaching and
departing traffic look alike.

**SAR (`towardswarehouse.wav`).** RadarBench identifies it as SAR mode: the
sync is blanked for 2–4 s between bursts of ramps. Image formation from this
recording is covered by the SAR module (`radarbench.sar`), which uses
`cc.sar_positions(..., polarity="inverted", max_stop_s=0.25)` for the
per-position profiles.

## 8. Opening a recording in Studio

Studio's file dialog lists the devices `coffeecan-ranging` and
`coffeecan-doppler`. Both use `cc.open_wav`, so channel order, polarity,
sample rate and bit depth are handled the same way as above. Parameters
(`f_start`, `f_stop`, `fc`, `preset`, `polarity`, `ramps_per_frame`, default 16
ramps = 0.64 s per frame) go in the device-parameter field (`--device-params`
on the command line). From the command line:

```text
python -m radarbench.studio --batch --file ranging.wav --device coffeecan-ranging
python -m radarbench.studio --batch --file doppler.wav --device coffeecan-doppler
```

A recording has no truth, so Studio shows detections and maps but cannot score
them. One thing to know when reading Studio's range–Doppler map of a
coffee-can recording: its velocity axis comes from the phase step between
ramps 40 ms apart, so it only covers ±0.75 m/s (section 6) and faster movers
**fold over**. A walker moving away at 1.0 m/s shows up at about −0.5 m/s.
Their *range* is right. For speeds, use range rate or triangle Doppler
(`rec.follow()`), or record in Doppler mode. The offscreen screenshot path
works too:

```text
python -m radarbench.studio --screenshot ranging.png --file ranging.wav --device coffeecan-ranging
```

## 9. What has been verified, honestly

* Everything in sections 4–6 was verified on **synthesised recordings in the
  course's format**: the sound-card WAV layout, the triangle ramp and sync,
  the 15 kHz video filter, receiver noise, and every imperfection listed in
  section 5. The synthesiser's physics is the same delay-and-mix model that
  produces the beat tone, worked out continuously in time.
* MIT's three example recordings were opened and processed as described in
  section 7. They are real data without truth, so the results are plausibility
  checks (MIT's reference image, sensible human and vehicle speeds, two
  independent velocity measurements that agree in sign), not accuracy
  measurements.
* Nothing here was tested on a coffee-can radar built by a RadarBench
  developer. If you run your own unit, the first things to check are the
  sweep (section 3) and the polarity note that `rec.ranging(return_info=True)`
  prints.
