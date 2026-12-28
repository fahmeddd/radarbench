# Tutorial 6: the MIT coffee-can radar

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/06_coffee_can.ipynb)

**What you will learn:** how a radar you can build on a table works; how to
read its sound-card recordings; and how to run its three modes — Doppler
(speed), ranging (distance over time) and SAR (an image) — checking speed and
range against the truth.

**Before this:** [Tutorial 1](01_first_frame.md). Tutorials 2–5 help but are
not required.

---

## 1. The radar

MIT Lincoln Laboratory's short course *Build a Small Radar System Capable of
Sensing Range, Doppler, and Synthetic Aperture Radar Imaging* (MIT
OpenCourseWare RES.LL-003, 2011; see [references](../references.md#mit-coffee-can-radar))
builds a 2.4 GHz radar from off-the-shelf connectorised parts, with two coffee
cans as antennas (one to transmit, one to receive). Its clever trick: there is
no data-acquisition board. A laptop's **sound card** records a stereo WAV file:

- **left channel = sync**: a square wave that is high while the frequency
  ramps up (each up-ramp lasts 20 ms; one every 40 ms);
- **right channel = video**: the mixer output (the beat signal of tutorial 1),
  low-pass filtered at 15 kHz so the 44.1 kHz sound card does not alias it.

It is an FMCW radar like the 77 GHz one in tutorial 1, only slower and
narrower: it sweeps about 93 MHz in 20 ms instead of 1.2 GHz in 40 µs. (The
default 2.402–2.495 GHz sweep is the one listed in the course's own processing
scripts for its ISM-band setting.)

!!! tip blip "Blip's key idea"
    Ping! I'm picking up good vibes... at 2.4 GHz. This chirp is so slow (93 MHz in
    20 ms) that a target 100 m away beats at only about 3.1 kHz, so an ordinary
    sound card is fast enough to record it.

```python
import numpy as np
import radarbench as rb
from radarbench import coffeecan as cc, sar

radar = cc.coffee_can_fmcw()      # 2.402-2.495 GHz sweep (measure your own unit's!)
print(radar.summary())
print(f"15 kHz video filter limits range to {cc.video_bandwidth_max_range(radar):.0f} m")
```

```text
Radar type          : FMCW
Wavelength          : 122.44 mm
Chirp slope         : 0.005 MHz/us
Sampled bandwidth   : 93.0 MHz
Range resolution    : 1.612 m
Unambiguous range   : 710.8 m
Velocity resolution : 1.530 m/s
Max |velocity|      : 0.77 m/s
Dwell time          : 40.00 ms
Rx channels         : 1
Unambiguous FOV     : +/-90.0 deg
Angle resolution    : nan deg (boresight)
15 kHz video filter limits range to 484 m
```

The beat frequency is `f_b = 2SR/c` with slope `S = 93 MHz / 20 ms`, so a
target at 100 m beats at about 3.1 kHz — well inside audio. The 15 kHz
filter caps the range at roughly 480 m. Range resolution `c/2B` is 1.6 m.

We do not have a coffee can here, so RadarBench **synthesises** WAV files in
exactly the radar's format, then reads them back with the same functions you
would use on a real recording.

## 2. Mode 1: Doppler (speed of a car)

With the ramp switched off the radar transmits a steady tone (CW). A moving
target returns it shifted by `f_D = 2v/λ`; at 2.495 GHz (`λ` = 12.0 cm) that is
17 Hz per m/s. An FFT of each 0.1 s block (4410 samples) gives speed versus
time.

One real audio channel has a catch: a real signal's spectrum is symmetric, so
`+f_D` and `−f_D` look the same. **It measures speed, not direction.**

!!! tip blip "Blip's warning"
    One real audio channel cannot tell `+f_D` from `−f_D`, so a car coming and a car
    going both read 12 m/s. Two channels, I and Q, recover the sign (tutorial 7).

```python
car = rb.Target(range=30, velocity=-12.0, snr_db=0, label="car")    # approaching at 12 m/s
cc.synthesize_recording("doppler", "doppler.wav", duration=3, targets=[car], rng=2)

fs, data = cc.read_wav("doppler.wav")              # exactly what you'd do with a real file
sync, video = cc.split_channels(data)
t, speeds, db = cc.doppler_time(video, cc.coffee_can_doppler())
measured = np.array([cc.peak_speed(speeds, row) for row in db])
print(f"{len(t)} blocks of 0.1 s; speed {measured.mean():.2f} +/- {measured.std():.2f} m/s "
      f"(truth |v| = {abs(car.velocity)}; bin size {speeds[1] - speeds[0]:.2f} m/s)")
assert abs(measured.mean() - abs(car.velocity)) < 0.3
```

```text
30 blocks of 0.1 s; speed 12.00 +/- 0.01 m/s (truth |v| = 12.0; bin size 0.60 m/s)
```

The speed is right to a fraction of the 0.6 m/s bin (the block is 0.1 s long,
so `Δv = λ / (2 × 0.1 s)`).

## 3. Mode 2: ranging (a person walking away, a wall)

With the ramp on, each 20 ms up-ramp is one dechirped chirp. The rising edges
of the sync channel tell where each ramp starts. An FFT of each ramp is a
range profile; stacking them over time gives a **range–time–intensity** (RTI)
image.

A wall reflects much more strongly than a person. The course removes it with a
**two-pulse canceller**: subtract the previous ramp's profile from each new
one. Anything that did not move between ramps cancels; a moving target does
not. (The canceller is blind at speeds where the target moves exactly half a
wavelength per ramp period, `λ / (2 × 40 ms)` ≈ 1.5 m/s, and multiples.)

!!! tip blip "Blip's warning"
    Clutter: my nemesis. The two-pulse canceller deletes the wall, but a target that
    moves exactly half a wavelength per ramp period (about 1.5 m/s here) cancels
    too. Every clutter filter has a blind speed somewhere.

```python
walker = rb.Target(range=20, velocity=1.0, snr_db=0, label="walker")    # walking away at 1 m/s
wall = rb.Target(range=60, velocity=0.0, snr_db=10, label="wall")
cc.synthesize_recording("ranging", "ranging.wav", duration=6, targets=[walker, wall], rng=1)

fs, data = cc.read_wav("ranging.wav")
sync, video = cc.split_channels(data)
t_r, profiles = cc.ranging_profiles(sync, video, fs)            # one profile per up-ramp
ranges, rti = cc.range_time_intensity(profiles, radar, mti=True)
track = ranges[np.argmax(rti, axis=1)]                          # brightest range per ramp
rate = np.polyfit(t_r[1:], track, 1)[0]                         # slope of range vs time
print(f"{len(t_r)} ramps found from the sync channel")
print(f"walker range rate {rate:.3f} m/s (truth {walker.velocity})")
print(f"brightest range ever: {track.max():.1f} m  -> the 60 m wall was cancelled")
assert abs(rate - walker.velocity) < 0.05
assert track.max() < 40
```

```text
150 ramps found from the sync channel
walker range rate 1.003 m/s (truth 1.0)
brightest range ever: 26.6 m  -> the 60 m wall was cancelled
```

The *velocity* here comes from how range changes over 6 seconds, not from
Doppler, and it is right to a few millimetres per second. Why not Doppler
across ramps, as in tutorial 1? The summary above says "Max |velocity|
0.77 m/s": with one ramp every 40 ms, a walker at 1 m/s already moves more
than a quarter wavelength per ramp, so the phase step between ramps is
ambiguous. Range rate has no such limit.

<!-- notebook-code
# Picture it: range against time. The walker is the rising line; the wall at 60 m is gone.
from radarbench.plotting import plot_rti
import matplotlib.pyplot as plt
ax = plot_rti(t_r[1:], ranges, rti, max_range=100)
ax.plot(walker.range + walker.velocity * t_r[1:], t_r[1:], "w:", label="truth")
ax.legend(); plt.show()
-->

![Range against time: the walker is a line that slowly moves to larger range](../img/tutorials/06_1.png)

**Range–Doppler coupling.** In an FMCW radar a moving target's beat tone is
also shifted by its Doppler, `2v/λ`, which looks like extra range:
`ΔR = (2v/λ)·c/(2S)`. Here that is about 0.5 m per m/s, so the walker appears
about half a metre farther than they are. It does not change the range *rate*.

!!! tip blip "Blip's challenge"
    Try the walker at `velocity=2.0`: the coupling offset should roughly double to
    about 1 m (0.53 m per m/s), while the range rate stays right. Check velocity
    next to range, as always.

```python
coupling = (2 * walker.velocity / radar.wavelength) * rb.C / (2 * radar.slope)
mid = len(track) // 2
true_mid = walker.range + walker.velocity * t_r[1:][mid]
print(f"predicted coupling offset {coupling:.2f} m; measured offset at mid-recording "
      f"{track[mid] - true_mid:.2f} m (range bins are {ranges[1] - ranges[0]:.2f} m)")
```

```text
predicted coupling offset 0.53 m; measured offset at mid-recording 0.36 m (range bins are 0.40 m)
```

The measured offset matches the prediction to within one range bin, which
also confirms the absolute range of the walker.

## 4. Mode 3: SAR (an image)

A real antenna's beam is wide, so one measurement cannot tell two targets at
the same range apart. **Synthetic-aperture radar** moves the radar along a
rail and records at many positions. A target at `(x, y)` is at range
`R_p = √((x − x_p)² + y²)` from rail position `x_p`, with echo phase
`−4π R_p/λ`. **Backprojection** forms the image: for each pixel, look up every
recording at that pixel's range, undo the expected phase and add. Only at a
real target's pixel do all the recordings add up in phase.

The course moves the radar in 2-inch (5 cm) steps along an 8-foot rail and
blanks the sync while moving, so gaps in the sync mark each new position.
Cross-range resolution is `λR / (2L)`: with `L` = 2.4 m at 40 m, about 1 m.

```python
rail = np.arange(0, 2.44, 0.0508) - 1.22                 # 8 ft rail, 2-inch steps, centred on x = 0
scene = [(-3, 25, 5), (4, 40, 5), (5.5, 40, 5)]          # (x, y, SNR dB): two targets 1.5 m apart at 40 m
cc.synthesize_recording("sar", "sar.wav", scatterers=scene, rail_positions=rail, ramps_per_position=4, rng=3)

fs, data = cc.read_wav("sar.wav")
sync, video = cc.split_channels(data)
stops = cc.sar_positions(sync, video, fs)                # averaged profile at each rail stop
x_grid, y_grid = np.arange(-10, 10, 0.1), np.arange(15, 50, 0.25)
image = sar.backproject(stops, radar, rail, x_grid, y_grid)
print(f"{len(stops)} rail positions found from the sync gaps (truth {len(rail)})")
print(f"cross-range resolution at 40 m: {sar.cross_range_resolution(radar.wavelength, 40, np.ptp(rail)):.2f} m")

mag = np.abs(image)                                      # image is (y, x)
for x0, y0, _ in scene:                                  # strongest pixel near each true target
    iy = np.abs(y_grid - y0) < 2
    ix = np.abs(x_grid - x0) < 0.6
    sub = mag[np.ix_(iy, ix)]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    xe, ye = x_grid[ix][i], y_grid[iy][j]
    print(f"target at ({x0:5.1f}, {y0:4.1f}) m -> image peak at ({xe:5.1f}, {ye:4.1f}) m")
    assert abs(xe - x0) < 0.5 and abs(ye - y0) < 1.5
```

```text
49 rail positions found from the sync gaps (truth 49)
cross-range resolution at 40 m: 1.00 m
target at ( -3.0, 25.0) m -> image peak at ( -3.0, 25.0) m
target at (  4.0, 40.0) m -> image peak at (  4.0, 40.0) m
target at (  5.5, 40.0) m -> image peak at (  5.5, 40.0) m
```

<!-- notebook-code
# Picture it: the SAR image, true positions circled
from radarbench.plotting import plot_sar
import matplotlib.pyplot as plt
ax = plot_sar(image, x_grid, y_grid)
ax.plot([s[0] for s in scene], [s[1] for s in scene], "ro", mfc="none", ms=14, label="truth")
ax.legend(); plt.show()
-->

![SAR image: bright spots at the circled true positions](../img/tutorials/06_2.png)

The two targets 1.5 m apart at 40 m appear as separate peaks at their true
positions, as the 1 m resolution predicts. (SAR images stationary scenes, so
there is no velocity to check in this mode.)

## 5. Your own recordings

Real recordings are messier than the synthesised ones above: the two
channels may be swapped, the sync may be inverted, and sound cards use
different sample rates and bit depths. `cc.open_wav` checks all of that for
you and tells you in plain words what it found:

```python
# rec = cc.open_wav("my_recording.wav", f_start=2.405e9, f_stop=2.495e9)   # YOUR unit's measured sweep
```

The sweep (`f_start`, `f_stop`) depends on your VCO and how you set the ramp
voltage, and it sets the range scale directly. Measure it with a spectrum
analyser, or place a reflector at a taped-out distance and adjust until the
range reads correctly ([how to measure your own unit](../coffeecan.md#3-how-to-measure-your-own-unit)).
The [coffee-can guide](../coffeecan.md) covers recording, all three modes on
real data, accuracy tables and MIT's own example recordings. The same
recordings open in RadarBench Studio (device `coffeecan-ranging` or
`coffeecan-doppler`; see [Studio](../studio.md)).

!!! tip blip "Blip's recap"
    One stereo WAV file, three radar modes. Doppler gave the speed (velocity
    without its sign) within a fraction of a 0.6 m/s bin, ranging gave a range rate
    within mm/s of the truth, and SAR separated two reflectors 1.5 m apart at 40 m.
    ...echo received.

## What you did

- Read sound-card recordings of a home-built 2.4 GHz FMCW radar.
- Doppler mode: speed to within a fraction of a bin (but no direction, with one
  real channel).
- Ranging mode: a range–time image, a wall removed by a two-pulse canceller,
  and a range rate within mm/s of the truth.
- SAR mode: an image that separates two targets 1.5 m apart at 40 m.

**Next:** [Tutorial 7](07_real_recordings.md) — reading recordings from other
radars (AERIS-10, TI boards, CW audio).
