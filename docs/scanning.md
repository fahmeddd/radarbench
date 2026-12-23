# Scanning beams: rotating and electronically stepped antennas

!!! warning "Beta"
    Checked so far: Beam pattern, hits per scan, beam-shape loss and azimuth from beam splitting match theory in simulation. Not yet proven: A recording from a rotating radar with targets at known places. See [what's proven, and what's not yet](maturity.md).

Most search radars cannot look everywhere at once. A ship's radar, an airport radar
or a weather radar has a narrow **beam** and sweeps it around the horizon, so each
direction is looked at for a short moment and then not again until the beam comes
back. This page explains, from the beginning, what that does to the data, and how
`radarbench.scanning` simulates it.

## 1. The beam

An antenna sends most of its power in one direction, the **beam axis**, and less and
less as you move away from it. The **beam pattern** says how much, as a function of the
angle `d` between the beam axis and the direction you care about.

The usual way to say how narrow a beam is: the **one-way 3 dB beamwidth** `theta3`. It
is the full angle across which the transmitted *power* is at least half (-3 dB) of the
power on the axis. A marine X-band radar with a 1.2 m wide antenna has a beam about
2 degrees wide.

RadarBench offers two shapes (both are 1 on the axis):

| pattern | one-way power `G(d)` | notes |
|---|---|---|
| `"gaussian"` | `exp(-4 ln2 (d / theta3)^2)` | smooth, no sidelobes, easy maths |
| `"sinc"` | `sinc^2(0.8859 d / theta3)` | a uniformly lit antenna: sidelobes, the first one at -13.3 dB |

You can check the definition of `theta3`: put `d = theta3 / 2` into either formula and
you get 0.5, i.e. half power at each edge.

```python
import numpy as np
from radarbench.scanning import BeamPattern

beam = BeamPattern(2.0, "gaussian")     # 2 degree one-way 3 dB beamwidth
print(beam.one_way_power(1.0))          # 0.5 at theta3/2
print(beam.two_way_power(1.0))          # 0.25 (-6 dB): the echo is weighted twice
print(beam.two_way_beamwidth_deg)       # 1.414 = theta3 / sqrt(2)
```

### Why the echo is weighted *twice*

The same antenna transmits and receives. A target `d` degrees off the axis is lit with
power `G(d)` on the way out, and the antenna picks up its echo with the same `G(d)` on
the way back. So the echo's **power** is weighted by `G(d)^2` and its **voltage**
(amplitude) by `G(d)`. That is why the "two-way" beam is narrower than the one-way beam:
for a Gaussian beam the two-way 3 dB width is `theta3 / sqrt(2)`, and the two-way echo
is down 6 dB (not 3 dB) at the one-way beam edges.

## 2. Where does the beam point?

`Scan` answers that for every instant.

**Mechanical rotation.** The antenna turns at `rpm` revolutions per minute, so its
rotation rate is `omega = 360 x rpm / 60` degrees per second and

    pointing(t) = start + omega t      (clockwise; counter-clockwise subtracts)

A 24 rpm radar turns 144 degrees per second and comes back to the same direction every
2.5 s. A *sector scan* sweeps back and forth between two limits instead.

**Electronic step-scan.** A phased array has no moving parts: it changes the phase of
each element to steer the beam, so the beam jumps from one position to the next and
**dwells** (stays) at each one for a set time. One subtlety: a flat array steered to an
angle `theta_s` looks, from that direction, like a smaller (foreshortened) array. Its
beam gets wider by `1 / cos(theta_s)` and its gain drops by `cos(theta_s)` each way,
`cos^2` for the echo (3 dB at 45 degrees). `Scan.step(..., steering_loss=True)` models
both.

```python
from radarbench.scanning import Scan

marine = Scan.rotating(rpm=24, beamwidth_deg=2.0)                   # 360 deg, clockwise
sector = Scan.rotating(10, 2.0, sector_deg=(300, 60))               # back and forth over 120 deg
array = Scan.step([-20, -10, 0, 10, 20], dwell_s=0.004, beamwidth_deg=3.0)

print(marine.pointing(0.5))         # 72.0 degrees after half a second
print(marine.scan_period)           # 2.5 s per rotation
```

Azimuth is measured from straight ahead (`+y`, north on a ship's radar) toward the right
(`+x`, east): clockwise seen from above, the same as `Target.angle_deg` and
`CartesianTarget` in the simulator.

## 3. Hits per scan

As the beam sweeps past a target, the target sits inside the one-way 3 dB beamwidth for

    time on target = theta3 / omega

seconds. The radar sends `PRF` pulses per second, so the number of pulses that hit the
target per scan is

    hits_per_scan = theta3 / omega x PRF

For the marine radar above with a 4 kHz PRF: `2 / 144 x 4000 = 55.6` pulses.

```python
print(marine.time_on_target)        # 0.0139 s
print(marine.hits_per_scan(4000))   # 55.6
```

A pulse-Doppler radar groups pulses into **coherent processing intervals** (CPIs, also
called dwells or frames) and Fourier-transforms each group to measure Doppler. With 16
pulses per CPI, 55.6 hits means about 3.5 CPIs per beam passage, each one seeing the
target at a different part of the beam.

## 4. Scan loss: why the edges of the beam cost you

Only the pulses near the middle of the beam get the full gain. If you add up (integrate)
all the pulses within `+-theta3/2`, the average two-way power is less than the peak.
For a Gaussian beam and many pulses, the average of `G^2` over that span is

    sqrt(pi / (8 ln2)) x erf(sqrt(2 ln2)) = 0.680,   a loss of 1.67 dB

which is the classic "beam-shape loss of about 1.6 dB" in Blake's and Skolnik's books.
`beam_shape_loss_db()` computes it for any span, number of pulses and pattern.

Two flavours matter:

* **Non-coherent** integration (add *powers*, e.g. CPI after CPI): the loss is the mean
  of `G^2`, 1.67 dB.
* **Coherent** integration (add *voltages*, inside one CPI): the loss is the square of the
  mean of `G`, 1.83 dB over one beamwidth. A CPI with a Doppler window `w` (e.g. Hann)
  gets `|sum w_p g_p|^2 / |sum w_p|^2`, where `g_p` is the two-way voltage gain at pulse
  `p`; `Scan.cpi_gain(wf, t0, azimuth)` computes exactly that.

For a step-scan the same maths gives the **straddle loss**: a target exactly between two
beam positions spaced one beamwidth apart is 6 dB down (two-way) in both.

```python
from radarbench.scanning import beam_shape_loss_db, blake_beam_shape_loss_db, steering_loss_db

print(blake_beam_shape_loss_db())                          # 1.67 dB
print(beam_shape_loss_db("gaussian", integration="coherent"))  # 1.83 dB
print(steering_loss_db(45.0))                              # 3.01 dB for a phased array at 45 deg
```

## 5. Simulating a scanning radar

`simulate_scan` walks through the CPIs in time order. For each CPI it gives every target
an amplitude that follows the two-way voltage gain **pulse by pulse** (the beam keeps
turning during a CPI), using the simulator's `effects` hook, so it works for every
waveform family. Each frame carries its `Dwell`: start time, middle time, pointing at the
middle, scan number and (for an array) beam position.

```python
import radarbench as rb
from radarbench.waveforms import LFMPulse, Pulsed
from radarbench.scanning import Scan, PlotExtractor, simulate_scan, wrap_deg

# a coherent X-band marine-style radar: 9.41 GHz, 4 us chirp of 2.5 MHz, PRF 4 kHz, 16 pulses per CPI
radar = Pulsed(fc=9.41e9, pulse=LFMPulse(4e-6, 2.5e6), pri=250e-6, n_pulses=16, sample_rate=3e6)
scan = Scan.rotating(24, 2.0)
boat = rb.CartesianTarget(x=1500, y=2000, vx=-5, vy=3, snr_db=0.0)   # 2.5 km away, bearing 36.9 deg

pipe = rb.RadarPipeline(radar, rb.PipelineSettings(static_clutter_removal=False))
extract = PlotExtractor(range_gate=60, velocity_gate=4)
plots = []
# only simulate the part of the rotation around the boat, to keep this example quick
t_cross = 36.87 / scan.rotation_rate_dps
for frame in simulate_scan(radar, scan, [boat], duration=0.06, t_start=t_cross - 0.03, rng=1):
    result = pipe.process(frame.raw)
    plots += extract.add(frame.dwell, result.detections)
plots += extract.flush()

p = plots[0]
truth = boat.at(p.t)
print(f"{p.hits} CPIs saw it; range error {p.detection.range - truth.range:+.1f} m, "
      f"velocity error {p.detection.velocity - truth.velocity:+.2f} m/s, "
      f"azimuth error {float(wrap_deg(p.detection.angle_deg - truth.angle_deg)):+.3f} deg")
assert abs(p.detection.range - truth.range) < 15 and abs(p.detection.velocity - truth.velocity) < 1.0
```

Clutter and multipath can be scan-modulated too: `simulate_scan(..., effects=[...])` wraps
each effect in a `ScannedEffect`, which multiplies every scatterer it returns by the
two-way gain toward that scatterer's azimuth. (An effect that only returns a ready echo
cube cannot be weighted and passes through unchanged.)

## 6. From many detections to one plot, and the azimuth

A single-channel scanning radar has no way to measure angle inside one CPI. It knows the
direction from **when** the echo was strongest. `PlotExtractor` joins the detections of
consecutive CPIs that agree in range and velocity into one **plot** per beam passage
(this is called plot extraction), then estimates the azimuth in one of two ways:

* `"centroid"`: the average of the CPI pointings, each weighted by its echo power
  (often called beam-splitting).
* `"gaussian"`: fit a parabola to the *logarithm* of the power vs pointing. For a Gaussian
  beam, `ln G^2` is exactly a parabola in `d`, so its peak is the target's azimuth.

The plot's time is the moment the beam axis crossed that azimuth, its range is moved to
that moment using the measured velocity, and its range and velocity are the
noise-weighted averages of the detections (with the combined uncertainties, so a tracker
can weight them correctly).

## 7. Tracking with a scanning radar: revisit timing

A frame-based tracker assumes it sees every target in every frame. A rotating radar sees
each direction **once per scan**, and at a different time for each direction (a target at
bearing 90 degrees is seen 0.625 s after one at 0 degrees, on a 24 rpm radar). The time
between two looks at the same direction is the **revisit time**: the rotation period for a
360 degree scan, the frame time for an electronic scan, and two alternating intervals for
a sector scan (short near the turnaround edge, long on the other side).

`Scan.illumination_times(az, t0, t1)` gives the exact moments the beam points at a
direction, and `ScanTracker` uses them: once per scan, it updates each track at the time
the beam actually passed it (with that plot, or with a *miss* if nothing was detected), so
the tracker's prediction step uses the true revisit interval and its "confirm after M hits
in N looks" rule counts scans.

```python
from radarbench.scanning import ScanTracker
tracker = ScanTracker(rb.Tracker(sigma_a=0.5, angle_std_deg=0.15, confirm_hits=2, confirm_window=3), scan)
# per scan k:  confirmed = tracker.process_scan(plots_of_scan_k, k * scan.scan_period, (k + 1) * scan.scan_period)
print(scan.revisit_time())          # 2.5 s
```

## 8. Drawing it: the PPI

The classic round radar screen is a **plan-position indicator** (PPI): a map seen from
above with the radar in the middle. Each CPI gives a line of echo strength vs range in one
direction; `ppi_image(polar, pointings, range_axis)` places those lines on an x-y grid
(nearest neighbour, nothing invented) for `plt.imshow(image, origin="lower", extent=extent)`.
`polar_to_xy(range, azimuth)` converts a single point (`x = R sin(az)`, `y = R cos(az)`).

## 9. What the tests measured

`tests/test_scanning.py` checks every claim above against the formula, with fixed seeds:

| check | result |
|---|---|
| echo power vs beam position, Gaussian / sinc beam, 2 deg | within 0.001 / 0.002 dB of the two-way pattern down to -40 dB |
| two-way 3 dB width (theory 1.414 / 1.440 deg) | 1.411 / 1.435 deg; the -6 dB two-way width is the one-way 3 dB width (2.00 deg) to 0.2 % |
| per-pulse amplitude on a rotating beam | equals the two-way voltage gain at that pulse to 1e-6 |
| hits per scan (24 rpm / 2 deg / 4 kHz; 12 / 1.2 / 2 kHz; 48 / 1.8 / 3 kHz) | 55, 34, 18 pulses vs 55.6, 33.3, 18.75 |
| per-CPI coherent loss vs `abs(sum w g)^2 / abs(sum w)^2` | within 0.0001 dB |
| beam-shape loss, 28 CPIs across the beam | 1.694 dB (same offsets: 1.694 dB; Blake's continuous 1.67 dB) |
| one CPI across one beamwidth, coherent | 1.831 dB vs 1.830 dB |
| straddle loss halfway between beams / steering loss at 45 deg | 6.021 dB / 3.007 dB (theory 6.021 / 3.010) |
| marine radar, 24 rpm, 4 boats, 4 scans | one plot per boat per scan; plots: range rms 3.5 m (60 m resolution), velocity rms 0.21 m/s (4 m/s Doppler bin), azimuth rms 0.10 deg (0.05 beamwidth) |
| tracks after 4 scans | one track per boat from scan 2 on, ids unchanged, updated every 2.5 s; range rms 2.5 m, radial velocity rms 0.13 m/s, ground velocity rms 0.5 m/s |
| beam-split azimuth, 24 passages at 3 dB per-sample SNR | centroid bias -0.021 deg, rms 0.062 deg; Gaussian fit bias +0.003 deg, rms 0.064 deg; plots' range rms 2.7 m, velocity rms 0.13 m/s |

## 10. Limits

* The pattern is in azimuth only (a fan beam that is wide in elevation).
* The beam's rotation during one echo's round trip is ignored (0.003 degrees at 3 km
  and 24 rpm).
* `ScanTracker` drives the regular `Tracker` one group of plots at a time, using its
  internal predict step.

## References

* M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001: ch. 2
  (integration of pulses, hits per scan, beam-shape loss) and ch. 8 (phased arrays).
* L. V. Blake, *Radar Range-Performance Analysis*, Artech House, 1986 (beam-shape loss).
* D. K. Barton, *Radar Equations for Modern Radar*, Artech House, 2013 (beam-shape loss,
  coherent and non-coherent integration).
* R. J. Mailloux, *Phased Array Antenna Handbook*, 2nd ed., Artech House, 2005 (beam
  broadening and gain when steered).
