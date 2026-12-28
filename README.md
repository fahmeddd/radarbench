<p align="center">
  <img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/brand/radarbench_logo.png" alt="RadarBench logo: Blip the pixel robot at a lab bench with a wrench and an oscilloscope" width="480">
</p>

# RadarBench — open-source radar toolkit

**Radar signal processing in pure Python and NumPy, from raw samples to tracked objects,
with every result checked against the truth, for range *and* speed.**

<p align="center">
  <img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/studio_ab.gif" alt="Animated RadarBench Studio window: a busy simulated street processed by two chains side by side; range-Doppler maps, CFAR thresholds, a top-down view and a metrics table update frame by frame" width="900">
</p>
<p align="center"><sub>RadarBench Studio comparing the stock CFAR detector (chain A, blue) with a trimmed-mean plug-in (chain B, orange) on the same simulated street: B finds 97 % of the targets, A 82 %.</sub></p>

**New here? → [Start here](https://github.com/fahmeddd/radarbench/blob/main/docs/start_here.md)**: install it and see your first detection in five minutes, no radar
background needed. Full documentation: **<https://fahmeddd.github.io/radarbench/>**

## What you can do with it

- **Learn radar** from first principles: 13 tutorials that run in your browser.
- **Simulate** a radar (FMCW, pulsed, CW and more) and the scene in front of it, and always know the right answer.
- **Process** raw samples into detections, angles, 3-D points and tracks, with one function per step.
- **Compare** a new algorithm with the stock one on the same frames in Studio, a desktop app.
- **Read** recordings from TI, Infineon, Acconeer and other radars, MATLAB files, ROS 2 bags, ASTERIX
  and public datasets, or show a radar live in ROS 2. To just look at one: `radarbench view recording.bin`.

NumPy is the only dependency. MIT licence, Python 3.10+.

## Quickstart

```bash
pip install radarbench   # NumPy is the only dependency
```

Simulate a 77 GHz radar looking down a street, detect what is there, and check
every detection against the truth, for **range and velocity**:

```python
import radarbench as rb

# A 77 GHz car radar (FMCW: frequency-swept "chirps") with 8 receive antennas
radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
street = [rb.Target(range=12, velocity=1.4, angle_deg=-10, snr_db=0, label="pedestrian"),
          rb.Target(range=22, velocity=4.5, angle_deg=20, snr_db=5, label="cyclist"),
          rb.Target(range=30, velocity=-11, angle_deg=5, snr_db=10, label="car")]  # + = moving away
raw = rb.simulate_frame(radar, street, rng=0)       # raw ADC cube, same shape a real radar gives
result = rb.RadarPipeline(radar).process(raw)       # FFTs -> CFAR detection -> angle
truth = [t.at(radar.dwell_time / 2) for t in street]  # where each one was mid-frame
for m, t in zip(rb.match_detections(result.detections, truth), truth):
    print(f"{t.label:<10} range {t.range + m.range_error:6.3f} m (truth {t.range:6.3f})  "
          f"velocity {t.velocity + m.velocity_error:+7.3f} m/s (truth {t.velocity:+7.3f})")
```

```text
pedestrian range 12.004 m (truth 12.004)  velocity  +1.395 m/s (truth  +1.400)
cyclist    range 22.011 m (truth 22.014)  velocity  +4.497 m/s (truth  +4.500)
car        range 29.967 m (truth 29.965)  velocity -11.004 m/s (truth -11.000)
```

Each range step of this radar is 19.5 cm and each velocity step 30 cm/s, yet both are right to a few millimetres (per second),
because the pipeline interpolates between steps. Range comes from how long the echo takes to return, velocity from how its
phase shifts from one chirp to the next. [Tutorial 1](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md) derives both from scratch.

## Find your way

| You are ... | Start with |
|---|---|
| new to radar | [Start here](https://github.com/fahmeddd/radarbench/blob/main/docs/start_here.md), then the [tutorials](https://github.com/fahmeddd/radarbench/blob/main/docs/all_tutorials.md) |
| an engineer testing an algorithm | [What's inside](https://github.com/fahmeddd/radarbench/blob/main/docs/inside.md) and the [Studio guide](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md) |
| the owner of a radar board | [Supported radars](https://github.com/fahmeddd/radarbench/blob/main/docs/devices.md) and [reading a real recording](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/07_real_recordings.md) |
| coming from MATLAB | [MATLAB and RadarBench](https://github.com/fahmeddd/radarbench/blob/main/docs/matlab.md) |
| working with a dataset | [RadarBench on real data](https://github.com/fahmeddd/radarbench/blob/main/docs/validation.md) and [machine-learning datasets](https://github.com/fahmeddd/radarbench/blob/main/docs/ml.md) |
| looking for one function | the [API pages](https://fahmeddd.github.io/radarbench/api/) |

## How far to trust it

Every part carries a label: *alpha* (it runs), *beta* (matches theory and simulation) or **stable** (proven on real radar
recordings, or pure maths). [What's proven, and what's not yet](https://github.com/fahmeddd/radarbench/blob/main/docs/maturity.md) lists the evidence part by part, and
[known limits](https://github.com/fahmeddd/radarbench/blob/main/docs/checked.md) says where it falls short. The two that matter most:

- **Most radar readers have never met a real file.** They follow the makers' documents; only the TI DCA1000 and MIT coffee-can readers
  have been checked on recordings from their radar. Test range *and* velocity on a known target first.
- **Not for safety-critical use.** It is for research, teaching and testing.

## RadarBench Studio

Studio (*alpha*) runs two processing chains on exactly the same frames and scores both against the truth: targets found, false
alarms, and errors in range, velocity and angle.

- **No Python?** Download it for Windows, macOS or Linux from the [Releases page](https://github.com/fahmeddd/radarbench/releases).
  The app is not code-signed, so your computer will warn you: [what to click](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md#2-install-and-launch).
- **With Python:** `pip install "radarbench[studio]"`, then `radarbench-studio`.

## Tutorials

| Start with | You learn |
|---|---|
| [1. Your first radar frame](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md) | range and velocity from raw samples |
| [2. Range-Doppler and CFAR](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/02_range_doppler_cfar.md) | finding targets in noise |
| [3. Angle finding and point clouds](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/03_angle_point_clouds.md) | direction from several antennas |
| [4. Tracking](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/04_tracking.md) | following objects from frame to frame |

[All 13 tutorials](https://github.com/fahmeddd/radarbench/blob/main/docs/all_tutorials.md), each with a button that runs it in your browser: micro-Doppler, SAR, beamforming, vital
signs and more.

## Get involved

Bug reports, questions and real recordings with known truth are the most useful things you can send:
[open an issue](https://github.com/fahmeddd/radarbench/issues). To change the code, see [CONTRIBUTING.md](https://github.com/fahmeddd/radarbench/blob/main/CONTRIBUTING.md); what comes
next is in [ROADMAP.md](https://github.com/fahmeddd/radarbench/blob/main/ROADMAP.md).

**Created by [Fahim Ahmed](https://github.com/fahmeddd)**, an RF and microwave
engineer. Fahim conceived RadarBench, set its scope and physics conventions,
chose the radars it supports and the checks it must pass, and directed and
reviewed its development. Developed with AI-assisted coding.

RadarBench builds on Stone Soup, doatools.py, Acoular, pyroomacoustics, FilterPy, asterix-specs and others:
[full credits, and how to cite](https://github.com/fahmeddd/radarbench/blob/main/docs/about.md).
