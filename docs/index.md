# RadarBench

**Open-source radar toolkit.** RadarBench is a radar signal-processing
toolkit in pure Python and NumPy: small, tested building blocks for every
step from raw ADC samples to tracked objects, readers for real radars, and a
desktop app (Studio) for testing whether a new algorithm is really better.

Everything here is explained from first principles. You do not need a radar
background: the tutorials start from "a radio wave travels at the speed of
light" and build up.

**New here? Read [Start here](start_here.md) first**: install, your first comparison in
Studio, and your first ten lines of Python, in five minutes.

```python
import radarbench as rb      # RadarBench's Python package

radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
person = rb.Target(range=12, velocity=1.4, angle_deg=-10, snr_db=0)
result = rb.RadarPipeline(radar).process(rb.simulate_frame(radar, [person], rng=0))
d = result.detections[0]
print(f"range {d.range:.2f} m, velocity {d.velocity:+.2f} m/s, angle {d.angle_deg:+.1f} deg")
# range 12.00 m, velocity +1.40 m/s, angle -10.0 deg   (truth: 12 m, +1.4 m/s, -10 deg)
```

## Where to start

| If you want to ... | Go to |
|---|---|
| understand how a radar measures distance and speed | [Tutorial 1: your first radar frame](tutorials/01_first_frame.md) |
| detect targets automatically in noise and clutter | [Tutorial 2: range-Doppler and CFAR](tutorials/02_range_doppler_cfar.md) |
| find directions and build 3-D point clouds | [Tutorial 3: angle finding and point clouds](tutorials/03_angle_point_clouds.md) |
| follow objects over time | [Tutorial 4: tracking](tutorials/04_tracking.md) and the [tracking guide](tracking.md) |
| tell a drone from a bird | [Tutorial 5: micro-Doppler classification](tutorials/05_micro_doppler.md) |
| use a radar you can build yourself | [Tutorial 6: the MIT coffee-can radar](tutorials/06_coffee_can.md) and the [coffee-can guide](coffeecan.md) |
| load data from your own radar | [Tutorial 7: reading a real recording](tutorials/07_real_recordings.md) and [supported radars](devices.md) |
| test a new algorithm against the stock one | [Tutorial 8: writing a Studio plug-in](tutorials/08_studio_plugin.md) and the [Studio guide](studio.md) |
| make sharp images by moving the radar (SAR: backprojection, omega-k, moving targets, autofocus) | [Tutorial 9: SAR](tutorials/09_sar.md) and the [SAR guide (from first principles)](sar.md) |
| test a detector on real recordings with targets of known truth | [Tutorial 10: injecting synthetic targets](tutorials/10_injection.md) and the [injection guide](injection.md) |
| see why low targets fade and are placed at the wrong elevation over water | [Tutorial 11: clutter and multipath](tutorials/11_clutter_multipath.md) and the [multipath guide](multipath.md) |
| shape beams (tapers, nulls), null an interfering radar adaptively, and see why phase-steered beams squint across a chirp | [Tutorial 12: beamforming](tutorials/12_beamforming.md) and the [beamforming guide](beamforming.md) |
| measure breathing, heart rate and beat intervals from an echo's phase (CW and FMCW), with known truth | [Tutorial 13: vital signs](tutorials/13_vital_signs.md) and the [vital-signs guide](vitals.md) |
| put the radar on a moving car or rolling boat, with occlusion and changing conditions | [A radar on the move](platform.md) |
| estimate the radar's own velocity from stationary objects and track in world coordinates | [Ego-motion](egomotion.md) |
| simulate rotating or electronically scanned radars and track across scans | [Scanning radars](scanning.md) |
| see how other radars interfere, and remove it | [Interference from other radars](interference.md) |
| process RadarSimPy simulations in RadarBench | [RadarSimPy simulations](radarsimpy.md) |
| see how RadarBench does on public real-world radar datasets, failures included | [RadarBench on real data](validation.md) |
| see why ground, sea and rain echoes break detectors, and how MTI and CFAR fight back | [Tutorial 11](tutorials/11_clutter_multipath.md) and the [clutter guide](clutter.md) |
| understand exactly what the simulator models (timing, moving targets, extra echoes) | [How the simulator works](simulation.md) |
| pick the right angle-finding method (MUSIC, root-MUSIC, ESPRIT, IAA) and know its limit | [Angle finding (first principles)](angle_finding.md) |
| build labelled datasets for machine learning | [Machine-learning datasets](ml.md) |
| predict whether a target will be detected (Swerling, ROC, M-of-N) | [Detection theory](detection_theory.md) |
| see the maths behind a function | [Theory notes](theory.md) |
| make processing faster | [Performance](performance.md): optional Numba/CuPy backends, identical results |
| look up a radar term you have not met yet | [Glossary of radar terms](glossary.md) |
| know where a number comes from | [References](references.md) |

Each tutorial is runnable: copy its code blocks into one Python session in
order. Every one of them checks its results against the simulated truth —
**velocity as well as range** — and the test suite runs them all.

![RadarBench Studio comparing two CFAR detectors on the same frames](img/studio_ab.png)

## Conventions used everywhere

- Positive radial velocity means the object is moving **away** from the radar.
- Right-handed frame: `x` to the right, `y` straight out of the radar
  (boresight), `z` up. Azimuth is measured from boresight, elevation upwards.
- For FMCW radars, `fc` is the frequency at the first ADC sample; velocity and
  angle use the wavelength at the centre of the sampled sweep
  ([why](theory.md#19-which-frequency-sets-the-velocity-in-fmcw)).

## Honest status

- Every part says how far it is proven: stable, beta or alpha, with the evidence ([maturity](maturity.md)).
- Some file readers are checked on real recordings (TI raw captures, MATLAB files and the public datasets); others only
  on files built from the maker's documentation. [Supported radars](devices.md) says which. No live radar has been tested.
  Always check a new radar on a known target first ([Tutorial 7](tutorials/07_real_recordings.md)).
- RadarBench is MIT-licensed. Install it with `pip install radarbench`.
