# Using RadarSimPy simulations in RadarBench

!!! danger "Alpha"
    This runs, but don't trust its numbers yet. Checked so far: Tested on arrays built in RadarSimPy's documented layout; RadarSimPy itself is never imported. Next: Run check_convention() with a real RadarSimPy install, and compare a target's range and velocity with RadarBench's own simulator. See [what's proven, and what's not yet](maturity.md).

**In one sentence:** simulate a scene in RadarSimPy (for example a 3-D car model
seen by your radar), hand its output arrays to RadarBench, and process, score and
compare them exactly like a real recording, with range AND velocity checked
against the truth.

---

## 1. Two tools, two strengths

A radar simulation has two halves:

1. **The scene and the signal.** What comes back from the world: how a target's
   shape reflects the wave, where it hides behind something else, how a wave
   bounces off the ground and then the target.
2. **The processing.** What your radar does with the samples: range FFT, Doppler
   FFT, CFAR detection, angle finding, tracking.

[RadarSimPy](https://radarsimx.com) is strong at half 1. Besides ideal point
targets it can **ray-trace 3-D models** (a mesh file such as `.stl` or `.obj`):
it shoots many rays at the model, follows their reflections, and adds up every
path that returns. A car then looks like a car to the radar (many scattering
points, a bright wheel arch, shadowed parts), not like a single dot.

RadarBench is strong at half 2: a processing pipeline you can change stage by
stage, scoring against truth, injection of targets into real recordings, and
Studio, where two processing chains run side by side on the same data.

The bridge in `radarbench.devices.radarsimpy` passes the data from one to the other.

## 2. The licence boundary (please read)

RadarSimPy is licensed **GPL-3.0**. RadarBench is **MIT**. These licences differ
in what they require from code that *contains* or *links to* the other, so the two
are kept strictly apart:

* RadarBench **never imports** RadarSimPy, contains **none of its code**, and does
  **not** list it as a dependency (not even an optional one).
* **You** install RadarSimPy yourself (from radarsimx.com) and run it in **your
  own script**.
* RadarBench only reads **data**: the NumPy arrays in the dictionary that
  RadarSimPy's `sim_radar` returns, and plain settings of your `Radar` object read
  by attribute name (or the same settings written as a Python `dict`).
* The bridge was written from RadarSimPy's **public documentation** only (links in
  section 9), never from its source code.

If you share a script that uses both, that script is your own work, and it is
your call how to license it; RadarBench itself stays MIT.

## 3. What the two programs disagree on, and how the bridge fixes it

Three things must match before numbers from one program mean the same in the other.

### 3.1 How the samples are stacked (layout)

RadarSimPy's `sim_radar` returns `baseband` (the echo, **without** noise),
`noise` and, if you simulated other radars, `interference`. Each has the shape
`[channels, pulses, samples]`. The first axis lists **frame, then transmitter,
then receiver**, receiver fastest. With K frames, M transmitters and N receivers,
row `(k*M + m)*N + n` is frame k, transmitter m, receiver n.

RadarBench wants one cube `(n_rx, n_pulses, n_fast)` per frame. For TDM-MIMO
(transmitters taking turns) RadarBench puts the chirps in **firing order** along
the slow-time axis: chirp `p*M + slot`. "Slot" is the order the transmitters fire
in, which the bridge reads from each transmitter's `delay` (so transmitter 2 may
fire before transmitter 1).

### 3.2 Which way is "right" (axes)

| | x | y | z | azimuth positive toward |
|---|---|---|---|---|
| RadarSimPy | forward (boresight) | **left** | up | left (+y) |
| RadarBench | **right** | forward (boresight) | up | right (+x) |

So `x_rb = -y_rs`, `y_rb = x_rs`, `z_rb = z_rs`, and **a target to RadarSimPy's
left has a negative azimuth in RadarBench**. Antenna positions become
RadarBench's `(h, v) = (-y_rs, z_rs)`. Helpers: `rs_to_rb`, `rb_to_rs`.

### 3.3 Which way the phase turns (Doppler sign)

A receiver mixes the echo with its own transmitted signal. RadarSimPy documents
its mixer as `TX x conj(RX)`, and says a target moving **away** has a
**positive** baseband Doppler frequency. RadarBench's FMCW raw data is built the
same way (`Tx * conj(Rx)`), so FMCW and TDM-MIMO data need **no change**.

RadarBench's CW and pulsed raw data are the echo itself, the complex conjugate of
`TX x conj(RX)`, so the bridge **conjugates** CW and pulsed data.

| RadarBench family | conjugate | doppler_sign |
|---|---|---|
| FMCW, TDM-MIMO FMCW | no | +1 |
| CW Doppler, Pulsed | yes | +1 |

After conversion, everywhere in RadarBench: **velocity + = moving away; an
approaching target reads negative.**

How this was checked: tests build RadarSimPy-shaped data from the documented
signal model (exact path lengths, the documented timestamps, `TX x conj(RX)`)
and run `radarbench.inject.suggest_convention`, which tries all four sign choices
on one known target and picks the one that lands on its true range, velocity and
angle. Result: FMCW needs nothing; CW and pulsed need the conjugate. Because the
bridge has not been run against RadarSimPy itself here, run the same check on one
of **your** runs (`check_convention`, section 5.3).

## 4. What maps to what

| Your RadarSimPy radar | RadarBench waveform |
|---|---|
| linear up-chirp (`f=[f0, f1]`), one transmitter | `FMCW` |
| linear up-chirp, several transmitters with evenly spaced `delay` (0, Tc, 2Tc...) and `prp = n_tx * Tc` | `TDMMIMO` |
| linear up-chirp, several transmitters all at `delay` 0 | `FMCW` on the M x N virtual array (RadarSimPy reports each Tx-Rx pair as its own channel) |
| constant `f`, pulses back to back (`prp * fs = samples per pulse`) | `CWDoppler` |
| constant `f` with a transmit gate (`mod_t`/`amp`, optional `phs` code), `t = prp` | `Pulsed` (rectangular or phase-coded pulse) |

The mapping, from first principles: the chirp starts at `f[0]` and sweeps
`f[-1] - f[0]` in `t[-1] - t[0]` seconds; the ADC takes `samples_per_pulse`
samples at `fs` from the chirp start; chirps repeat every `prp`, so the idle time
between chirps is `prp - chirp`. The wavelength used for velocity and angle is the
one at the middle of the sampled sweep, as everywhere in RadarBench.

Not mapped (you get an error that says why): down-chirps, non-linear sweeps or
chirped pulses, a different `prp` per pulse (staggered), per-pulse frequency
offsets, slow-time codes on the transmitters (`pulse_phs` / `pulse_amp`, used for
CDM or DDM MIMO), and range gating (`gate_delay != 0`).

**Pulsed radars read from a `Radar` object:** the object's store of the fast-time
gate is not documented, so pass the pulse yourself, e.g.
`waveform_from_radarsimpy(radar, pulse=rb.RectPulse(1e-6))`. If you pass the
constructor settings as a dict instead (section 5.1), the pulse is read from
`mod_t`, `amp` and `phs` automatically.

**Pulse made of held values:** RadarSimPy holds each `mod_t` value until the next
one. Such a pulse switches on at the first *sample after* the echo arrives, so in
our documented-model tests the measured range reads between 0 and 1 range sample
(`c / 2fs`) long, depending on where the true delay falls between two samples.
Sample faster than the pulse's chips if that matters to you.

## 5. Step by step

### 5.1 Tell RadarBench about your radar

Any of these works:

```python
from radarbench.devices import radarsimpy as rsb

wf = rsb.waveform_from_radarsimpy(radar)          # your RadarSimPy Radar object
wf = rsb.waveform_from_radarsimpy(settings)       # the constructor arguments as a dict (below)
print(wf.summary())                                # range/velocity resolution, max range...
```

The dict form repeats exactly what you passed to RadarSimPy's constructors, so you
can write it once and use it for both:

```python
settings = {
    "transmitter": dict(f=[77e9, 77.3e9], t=[0, 40e-6], tx_power=15, prp=50e-6, pulses=64,
                        channels=[dict(location=(0, 0, 0))]),
    "receiver": dict(fs=6.4e6, noise_figure=8, rf_gain=20, load_resistor=500, baseband_gain=30,
                     channels=[dict(location=(0, -n * 1.94e-3, 0)) for n in range(4)]),
    "frame_time": [0.0, 0.1, 0.2],
}
```

`radarsimpy_params(radar)` gives the settings as RadarBench's plain JSON-ready
dict (this is what recordings store).

### 5.2 Convert the data

```python
raw, wf = rsb.from_radarsimpy(result, radar)                      # all frames: (frames, n_rx, n_pulses, n_fast)
raw0, wf = rsb.from_radarsimpy(result, radar, frame=0, add_noise=True)   # one frame, echo + RadarSimPy's noise
```

* `add_noise=True` adds RadarSimPy's separate `noise` array (leave it off when you
  want the clean echo, e.g. for injection); `add_interference=True` adds
  `interference`.
* `doppler_sign=-1` negates every velocity (the same switch every RadarBench
  reader and Studio has). You should not need it for RadarSimPy data.

### 5.3 Check the conventions once on your own run

Simulate **one** point target with a clearly non-zero speed and a clearly
non-zero angle, then:

```python
truth = rsb.truth_from_radarsimpy(targets, radar)   # RadarBench Targets at the dwell centre
print(truth)                                         # range, velocity (+ = away), azimuth (+ = right)
chk = rsb.check_convention(result, radar, truth[0])
print(chk["ok"], chk["table"])
```

`ok=True` means the documented conventions hold for your RadarSimPy version. If
not, the dict names the extra `conjugate=` / `doppler_sign=` that fits; pass it to
`from_radarsimpy` (and please open an issue with your RadarSimPy version).
`from_radarsimpy(..., check_target=truth[0])` runs the same check and warns.

**Or run the ready-made check.** Put RadarSimPy's `radarsimpy` folder next to
[`scripts/check_radarsimpy.py`](https://github.com/fahmeddd/radarbench/blob/main/scripts/check_radarsimpy.py)
and run it. It simulates a known target for each radar type, plus a small 3-D plate, and
prints the range, velocity and angle errors. It works with RadarSimPy's free trial, which
allows one transmitter and one receiver; the antenna-array cases are then skipped.

### 5.4 Process and score (range AND velocity)

```python
import radarbench as rb

res = rb.RadarPipeline(wf).process(raw0)
for m in rb.match_detections(res.detections, truth, max_range_error=3 * wf.range_resolution,
                             max_velocity_error=3 * wf.velocity_resolution):
    print(f"found={m.matched}  range error {m.range_error:+.3f} m  velocity error {m.velocity_error:+.3f} m/s  "
          f"angle error {m.angle_error_deg:+.2f} deg")
```

Always look at the velocity error next to the range error: a wrong sign or a wrong
wavelength shows up in velocity long before it shows up in range.

### 5.5 Save it as a recording and open it in Studio

```python
path = rsb.save_radarsimpy_recording("street_car", result, radar, targets=targets)  # -> street_car.rsim.npz
```

The `.rsim.npz` file holds the arrays as RadarSimPy produced them, the radar
settings as JSON, and (when you pass `targets=` or `truth=`) the truth of every
frame. It is a plain NumPy zip loaded with `allow_pickle=False`, so opening one
cannot run code.

* In Python: `radarbench.devices.open_recording("street_car.rsim.npz")` yields
  ordinary RadarBench frames (raw cube + waveform + truth).
* In Studio: **Open recording -> Any radar (device adapters)**, choose the file;
  the device `radarsimpy` is detected automatically. With truth inside, Studio
  scores both processing chains (detection rate, range AND velocity errors), the
  same as for its built-in scenarios.

### 5.6 Inject a RadarSimPy target into another recording

RadarSimPy's `baseband` is noise-free, which is exactly what injection needs: a
receiver is linear, so "recording + this target" equals "recording" plus "this
target's echo alone" (see [Injection](injection.md)).

```python
from radarbench.inject import inject_echo, score

echo, wf = rsb.from_radarsimpy(result, radar, frame=0)           # the 3-D model's echo, no noise
new, record = inject_echo(my_recording, wf, echo, truth, snr_db=15.0)
print(rb.inject.score_table(score(rb.RadarPipeline(wf).process(new), record)))
```

`my_recording` must come from the **same radar settings** (`wf`): for a real
recording, build the RadarSimPy radar to match your hardware. `snr_db` sets the
echo's strongest range-Doppler cell relative to the recording's own noise.

## 6. Worked example (run it on your machine)

This script needs RadarSimPy installed by you; RadarBench does not install it. It
simulates a 77 GHz radar with 2 transmitters taking turns (TDM-MIMO) and 4
receivers, watching an ideal point target and, if you have one, a 3-D model.

```python
# radarsimpy_to_radarbench.py: run on your own machine (RadarSimPy installed separately)
import numpy as np
import radarbench as rb
from radarbench.devices import radarsimpy as rsb

from radarsimpy import Radar, Receiver, Transmitter      # your own RadarSimPy install (GPL-3.0)
from radarsimpy.simulator import sim_radar

c = 299_792_458.0
f0, bw, t_chirp, prp, fs = 77e9, 0.3e9, 40e-6, 50e-6, 6.4e6
d = c / (f0 + bw / 2) / 2                                  # half-wavelength spacing
n_tx, n_rx = 2, 4
settings = {
    "transmitter": dict(f=[f0, f0 + bw], t=[0, t_chirp], tx_power=15, prp=n_tx * prp, pulses=64,
                        channels=[dict(location=(0, -m * n_rx * d, 0), delay=m * prp) for m in range(n_tx)]),
    "receiver": dict(fs=fs, noise_figure=8, rf_gain=20, load_resistor=500, baseband_gain=30,
                     channels=[dict(location=(0, -n * d, 0)) for n in range(n_rx)]),
    "frame_time": [0.0, 0.1],
}
radar = Radar(transmitter=Transmitter(**settings["transmitter"]), receiver=Receiver(**settings["receiver"]),
              frame_time=settings["frame_time"])

# one point target 25 m away, 15 deg to the LEFT, approaching at 5 m/s
az = np.radians(15.0)
u = np.array([np.cos(az), np.sin(az), 0.0])
targets = [dict(location=tuple(25.0 * u), speed=tuple(-5.0 * u), rcs=10.0, phase=0)]
# a 3-D model instead (any mesh you have): dict(model="car.stl", location=(30, -2, 0), speed=(-8, 0, 0))

result = sim_radar(radar, targets)

truth = rsb.truth_from_radarsimpy(targets, settings)
print("truth:", truth)                                    # azimuth -15 deg (left), velocity -5 m/s
print("conventions ok:", rsb.check_convention(result, settings, truth[0])["ok"])

raw, wf = rsb.from_radarsimpy(result, settings, frame=0, add_noise=True)
print(wf.summary())
res = rb.RadarPipeline(wf).process(raw)
for m in rb.match_detections(res.detections, truth, max_range_error=3 * wf.range_resolution,
                             max_velocity_error=3 * wf.velocity_resolution):
    print(f"found={m.matched}  range error {m.range_error:+.3f} m  velocity error {m.velocity_error:+.3f} m/s  "
          f"angle error {m.angle_error_deg:+.2f} deg")

path = rsb.save_radarsimpy_recording("radarsimpy_demo", result, settings, targets=targets)
print("open in Studio:", path)
```

What you should see: the target found, range error a few millimetres, velocity
error a few mm/s, the velocity **negative** (approaching) and the azimuth
**negative** (to the left). If not, look at `check_convention` first.

## 7. How well it works (measured on documented-model data)

Data built from RadarSimPy's documented signal model, converted, then run through
`RadarPipeline` with default settings; 20 noise draws per case, about 30 dB SNR in
the range-Doppler cell (`tests/test_radarsimpy_adapter.py`, script in the review log).

| Radar | found | range RMSE | velocity RMSE | angle RMSE |
|---|---|---|---|---|
| FMCW 1 Tx x 4 Rx, 77 GHz | 40/40 | 0.007 m (0.014 res) | 0.007 m/s (0.011 res) | 0.26 deg |
| TDM-MIMO 3 Tx x 4 Rx (Tx fire out of index order) | 40/40 | 0.005 m (0.010 res) | 0.005 m/s (0.013 res) | 0.08 deg |
| FMCW, real ADC | 20/20 | 0.024 m (0.047 res) | 0.017 m/s (0.027 res) | 1.4 deg |
| CW 24 GHz | 40/40 | (no range) | 0.0002 m/s (0.020 res) | - |
| Pulsed, Barker-13 | 40/40 | 0.87 m (0.058 res) | 0.15 m/s (0.025 res) | - |

"res" = the radar's resolution (range or velocity). Approaching targets read
negative velocity in every case.

## 8. RadarBench's settings dict (what `.rsim.npz` stores)

`radarsimpy_params(radar)` returns (format `radarbench-radarsimpy-params`, version 1):
`f`, `t` (sweep points), `pulses`, `prp`, `f_offset`, `fs`, `bb_type`,
`gate_delay`, `tx_locations`, `tx_delays`, `rx_locations` (all in RadarSimPy's own
axes), `tx_pulse_mod_uniform`, `samples_per_pulse`, `frame_times`,
`radar_location`, `radar_speed`, `radar_rotation_deg` (yaw, pitch, roll),
`radar_rotation_rate_deg`, `noise_std`, `pulse` and `notes`. `truth_from_radarsimpy`
uses the radar's location, speed and attitude (rotation `R = Rz(yaw) Ry(-pitch)
Rx(roll)`, positive pitch = nose up) to put targets into the radar's own frame.
From a `Radar` object the attitude is read from `radar_prop`, which the API page
lists in radians (converted to degrees here); the constructor takes degrees.

## 9. Sources (RadarSimPy documentation)

* `sim_radar` and its output layout: <https://radarsimx.github.io/radarsimpy/api/sim.html>
* `Transmitter`, `Receiver`, `Radar` and their attributes: <https://radarsimx.github.io/radarsimpy/api/radar.html>
* Axes, azimuth/elevation, yaw/pitch/roll: <https://radarsimx.github.io/radarsimpy/user_guide/coordinate_systems.html>
* Mixer `TX x conj(RX)` and the Doppler sign: <https://radarsimx.github.io/radarsimpy/user_guide/doppler_convention.html>
* Timestamps of every sample, TDM by per-channel delay: <https://radarsimx.github.io/radarsimpy/user_guide/system_model.html>
* Waveforms, pulsed radar with `mod_t`/`amp`: <https://radarsimx.github.io/radarsimpy/user_guide/transmitter.html>
* `fs`, `bb_type`, `gate_delay`, separate noise: <https://radarsimx.github.io/radarsimpy/user_guide/receiver.html>
