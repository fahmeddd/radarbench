# Tutorial 5: micro-Doppler — telling a drone from a bird

!!! warning "Beta"
    Checked so far: Stable until 22 Dec 2026, when the re-audit found too little evidence for the label (the scores themselves reproduced). KTH/SAAB people/birds/multirotors/reflector, recordings kept apart: balanced accuracy 0.85 per 15 ms, 0.96 per second (chance 0.25); body speed within 3 mm/s on fixed reflectors. Glasgow activities, person numbers kept apart: 0.62 (chance 0.17). The spectrogram equals SciPy's. Not yet proven: A pass rule committed before the scores; confidence intervals by recording or person; a test on untouched recordings and people (all of KTH/SAAB and Glasgow has been used); aircraft types the classifier has not seen (all six occur in training); limb speeds checked against truth; why speeds on Glasgow read about 0.8 of the range rate (their direction was reversed until 22 Dec 2026); an exact reference for every feature. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/05_micro_doppler.ipynb)

**What you will learn:** why moving *parts* (rotor blades, wings, legs) spread
an object's Doppler into a characteristic pattern; how a **spectrogram** shows
it; which physical numbers (blade-tip speed, flash rate) you can read off;
and how to train a simple classifier on features of that pattern. The body
velocity is checked against the truth, and so is every physical number we
read from the spectrogram.

**Before this:** [Tutorial 1](01_first_frame.md) (Doppler).

---

## 1. The physics

Doppler measures radial velocity. A rigid car has one velocity, so its echo is
one line in the Doppler spectrum. But a drone's rotor blades move relative to
its body: a point on a blade at radius `r`, spinning at `f_r` revolutions per
second, moves at `2π·f_r·r`. On the side coming towards the radar the blade
*adds* that speed; on the other side it *subtracts* it. So the echo contains
every velocity from `v_body − v_tip` to `v_body + v_tip`, where the **tip
speed** is

```
v_tip = 2π · f_r · L          (L = blade length)
```

A DJI Phantom 4 spins its rotors at about 70 rev/s with 12 cm blades
(measured; see [references](../references.md)), so `v_tip ≈ 53 m/s` — far
faster than the drone itself.

!!! tip blip "Blip's key idea"
    Ping! A rigid object sings one Doppler note; spinning blades sing a whole chord,
    from `v_body − v_tip` to `v_body + v_tip`. At 70 rev/s with 12 cm blades the tip
    moves at 2π × 70 × 0.12 ≈ 53 m/s, far faster than the body.

Two more effects:

- **Blade flashes.** A blade reflects most strongly when it is broadside to
  the radar, which happens twice per revolution for a 2-blade rotor. The
  flashes repeat at `n_blades × f_r` = 140 Hz for the Phantom 4. (With an odd
  number of blades no two are broadside together, so they come twice as often:
  `2 × n_blades × f_r`.)
- **Birds and people** are slower. Wings flap a few times per second; legs
  and arms swing at walking pace. Their micro-Doppler spreads only a few m/s
  and repeats at a few Hz.

To see velocities up to ±53 m/s the radar must sample fast enough: the largest
unambiguous speed is `λ·f_s / 4`. A 24 GHz CW radar (`λ` = 12.4 mm) sampling
at 40 kHz reaches ±124 m/s. CW radars have no range, but they are cheap and
ideal for this.

## 2. A spectrogram of a drone

A **spectrogram** chops the signal into short overlapping windows and takes a
Doppler FFT of each: velocity versus time. The window length is a trade-off:
longer windows resolve velocity finer (`λ / (2·T_window)`) but blur fast
events in time.

```python
import numpy as np
import radarbench as orad
from radarbench import microdoppler as md

radar = orad.CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096)
print(f"wavelength {radar.wavelength * 1e3:.1f} mm, unambiguous velocity +/-{radar.max_velocity:.0f} m/s")

drone = md.drone_from_preset("DJI Phantom 4", body_velocity=4.0)   # flying away at 4 m/s
print(f"rotor {drone.rotor_rate_hz:.0f} rev/s, blade {drone.blade_length * 100:.0f} cm, "
      f"{drone.n_blades} blades, rotor disc tilted {drone.look_deg:.0f} deg from the line of sight")

x = md.simulate_micro_doppler(drone, radar, duration=1.0, snr_db=25, rng=0)   # slow-time signal
spec = md.spectrogram(x, radar.pri, radar.wavelength, window_len=512, hop=64)
dv = spec.velocities[1] - spec.velocities[0]
print(f"spectrogram: {spec.power.shape[0]} time steps x {spec.power.shape[1]} velocity bins of {dv:.2f} m/s")
```

```text
wavelength 12.4 mm, unambiguous velocity +/-124 m/s
rotor 70 rev/s, blade 12 cm, 2 blades, rotor disc tilted 10 deg from the line of sight
spectrogram: 618 time steps x 512 velocity bins of 0.49 m/s
```

<!-- notebook-code
# Picture it: velocity against time. The body is the bright line near +4 m/s,
# the rotor blades fill the band out to about +/-52 m/s around it.
from radarbench.plotting import plot_spectrogram
import matplotlib.pyplot as plt
plot_spectrogram(spec, title="DJI Phantom 4 model, 24 GHz CW"); plt.show()
-->

### Check 1: body velocity against the truth

The body is the strongest scatterer, so the peak of each time step is the
body line.

```python
body_v = np.median(spec.velocities[np.argmax(spec.power, axis=1)])
print(f"body velocity: measured {body_v:.2f} m/s, truth {drone.body_velocity:.2f} m/s, "
      f"error {body_v - drone.body_velocity:+.2f} (bin size {dv:.2f})")
assert abs(body_v - drone.body_velocity) <= dv
```

```text
body velocity: measured 3.88 m/s, truth 4.00 m/s, error -0.12 (bin size 0.49)
```

### Check 2: the rotor band reaches the blade-tip speed

Cells more than 10 dB above the noise floor are "occupied" (noise alone does
that with probability `e⁻¹⁰`, five in 100 000). The outer edges of the occupied
band should sit at `body ± v_tip·cos(look)`.

```python
noise = np.median(spec.power) / np.log(2)          # mean of exponential noise = median / ln 2
occupied = spec.power > 10 * noise
top = np.percentile([spec.velocities[o].max() for o in occupied if o.any()], 90)
bottom = np.percentile([spec.velocities[o].min() for o in occupied if o.any()], 10)
v_tip = 2 * np.pi * drone.rotor_rate_hz * drone.blade_length * np.cos(np.radians(drone.look_deg))
print(f"rotor band {bottom:.1f} .. {top:.1f} m/s; predicted {drone.body_velocity - v_tip:.1f} .. "
      f"{drone.body_velocity + v_tip:.1f} m/s (tip speed {v_tip:.1f} m/s)")
assert abs(top - (drone.body_velocity + v_tip)) < 4 and abs(bottom - (drone.body_velocity - v_tip)) < 4
```

```text
rotor band -46.1 .. 53.9 m/s; predicted -48.0 .. 56.0 m/s (tip speed 52.0 m/s)
```

The band edges are about 2 m/s inside the prediction: the very tip is a thin
sliver of blade with little echo, so it is not always 10 dB above the noise.
(The rotors also spin at slightly different rates in the model, ±5 %.)

### Check 3: blade flashes at blades × rotor rate

The **cadence** feature finds how often the micro-Doppler energy repeats.

```python
features = dict(zip(md.FEATURE_NAMES, md.extract_features(spec)))
predicted = drone.n_blades * drone.rotor_rate_hz
print(f"cadence {features['cadence_hz']:.0f} Hz, predicted n_blades x rotor rate = {predicted:.0f} Hz")
assert abs(features["cadence_hz"] - predicted) < 0.1 * predicted
```

```text
cadence 138 Hz, predicted n_blades x rotor rate = 140 Hz
```

!!! tip blip "Blip's warning"
    A spectrogram window is a trade: a long one gives fine velocity bins but blurs
    fast changes in time, a short one does the opposite. Choose it for what you want
    to see; blade flashes 140 times a second need short windows.

## 3. Four classes side by side

```python
models = {
    "drone":   drone,
    "bird":    md.BirdModel(300, 10.0, wing_length=0.4 * md.bird_from_mass(0.35)[0],
                            flap_rate_hz=md.bird_from_mass(0.35)[2]),     # 350 g bird, Pennycuick wingbeat
    "person":  md.HumanModel(300, 1.4, gait_rate_hz=0.95),                 # walking 1.4 m/s
    "vehicle": md.VehicleModel(300, 15.0),                                 # rigid, 15 m/s
}
print(f"{'class':8s} {'body v':>7s} {'truth':>6s} {'spread p90':>11s} {'beyond 10 m/s':>14s}")
for name, model in models.items():
    s = md.spectrogram(md.simulate_micro_doppler(model, radar, duration=1.0, snr_db=25, rng=0),
                       radar.pri, radar.wavelength, window_len=512, hop=64)
    f = dict(zip(md.FEATURE_NAMES, md.extract_features(s)))
    body = np.median(s.velocities[np.argmax(s.power, axis=1)])
    print(f"{name:8s} {body:7.2f} {model.body_velocity:6.2f} {10 ** f['doppler_spread_p90'] - 1:9.1f} m/s"
          f" {10 ** f['energy_beyond_10mps']:13.4f}")
    assert abs(body - model.body_velocity) <= dv
```

```text
class     body v  truth  spread p90  beyond 10 m/s
drone       3.88   4.00      99.5 m/s        0.0124
bird       10.19  10.00       6.3 m/s        0.0000
person      1.46   1.40       2.9 m/s        0.0000
vehicle    15.05  15.00       2.4 m/s        0.0000
```

Only the drone has energy more than 10 m/s away from its body line (about
1 % of its echo, and a 100 m/s wide band). The bird, the person and the
vehicle each spread only a few m/s, so telling *them* apart needs the other
features too: how periodic the spread is (cadence: wingbeats and footsteps
repeat, a car does not), body speed, and how symmetric the sidebands are.
Every body velocity is within one bin of the truth.

## 4. Train and test a classifier

`make_dataset` simulates many random drones, birds, people and vehicles, each
with parameters drawn from **measured ranges** (rotor rates 70–140 rev/s,
blades 10–27 cm, bird masses 20 g–5 kg, walking speeds 0.8–2.2 m/s, SNR
5–25 dB), and turns each into 11 features. A **softmax classifier**
(multinomial logistic regression) learns a weighted vote over the features for
each class.

```python
X, y, names = md.make_dataset(radar, n_per_class=40, duration=0.5, snr_db_range=(5, 25),
                              window_len=512, hop=64, rng=1)
Xtr, Xte, ytr, yte = md.train_test_split(X, y, test_fraction=0.3, rng=2)
clf = md.SoftmaxClassifier().fit(Xtr, ytr, names)
print(md.classification_report(yte, clf.predict(Xte), names))
assert np.mean(clf.predict(Xte) == yte) > 0.75     # chance would be 0.25
```

```text
accuracy: 0.917

class    precision  recall    n
drone         1.00    0.67   12
bird          1.00    1.00   12
human         0.86    1.00   12
vehicle       0.86    1.00   12

confusion (rows = true, cols = predicted):
           drone    bird   human vehicle
drone          8       0       2       2
bird           0      12       0       0
human          0       0      12       0
vehicle        0       0       0      12
```

!!! tip blip "Blip's challenge"
    Try `snr_db_range=(0, 10)` in `make_dataset` and train again: weaker echoes bury
    the faint blade sidebands, so expect the accuracy to drop. Scope is wiggling
    with excitement to see by how much.

**Read this honestly.** About 90 % on *simulated* data, from a small test set
(48 examples, so a few per cent either way is luck). The confusion matrix
shows where the mistakes are: 4 of the 12 test drones were called a person or
a vehicle, which is the dangerous direction for a drone detector. Real accuracy has to be measured
on real labelled recordings: tutorial 7 shows how to read them, and
`radarbench.datasets.FeatureSet` collects labelled features from them for
training.

!!! tip blip "Blip's warning"
    With 48 test examples, one mistake moves the accuracy by about 2 %. Read the
    confusion matrix, then test on real labelled recordings before believing any
    number from simulated data.

## What you did

- Moving parts add their own Doppler: rotor blades spread the echo to
  `±2π·f_r·L`, and flash at `n_blades × f_r` (twice that for an odd number of blades).
- A spectrogram shows velocity versus time; window length trades velocity
  resolution against time resolution.
- You checked the body velocity, the blade-tip band and the flash rate against
  the physics, then trained a classifier and read its result with appropriate
  caution.

!!! tip blip "Blip's recap"
    Moving parts add their own Doppler, so the *shape* of the spectrum tells you
    what an object is. The body velocity of all four classes still matched the truth
    within one velocity bin. ...echo received.

**Next:** [Tutorial 6](06_coffee_can.md) — the MIT coffee-can radar: a radar you
can build, recorded through a sound card.
