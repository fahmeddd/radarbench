# Machine-learning datasets from simulated radar

!!! warning "Beta"
    Checked so far: Stable until 22 Dec 2026, when the re-audit found too little evidence for the label. Classifiers scored on KTH/SAAB, Glasgow and RadarScenes. RadarScenes road users, objects kept apart: balanced accuracy 0.73 (chance 0.20), but plain accuracy 74 %, below the 80 % of always answering "car", and two-wheeler precision 0.11. Its clusters were made by hand, which a radar in use does not have. The dataset generator is checked in simulation only. Not yet proven: A pass rule committed before the scores; a test on untouched recordings with clusters made automatically; plain accuracy above the most common class; at least 20 objects of every class; intervals by object; a comparison with standard classifiers; cluster speed checked against truth. See [what's proven, and what's not yet](maturity.md).

`radarbench.ml` turns simulated radar data into labelled datasets that you can
train a classifier or neural network on. This page explains what goes into a
dataset and why. Every code block runs (the test suite executes this page) and
checks its labels against the physics, velocity included.

## Why simulate training data?

A learning algorithm learns a mapping from an **input** (what the radar
measured) to a **label** (what was really there), and it learns only what its
examples show. Real labelled radar data are expensive: someone has to know,
for every echo, whether it was a drone or a bird, and how far away and how fast
it was. A simulator knows all of that exactly. Simulated data are the
quickest way to build and debug a training pipeline. A model meant for the
field must then be retrained, or at least checked, on labelled recordings from
your own radar.

## Four views of the same echoes

| `kind` | input | what it shows | made by |
|---|---|---|---|
| `"spectrogram"` | `(time, velocity)` image | micro-Doppler: blades, wings, limbs | `make_spectrogram_dataset` |
| `"features"` | 11 numbers | the spectrogram reduced to physical quantities | `features_dataset` |
| `"range_doppler"` | `(velocity, range)` image | one processed dwell (what CFAR sees) | `make_range_doppler_dataset` |
| `"pointcloud"` | `(points, 5)` table | the pipeline's detections: x, y, z, velocity, SNR | `make_pointcloud_dataset` |

**Spectrograms** carry the richest class information. A rigid car gives one
narrow Doppler line, while a drone's rotor blades sweep ± tens of m/s many times
a second (see the [micro-Doppler tutorial](tutorials/05_micro_doppler.md)).
**Range-Doppler maps and point clouds** here come from point scatterers. A
point has no moving parts, so in these two views the classes differ only in
their typical speeds and strengths (`ml.KINEMATIC_PRIORS`). They are meant for
training detectors and regressors, or for testing a point-cloud network's
plumbing, not for learning micro-Doppler.

## Labels

Every sample carries the truth for each target, as the columns of
`ds.targets` (`ml.LABEL_FIELDS`):

| column | meaning | unit |
|---|---|---|
| `class_id` | index into `ds.class_names` | |
| `range` | at the centre of the observation | m |
| `velocity` | radial, positive = moving away | m/s |
| `angle` | azimuth (0 = boresight, + = right) | deg |
| `elevation` | above boresight | deg |
| `snr_db` | per raw sample | dB |

Range and velocity are given at the *centre* of the dwell, because that is the
moment a range/Doppler measurement represents. `ds.y` is the class of the
strongest target, and `ds.label("velocity")` gives one column for that target.

## Spectrograms: make, check, split, save

```python
import numpy as np
import radarbench as orad
from radarbench import ml

# A 24 GHz CW Doppler sensor sampling at 40 kHz (no range measurement).
radar = orad.CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096)
ds = ml.make_spectrogram_dataset(radar, n_per_class=20, seed=7)
print(ds.X.shape, ds.class_names)

# Physics check: in each time slice the strongest line is the target's body, so
# its median velocity must equal the velocity label (sign included).
v_axis = ds.axes["velocity"]
body = np.array([np.median(v_axis[np.argmax(img, axis=1)]) for img in ds.X])
err = body - ds.label("velocity")
print(f"body-line velocity vs label: worst error {np.abs(err).max():.2f} m/s "
      f"(pooled bin {v_axis[1] - v_axis[0]:.2f} m/s)")
assert np.all(np.abs(err) < 2.5)
```

```text
(80, 64, 64) ('drone', 'bird', 'human', 'vehicle')
body-line velocity vs label: worst error 0.83 m/s (pooled bin 1.25 m/s)
```

Each input is velocity against time in dB above the noise floor. The image is
pooled to 64 × 64 so that a dataset fits in memory. The full-resolution
spectrogram's 11 features are kept in `ds.extra["features"]`.

**Seeds.** Sample `i` is generated from child `i` of one master seed
(`numpy.random.SeedSequence(seed).spawn`). The same seed always gives the
same data, and asking for more samples never changes the ones you already had.

**Splits.** A model must be scored on samples it never saw. `ds.split` shuffles
each class separately and cuts it into train, validation and test parts
(stratified), so each part has the same class mix and no sample appears twice.

```python
parts = ds.split((0.6, 0.2, 0.2), seed=0)
print({k: len(v) for k, v in parts.items()})
tr, te = set(parts["train"].extra["seed_index"]), set(parts["test"].extra["seed_index"])
assert not tr & te                                  # no leakage between train and test

ds.save_npz("micro_doppler.npz")                    # plain arrays, no pickles
back = ml.MLDataset.load_npz("micro_doppler.npz")
assert np.array_equal(back.X, ds.X) and np.array_equal(back.targets, ds.targets)
```

```text
{'train': 48, 'val': 16, 'test': 16}
```

The `.npz` file opens with `numpy.load(path, allow_pickle=False)` in any
NumPy program. Its arrays are `X`, `y`, `targets`, `n_targets`,
`class_names`, `label_fields`, `axis__*`, `extra__*` and `meta_json` (the
radar and generator settings, as JSON).

## Train a classifier

Without PyTorch, use the pure-NumPy classifiers on the micro-Doppler features.
Always compare against a trivial baseline, such as always guessing the most
common class: a model that does no better has learned nothing.

```python
model = ml.train_numpy_classifier(parts["train"])          # softmax regression
test = parts["test"]
acc = np.mean(model.predict(ml.features_dataset(test).X) == test.y)
baseline = np.bincount(test.y).max() / len(test)
print(f"NumPy softmax on features: test accuracy {acc:.2f} (always-guess baseline {baseline:.2f})")
assert acc > baseline + 0.2
```

```text
NumPy softmax on features: test accuracy 0.75 (always-guess baseline 0.25)
```

With PyTorch (`pip install "radarbench[ml]"`), `ds.to_torch()` gives a
`torch.utils.data.Dataset`. Images get a channel axis `(1, H, W)`. The target
can be `"class"`, `"regression"` (range, velocity, angle), one label name, or
`"all"`. `ml.train_tiny_classifier` trains a ~3k-parameter CNN on spectrograms,
deterministically for a given seed. PyTorch is imported only inside these
functions, so `import radarbench` never needs it.

```python
if ml.have_torch():
    cnn, history = ml.train_tiny_classifier(parts["train"], parts["val"], epochs=25, seed=0)
    acc_cnn = np.mean(ml.predict_torch(cnn, test) == test.y)
    print(f"tiny CNN on spectrograms: test accuracy {acc_cnn:.2f}")
    assert history["train_loss"][-1] < history["train_loss"][0]
else:
    print("PyTorch not installed: skipped the CNN (the NumPy classifier above still works)")
```

```text
tiny CNN on spectrograms: test accuracy 0.56
```

(That is the output with PyTorch 2.x on a CPU. Without PyTorch the block prints
the "skipped" line instead. The tiny CNN sees only 48 training images here, so
the hand-crafted physical features do better. Give it more data before
comparing the two.)

`ml.example()` runs this whole recipe in one call.

## Range-Doppler maps and point clouds

```python
radar77 = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                    sample_rate=10e6, n_samples=256, n_chirps=64, n_rx=8)
rd = ml.make_range_doppler_dataset(radar77, n_samples=6, seed=1, snr_db_range=(0, 10))
print("range-Doppler inputs:", rd.X.shape, " targets per map:", rd.n_targets)

# Physics check: each labelled (velocity, range) sits on a bright blob.
for img, tg, k in zip(rd.X, rd.targets, rd.n_targets):
    for _, r, v, *_ in tg[:k]:
        i = np.argmin(np.abs(rd.axes["velocity"] - v)); j = np.argmin(np.abs(rd.axes["range"] - r))
        assert img[max(i - 1, 0): i + 2, max(j - 1, 0): j + 2].max() > 15   # dB above noise

pc = ml.make_pointcloud_dataset(radar77, n_samples=6, seed=1, snr_db_range=(0, 10))
pts, lab = pc.X[0][pc.extra["point_mask"][0]], pc.extra["point_label"][0][pc.extra["point_mask"][0]]
t0 = pc.targets[0, 0]                                   # strongest target of scene 0
p0 = pts[lab == t0[0]][0]                               # its strongest point
rng_p = np.linalg.norm(p0[:3])
print(f"point vs truth: range {rng_p:.2f}/{t0[1]:.2f} m, velocity {p0[3]:.2f}/{t0[2]:.2f} m/s, "
      f"azimuth {np.degrees(np.arctan2(p0[0], p0[1])):.1f}/{t0[3]:.1f} deg")
assert abs(rng_p - t0[1]) < radar77.range_resolution
assert abs(p0[3] - t0[2]) < radar77.velocity_resolution      # Doppler velocity vs truth
```

```text
range-Doppler inputs: (6, 64, 256)  targets per map: [1 3 2 1 3 1]
point vs truth: range 15.30/15.30 m, velocity 1.05/1.04 m/s, azimuth 37.5/37.5 deg
```

For the point clouds, `extra["point_label"]` labels each point with the class
of the target it came from, or -1 for a false alarm or sidelobe. Those are the
labels a point-segmentation network needs.

## Good practice

* **Split before you look.** Choose models and settings on the validation part
  and report the test part once. Statistics used for normalisation come from the
  training part only (`train_tiny_classifier` does this).
* **Vary the nuisance factors.** SNR, aspect (`look_deg`), range and speed are
  drawn at random so the model cannot learn a shortcut, such as "loud = car".
* **Mind the gap to reality.** Real clutter, multipath and hardware effects are
  absent here. Mixing in labelled recordings (`radarbench.datasets.FeatureSet`)
  is the honest next step.
